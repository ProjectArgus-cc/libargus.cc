package cc.projectargus.libargus.security;

import static org.junit.jupiter.api.Assertions.*;

import java.io.IOException;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Base64;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Fanged security tests for {@link ArgusMediaSecurity} covering SSRF/UNC blocking,
 * symlink confinement, CWE-209 path redaction, existence-oracle collapse, TOCTOU bounded reads,
 * and zero-allocation exact Base64 bounds enforcement.
 */
class ArgusMediaSecurityTest {

    @TempDir
    Path tempDir;

    @Test
    void testSsrfSchemesAndUncAuthoritiesRejected() {
        ArgusMediaSecurity.Policy permissive = ArgusMediaSecurity.Policy.builder()
            .allowLocalFileMedia(true)
            .maxMediaBytes(4096)
            .build();

        for (String badUri : new String[]{
            "http://169.254.169.254/latest/meta-data/",
            "https://example.com/image.png",
            "ftp://example.com/clip.wav",
            "jar:file:///tmp/archive.jar!/img.png",
            "file://attacker.example/share/leak.png",
            "file://127.0.0.1/c$/Windows/win.ini",
            "file:///tmp/photo.png?token=secret",
            "file:///tmp/photo.png#section"
        }) {
            IllegalArgumentException ex = assertThrows(
                IllegalArgumentException.class,
                () -> permissive.resolveAuthorizedLocalFile(URI.create(badUri), "ImageContent"),
                "Must reject URI: " + badUri
            );
            assertNotNull(ex.getMessage());
        }

        // Raw Windows UNC path strings must also be rejected directly on Path overloads
        assertThrows(
            IllegalArgumentException.class,
            () -> permissive.resolveAuthorizedLocalFile(Path.of("\\\\attacker.example\\share\\leak.png"), "ImageContent")
        );
    }

    @Test
    void testDefaultDenyAndFailSafeConfinementPrecedence() throws IOException {
        Path root = Files.createDirectory(tempDir.resolve("sandbox"));
        Path outside = Files.createDirectory(tempDir.resolve("outside"));
        Path insideFile = Files.write(root.resolve("ok.bin"), new byte[]{1, 2, 3, 4});
        Path outsideFile = Files.write(outside.resolve("secret.bin"), new byte[]{9, 8, 7, 6});

        // Strict default policy denies all local files
        ArgusMediaSecurity.Policy strict = ArgusMediaSecurity.Policy.strict();
        assertEquals(ArgusMediaSecurity.LocalFileAccess.DENY, strict.localFileAccess());
        IllegalArgumentException denyEx = assertThrows(
            IllegalArgumentException.class,
            () -> strict.resolveAuthorizedLocalFile(insideFile.toUri(), "ImageContent")
        );
        assertTrue(denyEx.getMessage().contains("allowedMediaRoot"));

        // Even when allowLocalFileMedia(true) is ALSO set, allowedMediaRoot confinement MUST win
        ArgusMediaSecurity.Policy confined = ArgusMediaSecurity.Policy.builder()
            .allowedMediaRoot(root)
            .allowLocalFileMedia(true)
            .maxMediaBytes(1024)
            .build();
        assertEquals(ArgusMediaSecurity.LocalFileAccess.CONFINED_TO_ROOT, confined.localFileAccess());
        assertEquals(insideFile.toRealPath(), confined.resolveAuthorizedLocalFile(insideFile.toUri(), "ImageContent"));
        assertThrows(
            SecurityException.class,
            () -> confined.resolveAuthorizedLocalFile(outsideFile.toUri(), "ImageContent")
        );
    }

    @Test
    void testSymlinkEscapeRedactsPathsAndCollapsesExistenceOracle() throws IOException {
        Path root = Files.createDirectory(tempDir.resolve("media_root_secret_dir"));
        Path outside = Files.createDirectory(tempDir.resolve("outside_secret_dir"));
        Path secretExisting = Files.write(outside.resolve("classified.txt"), "topsecret".getBytes(StandardCharsets.UTF_8));
        Path secretMissing = outside.resolve("does_not_exist.txt");

        Path symlinkEscape = root.resolve("escape_link.png");
        try {
            Files.createSymbolicLink(symlinkEscape, secretExisting);
        } catch (UnsupportedOperationException | IOException e) {
            // Fall back to lexical traversal check if OS disallows symlinks
            symlinkEscape = root.resolve("../outside_secret_dir/classified.txt");
        }

        ArgusMediaSecurity.Policy policy = ArgusMediaSecurity.Policy.confinedTo(root);

        Path finalEscape = symlinkEscape;
        SecurityException symlinkEx = assertThrows(
            SecurityException.class,
            () -> policy.resolveAuthorizedLocalFile(finalEscape, "AudioContent")
        );
        SecurityException existingOutsideEx = assertThrows(
            SecurityException.class,
            () -> policy.resolveAuthorizedLocalFile(secretExisting.toUri(), "AudioContent")
        );
        SecurityException missingOutsideEx = assertThrows(
            SecurityException.class,
            () -> policy.resolveAuthorizedLocalFile(secretMissing.toUri(), "AudioContent")
        );

        // CWE-209: Never leak resolved symlink targets or configured root paths
        for (SecurityException ex : new SecurityException[]{symlinkEx, existingOutsideEx, missingOutsideEx}) {
            String msg = ex.getMessage();
            assertFalse(msg.contains("classified.txt"), "SecurityException leaked target filename: " + msg);
            assertFalse(msg.contains("outside_secret_dir"), "SecurityException leaked outside directory: " + msg);
            assertFalse(msg.contains("media_root_secret_dir"), "SecurityException leaked root directory: " + msg);
        }

        // Existence oracle collapse: existing vs non-existent outside files yield identical SecurityException message
        assertEquals(existingOutsideEx.getMessage(), missingOutsideEx.getMessage());
    }

    @Test
    void testBoundedLocalFileReadAndRegularFileValidation() throws IOException {
        Path root = Files.createDirectory(tempDir.resolve("root"));
        byte[] exactPayload = new byte[128];
        Arrays.fill(exactPayload, (byte) 0x5A);
        Path exactFile = Files.write(root.resolve("exact.bin"), exactPayload);
        Path overFile = Files.write(root.resolve("over.bin"), new byte[129]);
        Path emptyFile = Files.write(root.resolve("empty.bin"), new byte[0]);

        ArgusMediaSecurity.Policy policy = ArgusMediaSecurity.Policy.builder()
            .allowedMediaRoot(root)
            .maxMediaBytes(128)
            .build();

        assertArrayEquals(exactPayload, policy.readAuthorizedLocalFileBytes(exactFile.toUri(), "AudioContent"));
        assertArrayEquals(exactPayload, policy.readAuthorizedLocalFileBytes(exactFile, "AudioContent"));

        assertThrows(IllegalArgumentException.class, () -> policy.readAuthorizedLocalFileBytes(overFile.toUri(), "AudioContent"));
        assertThrows(IllegalArgumentException.class, () -> policy.readAuthorizedLocalFileBytes(emptyFile.toUri(), "AudioContent"));
        IllegalArgumentException dirEx = assertThrows(
            IllegalArgumentException.class,
            () -> policy.resolveAuthorizedLocalFile(root.toUri(), "ImageContent")
        );
        assertTrue(dirEx.getMessage().contains("regular file"));
    }

    @Test
    void testExactBoundedBase64MimeWrappingAndOversizedHeaderDefense() {
        // 1. Exact maxMediaBytes MIME-wrapped payload (with \r\n every 76 chars) must NOT be falsely rejected
        byte[] exact120 = new byte[120];
        for (int i = 0; i < exact120.length; i++) {
            exact120[i] = (byte) (i * 7 + 3);
        }
        String mimeWrapped = "  data:audio/wav;base64,\r\n" + Base64.getMimeEncoder(76, new byte[]{'\r', '\n'}).encodeToString(exact120) + "\r\n";
        assertArrayEquals(exact120, ArgusMediaSecurity.decodeBoundedBase64(mimeWrapped, 120, "AudioContent"));

        // Test every mod-3 remainder (exact cap = 1, 2, 3, 4, 64)
        for (int len : new int[]{1, 2, 3, 4, 64}) {
            byte[] payload = new byte[len];
            Arrays.fill(payload, (byte) 0x33);
            String b64 = Base64.getEncoder().encodeToString(payload);
            assertArrayEquals(payload, ArgusMediaSecurity.decodeBoundedBase64(b64, len, "ImageContent"));
            if (len > 1) {
                assertThrows(
                    IllegalArgumentException.class,
                    () -> ArgusMediaSecurity.decodeBoundedBase64(b64, len - 1, "ImageContent")
                );
            }
        }

        // 2. Oversized payload (65 bytes vs 64 cap) rejected
        String over65 = Base64.getEncoder().encodeToString(new byte[65]);
        IllegalArgumentException sizeEx = assertThrows(
            IllegalArgumentException.class,
            () -> ArgusMediaSecurity.decodeBoundedBase64(over65, 64, "ImageContent")
        );
        assertTrue(sizeEx.getMessage().contains("maxMediaBytes"));

        // 3. Oversized data: header without comma within 256 chars rejected before scanning payload
        String hugeBadHeader = "data:" + "x".repeat(512) + ";base64,AAAA";
        assertThrows(
            IllegalArgumentException.class,
            () -> ArgusMediaSecurity.decodeBoundedBase64(hugeBadHeader, 64, "ImageContent")
        );

        // 4. Malformed characters / empty / truncated quantum rejected
        assertThrows(IllegalArgumentException.class, () -> ArgusMediaSecurity.decodeBoundedBase64("   ", 64, "ImageContent"));
        assertThrows(IllegalArgumentException.class, () -> ArgusMediaSecurity.decodeBoundedBase64("A", 64, "ImageContent"));
        assertThrows(IllegalArgumentException.class, () -> ArgusMediaSecurity.decodeBoundedBase64("AA!=", 64, "ImageContent"));
        assertThrows(IllegalArgumentException.class, () -> ArgusMediaSecurity.decodeBoundedBase64("AA==AA", 64, "ImageContent"));
    }

    @Test
    void testValidateBinaryPayloadBounds() {
        byte[] ok = new byte[]{1, 2, 3};
        assertSame(ok, ArgusMediaSecurity.validateBinaryPayload(ok, 3, "AudioContent"));
        assertThrows(IllegalArgumentException.class, () -> ArgusMediaSecurity.validateBinaryPayload(null, 3, "AudioContent"));
        assertThrows(IllegalArgumentException.class, () -> ArgusMediaSecurity.validateBinaryPayload(new byte[0], 3, "AudioContent"));
        assertThrows(IllegalArgumentException.class, () -> ArgusMediaSecurity.validateBinaryPayload(new byte[4], 3, "AudioContent"));
        assertThrows(IllegalArgumentException.class, () -> ArgusMediaSecurity.validateBinaryPayload(ok, 0, "AudioContent"));
    }
}
