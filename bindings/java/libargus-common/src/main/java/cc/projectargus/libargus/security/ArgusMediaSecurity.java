package cc.projectargus.libargus.security;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.nio.file.FileSystemNotFoundException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Objects;

/**
 * Zero-Trust media validation and local-filesystem confinement boundary for multimodal and audio
 * inputs across {@code :libargus-core}, {@code :libargus-jni}, and {@code :libargus-langchain4j}.
 *
 * <p>Security invariants:
 * <ul>
 *   <li><b>OOM Amplification Defense:</b> Base64 payloads are scanned in zero-allocation O(N) time
 *       with exact post-padding byte math <em>before</em> allocating the decoded {@code byte[]}.</li>
 *   <li><b>SSRF &amp; UNC/SMB Defense:</b> Non-{@code file://} URI schemes (e.g. {@code http://},
 *       {@code https://}, {@code ftp://}), remote/UNC authorities ({@code file://host/share}),
 *       queries, fragments, and UNC paths ({@code \\host\share}) are unconditionally rejected.</li>
 *   <li><b>Default-Deny Local Files &amp; Symlink Confinement:</b> Local {@code file://} URIs and
 *       paths are denied by default unless confined to an explicit {@code allowedMediaRoot}
 *       (verified via {@link Path#toRealPath()} to defeat {@code ../} traversal and symlink escapes)
 *       or explicitly opted into unrestricted access.</li>
 *   <li><b>CWE-209 Path Hygiene &amp; Oracle Collapse:</b> {@link SecurityException} messages omit
 *       resolved host paths and collapse non-existent out-of-root paths into the same redacted
 *       confinement failure.</li>
 *   <li><b>TOCTOU-Hardened Bounded Reads:</b> Local file reads open with
 *       {@link LinkOption#NOFOLLOW_LINKS} and stream at most {@code maxMediaBytes + 1} bytes,
 *       preventing unbounded heap allocation even if a file grows between stat and read.</li>
 * </ul>
 */
public final class ArgusMediaSecurity {

    public static final long DEFAULT_MAX_MEDIA_BYTES = 64L * 1024L * 1024L; // 64 MiB
    public static final int MAX_BYTE_ARRAY_MEDIA_BYTES = Integer.MAX_VALUE - 8;

    private static final int MAX_DATA_URI_HEADER_CHARS = 256;
    private static final int STREAM_BUFFER_BYTES = 8192;

    private static final int[] BASE64_DECODE_TABLE = new int[128];

    static {
        Arrays.fill(BASE64_DECODE_TABLE, -1);
        for (int c = 'A'; c <= 'Z'; c++) {
            BASE64_DECODE_TABLE[c] = c - 'A';
        }
        for (int c = 'a'; c <= 'z'; c++) {
            BASE64_DECODE_TABLE[c] = c - 'a' + 26;
        }
        for (int c = '0'; c <= '9'; c++) {
            BASE64_DECODE_TABLE[c] = c - '0' + 52;
        }
        BASE64_DECODE_TABLE['+'] = 62;
        BASE64_DECODE_TABLE['/'] = 63;
    }

    /**
     * Explicit local filesystem authorization mode for {@link Policy}.
     */
    public enum LocalFileAccess {
        /** Local file URIs and paths are unconditionally rejected (default Zero-Trust mode). */
        DENY,
        /** Local file URIs and paths must resolve strictly within {@link Policy#allowedMediaRoot()}. */
        CONFINED_TO_ROOT,
        /** Any readable local regular file within {@link Policy#maxMediaBytes()} is permitted. */
        ALLOW_ANY
    }

    /**
     * Immutable Zero-Trust media validation policy.
     *
     * <p>When {@code allowedMediaRoot} is configured, confinement always takes precedence over
     * {@code allowLocalFileMedia(true)} (fail-safe invariant).
     */
    public static final class Policy {
        private static final Policy STRICT_DEFAULT = new Policy(DEFAULT_MAX_MEDIA_BYTES, null, LocalFileAccess.DENY);

        private final long maxMediaBytes;
        private final Path allowedMediaRoot;
        private final LocalFileAccess localFileAccess;

        private Policy(long maxMediaBytes, Path allowedMediaRoot, LocalFileAccess localFileAccess) {
            validateMaxMediaBytes(maxMediaBytes);
            this.maxMediaBytes = maxMediaBytes;
            this.allowedMediaRoot = allowedMediaRoot;
            this.localFileAccess = Objects.requireNonNull(localFileAccess, "localFileAccess");
            if (localFileAccess == LocalFileAccess.CONFINED_TO_ROOT && allowedMediaRoot == null) {
                throw new IllegalArgumentException("allowedMediaRoot must be non-null when LocalFileAccess is CONFINED_TO_ROOT");
            }
        }

        /** Returns the default strict Zero-Trust policy (64 MiB cap, local file access denied). */
        public static Policy strict() {
            return STRICT_DEFAULT;
        }

        /** Returns a policy confining local file access to {@code allowedMediaRoot} with the default 64 MiB cap. */
        public static Policy confinedTo(Path allowedMediaRoot) {
            Objects.requireNonNull(allowedMediaRoot, "allowedMediaRoot");
            return new Policy(DEFAULT_MAX_MEDIA_BYTES, allowedMediaRoot, LocalFileAccess.CONFINED_TO_ROOT);
        }

        public static Builder builder() {
            return new Builder();
        }

        public long maxMediaBytes() {
            return maxMediaBytes;
        }

        public Path allowedMediaRoot() {
            return allowedMediaRoot;
        }

        public LocalFileAccess localFileAccess() {
            return localFileAccess;
        }

        public byte[] decodeBoundedBase64(String rawBase64, String contentKind) {
            return ArgusMediaSecurity.decodeBoundedBase64(rawBase64, maxMediaBytes, contentKind);
        }

        public byte[] validateBinaryPayload(byte[] binaryData, String contentKind) {
            return ArgusMediaSecurity.validateBinaryPayload(binaryData, maxMediaBytes, contentKind);
        }

        public Path resolveAuthorizedLocalFile(URI uri, String contentKind) {
            return ArgusMediaSecurity.resolveAuthorizedLocalFileInternal(uri, this, contentKind);
        }

        public Path resolveAuthorizedLocalFile(Path candidatePath, String contentKind) {
            return ArgusMediaSecurity.resolveAuthorizedLocalFileInternal(candidatePath, this, contentKind);
        }

        public byte[] readAuthorizedLocalFileBytes(URI uri, String contentKind) {
            return ArgusMediaSecurity.readAuthorizedLocalFileBytesInternal(resolveAuthorizedLocalFile(uri, contentKind), maxMediaBytes, contentKind);
        }

        public byte[] readAuthorizedLocalFileBytes(Path candidatePath, String contentKind) {
            return ArgusMediaSecurity.readAuthorizedLocalFileBytesInternal(resolveAuthorizedLocalFile(candidatePath, contentKind), maxMediaBytes, contentKind);
        }

        public static final class Builder {
            private long maxMediaBytes = DEFAULT_MAX_MEDIA_BYTES;
            private Path allowedMediaRoot;
            private boolean allowLocalFileMedia;

            private Builder() {}

            public Builder maxMediaBytes(long maxMediaBytes) {
                validateMaxMediaBytes(maxMediaBytes);
                this.maxMediaBytes = maxMediaBytes;
                return this;
            }

            public Builder allowedMediaRoot(Path allowedMediaRoot) {
                this.allowedMediaRoot = allowedMediaRoot;
                return this;
            }

            /**
             * Enables local file access when {@code allowedMediaRoot} is not set.
             * If {@code allowedMediaRoot} is also configured, confinement still takes precedence.
             */
            public Builder allowLocalFileMedia(boolean allowLocalFileMedia) {
                this.allowLocalFileMedia = allowLocalFileMedia;
                return this;
            }

            public Policy build() {
                LocalFileAccess access;
                if (allowedMediaRoot != null) {
                    access = LocalFileAccess.CONFINED_TO_ROOT;
                } else if (allowLocalFileMedia) {
                    access = LocalFileAccess.ALLOW_ANY;
                } else {
                    access = LocalFileAccess.DENY;
                }
                return new Policy(maxMediaBytes, allowedMediaRoot, access);
            }
        }
    }

    private ArgusMediaSecurity() {}

    /**
     * Decodes a Base64 (or {@code data:<mime>;base64,...}) payload while enforcing {@code maxMediaBytes}
     * with exact pre-decode sizing and zero intermediate buffer copies.
     */
    public static byte[] decodeBoundedBase64(String rawBase64, long maxMediaBytes, String contentKind) {
        String kind = normalizeKind(contentKind);
        if (rawBase64 == null) {
            throw new IllegalArgumentException(kind + " Base64 payload cannot be null");
        }
        validateByteArrayMaxMediaBytes(maxMediaBytes);

        int start = 0;
        int end = rawBase64.length();
        while (start < end && isAsciiWhitespace(rawBase64.charAt(start))) {
            start++;
        }
        while (end > start && isAsciiWhitespace(rawBase64.charAt(end - 1))) {
            end--;
        }

        // Bounded data-URI / base64 header stripping (never allocates substring before bounds check)
        int headerLimit = Math.min(end, start + MAX_DATA_URI_HEADER_CHARS);
        boolean startsWithDataScheme = (end - start >= 5)
            && rawBase64.regionMatches(true, start, "data:", 0, 5);
        int commaIdx = -1;
        for (int i = start; i < headerLimit; i++) {
            if (rawBase64.charAt(i) == ',') {
                commaIdx = i;
                break;
            }
        }
        if (startsWithDataScheme && commaIdx < 0) {
            throw new IllegalArgumentException(
                kind + " malformed or oversized data: URI header exceeds " + MAX_DATA_URI_HEADER_CHARS + " characters"
            );
        }
        if (commaIdx >= 0 && containsAsciiIgnoreCase(rawBase64, start, commaIdx, "base64")) {
            start = commaIdx + 1;
            while (start < end && isAsciiWhitespace(rawBase64.charAt(start))) {
                start++;
            }
        }

        // Pass 1: zero-allocation exact Base64 validation and decoded byte count computation
        long b64Chars = 0;
        int padChars = 0;
        for (int i = start; i < end; i++) {
            char ch = rawBase64.charAt(i);
            if (isAsciiWhitespace(ch)) {
                continue;
            }
            if (ch == '=') {
                padChars++;
                if (padChars > 2) {
                    throw new IllegalArgumentException(kind + " contains malformed Base64 padding");
                }
                continue;
            }
            if (padChars > 0) {
                throw new IllegalArgumentException(kind + " contains unexpected Base64 data after '=' padding");
            }
            if (ch >= 128 || BASE64_DECODE_TABLE[ch] < 0) {
                throw new IllegalArgumentException(kind + " contains invalid Base64 character");
            }
            b64Chars++;
            long currentDecodedBytes = (b64Chars * 3L) / 4L;
            if (currentDecodedBytes > maxMediaBytes) {
                throw new IllegalArgumentException(
                    kind + " Base64 payload (~" + currentDecodedBytes +
                    " bytes) exceeds maxMediaBytes limit (" + maxMediaBytes + " bytes)"
                );
            }
        }

        if (b64Chars == 0) {
            throw new IllegalArgumentException(kind + " Base64 payload decoded to 0 bytes");
        }
        int rem = (int) (b64Chars & 3L);
        if (rem == 1) {
            throw new IllegalArgumentException(kind + " contains truncated Base64 quantum (mod 4 == 1)");
        }
        if (padChars > 0 && ((b64Chars + padChars) & 3L) != 0L) {
            throw new IllegalArgumentException(kind + " contains misaligned Base64 '=' padding");
        }

        int exactDecodedBytes = (int) ((b64Chars * 3L) / 4L);
        if (exactDecodedBytes <= 0 || exactDecodedBytes > maxMediaBytes) {
            throw new IllegalArgumentException(
                kind + " decoded payload (" + exactDecodedBytes +
                " bytes) exceeds maxMediaBytes limit (" + maxMediaBytes + " bytes)"
            );
        }

        // Pass 2: direct single-allocation decode into the exact output byte[]
        byte[] out = new byte[exactDecodedBytes];
        int outPos = 0;
        int acc = 0;
        int bits = 0;
        for (int i = start; i < end; i++) {
            char ch = rawBase64.charAt(i);
            if (isAsciiWhitespace(ch)) {
                continue;
            }
            if (ch == '=') {
                break;
            }
            acc = (acc << 6) | BASE64_DECODE_TABLE[ch];
            bits += 6;
            if (bits >= 8) {
                bits -= 8;
                out[outPos++] = (byte) ((acc >>> bits) & 0xFF);
            }
        }
        return out;
    }

    /**
     * Validates an in-memory binary payload against non-null, non-empty, and {@code maxMediaBytes} constraints.
     */
    public static byte[] validateBinaryPayload(byte[] binaryData, long maxMediaBytes, String contentKind) {
        String kind = normalizeKind(contentKind);
        validateMaxMediaBytes(maxMediaBytes);
        if (binaryData == null) {
            throw new IllegalArgumentException(kind + " binaryData cannot be null");
        }
        if (binaryData.length == 0) {
            throw new IllegalArgumentException(kind + " binaryData cannot be empty (0 bytes)");
        }
        if (binaryData.length > maxMediaBytes) {
            throw new IllegalArgumentException(
                kind + " binaryData (" + binaryData.length +
                " bytes) exceeds maxMediaBytes limit (" + maxMediaBytes + " bytes)"
            );
        }
        return binaryData;
    }

    /**
     * Validates and resolves a {@code file://} URI under the Zero-Trust media policy.
     */
    public static Path resolveAuthorizedLocalFile(
        URI uri,
        Path allowedMediaRoot,
        boolean allowLocalFileMedia,
        long maxMediaBytes,
        String contentKind
    ) {
        Policy policy = Policy.builder()
            .allowedMediaRoot(allowedMediaRoot)
            .allowLocalFileMedia(allowLocalFileMedia)
            .maxMediaBytes(maxMediaBytes)
            .build();
        return resolveAuthorizedLocalFileInternal(uri, policy, contentKind);
    }

    /**
     * Validates and resolves a local {@link Path} under the Zero-Trust media policy.
     */
    public static Path resolveAuthorizedLocalFile(
        Path candidatePath,
        Path allowedMediaRoot,
        boolean allowLocalFileMedia,
        long maxMediaBytes,
        String contentKind
    ) {
        Policy policy = Policy.builder()
            .allowedMediaRoot(allowedMediaRoot)
            .allowLocalFileMedia(allowLocalFileMedia)
            .maxMediaBytes(maxMediaBytes)
            .build();
        return resolveAuthorizedLocalFileInternal(candidatePath, policy, contentKind);
    }

    /**
     * Validates, resolves, and reads a {@code file://} URI using a TOCTOU-hardened bounded stream
     * capped at {@code maxMediaBytes}.
     */
    public static byte[] readAuthorizedLocalFileBytes(
        URI uri,
        Path allowedMediaRoot,
        boolean allowLocalFileMedia,
        long maxMediaBytes,
        String contentKind
    ) {
        validateByteArrayMaxMediaBytes(maxMediaBytes);
        Path realFile = resolveAuthorizedLocalFile(uri, allowedMediaRoot, allowLocalFileMedia, maxMediaBytes, contentKind);
        return readAuthorizedLocalFileBytesInternal(realFile, maxMediaBytes, contentKind);
    }

    /**
     * Validates, resolves, and reads a local {@link Path} using a TOCTOU-hardened bounded stream
     * capped at {@code maxMediaBytes}.
     */
    public static byte[] readAuthorizedLocalFileBytes(
        Path candidatePath,
        Path allowedMediaRoot,
        boolean allowLocalFileMedia,
        long maxMediaBytes,
        String contentKind
    ) {
        validateByteArrayMaxMediaBytes(maxMediaBytes);
        Path realFile = resolveAuthorizedLocalFile(candidatePath, allowedMediaRoot, allowLocalFileMedia, maxMediaBytes, contentKind);
        return readAuthorizedLocalFileBytesInternal(realFile, maxMediaBytes, contentKind);
    }

    private static Path resolveAuthorizedLocalFileInternal(URI uri, Policy policy, String contentKind) {
        String kind = normalizeKind(contentKind);
        if (uri == null) {
            throw new IllegalArgumentException(kind + " URI cannot be null");
        }
        String scheme = uri.getScheme();
        if (scheme == null || !scheme.equalsIgnoreCase("file")) {
            throw new IllegalArgumentException(
                "Disallowed URI scheme '" + scheme + "' in " + kind +
                ": remote network media fetches are prohibited (SSRF defense). Provide Base64 data or an authorized file:// URI."
            );
        }
        String rawAuthority = uri.getRawAuthority();
        String host = uri.getHost();
        if ((rawAuthority != null && !rawAuthority.isEmpty()) || (host != null && !host.isEmpty())) {
            throw new IllegalArgumentException(
                "Disallowed authority/UNC host in file:// URI for " + kind +
                ": remote/SMB file access is prohibited (SSRF defense)."
            );
        }
        if (uri.getRawQuery() != null || uri.getRawFragment() != null) {
            throw new IllegalArgumentException(
                "Disallowed query or fragment in file:// URI for " + kind
            );
        }

        final Path candidatePath;
        try {
            candidatePath = Path.of(uri);
        } catch (IllegalArgumentException | FileSystemNotFoundException e) {
            throw new IllegalArgumentException("Failed to convert local media file URI in " + kind, e);
        }
        return resolveAuthorizedLocalFileInternal(candidatePath, policy, kind);
    }

    private static Path resolveAuthorizedLocalFileInternal(Path candidatePath, Policy policy, String contentKind) {
        String kind = normalizeKind(contentKind);
        if (candidatePath == null) {
            throw new IllegalArgumentException(kind + " path cannot be null");
        }
        String rawPathStr = candidatePath.toString();
        if (rawPathStr.startsWith("\\\\") || rawPathStr.startsWith("//")) {
            throw new IllegalArgumentException(
                "Disallowed UNC/network path in " + kind + ": remote/SMB file access is prohibited (SSRF defense)."
            );
        }

        if (policy.localFileAccess == LocalFileAccess.DENY) {
            throw new IllegalArgumentException(
                "Local file:// media URIs are disabled by default for security in " + kind +
                "; configure allowedMediaRoot(Path) or allowLocalFileMedia(true), or pass Base64 media content."
            );
        }

        final Path realRoot;
        final Path normalizedRoot;
        if (policy.localFileAccess == LocalFileAccess.CONFINED_TO_ROOT) {
            try {
                realRoot = policy.allowedMediaRoot.toRealPath();
            } catch (IOException e) {
                throw new IllegalArgumentException("Failed to resolve configured allowedMediaRoot for " + kind, e);
            }
            if (!Files.isDirectory(realRoot)) {
                throw new IllegalArgumentException("Configured allowedMediaRoot must be an existing directory for " + kind);
            }
            normalizedRoot = policy.allowedMediaRoot.toAbsolutePath().normalize();
        } else {
            realRoot = null;
            normalizedRoot = null;
        }

        final Path realFilePath;
        try {
            realFilePath = candidatePath.toRealPath();
        } catch (IOException e) {
            if (realRoot != null) {
                Path normalizedCandidate = candidatePath.toAbsolutePath().normalize();
                if (!normalizedCandidate.startsWith(realRoot) && !normalizedCandidate.startsWith(normalizedRoot)) {
                    throw new SecurityException(
                        "Local media file in " + kind + " escapes configured allowedMediaRoot"
                    );
                }
            }
            throw new IllegalArgumentException("Failed to resolve local media file in " + kind, e);
        }

        if (realRoot != null && !realFilePath.startsWith(realRoot)) {
            throw new SecurityException(
                "Local media file in " + kind + " escapes configured allowedMediaRoot"
            );
        }

        if (!Files.isRegularFile(realFilePath, LinkOption.NOFOLLOW_LINKS)) {
            throw new IllegalArgumentException(kind + " URI must point to a regular file");
        }

        final long fileSize;
        try {
            fileSize = Files.size(realFilePath);
        } catch (IOException e) {
            throw new IllegalArgumentException("Unable to read size of local media file in " + kind, e);
        }
        if (fileSize <= 0 || fileSize > policy.maxMediaBytes) {
            throw new IllegalArgumentException(
                kind + " file size (" + fileSize + " bytes) must be in [1, " + policy.maxMediaBytes + "]"
            );
        }
        return realFilePath;
    }

    private static byte[] readAuthorizedLocalFileBytesInternal(Path realFilePath, long maxMediaBytes, String contentKind) {
        String kind = normalizeKind(contentKind);
        validateByteArrayMaxMediaBytes(maxMediaBytes);
        int maxBytesInt = (int) maxMediaBytes;

        try (InputStream in = Files.newInputStream(realFilePath, LinkOption.NOFOLLOW_LINKS)) {
            int initialCap = Math.min(65536, maxBytesInt);
            ByteArrayOutputStream out = new ByteArrayOutputStream(initialCap);
            byte[] buf = new byte[Math.min(STREAM_BUFFER_BYTES, Math.max(1, maxBytesInt))];
            long totalRead = 0L;
            while (true) {
                long remainingPlusOne = (maxMediaBytes + 1L) - totalRead;
                int toRead = (int) Math.min(buf.length, remainingPlusOne);
                int n = in.read(buf, 0, toRead);
                if (n < 0) {
                    break;
                }
                if (n == 0) {
                    continue;
                }
                totalRead += n;
                if (totalRead > maxMediaBytes) {
                    throw new IllegalArgumentException(
                        kind + " file size exceeds maxMediaBytes limit (" + maxMediaBytes + " bytes)"
                    );
                }
                out.write(buf, 0, n);
            }
            if (totalRead == 0L) {
                throw new IllegalArgumentException(kind + " file size (0 bytes) must be in [1, " + maxMediaBytes + "]");
            }
            return out.toByteArray();
        } catch (IOException e) {
            throw new IllegalArgumentException("Failed to read local media file in " + kind, e);
        }
    }

    private static void validateMaxMediaBytes(long maxMediaBytes) {
        if (maxMediaBytes <= 0L) {
            throw new IllegalArgumentException("maxMediaBytes must be > 0 (got " + maxMediaBytes + ")");
        }
    }

    private static void validateByteArrayMaxMediaBytes(long maxMediaBytes) {
        validateMaxMediaBytes(maxMediaBytes);
        if (maxMediaBytes > MAX_BYTE_ARRAY_MEDIA_BYTES) {
            throw new IllegalArgumentException(
                "maxMediaBytes (" + maxMediaBytes + ") exceeds maximum Java byte[] limit (" + MAX_BYTE_ARRAY_MEDIA_BYTES + ")"
            );
        }
    }

    private static String normalizeKind(String contentKind) {
        return (contentKind == null || contentKind.isBlank()) ? "Media" : contentKind;
    }

    private static boolean isAsciiWhitespace(char ch) {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
    }

    private static boolean containsAsciiIgnoreCase(String source, int start, int end, String needleLower) {
        int needleLen = needleLower.length();
        int limit = end - needleLen;
        for (int i = start; i <= limit; i++) {
            if (source.regionMatches(true, i, needleLower, 0, needleLen)) {
                return true;
            }
        }
        return false;
    }
}
