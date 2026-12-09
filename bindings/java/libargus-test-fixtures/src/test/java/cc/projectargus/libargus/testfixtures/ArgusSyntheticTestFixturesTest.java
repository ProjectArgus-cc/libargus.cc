package cc.projectargus.libargus.testfixtures;

import static org.junit.jupiter.api.Assertions.*;

import cc.projectargus.libargus.audio.ArgusAudioCodec;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.zip.CRC32;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Fanged structural, determinism, and zero-{@code java.desktop} bytecode verification for
 * {@link ArgusSyntheticTestFixtures}.
 */
class ArgusSyntheticTestFixturesTest {

    @TempDir
    Path tempDir;

    @Test
    void testAllNineGeneratorsAreByteDeterministicAndStructurallyValid() throws IOException {
        Path dirA = Files.createDirectory(tempDir.resolve("runA"));
        Path dirB = Files.createDirectory(tempDir.resolve("runB"));

        Path causalA = ArgusSyntheticTestFixtures.generateTinyCausalModel(dirA);
        Path causalB = ArgusSyntheticTestFixtures.generateTinyCausalModel(dirB);
        assertGgufV3(causalA);
        assertArrayEquals(Files.readAllBytes(causalA), Files.readAllBytes(causalB));

        Path embedA = ArgusSyntheticTestFixtures.generateTinyEmbeddingModel(dirA);
        Path embedB = ArgusSyntheticTestFixtures.generateTinyEmbeddingModel(dirB);
        assertGgufV3(embedA);
        assertArrayEquals(Files.readAllBytes(embedA), Files.readAllBytes(embedB));

        Path gemmaEmbed2A = ArgusSyntheticTestFixtures.generateTinyGemmaEmbedding2Model(dirA);
        Path gemmaEmbed2B = ArgusSyntheticTestFixtures.generateTinyGemmaEmbedding2Model(dirB);
        assertGgufV3(gemmaEmbed2A);
        assertArrayEquals(Files.readAllBytes(gemmaEmbed2A), Files.readAllBytes(gemmaEmbed2B));

        Path omniA = ArgusSyntheticTestFixtures.generateTinyOmniProjector(dirA);
        Path omniB = ArgusSyntheticTestFixtures.generateTinyOmniProjector(dirB);
        assertGgufV3(omniA);
        assertArrayEquals(Files.readAllBytes(omniA), Files.readAllBytes(omniB));

        Path vocoderA = ArgusSyntheticTestFixtures.generateTinyVocoderModel(dirA);
        Path vocoderB = ArgusSyntheticTestFixtures.generateTinyVocoderModel(dirB);
        assertGgufV3(vocoderA);
        assertArrayEquals(Files.readAllBytes(vocoderA), Files.readAllBytes(vocoderB));

        Path whisperA = ArgusSyntheticTestFixtures.generateTinyWhisperModel(dirA);
        Path whisperB = ArgusSyntheticTestFixtures.generateTinyWhisperModel(dirB);
        byte[] whisperBytes = Files.readAllBytes(whisperA);
        assertEquals(0x67676d6c, ByteBuffer.wrap(whisperBytes, 0, 4).order(ByteOrder.LITTLE_ENDIAN).getInt());
        assertArrayEquals(whisperBytes, Files.readAllBytes(whisperB));

        Path pngA = ArgusSyntheticTestFixtures.generateTestPng(dirA, "sample.png");
        Path pngB = ArgusSyntheticTestFixtures.generateTestPng(dirB, "sample.png");
        byte[] pngBytes = Files.readAllBytes(pngA);
        assertValidPngCrcs(pngBytes);
        assertArrayEquals(pngBytes, Files.readAllBytes(pngB));

        Path wavA = ArgusSyntheticTestFixtures.generateTestWav16kHz(dirA, "sample.wav");
        Path wavB = ArgusSyntheticTestFixtures.generateTestWav16kHz(dirB, "sample.wav");
        byte[] wavBytes = Files.readAllBytes(wavA);
        float[] decodedPcm = ArgusAudioCodec.decodeToMono16kHzPcm(wavBytes, "audio/wav", 1024 * 1024);
        assertEquals(16_000, decodedPcm.length);
        assertArrayEquals(wavBytes, Files.readAllBytes(wavB));

        Path y4mA = ArgusSyntheticTestFixtures.generateTestVideoY4m(dirA, "sample.y4m");
        Path y4mB = ArgusSyntheticTestFixtures.generateTestVideoY4m(dirB, "sample.y4m");
        byte[] y4mBytes = Files.readAllBytes(y4mA);
        assertEquals(1_210, y4mBytes.length);
        assertTrue(new String(y4mBytes, 0, 40, StandardCharsets.US_ASCII).startsWith("YUV4MPEG2 W16 H16 F2:1"));
        assertArrayEquals(y4mBytes, Files.readAllBytes(y4mB));
    }

    @Test
    void testZeroJavaDesktopBytecodeDependenciesForAndroidApi26Compatibility() throws IOException {
        try (InputStream in = ArgusSyntheticTestFixtures.class.getResourceAsStream("ArgusSyntheticTestFixtures.class")) {
            assertNotNull(in, "Could not load ArgusSyntheticTestFixtures.class bytecode");
            String rawAscii = new String(in.readAllBytes(), StandardCharsets.ISO_8859_1);
            assertFalse(rawAscii.contains("java/awt/"), "ArgusSyntheticTestFixtures must not reference java.awt (breaks Android API 26+)");
            assertFalse(rawAscii.contains("javax/imageio/"), "ArgusSyntheticTestFixtures must not reference javax.imageio (breaks Android API 26+)");
            assertFalse(rawAscii.contains("javax/sound/"), "ArgusSyntheticTestFixtures must not reference javax.sound (breaks Android API 26+)");
        }
    }

    private static void assertGgufV3(Path ggufPath) throws IOException {
        byte[] bytes = Files.readAllBytes(ggufPath);
        assertTrue(bytes.length > 64, "GGUF file unexpectedly small: " + ggufPath);
        assertEquals("GGUF", new String(bytes, 0, 4, StandardCharsets.US_ASCII));
        assertEquals(3, ByteBuffer.wrap(bytes, 4, 4).order(ByteOrder.LITTLE_ENDIAN).getInt());
    }

    private static void assertValidPngCrcs(byte[] png) {
        assertTrue(png.length > 33);
        assertArrayEquals(new byte[]{(byte) 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A},
            java.util.Arrays.copyOfRange(png, 0, 8));
        ByteBuffer buf = ByteBuffer.wrap(png).order(ByteOrder.BIG_ENDIAN);
        int pos = 8;
        boolean sawIhdr = false;
        boolean sawIdat = false;
        boolean sawIend = false;
        while (pos < png.length) {
            int len = buf.getInt(pos);
            String type = new String(png, pos + 4, 4, StandardCharsets.US_ASCII);
            int expectedCrc = buf.getInt(pos + 8 + len);
            CRC32 crc = new CRC32();
            crc.update(png, pos + 4, 4 + len);
            assertEquals((int) crc.getValue(), expectedCrc, "CRC32 mismatch in PNG chunk " + type);
            if ("IHDR".equals(type)) sawIhdr = true;
            if ("IDAT".equals(type)) sawIdat = true;
            if ("IEND".equals(type)) sawIend = true;
            pos += 12 + len;
        }
        assertEquals(png.length, pos);
        assertTrue(sawIhdr && sawIdat && sawIend, "PNG missing required chunks");
    }
}
