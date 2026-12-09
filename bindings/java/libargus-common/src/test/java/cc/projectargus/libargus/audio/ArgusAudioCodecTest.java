package cc.projectargus.libargus.audio;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

/**
 * Fanged DSP, container compliance, memory-ceiling, and Whisper padding tests for {@link ArgusAudioCodec}.
 */
class ArgusAudioCodecTest {

    @Test
    void testKaiserSincResamplerPassbandAndAntiAliasingStopband() {
        // Synthesize 1.0s @ 44.1 kHz containing:
        // - 1,000 Hz passband tone (amplitude 0.5) -> must survive with < 0.25 dB error
        // - 12,000 Hz out-of-band aliaser (amplitude 0.5) -> would fold to 4,000 Hz @ 16 kHz if unattenuated!
        final int srcRate = 44_100;
        final int dstRate = 16_000;
        float[] src = new float[srcRate];
        for (int n = 0; n < srcRate; n++) {
            double t = (double) n / srcRate;
            src[n] = (float) (0.5 * Math.sin(2.0 * Math.PI * 1_000.0 * t)
                            + 0.5 * Math.sin(2.0 * Math.PI * 12_000.0 * t));
        }

        float[] dst = ArgusAudioCodec.resample(src, srcRate, dstRate);
        assertEquals(dstRate, dst.length);

        // Measure interior steady-state window [512, 15488) via exact DFT at 1 kHz and 4 kHz (alias image of 12 kHz)
        int start = 512;
        int count = dstRate - 1024;
        double mag1k = dftMagnitude(dst, start, count, 1_000.0, dstRate);
        double mag4kAlias = dftMagnitude(dst, start, count, 4_000.0, dstRate);

        double passbandDbError = Math.abs(20.0 * Math.log10(mag1k / 0.5));
        double stopbandAttenuationDb = 20.0 * Math.log10(0.5 / Math.max(1e-12, mag4kAlias));

        assertTrue(passbandDbError < 0.25, "1 kHz passband error too large: " + passbandDbError + " dB");
        assertTrue(stopbandAttenuationDb > 50.0,
            "12 kHz -> 4 kHz alias suppression too weak: " + stopbandAttenuationDb + " dB (expected > 50 dB)");
    }

    @Test
    void testKaiserSincUnityDcGainAcrossDownsampleAndUpsample() {
        float[] dc44k = new float[4_410];
        Arrays.fill(dc44k, 0.75f);
        float[] down = ArgusAudioCodec.resample(dc44k, 44_100, 16_000);
        for (float s : down) {
            assertEquals(0.75f, s, 1e-4f, "DC gain drifted during 44.1kHz -> 16kHz downsampling");
        }

        float[] dc8k = new float[800];
        Arrays.fill(dc8k, -0.5f);
        float[] up = ArgusAudioCodec.resample(dc8k, 8_000, 16_000);
        assertEquals(1_600, up.length);
        for (float s : up) {
            assertEquals(-0.5f, s, 1e-4f, "DC gain drifted during 8kHz -> 16kHz upsampling");
        }
    }

    @Test
    void testRiffWaveDataBeforeFmtAndExtensibleGuidValidation() {
        // 1. Valid WAV with JUNK + data chunk appearing BEFORE fmt chunk
        byte[] dataBeforeFmt = buildWavDataBeforeFmt(16_000, new short[]{0, 16384, -16384, 32767});
        float[] decoded = ArgusAudioCodec.decodeToMono16kHzPcm(dataBeforeFmt, "audio/wav", 65_536);
        assertEquals(4, decoded.length);
        assertEquals(0.0f, decoded[0], 1e-4f);
        assertEquals(0.5f, decoded[1], 1e-4f);
        assertEquals(-0.5f, decoded[2], 1e-4f);

        // 2. Valid WAVE_FORMAT_EXTENSIBLE (PCM GUID) succeeds
        byte[] validExtensible = buildExtensibleWav(true);
        float[] extPcm = ArgusAudioCodec.decodeToMono16kHzPcm(validExtensible, "audio/wav", 65_536);
        assertEquals(4, extPcm.length);

        // 3. WAVE_FORMAT_EXTENSIBLE with bogus GUID tail (even though leading 2 bytes == 0x0001) MUST reject
        byte[] bogusExtensible = buildExtensibleWav(false);
        assertThrows(
            IllegalArgumentException.class,
            () -> ArgusAudioCodec.decodeToMono16kHzPcm(bogusExtensible, "audio/wav", 65_536)
        );
    }

    @Test
    void testEncodeSliceOverloadAndRawMimeParametersAndCeilingEnforcement() {
        float[] buffer = new float[200];
        Arrays.fill(buffer, 1.0f);
        for (int i = 50; i < 150; i++) {
            buffer[i] = (float) Math.sin(2.0 * Math.PI * 440.0 * (i - 50) / 16_000.0) * 0.5f;
        }
        byte[] sliceWav = ArgusAudioCodec.encodeMonoPcm16Wav(buffer, 50, 100, 16_000);
        float[] decodedSlice = ArgusAudioCodec.decodeToMono16kHzPcm(sliceWav, "audio/wav", 4096);
        assertEquals(100, decodedSlice.length);
        for (int i = 0; i < 100; i++) {
            assertEquals(buffer[50 + i], decodedSlice[i], 1e-3f);
        }

        // Raw PCM with ;rate=32000;endianness=big
        ByteBuffer bePcm = ByteBuffer.allocate(320 * 2).order(ByteOrder.BIG_ENDIAN);
        for (int i = 0; i < 320; i++) {
            bePcm.putShort((short) 16384);
        }
        float[] resampledRaw = ArgusAudioCodec.decodeToMono16kHzPcm(bePcm.array(), "audio/L16;rate=32000;endianness=big", 4096);
        assertEquals(160, resampledRaw.length);
        assertEquals(0.5f, resampledRaw[80], 1e-3f);

        // Tight maxMediaBytes must NOT be silently bypassed by a hardcoded 16 MiB floor:
        // 8-bit 1 kHz WAV of 100 samples (144 bytes) upsampled 16x to 16 kHz = 1,600 floats = 6,400 bytes > 200 * 4 (800 bytes)
        byte[] tinyUpsampleBomb = build8BitWav(1_000, 100);
        assertThrows(
            IllegalArgumentException.class,
            () -> ArgusAudioCodec.decodeToMono16kHzPcm(tinyUpsampleBomb, "audio/wav", 200)
        );
    }

    @Test
    void testPadForWhisperMinWindowZeroCopyAndTailSanitization() {
        // 1. Sub-1.0s inside oversized buffer containing non-zero stale tail
        float[] reused = new float[20_000];
        Arrays.fill(reused, 0.9f);
        reused[0] = 0.25f;
        reused[1] = -0.25f;
        float[] padded = ArgusAudioCodec.padForWhisperMinWindow(reused, 2);
        assertEquals(16_000, padded.length);
        assertEquals(0.25f, padded[0], 1e-6f);
        assertEquals(-0.25f, padded[1], 1e-6f);
        for (int i = 2; i < padded.length; i++) {
            assertEquals(0.0f, padded[i], "Trailing samples beyond numSamples must be zero-padded");
        }

        // 2. Exact >= 16_000 length returns SAME reference (zero-copy)
        float[] full = new float[16_000];
        assertSame(full, ArgusAudioCodec.padForWhisperMinWindow(full, 16_000));

        // 3. >= 16_000 slice shorter than backing array returns trimmed copy
        float[] trimmed = ArgusAudioCodec.padForWhisperMinWindow(reused, 16_500);
        assertNotSame(reused, trimmed);
        assertEquals(16_500, trimmed.length);

        // 4. Invalid bounds throw
        assertThrows(IllegalArgumentException.class, () -> ArgusAudioCodec.padForWhisperMinWindow(full, 0));
        assertThrows(IllegalArgumentException.class, () -> ArgusAudioCodec.padForWhisperMinWindow(full, 16_001));
    }

    private static double dftMagnitude(float[] signal, int start, int count, double freqHz, int sampleRate) {
        double re = 0.0;
        double im = 0.0;
        double omega = 2.0 * Math.PI * freqHz / sampleRate;
        for (int i = 0; i < count; i++) {
            // Hann window to avoid spectral leakage between 1 kHz and 4 kHz bins
            double win = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * i / (count - 1)));
            double s = signal[start + i] * win;
            double angle = omega * i;
            re += s * Math.cos(angle);
            im -= s * Math.sin(angle);
        }
        // Coherent gain of Hann window is 0.5 -> divide by (0.25 * count) for single-sided sine amplitude
        return Math.hypot(re, im) / (0.25 * count);
    }

    private static byte[] buildWavDataBeforeFmt(int sampleRate, short[] samples) {
        int dataBytes = samples.length * 2;
        int totalSize = 12 + (8 + 4) + (8 + dataBytes) + (8 + 16);
        ByteBuffer buf = ByteBuffer.allocate(totalSize).order(ByteOrder.LITTLE_ENDIAN);
        buf.put("RIFF".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(totalSize - 8);
        buf.put("WAVE".getBytes(StandardCharsets.US_ASCII));
        buf.put("JUNK".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(4);
        buf.putInt(0);
        buf.put("data".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(dataBytes);
        for (short s : samples) {
            buf.putShort(s);
        }
        buf.put("fmt ".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(16);
        buf.putShort((short) 1);
        buf.putShort((short) 1);
        buf.putInt(sampleRate);
        buf.putInt(sampleRate * 2);
        buf.putShort((short) 2);
        buf.putShort((short) 16);
        return buf.array();
    }

    private static byte[] buildExtensibleWav(boolean validGuidTail) {
        int dataBytes = 4 * 2;
        int totalSize = 12 + (8 + 40) + (8 + dataBytes);
        ByteBuffer buf = ByteBuffer.allocate(totalSize).order(ByteOrder.LITTLE_ENDIAN);
        buf.put("RIFF".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(totalSize - 8);
        buf.put("WAVE".getBytes(StandardCharsets.US_ASCII));
        buf.put("fmt ".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(40);
        buf.putShort((short) 0xFFFE); // WAVE_FORMAT_EXTENSIBLE
        buf.putShort((short) 1);
        buf.putInt(16_000);
        buf.putInt(32_000);
        buf.putShort((short) 2);
        buf.putShort((short) 16);
        buf.putShort((short) 22);     // cbSize
        buf.putShort((short) 16);     // wValidBitsPerSample
        buf.putInt(4);                // dwChannelMask
        buf.putShort((short) 1);      // SubFormat code = PCM
        byte[] tail = new byte[]{
            0x00, 0x00, 0x00, 0x00, 0x10, 0x00, (byte) 0x80, 0x00,
            0x00, (byte) 0xAA, 0x00, 0x38, (byte) 0x9B, (byte) (validGuidTail ? 0x71 : 0x72)
        };
        buf.put(tail);
        buf.put("data".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(dataBytes);
        for (int i = 0; i < 4; i++) {
            buf.putShort((short) 1000);
        }
        return buf.array();
    }

    private static byte[] build8BitWav(int sampleRate, int sampleCount) {
        int totalSize = 44 + sampleCount;
        ByteBuffer buf = ByteBuffer.allocate(totalSize).order(ByteOrder.LITTLE_ENDIAN);
        buf.put("RIFF".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(36 + sampleCount);
        buf.put("WAVE".getBytes(StandardCharsets.US_ASCII));
        buf.put("fmt ".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(16);
        buf.putShort((short) 1);
        buf.putShort((short) 1);
        buf.putInt(sampleRate);
        buf.putInt(sampleRate);
        buf.putShort((short) 1);
        buf.putShort((short) 8);
        buf.put("data".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(sampleCount);
        for (int i = 0; i < sampleCount; i++) {
            buf.put((byte) 128);
        }
        return buf.array();
    }
}
