package cc.projectargus.libargus.audio;

import cc.projectargus.libargus.internal.ArgusCommonValidation;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Locale;
import java.util.Objects;

/**
 * Pure-Java, zero-dependency, Android API 26+-compatible RIFF/WAVE and raw PCM audio codec,
 * L1-cache-resident Kaiser-windowed sinc resampler, and Whisper ASR minimum-window padding helper.
 *
 * <p>Avoids {@code javax.sound.sampled.AudioSystem} ({@code java.desktop}) so consumers execute
 * cleanly on Android API 26+, minimal {@code java.base} JLink server images, and standard JVMs.
 */
public final class ArgusAudioCodec {

    public static final int WHISPER_SAMPLE_RATE_HZ = 16_000;
    public static final int DEFAULT_TTS_SAMPLE_RATE_HZ = 24_000;

    private static final int MIN_SAMPLE_RATE_HZ = 1_000;
    private static final int MAX_SAMPLE_RATE_HZ = 384_000;

    private static final int WAVE_FORMAT_PCM = 0x0001;
    private static final int WAVE_FORMAT_IEEE_FLOAT = 0x0003;
    private static final int WAVE_FORMAT_EXTENSIBLE = 0xFFFE;

    /**
     * Trailing 14 bytes shared by Microsoft {@code KSDATAFORMAT_SUBTYPE_PCM} and
     * {@code KSDATAFORMAT_SUBTYPE_IEEE_FLOAT} GUIDs after the 16-bit subformat code.
     */
    private static final byte[] WAVE_EXTENSIBLE_GUID_TAIL = {
        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, (byte) 0x80, 0x00,
        0x00, (byte) 0xAA, 0x00, 0x38, (byte) 0x9B, 0x71
    };

    // L1-cache-resident Kaiser-windowed sinc FIR kernel (~12.3 KB static LUT, ~-68 dB stopband)
    private static final int SINC_HALF_LOBES = 12;
    private static final int SINC_PHASE_STEPS = 256;
    private static final double KAISER_BETA = 6.5;
    private static final double DOWNSAMPLE_CUTOFF = 0.90;
    private static final int LUT_MAX_INDEX = SINC_HALF_LOBES * SINC_PHASE_STEPS;
    private static final float[] KAISER_SINC_LUT = buildKaiserSincLut();

    private ArgusAudioCodec() {}

    /**
     * Decodes a RIFF/WAVE container (8/16/24/32-bit PCM or 32-bit IEEE float, including
     * {@code WAVE_FORMAT_EXTENSIBLE}, mono or multi-channel, arbitrary chunk ordering) or raw
     * PCM payload ({@code audio/pcm}, {@code audio/L16}, {@code audio/f32le}) into normalized
     * 16 kHz mono {@code float[]} samples in {@code [-1.0f, 1.0f]}.
     *
     * <p>Raw PCM MIME types default to little-endian 16 kHz mono; optional {@code ;rate=<hz>}
     * (resampled via Kaiser-windowed sinc) and {@code ;endianness=big} parameters are supported.
     */
    public static float[] decodeToMono16kHzPcm(byte[] audioBytes, String mimeType, long maxMediaBytes) {
        Objects.requireNonNull(audioBytes, "audioBytes");
        ArgusCommonValidation.checkPositive(maxMediaBytes, "maxMediaBytes");
        if (audioBytes.length == 0) {
            throw new IllegalArgumentException("Audio payload cannot be empty (0 bytes)");
        }
        if (audioBytes.length > maxMediaBytes) {
            throw new IllegalArgumentException(
                "Audio payload (" + audioBytes.length + " bytes) exceeds maxMediaBytes limit (" + maxMediaBytes + " bytes)"
            );
        }

        if (isRiffWave(audioBytes)) {
            return decodeRiffWaveTo16kHzMono(audioBytes, maxMediaBytes);
        }

        String lowerMime = mimeType != null ? mimeType.toLowerCase(Locale.ROOT).trim() : "";
        int srcRate = parseMimeRate(lowerMime, WHISPER_SAMPLE_RATE_HZ);
        ByteOrder byteOrder = parseMimeByteOrder(lowerMime);

        if (lowerMime.startsWith("audio/f32le") || lowerMime.startsWith("audio/f32be")) {
            if ((audioBytes.length & 3) != 0) {
                throw new IllegalArgumentException(lowerMime + " payload byte length (" + audioBytes.length + ") must be a multiple of 4");
            }
            ByteOrder f32Order = lowerMime.startsWith("audio/f32be") ? ByteOrder.BIG_ENDIAN : ByteOrder.LITTLE_ENDIAN;
            int nSamples = audioBytes.length / 4;
            checkDecodedSampleLimit(nSamples, maxMediaBytes);
            ByteBuffer buf = ByteBuffer.wrap(audioBytes).order(f32Order);
            float[] out = new float[nSamples];
            for (int i = 0; i < nSamples; i++) {
                float f = buf.getFloat();
                out[i] = Float.isFinite(f) ? clampUnit(f) : 0.0f;
            }
            return srcRate == WHISPER_SAMPLE_RATE_HZ
                ? out
                : resampleBounded(out, srcRate, WHISPER_SAMPLE_RATE_HZ, maxMediaBytes);
        }

        if (lowerMime.startsWith("audio/l16") || lowerMime.startsWith("audio/pcm")) {
            if ((audioBytes.length & 1) != 0) {
                throw new IllegalArgumentException(lowerMime + " payload byte length (" + audioBytes.length + ") must be even");
            }
            int nSamples = audioBytes.length / 2;
            checkDecodedSampleLimit(nSamples, maxMediaBytes);
            ByteBuffer buf = ByteBuffer.wrap(audioBytes).order(byteOrder);
            float[] out = new float[nSamples];
            for (int i = 0; i < nSamples; i++) {
                out[i] = buf.getShort() / 32768.0f;
            }
            return srcRate == WHISPER_SAMPLE_RATE_HZ
                ? out
                : resampleBounded(out, srcRate, WHISPER_SAMPLE_RATE_HZ, maxMediaBytes);
        }

        throw new IllegalArgumentException(
            "Unsupported audio format (expected RIFF/WAVE container or raw audio/L16, audio/pcm, audio/f32le; mimeType="
                + (mimeType != null ? mimeType : "unspecified") + ")"
        );
    }

    /**
     * Resamples mono normalized {@code [-1.0f, 1.0f]} PCM audio between arbitrary sample rates
     * ({@code [1_000, 384_000]} Hz) using an L1-cache-resident Kaiser-windowed sinc FIR filter
     * (~68 dB stopband attenuation, unity DC gain, zero runtime trigonometric evaluations).
     */
    public static float[] resample(float[] monoPcm, int srcSampleRateHz, int dstSampleRateHz) {
        Objects.requireNonNull(monoPcm, "monoPcm");
        validateSampleRate(srcSampleRateHz, "srcSampleRateHz");
        validateSampleRate(dstSampleRateHz, "dstSampleRateHz");
        if (monoPcm.length == 0) {
            return new float[0];
        }
        if (srcSampleRateHz == dstSampleRateHz) {
            return monoPcm.clone();
        }
        return resampleCore(monoPcm, srcSampleRateHz, dstSampleRateHz, -1L);
    }

    /**
     * Encodes normalized {@code [-1.0f, 1.0f]} mono PCM float samples into a canonical 44-byte-header
     * 16-bit signed little-endian RIFF/WAVE byte array ({@code audio/wav}).
     */
    public static byte[] encodeMonoPcm16Wav(float[] pcmSamples, int sampleRateHz) {
        Objects.requireNonNull(pcmSamples, "pcmSamples");
        return encodeMonoPcm16Wav(pcmSamples, 0, pcmSamples.length, sampleRateHz);
    }

    /**
     * Encodes a slice {@code [offset, offset + length)} of normalized {@code [-1.0f, 1.0f]} mono
     * PCM float samples into a canonical 44-byte-header 16-bit signed little-endian RIFF/WAVE byte array.
     *
     * <p>Avoids intermediate array copies when encoding directly from reusable TTS output buffers.
     */
    public static byte[] encodeMonoPcm16Wav(float[] pcmSamples, int offset, int length, int sampleRateHz) {
        Objects.requireNonNull(pcmSamples, "pcmSamples");
        ArgusCommonValidation.checkArraySlice(pcmSamples.length, offset, length, "pcmSamples");
        if (sampleRateHz <= 0) {
            throw new IllegalArgumentException("sampleRateHz must be > 0 (got " + sampleRateHz + ")");
        }
        int dataBytes = Math.multiplyExact(length, 2);
        int totalBytes = Math.addExact(44, dataBytes);
        int byteRate = Math.multiplyExact(sampleRateHz, 2);

        ByteBuffer buf = ByteBuffer.allocate(totalBytes).order(ByteOrder.LITTLE_ENDIAN);
        buf.put((byte) 'R').put((byte) 'I').put((byte) 'F').put((byte) 'F');
        buf.putInt(36 + dataBytes);
        buf.put((byte) 'W').put((byte) 'A').put((byte) 'V').put((byte) 'E');
        buf.put((byte) 'f').put((byte) 'm').put((byte) 't').put((byte) ' ');
        buf.putInt(16);                  // PCM fmt chunk size
        buf.putShort((short) 1);         // AudioFormat = WAVE_FORMAT_PCM
        buf.putShort((short) 1);         // NumChannels = 1 (mono)
        buf.putInt(sampleRateHz);        // SampleRate
        buf.putInt(byteRate);            // ByteRate = sampleRateHz * 1 * 2
        buf.putShort((short) 2);         // BlockAlign = 2 bytes
        buf.putShort((short) 16);        // BitsPerSample = 16
        buf.put((byte) 'd').put((byte) 'a').put((byte) 't').put((byte) 'a');
        buf.putInt(dataBytes);

        int end = offset + length;
        for (int i = offset; i < end; i++) {
            float sample = pcmSamples[i];
            float clean = Float.isFinite(sample) ? clampUnit(sample) : 0.0f;
            int quantized = Math.round(clean * 32767.0f);
            if (quantized > Short.MAX_VALUE) {
                quantized = Short.MAX_VALUE;
            }
            if (quantized < Short.MIN_VALUE) {
                quantized = Short.MIN_VALUE;
            }
            buf.putShort((short) quantized);
        }
        return buf.array();
    }

    /**
     * Zero-pads sub-1.0s 16 kHz mono PCM clips to 16,000 samples (1.0s @ 16 kHz) so {@code whisper.cpp}
     * evaluates short spoken commands instead of skipping sub-second windows.
     *
     * <p>Returns {@code pcm16kHz} unchanged (zero-copy) when {@code numSamples >= 16_000} and
     * {@code numSamples == pcm16kHz.length}. When {@code numSamples >= 16_000} and
     * {@code numSamples < pcm16kHz.length}, returns a trimmed copy of {@code [0, numSamples)}.
     */
    public static float[] padForWhisperMinWindow(float[] pcm16kHz, int numSamples) {
        Objects.requireNonNull(pcm16kHz, "pcm16kHz");
        if (numSamples <= 0 || numSamples > pcm16kHz.length) {
            throw new IllegalArgumentException(
                "numSamples (" + numSamples + ") must be in [1, " + pcm16kHz.length + "]"
            );
        }
        if (numSamples >= WHISPER_SAMPLE_RATE_HZ) {
            return numSamples == pcm16kHz.length ? pcm16kHz : Arrays.copyOf(pcm16kHz, numSamples);
        }
        float[] padded = new float[WHISPER_SAMPLE_RATE_HZ];
        System.arraycopy(pcm16kHz, 0, padded, 0, numSamples);
        return padded;
    }

    private static boolean isRiffWave(byte[] b) {
        return b.length >= 44
            && b[0] == 'R' && b[1] == 'I' && b[2] == 'F' && b[3] == 'F'
            && b[8] == 'W' && b[9] == 'A' && b[10] == 'V' && b[11] == 'E';
    }

    private static float[] decodeRiffWaveTo16kHzMono(byte[] bytes, long maxMediaBytes) {
        ByteBuffer buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        int pos = 12;

        int audioFormat = -1;
        int channels = -1;
        int sampleRate = -1;
        int blockAlign = -1;
        int bitsPerSample = -1;
        int dataOffset = -1;
        int dataLength = -1;

        while (pos + 8 <= bytes.length) {
            String chunkId = new String(bytes, pos, 4, StandardCharsets.US_ASCII);
            long rawChunkSize = Integer.toUnsignedLong(buf.getInt(pos + 4));
            int chunkBodyStart = pos + 8;
            long remaining = bytes.length - chunkBodyStart;

            if ("fmt ".equals(chunkId) && audioFormat < 0) {
                if (rawChunkSize < 16 || rawChunkSize > remaining) {
                    throw new IllegalArgumentException("Malformed WAV fmt chunk");
                }
                int rawFormat = Short.toUnsignedInt(buf.getShort(chunkBodyStart));
                channels = Short.toUnsignedInt(buf.getShort(chunkBodyStart + 2));
                sampleRate = buf.getInt(chunkBodyStart + 4);
                blockAlign = Short.toUnsignedInt(buf.getShort(chunkBodyStart + 12));
                bitsPerSample = Short.toUnsignedInt(buf.getShort(chunkBodyStart + 14));

                if (rawFormat == WAVE_FORMAT_EXTENSIBLE) {
                    if (rawChunkSize < 40) {
                        throw new IllegalArgumentException("Malformed WAVE_FORMAT_EXTENSIBLE fmt chunk");
                    }
                    if (!matchesExtensibleGuidTail(bytes, chunkBodyStart + 26)) {
                        throw new IllegalArgumentException("Unsupported WAVE_FORMAT_EXTENSIBLE SubFormat GUID");
                    }
                    audioFormat = Short.toUnsignedInt(buf.getShort(chunkBodyStart + 24));
                } else {
                    audioFormat = rawFormat;
                }
            } else if ("data".equals(chunkId) && dataOffset < 0) {
                dataOffset = chunkBodyStart;
                dataLength = (int) Math.min(rawChunkSize, remaining);
            }

            if (audioFormat >= 0 && dataOffset >= 0) {
                break;
            }

            long paddedAdvance = rawChunkSize + (rawChunkSize & 1L);
            if (paddedAdvance > remaining) {
                break;
            }
            pos = (int) (chunkBodyStart + paddedAdvance);
        }

        if (audioFormat < 0 || dataOffset < 0) {
            throw new IllegalArgumentException("Malformed WAV container: missing fmt or data chunk");
        }
        if (audioFormat != WAVE_FORMAT_PCM && audioFormat != WAVE_FORMAT_IEEE_FLOAT) {
            throw new IllegalArgumentException("Unsupported WAV encoding format code: " + audioFormat);
        }
        if (channels < 1 || channels > 16) {
            throw new IllegalArgumentException("Unsupported WAV channel count: " + channels);
        }
        validateSampleRate(sampleRate, "WAV sample rate");

        int bytesPerSample = bitsPerSample / 8;
        if (bytesPerSample < 1 || (bitsPerSample != 8 && bitsPerSample != 16 && bitsPerSample != 24 && bitsPerSample != 32)) {
            throw new IllegalArgumentException("Unsupported WAV bit depth: " + bitsPerSample);
        }
        if (audioFormat == WAVE_FORMAT_IEEE_FLOAT && bitsPerSample != 32) {
            throw new IllegalArgumentException("IEEE float WAV requires 32-bit samples (got " + bitsPerSample + ")");
        }
        int expectedFrameBytes = channels * bytesPerSample;
        if (blockAlign > 0 && blockAlign < expectedFrameBytes) {
            throw new IllegalArgumentException(
                "Malformed WAV blockAlign (" + blockAlign + ") < expected frame size (" + expectedFrameBytes + ")"
            );
        }
        int frameStride = blockAlign >= expectedFrameBytes ? blockAlign : expectedFrameBytes;
        int frameCount = dataLength / frameStride;
        if (frameCount <= 0) {
            throw new IllegalArgumentException("WAV data chunk contains 0 complete audio frames");
        }
        checkDecodedSampleLimit(frameCount, maxMediaBytes);

        float[] mono = new float[frameCount];
        float invChannels = 1.0f / channels;
        for (int f = 0; f < frameCount; f++) {
            int framePos = dataOffset + f * frameStride;
            float sum = 0.0f;
            for (int ch = 0; ch < channels; ch++) {
                int samplePos = framePos + ch * bytesPerSample;
                sum += decodeSample(buf, bytes, samplePos, audioFormat, bitsPerSample);
            }
            mono[f] = clampUnit(sum * invChannels);
        }

        if (sampleRate == WHISPER_SAMPLE_RATE_HZ) {
            return mono;
        }
        return resampleBounded(mono, sampleRate, WHISPER_SAMPLE_RATE_HZ, maxMediaBytes);
    }

    private static boolean matchesExtensibleGuidTail(byte[] bytes, int tailOffset) {
        if (tailOffset + WAVE_EXTENSIBLE_GUID_TAIL.length > bytes.length) {
            return false;
        }
        for (int i = 0; i < WAVE_EXTENSIBLE_GUID_TAIL.length; i++) {
            if (bytes[tailOffset + i] != WAVE_EXTENSIBLE_GUID_TAIL[i]) {
                return false;
            }
        }
        return true;
    }

    private static float decodeSample(ByteBuffer buf, byte[] raw, int pos, int audioFormat, int bitsPerSample) {
        if (audioFormat == WAVE_FORMAT_IEEE_FLOAT) {
            float v = buf.getFloat(pos);
            return Float.isFinite(v) ? v : 0.0f;
        }
        return switch (bitsPerSample) {
            case 8 -> ((raw[pos] & 0xFF) - 128) / 128.0f;
            case 16 -> buf.getShort(pos) / 32768.0f;
            case 24 -> {
                int b0 = raw[pos] & 0xFF;
                int b1 = raw[pos + 1] & 0xFF;
                int b2 = raw[pos + 2]; // signed MSB
                int s24 = b0 | (b1 << 8) | (b2 << 16);
                yield s24 / 8388608.0f;
            }
            case 32 -> buf.getInt(pos) / 2147483648.0f;
            default -> throw new IllegalArgumentException("Unsupported PCM bit depth: " + bitsPerSample);
        };
    }

    private static float[] resampleBounded(float[] mono, int srcRate, int dstRate, long maxMediaBytes) {
        return resampleCore(mono, srcRate, dstRate, maxMediaBytes);
    }

    private static float[] resampleCore(float[] mono, int srcRate, int dstRate, long maxMediaBytes) {
        long rawTargetLen = Math.max(1L, Math.round((double) mono.length * dstRate / (double) srcRate));
        if (rawTargetLen > Integer.MAX_VALUE / Float.BYTES) {
            throw new IllegalArgumentException("Resampled audio length overflow: " + rawTargetLen);
        }
        int outLen = (int) rawTargetLen;
        if (maxMediaBytes > 0L) {
            checkDecodedSampleLimit(outLen, maxMediaBytes);
        }

        float[] out = new float[outLen];
        if (mono.length == 1) {
            float v = Float.isFinite(mono[0]) ? clampUnit(mono[0]) : 0.0f;
            Arrays.fill(out, v);
            return out;
        }

        final double step = (double) srcRate / (double) dstRate;
        final double cutoffScale = (dstRate < srcRate)
            ? (DOWNSAMPLE_CUTOFF * (double) dstRate / (double) srcRate)
            : 1.0;
        final double halfWidthSrc = SINC_HALF_LOBES / cutoffScale;
        final int lastIdx = mono.length - 1;
        final float[] lut = KAISER_SINC_LUT;

        for (int i = 0; i < outLen; i++) {
            double center = (i + 0.5) * step - 0.5;
            int jStart = Math.max(0, (int) Math.ceil(center - halfWidthSrc));
            int jEnd = Math.min(lastIdx, (int) Math.floor(center + halfWidthSrc));

            double acc = 0.0;
            double wSum = 0.0;
            for (int j = jStart; j <= jEnd; j++) {
                double dist = Math.abs(j - center) * cutoffScale;
                double pos = dist * SINC_PHASE_STEPS;
                int lutIdx = (int) pos;
                if (lutIdx >= LUT_MAX_INDEX) {
                    continue;
                }
                double frac = pos - lutIdx;
                double w = lut[lutIdx] + frac * (lut[lutIdx + 1] - lut[lutIdx]);
                float sample = mono[j];
                if (Float.isFinite(sample)) {
                    acc += sample * w;
                }
                wSum += w;
            }
            out[i] = (wSum > 1e-12) ? clampUnit((float) (acc / wSum)) : 0.0f;
        }
        return out;
    }

    private static float[] buildKaiserSincLut() {
        float[] lut = new float[LUT_MAX_INDEX + 1];
        double invI0Beta = 1.0 / besselI0(KAISER_BETA);
        for (int i = 0; i <= LUT_MAX_INDEX; i++) {
            double x = (double) i / SINC_PHASE_STEPS;
            double sinc = (x == 0.0) ? 1.0 : Math.sin(Math.PI * x) / (Math.PI * x);
            double u = x / SINC_HALF_LOBES;
            double rad = Math.max(0.0, 1.0 - u * u);
            double window = besselI0(KAISER_BETA * Math.sqrt(rad)) * invI0Beta;
            lut[i] = (float) (sinc * window);
        }
        return lut;
    }

    private static double besselI0(double x) {
        double sum = 1.0;
        double term = 1.0;
        double halfX = 0.5 * x;
        for (int k = 1; k <= 25; k++) {
            double r = halfX / k;
            term *= r * r;
            sum += term;
            if (term < sum * 1e-15) {
                break;
            }
        }
        return sum;
    }

    private static int parseMimeRate(String lowerMime, int defaultRate) {
        int idx = lowerMime.indexOf("rate=");
        if (idx < 0) {
            return defaultRate;
        }
        int start = idx + 5;
        int end = start;
        while (end < lowerMime.length() && Character.isDigit(lowerMime.charAt(end))) {
            end++;
        }
        if (end == start) {
            throw new IllegalArgumentException("Malformed rate parameter in audio MIME type: " + lowerMime);
        }
        int parsed;
        try {
            parsed = Integer.parseInt(lowerMime.substring(start, end));
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException("Invalid rate parameter in audio MIME type: " + lowerMime, e);
        }
        validateSampleRate(parsed, "MIME rate");
        return parsed;
    }

    private static ByteOrder parseMimeByteOrder(String lowerMime) {
        if (lowerMime.contains("endianness=big")) {
            return ByteOrder.BIG_ENDIAN;
        }
        return ByteOrder.LITTLE_ENDIAN;
    }

    private static void validateSampleRate(int sampleRate, String label) {
        if (sampleRate < MIN_SAMPLE_RATE_HZ || sampleRate > MAX_SAMPLE_RATE_HZ) {
            throw new IllegalArgumentException(
                "Unsupported " + label + ": " + sampleRate + " Hz (expected [" + MIN_SAMPLE_RATE_HZ + ", " + MAX_SAMPLE_RATE_HZ + "])"
            );
        }
    }

    private static void checkDecodedSampleLimit(int sampleCount, long maxMediaBytes) {
        long floatBytes = (long) sampleCount * Float.BYTES;
        long maxExpandedBytes = maxMediaBytes > Long.MAX_VALUE / 4L ? Long.MAX_VALUE : maxMediaBytes * 4L;
        if (floatBytes > maxExpandedBytes) {
            throw new IllegalArgumentException(
                "Decoded PCM buffer (" + floatBytes + " bytes) exceeds safe memory ceiling (" + maxExpandedBytes + " bytes)"
            );
        }
    }

    private static float clampUnit(float v) {
        if (v > 1.0f) return 1.0f;
        if (v < -1.0f) return -1.0f;
        return v;
    }
}
