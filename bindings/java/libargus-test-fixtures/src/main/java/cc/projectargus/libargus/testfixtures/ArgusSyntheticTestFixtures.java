package cc.projectargus.libargus.testfixtures;

import cc.projectargus.libargus.audio.ArgusAudioCodec;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.zip.CRC32;
import java.util.zip.Deflater;

/**
 * Pure-Java ({@code java.base} only, zero {@code java.desktop}, Android API 26+ compatible)
 * deterministic synthetic binary fixture generator for {@code libargus} integration tests.
 *
 * <p>Synthesizes tiny, CPU-executable neural network weights and media assets on the fly into
 * temporary directories with zero repository binary bloat or external downloads:
 * <ul>
 *   <li>{@link #generateTinyCausalModel(Path)}: 1-layer 32-dim causal LLaMA GGUF v3 ({@code tiny-causal-260.gguf})</li>
 *   <li>{@link #generateTinyEmbeddingModel(Path)}: 1-layer 32-dim bidirectional MEAN-pooling GGUF v3 ({@code tiny-embed.gguf})</li>
 *   <li>{@link #generateTinyGemmaEmbedding2Model(Path)}: 2-layer SWA+dense {@code gemma-embedding2} decoupled projection GGUF v3 ({@code tiny-gemma-embed2.gguf})</li>
 *   <li>{@link #generateTinyWhisperModel(Path)}: GGML Whisper ASR model ({@code tiny-whisper.bin}, transcribes {@code " argus"})</li>
 *   <li>{@link #generateTinyOmniProjector(Path)}: Unified Vision ({@code mlp}) + Audio ({@code gemma4ua}) {@code libmtmd} GGUF v3 projector ({@code tiny-mmproj-omni.gguf})</li>
 *   <li>{@link #generateTinyVocoderModel(Path)}: 1,282-dim spectral vocoder GGUF v3 model ({@code tiny-vocoder.gguf})</li>
 *   <li>{@link #generateTestPng(Path, String)}: Byte-deterministic 16x16 RGB PNG image (pure {@code java.base})</li>
 *   <li>{@link #generateTestWav16kHz(Path, String)}: 1-second 16 kHz 16-bit mono PCM RIFF/WAVE audio</li>
 *   <li>{@link #generateTestVideoY4m(Path, String)}: 3-frame 16x16 YUV420p @ 2 fps YUV4MPEG2 video stream</li>
 * </ul>
 */
public final class ArgusSyntheticTestFixtures {

    private static final byte[] PNG_SIGNATURE = {
        (byte) 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A
    };

    private ArgusSyntheticTestFixtures() {}

    /**
     * Generates a minimal valid Whisper GGML model ({@code tiny-whisper.bin}) that executes
     * end-to-end on CPU in milliseconds and deterministically transcribes {@code " argus"}.
     */
    public static Path generateTinyWhisperModel(Path targetDir) throws IOException {
        Objects.requireNonNull(targetDir, "targetDir");
        Files.createDirectories(targetDir);
        Path out = targetDir.resolve("tiny-whisper.bin");
        if (Files.isRegularFile(out)) {
            return out;
        }

        final int nVocab = 51864;
        final int nAudioCtx = 64;
        final int nAudioState = 8;
        final int nAudioHead = 2;
        final int nAudioLayer = 1;
        final int nTextCtx = 16;
        final int nTextState = 8;
        final int nTextHead = 2;
        // n_text_layer == 2 && n_vocab != 51866 activates Whisper's single-pass no_timestamps fast path
        final int nTextLayer = 2;
        final int nMels = 80;
        final int ftype = 0; // GGML_TYPE_F32
        final int nFft = 201;

        ByteArrayOutputStream bos = new ByteArrayOutputStream(2 * 1024 * 1024);

        // 1. Magic + 11 int32 hparams + mel filter header
        ByteBuffer hdr = ByteBuffer.allocate(14 * 4).order(ByteOrder.LITTLE_ENDIAN);
        hdr.putInt(0x67676d6c); // "ggml"
        hdr.putInt(nVocab);
        hdr.putInt(nAudioCtx);
        hdr.putInt(nAudioState);
        hdr.putInt(nAudioHead);
        hdr.putInt(nAudioLayer);
        hdr.putInt(nTextCtx);
        hdr.putInt(nTextState);
        hdr.putInt(nTextHead);
        hdr.putInt(nTextLayer);
        hdr.putInt(nMels);
        hdr.putInt(ftype);
        hdr.putInt(nMels);
        hdr.putInt(nFft);
        bos.write(hdr.array());

        // 2. Mel filterbank weights (nMels * nFft floats)
        ByteBuffer melBuf = ByteBuffer.allocate(nMels * nFft * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < nMels * nFft; i++) {
            melBuf.putFloat(0.01f);
        }
        bos.write(melBuf.array());

        // 3. Stored vocabulary tokens (whisper_model_load auto-populates special tokens 2..51863)
        // Token 0 MUST be " " because suppress_blank looks up vocab.token_to_id.at(" ").
        // Token 1 is " argus".
        byte[] tok0 = " ".getBytes(StandardCharsets.UTF_8);
        byte[] tok1 = " argus".getBytes(StandardCharsets.UTF_8);
        ByteBuffer vocabBuf = ByteBuffer.allocate(4 + 4 + tok0.length + 4 + tok1.length)
            .order(ByteOrder.LITTLE_ENDIAN);
        vocabBuf.putInt(2);
        vocabBuf.putInt(tok0.length);
        vocabBuf.put(tok0);
        vocabBuf.putInt(tok1.length);
        vocabBuf.put(tok1);
        bos.write(vocabBuf.array());

        // 4. Encoder & decoder tensors
        writeWhisperTensor(bos, "encoder.positional_embedding", new int[]{nAudioState, nAudioCtx}, null);
        writeWhisperTensor(bos, "encoder.conv1.weight", new int[]{3, nMels, nAudioState}, null);
        writeWhisperTensor(bos, "encoder.conv1.bias", new int[]{1, nAudioState}, null);
        writeWhisperTensor(bos, "encoder.conv2.weight", new int[]{3, nAudioState, nAudioState}, null);
        writeWhisperTensor(bos, "encoder.conv2.bias", new int[]{1, nAudioState}, null);
        writeWhisperTensor(bos, "encoder.ln_post.weight", new int[]{nAudioState}, null);
        writeWhisperTensor(bos, "encoder.ln_post.bias", new int[]{nAudioState}, null);

        for (int i = 0; i < nAudioLayer; i++) {
            String p = "encoder.blocks." + i + ".";
            writeWhisperTensor(bos, p + "mlp_ln.weight", new int[]{nAudioState}, null);
            writeWhisperTensor(bos, p + "mlp_ln.bias", new int[]{nAudioState}, null);
            writeWhisperTensor(bos, p + "mlp.0.weight", new int[]{nAudioState, 4 * nAudioState}, null);
            writeWhisperTensor(bos, p + "mlp.0.bias", new int[]{4 * nAudioState}, null);
            writeWhisperTensor(bos, p + "mlp.2.weight", new int[]{4 * nAudioState, nAudioState}, null);
            writeWhisperTensor(bos, p + "mlp.2.bias", new int[]{nAudioState}, null);
            writeWhisperTensor(bos, p + "attn_ln.weight", new int[]{nAudioState}, null);
            writeWhisperTensor(bos, p + "attn_ln.bias", new int[]{nAudioState}, null);
            writeWhisperTensor(bos, p + "attn.query.weight", new int[]{nAudioState, nAudioState}, null);
            writeWhisperTensor(bos, p + "attn.query.bias", new int[]{nAudioState}, null);
            writeWhisperTensor(bos, p + "attn.key.weight", new int[]{nAudioState, nAudioState}, null);
            writeWhisperTensor(bos, p + "attn.value.weight", new int[]{nAudioState, nAudioState}, null);
            writeWhisperTensor(bos, p + "attn.value.bias", new int[]{nAudioState}, null);
            writeWhisperTensor(bos, p + "attn.out.weight", new int[]{nAudioState, nAudioState}, null);
            writeWhisperTensor(bos, p + "attn.out.bias", new int[]{nAudioState}, null);
        }

        writeWhisperTensor(bos, "decoder.positional_embedding", new int[]{nTextState, nTextCtx}, null);

        // Construct decoder.token_embedding.weight so that:
        // - Step 0 (is_initial = true, token_eot=50256 masked to -inf) selects token 1 (" argus")
        // - Step 1 (is_initial = false, token_eot=50256 unmasked) selects token_eot (50256)
        float[] dTe = new float[nTextState * nVocab];
        for (int tok = 0; tok < nVocab; tok++) {
            dTe[tok * nTextState] = -10.0f;
        }
        dTe[1 * nTextState] = 15.0f;      // token 1 (" argus")
        dTe[50256 * nTextState] = 20.0f;  // token_eot ("<|endoftext|>")
        writeWhisperTensor(bos, "decoder.token_embedding.weight", new int[]{nTextState, nVocab}, dTe);

        writeWhisperTensor(bos, "decoder.ln.weight", new int[]{nTextState}, null);
        float[] dLnBias = new float[nTextState];
        dLnBias[0] = 1.0f;
        writeWhisperTensor(bos, "decoder.ln.bias", new int[]{nTextState}, dLnBias);

        for (int i = 0; i < nTextLayer; i++) {
            String p = "decoder.blocks." + i + ".";
            writeWhisperTensor(bos, p + "mlp_ln.weight", new int[]{nTextState}, null);
            writeWhisperTensor(bos, p + "mlp_ln.bias", new int[]{nTextState}, null);
            writeWhisperTensor(bos, p + "mlp.0.weight", new int[]{nTextState, 4 * nTextState}, null);
            writeWhisperTensor(bos, p + "mlp.0.bias", new int[]{4 * nTextState}, null);
            writeWhisperTensor(bos, p + "mlp.2.weight", new int[]{4 * nTextState, nTextState}, null);
            writeWhisperTensor(bos, p + "mlp.2.bias", new int[]{nTextState}, null);
            writeWhisperTensor(bos, p + "attn_ln.weight", new int[]{nTextState}, null);
            writeWhisperTensor(bos, p + "attn_ln.bias", new int[]{nTextState}, null);
            writeWhisperTensor(bos, p + "attn.query.weight", new int[]{nTextState, nTextState}, null);
            writeWhisperTensor(bos, p + "attn.query.bias", new int[]{nTextState}, null);
            writeWhisperTensor(bos, p + "attn.key.weight", new int[]{nTextState, nTextState}, null);
            writeWhisperTensor(bos, p + "attn.value.weight", new int[]{nTextState, nTextState}, null);
            writeWhisperTensor(bos, p + "attn.value.bias", new int[]{nTextState}, null);
            writeWhisperTensor(bos, p + "attn.out.weight", new int[]{nTextState, nTextState}, null);
            writeWhisperTensor(bos, p + "attn.out.bias", new int[]{nTextState}, null);

            writeWhisperTensor(bos, p + "cross_attn_ln.weight", new int[]{nTextState}, null);
            writeWhisperTensor(bos, p + "cross_attn_ln.bias", new int[]{nTextState}, null);
            writeWhisperTensor(bos, p + "cross_attn.query.weight", new int[]{nTextState, nTextState}, null);
            writeWhisperTensor(bos, p + "cross_attn.query.bias", new int[]{nTextState}, null);
            writeWhisperTensor(bos, p + "cross_attn.key.weight", new int[]{nTextState, nTextState}, null);
            writeWhisperTensor(bos, p + "cross_attn.value.weight", new int[]{nTextState, nTextState}, null);
            writeWhisperTensor(bos, p + "cross_attn.value.bias", new int[]{nTextState}, null);
            writeWhisperTensor(bos, p + "cross_attn.out.weight", new int[]{nTextState, nTextState}, null);
            writeWhisperTensor(bos, p + "cross_attn.out.bias", new int[]{nTextState}, null);
        }

        Files.write(out, bos.toByteArray());
        return out;
    }

    private static void writeWhisperTensor(ByteArrayOutputStream bos, String name, int[] shape, float[] values)
            throws IOException {
        byte[] nameBytes = name.getBytes(StandardCharsets.UTF_8);
        int nDims = shape.length;
        int nElements = 1;
        for (int d : shape) {
            nElements *= d;
        }
        ByteBuffer hdr = ByteBuffer.allocate((3 + nDims) * 4 + nameBytes.length + nElements * 4)
            .order(ByteOrder.LITTLE_ENDIAN);
        hdr.putInt(nDims);
        hdr.putInt(nameBytes.length);
        hdr.putInt(0); // GGML_TYPE_F32
        for (int d : shape) {
            hdr.putInt(d);
        }
        hdr.put(nameBytes);
        if (values != null) {
            for (float v : values) {
                hdr.putFloat(v);
            }
        } else {
            hdr.position(hdr.position() + nElements * 4);
        }
        bos.write(hdr.array());
    }

    /**
     * Generates a unified Vision ({@code mlp}) + Audio ({@code gemma4ua}) GGUF v3 projector
     * ({@code tiny-mmproj-omni.gguf}) compatible with 32-dim text models.
     */
    public static Path generateTinyOmniProjector(Path targetDir) throws IOException {
        Objects.requireNonNull(targetDir, "targetDir");
        Files.createDirectories(targetDir);
        Path out = targetDir.resolve("tiny-mmproj-omni.gguf");
        if (Files.isRegularFile(out)) {
            return out;
        }

        GgufV3Builder b = new GgufV3Builder();
        b.addString("general.architecture", "clip");
        b.addString("general.name", "Argus synthetic omni projector");
        b.addUint32("general.file_type", 0);
        b.addBool("clip.has_vision_encoder", true);
        b.addBool("clip.has_audio_encoder", true);
        b.addBool("clip.use_gelu", true);

        // Vision encoder metadata
        b.addString("clip.vision.projector_type", "mlp");
        b.addUint32("clip.vision.embedding_length", 8);
        b.addUint32("clip.vision.feed_forward_length", 16);
        b.addUint32("clip.vision.block_count", 2);
        b.addUint32("clip.vision.projection_dim", 32);
        b.addUint32("clip.vision.attention.head_count", 2);
        b.addUint32("clip.vision.image_size", 16);
        b.addUint32("clip.vision.patch_size", 8);
        b.addFloat32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
        b.addFloat32Array("clip.vision.image_mean", new float[]{0.5f, 0.5f, 0.5f});
        b.addFloat32Array("clip.vision.image_std", new float[]{0.5f, 0.5f, 0.5f});

        // Audio encoder metadata (encoder-free gemma4ua raw-waveform projector)
        b.addString("clip.audio.projector_type", "gemma4ua");
        b.addUint32("clip.audio.embedding_length", 640);
        b.addUint32("clip.audio.feed_forward_length", 16);
        b.addUint32("clip.audio.block_count", 0);
        b.addUint32("clip.audio.projection_dim", 32);
        b.addUint32("clip.audio.attention.head_count", 2);
        b.addUint32("clip.audio.num_mel_bins", 640);
        b.addFloat32("clip.audio.attention.layer_norm_epsilon", 1e-6f);

        // Vision tensors (24 tensors)
        b.addHashSeededTensor("v.patch_embd.weight", new long[]{8, 8, 3, 8}, false);
        b.addHashSeededTensor("v.position_embd.weight", new long[]{8, 4}, false);
        for (int layer = 0; layer < 2; layer++) {
            String prefix = "v.blk." + layer + ".";
            b.addHashSeededTensor(prefix + "attn_q.weight", new long[]{8, 8}, false);
            b.addHashSeededTensor(prefix + "attn_k.weight", new long[]{8, 8}, false);
            b.addHashSeededTensor(prefix + "attn_v.weight", new long[]{8, 8}, false);
            b.addHashSeededTensor(prefix + "attn_out.weight", new long[]{8, 8}, false);
            b.addHashSeededTensor(prefix + "ln1.weight", new long[]{8}, true);
            b.addHashSeededTensor(prefix + "ln2.weight", new long[]{8}, true);
            b.addHashSeededTensor(prefix + "ffn_up.weight", new long[]{8, 16}, false);
            b.addHashSeededTensor(prefix + "ffn_down.weight", new long[]{16, 8}, false);
        }
        b.addHashSeededTensor("mm.0.weight", new long[]{8, 32}, false);
        b.addHashSeededTensor("mm.0.bias", new long[]{32}, false);
        b.addHashSeededTensor("mm.2.weight", new long[]{32, 32}, false);
        b.addHashSeededTensor("mm.2.bias", new long[]{32}, false);

        // Audio tensor (640 -> 32 projection)
        b.addHashSeededTensor("mm.a.input_projection.weight", new long[]{640, 32}, false);

        Files.write(out, b.build());
        return out;
    }

    /**
     * Generates a 1-layer, 32-dim causal LLaMA GGUF v3 model ({@code tiny-causal-260.gguf}) with
     * full 256-byte fallback vocabulary ({@code <0x00>..<0xFF>}) so universal UTF-8 prompts,
     * multimodal {@code mtmd_tokenize}, KV shifting, and TTS speech synthesis all execute cleanly.
     */
    public static Path generateTinyCausalModel(Path targetDir) throws IOException {
        return writeTinyLlamaModel(targetDir, "tiny-causal-260.gguf", false);
    }

    /**
     * Generates a 1-layer, 32-dim bidirectional embedding LLaMA GGUF v3 model ({@code tiny-embed.gguf})
     * configured with {@code MEAN} pooling ({@code llama.pooling_type = 1}) and non-causal attention
     * ({@code llama.attention.causal = false}) for offline embeddings testing.
     */
    public static Path generateTinyEmbeddingModel(Path targetDir) throws IOException {
        return writeTinyLlamaModel(targetDir, "tiny-embed.gguf", true);
    }

    /**
     * Generates a 2-layer SWA+dense {@code gemma-embedding2} (EmbeddingGemma 2) GGUF v3 model
     * ({@code tiny-gemma-embed2.gguf}) with decoupled internal backbone width ({@code n_embd_inp = 32})
     * and projected output dimension ({@code n_embd_out = 16}), {@code MEAN} pooling, and non-causal attention.
     */
    public static Path generateTinyGemmaEmbedding2Model(Path targetDir) throws IOException {
        return writeGemmaEmbedding2Model(targetDir, "tiny-gemma-embed2.gguf", 16, 1);
    }

    /**
     * Generates a 1,282-dimensional spectral vocoder GGUF v3 model ({@code tiny-vocoder.gguf})
     * using the {@code gemma-embedding2} decoupled output projection architecture
     * ({@code n_embd = 32}, {@code n_embd_out = 1282}) for end-to-end {@code synthesizeSpeech} tests.
     */
    public static Path generateTinyVocoderModel(Path targetDir) throws IOException {
        return writeGemmaEmbedding2Model(targetDir, "tiny-vocoder.gguf", 1282, 0);
    }

    /**
     * Generates a byte-deterministic, valid 16x16 8-bit RGB PNG image file using pure
     * {@code java.base} ({@link Deflater} + {@link CRC32}, zero {@code java.desktop} dependency).
     */
    public static Path generateTestPng(Path targetDir, String filename) throws IOException {
        Objects.requireNonNull(targetDir, "targetDir");
        Objects.requireNonNull(filename, "filename");
        Files.createDirectories(targetDir);
        Path out = targetDir.resolve(filename);
        if (Files.isRegularFile(out)) {
            return out;
        }

        final int width = 16;
        final int height = 16;

        ByteArrayOutputStream rawScanlines = new ByteArrayOutputStream(height * (1 + width * 3));
        for (int y = 0; y < height; y++) {
            rawScanlines.write(0); // Filter type 0 (None)
            for (int x = 0; x < width; x++) {
                rawScanlines.write((x * 16) & 0xFF);
                rawScanlines.write((y * 16) & 0xFF);
                rawScanlines.write(((x + y) * 8) & 0xFF);
            }
        }

        byte[] compressedIdat = deflateZlib(rawScanlines.toByteArray());

        ByteBuffer ihdr = ByteBuffer.allocate(13).order(ByteOrder.BIG_ENDIAN);
        ihdr.putInt(width);
        ihdr.putInt(height);
        ihdr.put((byte) 8); // 8-bit depth
        ihdr.put((byte) 2); // Color type 2 (Truecolor RGB)
        ihdr.put((byte) 0); // Deflate compression
        ihdr.put((byte) 0); // Standard filter method
        ihdr.put((byte) 0); // Non-interlaced

        ByteArrayOutputStream png = new ByteArrayOutputStream(128 + compressedIdat.length);
        png.write(PNG_SIGNATURE);
        writePngChunk(png, "IHDR", ihdr.array());
        writePngChunk(png, "IDAT", compressedIdat);
        writePngChunk(png, "IEND", new byte[0]);

        Files.write(out, png.toByteArray());
        return out;
    }

    /**
     * Generates a valid 1-second 16 kHz 16-bit mono PCM RIFF/WAVE file (440 Hz tone) via
     * {@link ArgusAudioCodec#encodeMonoPcm16Wav(float[], int)} for ASR and multimodal audio tests.
     */
    public static Path generateTestWav16kHz(Path targetDir, String filename) throws IOException {
        Objects.requireNonNull(targetDir, "targetDir");
        Objects.requireNonNull(filename, "filename");
        Files.createDirectories(targetDir);
        Path out = targetDir.resolve(filename);
        if (Files.isRegularFile(out)) {
            return out;
        }
        final int sampleRate = ArgusAudioCodec.WHISPER_SAMPLE_RATE_HZ;
        final int numSamples = sampleRate; // 1.0 second
        float[] pcm = new float[numSamples];
        for (int i = 0; i < numSamples; i++) {
            double t = (double) i / sampleRate;
            pcm[i] = (float) (Math.sin(2.0 * Math.PI * 440.0 * t) * 0.25);
        }
        byte[] wav = ArgusAudioCodec.encodeMonoPcm16Wav(pcm, sampleRate);
        Files.write(out, wav);
        return out;
    }

    /**
     * Generates a deterministic 3-frame, 16x16 YUV420p @ 2 fps YUV4MPEG2 video stream
     * ({@code 1,210} bytes) decodable by FFmpeg/FFprobe for {@code ArgusVideo} integration tests.
     */
    public static Path generateTestVideoY4m(Path targetDir, String filename) throws IOException {
        Objects.requireNonNull(targetDir, "targetDir");
        Objects.requireNonNull(filename, "filename");
        Files.createDirectories(targetDir);
        Path out = targetDir.resolve(filename);
        if (Files.isRegularFile(out)) {
            return out;
        }
        final byte[] streamHeader = "YUV4MPEG2 W16 H16 F2:1 Ip A1:1 C420jpeg\n".getBytes(StandardCharsets.US_ASCII);
        final byte[] frameHeader = "FRAME\n".getBytes(StandardCharsets.US_ASCII);
        final int yBytes = 16 * 16;
        final int uvBytes = 8 * 8;
        final byte[] lumaLevels = { (byte) 32, (byte) 128, (byte) 224 };

        ByteArrayOutputStream bos = new ByteArrayOutputStream(streamHeader.length + lumaLevels.length * (frameHeader.length + yBytes + 2 * uvBytes));
        bos.write(streamHeader);
        byte[] yPlane = new byte[yBytes];
        byte[] uvPlane = new byte[uvBytes];
        Arrays.fill(uvPlane, (byte) 128);
        for (byte luma : lumaLevels) {
            bos.write(frameHeader);
            Arrays.fill(yPlane, luma);
            bos.write(yPlane);
            bos.write(uvPlane); // U
            bos.write(uvPlane); // V
        }
        Files.write(out, bos.toByteArray());
        return out;
    }

    private static Path writeTinyLlamaModel(Path targetDir, String filename, boolean bidirectionalEmbedding) throws IOException {
        Objects.requireNonNull(targetDir, "targetDir");
        Files.createDirectories(targetDir);
        Path out = targetDir.resolve(filename);
        if (Files.isRegularFile(out)) {
            return out;
        }

        final String arch = "llama";
        final int nEmbd = 32;
        final int nHead = 2;
        final int nHeadKv = 2;
        final int nLayer = 1;
        final int nFf = 64;
        final int nCtx = 512;
        final int vocabSize = 260;

        GgufV3Builder b = new GgufV3Builder();
        b.addString("general.architecture", arch);
        b.addUint32(arch + ".context_length", nCtx);
        b.addUint32(arch + ".embedding_length", nEmbd);
        b.addUint32(arch + ".block_count", nLayer);
        b.addUint32(arch + ".feed_forward_length", nFf);
        b.addUint32(arch + ".attention.head_count", nHead);
        b.addUint32(arch + ".attention.head_count_kv", nHeadKv);
        b.addUint32(arch + ".rope.dimension_count", nEmbd / nHead);
        b.addFloat32(arch + ".attention.layer_norm_rms_epsilon", 1e-5f);
        if (bidirectionalEmbedding) {
            b.addUint32(arch + ".pooling_type", 1); // LLAMA_POOLING_TYPE_MEAN
            b.addBool(arch + ".attention.causal", false);
        }

        addByteFallbackLlamaVocab(b);

        b.addHashSeededTensor("token_embd.weight", new long[]{nEmbd, vocabSize}, false);
        b.addHashSeededTensor("output_norm.weight", new long[]{nEmbd}, true);
        b.addHashSeededTensor("output.weight", new long[]{nEmbd, vocabSize}, false);

        b.addHashSeededTensor("blk.0.attn_norm.weight", new long[]{nEmbd}, true);
        b.addHashSeededTensor("blk.0.attn_q.weight", new long[]{nEmbd, nEmbd}, false);
        b.addHashSeededTensor("blk.0.attn_k.weight", new long[]{nEmbd, nEmbd}, false);
        b.addHashSeededTensor("blk.0.attn_v.weight", new long[]{nEmbd, nEmbd}, false);
        b.addHashSeededTensor("blk.0.attn_output.weight", new long[]{nEmbd, nEmbd}, false);
        b.addHashSeededTensor("blk.0.ffn_norm.weight", new long[]{nEmbd}, true);
        b.addHashSeededTensor("blk.0.ffn_gate.weight", new long[]{nEmbd, nFf}, false);
        b.addHashSeededTensor("blk.0.ffn_up.weight", new long[]{nEmbd, nFf}, false);
        b.addHashSeededTensor("blk.0.ffn_down.weight", new long[]{nFf, nEmbd}, false);

        Files.write(out, b.build());
        return out;
    }

    private static Path writeGemmaEmbedding2Model(Path targetDir, String filename, int nEmbdOut, int poolingType)
            throws IOException {
        Objects.requireNonNull(targetDir, "targetDir");
        Files.createDirectories(targetDir);
        Path out = targetDir.resolve(filename);
        if (Files.isRegularFile(out)) {
            return out;
        }

        final String arch = "gemma-embedding2";
        final int nEmbd = 32;
        final int nEmbdPerLayer = 8;
        final int nHead = 2;
        final int nHeadKv = 2;
        final int nEmbdHead = nEmbd / nHead;
        final int nLayer = 2;
        final int nFf = 64;
        final int nCtx = 512;
        final int nSwa = 64;
        final int vocabSize = 260;

        GgufV3Builder b = new GgufV3Builder();
        b.addString("general.architecture", arch);
        b.addUint32(arch + ".context_length", nCtx);
        b.addUint32(arch + ".embedding_length", nEmbd);
        b.addUint32(arch + ".embedding_length_out", nEmbdOut);
        b.addUint32(arch + ".embedding_length_per_layer_input", nEmbdPerLayer);
        b.addUint32(arch + ".block_count", nLayer);
        b.addUint32(arch + ".feed_forward_length", nFf);
        b.addUint32(arch + ".attention.head_count", nHead);
        b.addUint32(arch + ".attention.head_count_kv", nHeadKv);
        b.addUint32(arch + ".attention.key_length", nEmbdHead);
        b.addUint32(arch + ".attention.value_length", nEmbdHead);
        b.addUint32(arch + ".attention.key_length_swa", nEmbdHead);
        b.addUint32(arch + ".attention.value_length_swa", nEmbdHead);
        b.addUint32(arch + ".attention.sliding_window", nSwa);
        b.addUint32(arch + ".attention.sliding_window_pattern", 2);
        b.addUint32(arch + ".rope.dimension_count", nEmbdHead);
        b.addUint32(arch + ".rope.dimension_count_swa", nEmbdHead);
        b.addFloat32(arch + ".attention.layer_norm_rms_epsilon", 1e-5f);
        b.addUint32(arch + ".pooling_type", poolingType);
        b.addBool(arch + ".attention.causal", false);

        addByteFallbackLlamaVocab(b);

        // Tensors (shapes in ggml order: {ne0, ne1})
        b.addHashSeededTensor("token_embd.weight", new long[]{nEmbd, vocabSize}, false);
        b.addHashSeededTensor("per_layer_model_proj.weight", new long[]{nEmbd, (long) nEmbdPerLayer * nLayer}, false);
        b.addHashSeededTensor("per_layer_proj_norm.weight", new long[]{nEmbdPerLayer}, true);
        b.addHashSeededTensor("output_norm.weight", new long[]{nEmbd}, true);
        b.addHashSeededTensor("output.weight", new long[]{nEmbd, nEmbdOut}, false);

        for (int il = 0; il < nLayer; il++) {
            String p = "blk." + il + ".";
            b.addHashSeededTensor(p + "attn_norm.weight", new long[]{nEmbd}, true);
            b.addHashSeededTensor(p + "attn_q.weight", new long[]{nEmbd, nEmbd}, false);
            b.addHashSeededTensor(p + "attn_k.weight", new long[]{nEmbd, nEmbd}, false);
            b.addHashSeededTensor(p + "attn_v.weight", new long[]{nEmbd, nEmbd}, false);
            b.addHashSeededTensor(p + "attn_output.weight", new long[]{nEmbd, nEmbd}, false);
            b.addHashSeededTensor(p + "attn_q_norm.weight", new long[]{nEmbdHead}, true);
            b.addHashSeededTensor(p + "attn_k_norm.weight", new long[]{nEmbdHead}, true);
            b.addHashSeededTensor(p + "post_attention_norm.weight", new long[]{nEmbd}, true);

            b.addHashSeededTensor(p + "ffn_norm.weight", new long[]{nEmbd}, true);
            b.addHashSeededTensor(p + "ffn_gate.weight", new long[]{nEmbd, nFf}, false);
            b.addHashSeededTensor(p + "ffn_up.weight", new long[]{nEmbd, nFf}, false);
            b.addHashSeededTensor(p + "ffn_down.weight", new long[]{nFf, nEmbd}, false);
            b.addHashSeededTensor(p + "post_ffw_norm.weight", new long[]{nEmbd}, true);

            b.addHashSeededTensor(p + "inp_gate.weight", new long[]{nEmbd, nEmbdPerLayer}, false);
            b.addHashSeededTensor(p + "proj.weight", new long[]{nEmbdPerLayer, nEmbd}, false);
            b.addHashSeededTensor(p + "post_norm.weight", new long[]{nEmbd}, true);
            b.addHashSeededTensor(p + "layer_output_scale.weight", new long[]{1}, true);
        }

        Files.write(out, b.build());
        return out;
    }

    private static void addByteFallbackLlamaVocab(GgufV3Builder b) {
        final int vocabSize = 260;
        b.addString("tokenizer.ggml.model", "llama");
        List<String> tokens = new ArrayList<>(vocabSize);
        tokens.add("<unk>");
        tokens.add("<s>");
        tokens.add("</s>");
        tokens.add("<pad>");
        int[] tokTypes = new int[vocabSize];
        tokTypes[0] = 2; // UNKNOWN
        tokTypes[1] = 3; // CONTROL
        tokTypes[2] = 3; // CONTROL
        tokTypes[3] = 3; // CONTROL
        float[] scores = new float[vocabSize];
        for (int i = 0; i < 256; i++) {
            tokens.add(String.format("<0x%02X>", i));
            tokTypes[4 + i] = 6; // BYTE
        }
        b.addStringArray("tokenizer.ggml.tokens", tokens);
        b.addFloat32Array("tokenizer.ggml.scores", scores);
        b.addInt32Array("tokenizer.ggml.token_type", tokTypes);
        b.addUint32("tokenizer.ggml.bos_token_id", 1);
        b.addUint32("tokenizer.ggml.eos_token_id", 2);
        b.addUint32("tokenizer.ggml.padding_token_id", 3);
    }

    private static byte[] deflateZlib(byte[] input) {
        Deflater deflater = new Deflater(Deflater.DEFAULT_COMPRESSION);
        try {
            deflater.setInput(input);
            deflater.finish();
            ByteArrayOutputStream out = new ByteArrayOutputStream(input.length);
            byte[] buf = new byte[512];
            while (!deflater.finished()) {
                int n = deflater.deflate(buf);
                if (n > 0) {
                    out.write(buf, 0, n);
                }
            }
            return out.toByteArray();
        } finally {
            deflater.end();
        }
    }

    private static void writePngChunk(ByteArrayOutputStream out, String type, byte[] data) throws IOException {
        byte[] typeBytes = type.getBytes(StandardCharsets.US_ASCII);
        ByteBuffer lenBuf = ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN);
        lenBuf.putInt(data.length);
        out.write(lenBuf.array());
        out.write(typeBytes);
        out.write(data);

        CRC32 crc = new CRC32();
        crc.update(typeBytes);
        crc.update(data);
        ByteBuffer crcBuf = ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN);
        crcBuf.putInt((int) crc.getValue());
        out.write(crcBuf.array());
    }

    /**
     * Minimal, zero-dependency GGUF v3 binary builder.
     */
    private static final class GgufV3Builder {
        private final List<byte[]> metadata = new ArrayList<>();
        private final List<TensorEntry> tensors = new ArrayList<>();

        private record TensorEntry(String name, long[] shape, byte[] data) {}

        private static byte[] encodeString(String s) {
            byte[] utf8 = s.getBytes(StandardCharsets.UTF_8);
            ByteBuffer buf = ByteBuffer.allocate(8 + utf8.length).order(ByteOrder.LITTLE_ENDIAN);
            buf.putLong(utf8.length);
            buf.put(utf8);
            return buf.array();
        }

        void addUint32(String key, int value) {
            byte[] k = encodeString(key);
            ByteBuffer buf = ByteBuffer.allocate(k.length + 8).order(ByteOrder.LITTLE_ENDIAN);
            buf.put(k);
            buf.putInt(4); // GGUF_TYPE_UINT32
            buf.putInt(value);
            metadata.add(buf.array());
        }

        void addFloat32(String key, float value) {
            byte[] k = encodeString(key);
            ByteBuffer buf = ByteBuffer.allocate(k.length + 8).order(ByteOrder.LITTLE_ENDIAN);
            buf.put(k);
            buf.putInt(6); // GGUF_TYPE_FLOAT32
            buf.putFloat(value);
            metadata.add(buf.array());
        }

        void addBool(String key, boolean value) {
            byte[] k = encodeString(key);
            ByteBuffer buf = ByteBuffer.allocate(k.length + 5).order(ByteOrder.LITTLE_ENDIAN);
            buf.put(k);
            buf.putInt(7); // GGUF_TYPE_BOOL
            buf.put((byte) (value ? 1 : 0));
            metadata.add(buf.array());
        }

        void addString(String key, String value) {
            byte[] k = encodeString(key);
            byte[] v = encodeString(value);
            ByteBuffer buf = ByteBuffer.allocate(k.length + 4 + v.length).order(ByteOrder.LITTLE_ENDIAN);
            buf.put(k);
            buf.putInt(8); // GGUF_TYPE_STRING
            buf.put(v);
            metadata.add(buf.array());
        }

        void addFloat32Array(String key, float[] values) {
            byte[] k = encodeString(key);
            ByteBuffer buf = ByteBuffer.allocate(k.length + 16 + values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
            buf.put(k);
            buf.putInt(9); // GGUF_TYPE_ARRAY
            buf.putInt(6); // GGUF_TYPE_FLOAT32
            buf.putLong(values.length);
            for (float v : values) {
                buf.putFloat(v);
            }
            metadata.add(buf.array());
        }

        void addInt32Array(String key, int[] values) {
            byte[] k = encodeString(key);
            ByteBuffer buf = ByteBuffer.allocate(k.length + 16 + values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
            buf.put(k);
            buf.putInt(9); // GGUF_TYPE_ARRAY
            buf.putInt(5); // GGUF_TYPE_INT32
            buf.putLong(values.length);
            for (int v : values) {
                buf.putInt(v);
            }
            metadata.add(buf.array());
        }

        void addStringArray(String key, List<String> values) {
            ByteArrayOutputStream arrBos = new ByteArrayOutputStream();
            try {
                arrBos.write(encodeString(key));
                ByteBuffer hdr = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
                hdr.putInt(9); // GGUF_TYPE_ARRAY
                hdr.putInt(8); // GGUF_TYPE_STRING
                hdr.putLong(values.size());
                arrBos.write(hdr.array());
                for (String s : values) {
                    arrBos.write(encodeString(s));
                }
            } catch (IOException e) {
                throw new AssertionError(e);
            }
            metadata.add(arrBos.toByteArray());
        }

        void addHashSeededTensor(String name, long[] shape, boolean normOnes) {
            int count = 1;
            for (long d : shape) {
                count = Math.multiplyExact(count, Math.toIntExact(d));
            }
            int seed = sha256PrefixInt(name);
            ByteBuffer data = ByteBuffer.allocate(count * 4).order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < count; i++) {
                float val = normOnes ? 1.0f : ((((seed + i * 2654435761L) & 255L) - 128L) / 8192.0f);
                data.putFloat(val);
            }
            tensors.add(new TensorEntry(name, shape, data.array()));
        }

        private static int sha256PrefixInt(String s) {
            try {
                byte[] digest = MessageDigest.getInstance("SHA-256")
                    .digest(s.getBytes(StandardCharsets.UTF_8));
                return ByteBuffer.wrap(digest, 0, 4).order(ByteOrder.LITTLE_ENDIAN).getInt();
            } catch (NoSuchAlgorithmException e) {
                throw new AssertionError(e);
            }
        }

        byte[] build() throws IOException {
            ByteArrayOutputStream headerBos = new ByteArrayOutputStream();
            headerBos.write("GGUF".getBytes(StandardCharsets.US_ASCII));
            ByteBuffer counts = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN);
            counts.putInt(3); // GGUF v3
            counts.putLong(tensors.size());
            counts.putLong(metadata.size());
            headerBos.write(counts.array());

            for (byte[] kv : metadata) {
                headerBos.write(kv);
            }

            ByteArrayOutputStream payloadBos = new ByteArrayOutputStream();
            long offset = 0;
            for (TensorEntry t : tensors) {
                headerBos.write(encodeString(t.name()));
                ByteBuffer thdr = ByteBuffer.allocate(4 + t.shape().length * 8 + 12)
                    .order(ByteOrder.LITTLE_ENDIAN);
                thdr.putInt(t.shape().length);
                for (long d : t.shape()) {
                    thdr.putLong(d);
                }
                thdr.putInt(0); // GGML_TYPE_F32
                thdr.putLong(offset);
                headerBos.write(thdr.array());

                byte[] data = t.data();
                payloadBos.write(data);
                int pad = (int) ((-data.length) & 31);
                if (pad > 0) {
                    payloadBos.write(new byte[pad]);
                }
                offset += data.length + pad;
            }

            byte[] headerBytes = headerBos.toByteArray();
            int headerPad = (-headerBytes.length) & 31;
            ByteArrayOutputStream full = new ByteArrayOutputStream(
                headerBytes.length + headerPad + payloadBos.size());
            full.write(headerBytes);
            if (headerPad > 0) {
                full.write(new byte[headerPad]);
            }
            payloadBos.writeTo(full);
            return full.toByteArray();
        }
    }
}
