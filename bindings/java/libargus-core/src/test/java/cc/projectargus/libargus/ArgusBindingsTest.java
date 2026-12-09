package cc.projectargus.libargus;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

import cc.projectargus.libargus.internal.ArgusBindings;
import cc.projectargus.libargus.internal.ArgusNativeResource;
import cc.projectargus.libargus.internal.TestNativeResource;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

public class ArgusBindingsTest {

    @Test
    public void testBackendLifecycle() {
        System.out.println("[Java Test] Starting FFM backend lifecycle validation...");

        // 1. Initialize backends
        boolean initStatus = ArgusBackend.init();
        assertTrue(initStatus, "Global backend initialization failed");

        // 2. Query counts and names
        int count = ArgusBackend.getCount();
        assertTrue(count > 0, "No backends detected by unmanaged registry");
        System.out.println("[Java Test] Detected " + count + " native backend(s):");

        List<String> backends = ArgusBackend.getAvailableBackends();
        assertEquals(count, backends.size());
        for (int i = 0; i < count; i++) {
            String name = backends.get(i);
            assertNotNull(name);
            System.out.println("  - Backend " + i + ": " + name);
        }

        // 3. Free backends
        ArgusBackend.free();
        System.out.println("[Java Test] FFM backend lifecycle successfully completed.");
    }

    @Test
    public void testMultimodalWrappers() {
        System.out.println("[Java Test] Starting FFM multimodal wrappers validation...");

        try (Arena arena = Arena.ofConfined()) {
            assertThrows(RuntimeException.class, () -> {
                ArgusMultimodalContext.init(arena, null, Paths.get("non-existent-mmproj.gguf"), 4, false);
            });

            assertThrows(NullPointerException.class, () -> {
                ArgusBitmap.fromRgb(10, 10, (MemorySegment) null);
            });
            assertThrows(NullPointerException.class, () -> {
                ArgusBitmap.fromRgb(10, 10, (byte[]) null);
            });

            assertThrows(NullPointerException.class, () -> {
                ArgusBitmap.fromPcm((MemorySegment) null, 0);
            });
            assertThrows(NullPointerException.class, () -> {
                ArgusBitmap.fromPcm((float[]) null, 0);
            });

            try (ArgusInputChunks chunks = ArgusInputChunks.init()) {
                assertNotNull(chunks.unsafeBorrowedHandle());
                assertFalse(chunks.unsafeBorrowedHandle().equals(Arena.ofConfined().allocate(0)));
            }
        }
        System.out.println("[Java Test] FFM multimodal wrappers successfully validated.");
    }

    @Test
    public void testModelLifecycleAndLeaseProtection() {
        System.out.println("[Java Test] Validating resource lifecycle and handle leasing...");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dummyPtr = arena.allocate(16);
            TestNativeResource res = new TestNativeResource(dummyPtr);
            assertFalse(res.isClosed());
            assertEquals(dummyPtr.address(), res.unsafeBorrowedHandle().address());

            // Acquire read lease via AutoCloseable lease()
            try (ArgusNativeResource.Lease lease = res.lease()) {
                assertEquals(dummyPtr.address(), lease.handle().address());
                assertFalse(res.isClosed());
            }

            // Test unsafeBorrowedHandle
            assertEquals(dummyPtr.address(), res.unsafeBorrowedHandle().address());

            res.close(); // closes resource cleanly
            assertTrue(res.isClosed());
            assertEquals(1, res.getReleaseCount());
            assertEquals(dummyPtr.address(), res.getReleasedHandle().address());
            assertThrows(IllegalStateException.class, res::unsafeBorrowedHandle);
            assertThrows(IllegalStateException.class, res::lease);

            // Idempotent double close must not throw and must not double-release
            res.close();
            assertTrue(res.isClosed());
            assertEquals(1, res.getReleaseCount());
        }
    }

    @Test
    public void testContextInitExceptionSafety() {
        System.out.println("[Java Test] Validating context init exception safety...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            java.nio.file.Path root = java.nio.file.Paths.get("").toAbsolutePath();
            while (root != null && !java.nio.file.Files.exists(root.resolve("tests/data/tiny.gguf"))) {
                root = root.getParent();
            }
            assertNotNull(root, "Could not locate project root containing tests/data/tiny.gguf");
            java.nio.file.Path modelPath = root.resolve("tests/data/tiny.gguf");

            ArgusModel model = ArgusModel.load(arena, modelPath, 0, false);
            assertFalse(model.isClosed());

            ArgusContextConfig invalidConfig = new ArgusContextConfig.Builder()
                .contextLength(-100)
                .build();

            assertThrows(RuntimeException.class, () -> {
                ArgusContext.init(arena, model, invalidConfig);
            });

            // The exception handler must leave the model valid and open
            assertFalse(model.isClosed());
            model.close();
            assertTrue(model.isClosed());
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testReusableVideoItemLoop() {
        System.out.println("[Java Test] Validating reusable ArgusVideoItem loop...");
        boolean initStatus = ArgusBackend.init();
        assertTrue(initStatus);

        try (Arena arena = Arena.ofConfined()) {
            try (ArgusVideoItem item = new ArgusVideoItem()) {
                assertNull(item.bitmap());
                assertNull(item.text());

                // Update item with timestamp text only (no bitmap)
                item.update(MemorySegment.NULL, "[00m10s]");
                assertNull(item.bitmap());
                assertEquals("[00m10s]", item.text());

                // Create a real native bitmap using ArgusBitmap.fromRgb
                MemorySegment rgbData = arena.allocate(3); // 1 pixel
                ArgusBitmap realBitmap1 = ArgusBitmap.fromRgb(1, 1, rgbData);
                MemorySegment handle1 = realBitmap1.unsafeBorrowedHandle();

                // Pass the handle to item. Note that realBitmap1 must NOT be closed manually,
                // because item will take ownership of this handle and close it when updated/closed.
                item.update(handle1, null);
                assertNotNull(item.bitmap());
                assertEquals(handle1, item.bitmap().unsafeBorrowedHandle());
                assertNull(item.text());

                // Create another native bitmap
                ArgusBitmap realBitmap2 = ArgusBitmap.fromRgb(1, 1, rgbData);
                MemorySegment handle2 = realBitmap2.unsafeBorrowedHandle();

                // Updating item with handle2 will automatically close/free handle1!
                item.update(handle2, "frame 2");
                assertNotNull(item.bitmap());
                assertEquals(handle2, item.bitmap().unsafeBorrowedHandle());
                assertEquals("frame 2", item.text());
            } // item.close() will automatically close/free handle2!
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testContextConfigBuilder() {
        System.out.println("[Java Test] Validating ArgusContextConfig.Builder...");
        
        // Verify Panama struct layout byteSize matches C sizeof(argus_context_params_t) exactly (40 bytes)
        assertEquals(40L, cc.projectargus.libargus.internal.ArgusLayouts.CONTEXT_PARAMS.byteSize());
        assertEquals(32L, cc.projectargus.libargus.internal.ArgusLayouts.CONTEXT_PARAMS.byteOffset(java.lang.foreign.MemoryLayout.PathElement.groupElement("n_seq_max")));
        assertEquals(38L, cc.projectargus.libargus.internal.ArgusLayouts.CONTEXT_PARAMS.byteOffset(java.lang.foreign.MemoryLayout.PathElement.groupElement("kv_unified")));

        // Test default constructor
        ArgusContextConfig.Builder builder1 = new ArgusContextConfig.Builder();
        ArgusContextConfig config1 = builder1.build();
        assertNull(config1.draftModel());
        assertEquals(2048, config1.contextLength());
        assertEquals(ArgusContextConfig.KV_TYPE_F16, config1.typeK());
        assertEquals(ArgusContextConfig.KV_TYPE_F16, config1.typeV());
        assertEquals(0, config1.uBatch());
        assertEquals(0, config1.seqMax());
        assertFalse(config1.enableDraftMtp());
        assertFalse(config1.embeddings());
        assertTrue(config1.kvUnified());
        
        // Test custom constructor and fluent setters
        ArgusContextConfig.Builder builder2 = new ArgusContextConfig.Builder(1024)
            .cpuThreads(4)
            .typeK(ArgusContextConfig.KV_TYPE_Q4_0)
            .typeV(ArgusContextConfig.KV_TYPE_Q8_0)
            .specDraftNMax(5)
            .uBatch(1024)
            .seqMax(2)
            .enableDraftMtp(true)
            .embeddings(true)
            .kvUnified(false);
            
        ArgusContextConfig config2 = builder2.build();
        assertEquals(1024, config2.contextLength());
        assertEquals(4, config2.cpuThreads());
        assertEquals(ArgusContextConfig.KV_TYPE_Q4_0, config2.typeK());
        assertEquals(ArgusContextConfig.KV_TYPE_Q8_0, config2.typeV());
        assertEquals(5, config2.specDraftNMax());
        assertEquals(1024, config2.uBatch());
        assertEquals(2, config2.seqMax());
        assertTrue(config2.enableDraftMtp());
        assertTrue(config2.embeddings());
        assertFalse(config2.kvUnified());

        ArgusContextConfig configClone = new ArgusContextConfig.Builder(1024)
            .seqMax(2)
            .cloneSlots(3)
            .build();
        assertEquals(5, configClone.seqMax());
        assertEquals(3, configClone.cloneSlots());

        ArgusContextConfig configDefaultClone = new ArgusContextConfig.Builder(1024)
            .cloneSlots(2)
            .build();
        assertEquals(3, configDefaultClone.seqMax());
        assertEquals(2, configDefaultClone.cloneSlots());

        assertThrows(IllegalArgumentException.class, () -> new ArgusContextConfig.Builder().cloneSlots(-1));
    }

    @Test
    public void testModelVocabAndMetadataNullChecks() {
        System.out.println("[Java Test] Validating vocab and metadata null/error pathways on dummy model...");
        ArgusBackend.init();
        try {
            ArgusModel dummyModel = new ArgusModel(MemorySegment.NULL);
            assertEquals(-1, dummyModel.vocabBos());
            assertEquals(-1, dummyModel.vocabEos());
            assertEquals(-1, dummyModel.vocabEot());
            assertEquals(-1, dummyModel.vocabPad());
            assertEquals(-1, dummyModel.vocabNTokens());
            assertFalse(dummyModel.vocabIsEog(0));
            
            assertEquals(-1, dummyModel.nEmbd());
            assertEquals(-1, dummyModel.nCtxTrain());
            assertEquals(-1, dummyModel.nLayer());
            assertEquals(-1, dummyModel.nHead());
            assertEquals(-1, dummyModel.nHeadKv());
            assertEquals(0L, dummyModel.nParams());
            assertFalse(dummyModel.hasEncoder());
            
            assertNull(dummyModel.getMetadataValue("some_key"));
            assertTrue(dummyModel.getMetadataMap().isEmpty());
            
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment keySeg = arena.allocateFrom("some_key");
                MemorySegment valSeg = arena.allocate(10);
                int res = dummyModel.getMetadataValue(keySeg, valSeg, 10);
                assertEquals(-1, res);
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testSampleTokenWithBiasNullChecks() {
        System.out.println("[Java Test] Validating sampleTokenWithBias null/error pathways...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dummyBiases = arena.allocate(cc.projectargus.libargus.internal.ArgusLayouts.LOGIT_BIAS, 3);
            int token = (int) ArgusBindings.argus_sample_token_with_bias.invokeExact(
                MemorySegment.NULL, 0, 0.0f, 0.0f, dummyBiases, 3
            );
            assertEquals(-1, token);
        } catch (Throwable t) {
            fail("Exception thrown in native downcall: " + t.getMessage());
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testStructLayoutSizes() {
        System.out.println("[Java Test] Validating FFM struct layout byte sizes against 64-bit alignment...");
        assertEquals(56L, cc.projectargus.libargus.internal.ArgusLayouts.SAMPLER_PARAMS.byteSize(), "SAMPLER_PARAMS layout must be exactly 56 bytes");
        assertEquals(40L, cc.projectargus.libargus.internal.ArgusLayouts.CONTEXT_PARAMS.byteSize(), "CONTEXT_PARAMS layout must be exactly 40 bytes");
        assertEquals(16L, cc.projectargus.libargus.internal.ArgusLayouts.AUDIO_PARAMS.byteSize(), "AUDIO_PARAMS layout must be exactly 16 bytes");
        assertEquals(32L, cc.projectargus.libargus.internal.ArgusLayouts.TOKEN_BATCH.byteSize(), "TOKEN_BATCH layout must be exactly 32 bytes");
        assertEquals(16L, cc.projectargus.libargus.internal.ArgusLayouts.MULTIMODAL_PARAMS.byteSize(), "MULTIMODAL_PARAMS layout must be exactly 16 bytes");
        assertEquals(8L, cc.projectargus.libargus.internal.ArgusLayouts.LOGIT_BIAS.byteSize(), "LOGIT_BIAS layout must be exactly 8 bytes");
    }

    @Test
    public void testCustomNativeDirExtraction() {
        System.out.println("[Java Test] Validating custom native dir property...");
        assertNotNull(ArgusBindings.EXTRACTED_DIR);
        System.out.println("[Java Test] EXTRACTED_DIR was resolved to: " + ArgusBindings.EXTRACTED_DIR);
    }

    @Test
    public void testLibraryVersionAssertion() {
        System.out.println("[Java Test] Validating compiled native library version...");
        assertEquals(ArgusBindings.VERSION, ArgusBackend.getBuildInfo().get("version"));
        try {
            MemorySegment verPtr = (MemorySegment) ArgusBindings.argus_version.invokeExact();
            assertNotNull(verPtr);
            assertFalse(verPtr.equals(MemorySegment.NULL));
            String nativeVer = verPtr.reinterpret(Long.MAX_VALUE).getString(0);
            assertEquals(ArgusBindings.VERSION, nativeVer);
            assertEquals(ArgusBindings.VERSION, nativeVer);
            System.out.println("[Java Test] Java static version matches native compiled version: " + nativeVer);
        } catch (Throwable t) {
            fail("Failed to verify native version: " + t.getMessage());
        }
    }

    @Test
    public void testQuantizationTypeIntrospection() {
        System.out.println("[Java Test] Validating GGML quantization type introspection via Java Panama...");
        ArgusBackend.init();
        try {
            assertEquals(2L, ArgusModel.quantTypeSize(ArgusContextConfig.KV_TYPE_F16));
            assertEquals(1, ArgusModel.quantBlockSize(ArgusContextConfig.KV_TYPE_F16));

            assertTrue(ArgusModel.quantTypeSize(ArgusContextConfig.KV_TYPE_Q8_0) > 0);
            assertTrue(ArgusModel.quantBlockSize(ArgusContextConfig.KV_TYPE_Q8_0) > 0);

            assertTrue(ArgusModel.quantTypeSize(ArgusContextConfig.KV_TYPE_Q4_0) > 0);
            assertTrue(ArgusModel.quantBlockSize(ArgusContextConfig.KV_TYPE_Q4_0) > 0);

            assertEquals(0L, ArgusModel.quantTypeSize(-1));
            assertEquals(0, ArgusModel.quantBlockSize(-1));
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testModelMemoryCalculationNullSafety() {
        System.out.println("[Java Test] Validating Model memory calculation null handling downcalls...");
        ArgusBackend.init();
        try {
            long size = (long) ArgusBindings.argus_model_size.invokeExact(MemorySegment.NULL);
            assertEquals(0L, size);

            long kvBytes = (long) ArgusBindings.argus_model_kv_bytes_per_token.invokeExact(
                MemorySegment.NULL, ArgusContextConfig.KV_TYPE_F16, ArgusContextConfig.KV_TYPE_F16
            );
            assertEquals(-1L, kvBytes);

            long estVram = (long) ArgusBindings.argus_model_estimate_vram_bytes.invokeExact(
                MemorySegment.NULL, 4096, ArgusContextConfig.KV_TYPE_Q4_0, ArgusContextConfig.KV_TYPE_Q4_0
            );
            assertEquals(-1L, estVram);
        } catch (Throwable t) {
            fail("Exception thrown in model memory calculation downcalls: " + t.getMessage());
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testThreadControlNullChecks() {
        System.out.println("[Java Test] Validating thread control null/error downcalls...");
        ArgusBackend.init();
        try {
            ArgusBindings.argus_set_n_threads.invokeExact(MemorySegment.NULL, 4, 4);
            int nThreads = (int) ArgusBindings.argus_get_n_threads.invokeExact(MemorySegment.NULL);
            assertEquals(-1, nThreads);

            int nThreadsBatch = (int) ArgusBindings.argus_get_n_threads_batch.invokeExact(MemorySegment.NULL);
            assertEquals(-1, nThreadsBatch);

            ArgusBindings.argus_audio_set_n_threads.invokeExact(MemorySegment.NULL, 4);
            int audioThreads = (int) ArgusBindings.argus_audio_get_n_threads.invokeExact(MemorySegment.NULL);
            assertEquals(-1, audioThreads);
        } catch (Throwable t) {
            fail("Exception thrown in thread control downcalls: " + t.getMessage());
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testMRoPEAndKVCachePositionNullSafety() {
        System.out.println("[Java Test] Validating M-RoPE shape queries and KV cache position downcalls on null segments...");
        ArgusBackend.init();
        try {
            int nPos = (int) ArgusBindings.argus_model_n_pos_per_embd.invokeExact(MemorySegment.NULL);
            assertEquals(-1, nPos);

            boolean isMRoPE = (boolean) ArgusBindings.argus_model_is_mrope.invokeExact(MemorySegment.NULL);
            assertFalse(isMRoPE);

            boolean isRecurrent = (boolean) ArgusBindings.argus_model_is_recurrent.invokeExact(MemorySegment.NULL);
            assertFalse(isRecurrent);

            boolean isHybrid = (boolean) ArgusBindings.argus_model_is_hybrid.invokeExact(MemorySegment.NULL);
            assertFalse(isHybrid);

            boolean isDiffusion = (boolean) ArgusBindings.argus_model_is_diffusion.invokeExact(MemorySegment.NULL);
            assertFalse(isDiffusion);

            int posMax = (int) ArgusBindings.argus_kv_cache_seq_pos_max.invokeExact(MemorySegment.NULL, 0);
            assertEquals(-1, posMax);

            int posMin = (int) ArgusBindings.argus_kv_cache_seq_pos_min.invokeExact(MemorySegment.NULL, 0);
            assertEquals(-1, posMin);

            int seqMax = (int) ArgusBindings.argus_context_get_seq_max.invokeExact(MemorySegment.NULL);
            assertEquals(-1, seqMax);

            boolean canShift = (boolean) ArgusBindings.argus_kv_cache_can_shift.invokeExact(MemorySegment.NULL);
            assertFalse(canShift);

            boolean clearRes = (boolean) ArgusBindings.argus_kv_cache_clear_slot.invokeExact(MemorySegment.NULL, 0, 0, -1);
            assertFalse(clearRes);

            boolean cpRes = (boolean) ArgusBindings.argus_kv_cache_seq_cp.invokeExact(MemorySegment.NULL, 0, 1, 0, -1);
            assertFalse(cpRes);
        } catch (Throwable t) {
            fail("Exception thrown in M-RoPE/KV cache position downcalls: " + t.getMessage());
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testSamplerParamsLayoutAndConfig() {
        System.out.println("[Java Test] Validating SamplerParams struct layout and ArgusSamplerConfig...");
        assertEquals(56L, cc.projectargus.libargus.internal.ArgusLayouts.SAMPLER_PARAMS.byteSize());

        ArgusSamplerConfig defaultCfg = ArgusSamplerConfig.createDefault();
        assertEquals(0.7f, defaultCfg.temperature());
        assertEquals(1.1f, defaultCfg.repeatPenalty());
        assertEquals(64, defaultCfg.repeatLastN());
        assertEquals(0.90f, defaultCfg.topP());
        assertEquals(0.05f, defaultCfg.minP());
        assertEquals(40, defaultCfg.topK());
        assertEquals(0.0f, defaultCfg.dryMultiplier());
        assertEquals(-1L, defaultCfg.seed());

        ArgusSamplerConfig customCfg = new ArgusSamplerConfig.Builder()
            .temperature(0.5f)
            .repeatPenalty(1.2f)
            .repeatLastN(32)
            .frequencyPenalty(0.1f)
            .presencePenalty(0.2f)
            .topP(0.85f)
            .minP(0.10f)
            .topK(20)
            .seed(987654321)
            .dry(0.5f, 1.8f, 3, 100)
            .build();

        assertEquals(0.5f, customCfg.temperature());
        assertEquals(1.2f, customCfg.repeatPenalty());
        assertEquals(32, customCfg.repeatLastN());
        assertEquals(0.1f, customCfg.frequencyPenalty());
        assertEquals(0.2f, customCfg.presencePenalty());
        assertEquals(0.85f, customCfg.topP());
        assertEquals(0.10f, customCfg.minP());
        assertEquals(20, customCfg.topK());
        assertEquals(987654321, customCfg.seed());
        assertEquals(0.5f, customCfg.dryMultiplier());
        assertEquals(1.8f, customCfg.dryBase());
        assertEquals(3, customCfg.dryAllowedLength());
        assertEquals(100, customCfg.dryPenaltyLastN());

        ArgusSamplerConfig greedyCfg = ArgusSamplerConfig.greedy();
        assertEquals(0.0f, greedyCfg.temperature());
    }

    @Test
    public void testFangedEndToEndExecutionWithTinyModel() {
        System.out.println("[Java Test] Starting fanged end-to-end model execution verification in Java FFM...");
        java.nio.file.Path root = java.nio.file.Paths.get("").toAbsolutePath();
        while (root != null && !java.nio.file.Files.exists(root.resolve("tests/data/tiny.gguf"))) {
            root = root.getParent();
        }
        assertNotNull(root, "Could not locate project root containing tests/data/tiny.gguf");
        java.nio.file.Path modelPath = root.resolve("tests/data/tiny.gguf");
        assertTrue(java.nio.file.Files.exists(modelPath), "tests/data/tiny.gguf missing at " + modelPath);

        boolean initStatus = ArgusBackend.init();
        assertTrue(initStatus);

        try (Arena arena = Arena.ofConfined();
             ArgusModel model = ArgusModel.load(arena, modelPath, 0, false);
             ArgusModel draftModel = ArgusModel.load(arena, modelPath, 0, false)) {

            // 1. Assert model metadata and shape introspection
            assertEquals(1, model.vocabBos());
            assertEquals(2, model.vocabEos());
            assertEquals(3, model.vocabPad());
            assertEquals(64, model.vocabNTokens());
            assertEquals(32, model.nEmbd());
            assertEquals(512, model.nCtxTrain());
            assertEquals(1, model.nLayer());
            assertEquals(2, model.nHead());
            assertEquals(2, model.nHeadKv());

            // 2. Initialize context with speculative draft model
            ArgusContextConfig config = new ArgusContextConfig.Builder(256)
                .draftModel(draftModel)
                .cpuThreads(2)
                .specDraftNMax(4)
                .seqMax(2)
                .kvUnified(true)
                .build();

            try (ArgusContext context = ArgusContext.init(arena, model, config)) {
                assertTrue(context.hasDraftContext(), "Speculative draft context should be active");

                // 3. Batch decode initial prompt
                int[] promptTokens = new int[] { 1, 4, 5, 6, 7 }; // 5 tokens (BOS, a, b, c, d)
                MemorySegment promptSeg = arena.allocate(ValueLayout.JAVA_INT, promptTokens.length);
                for (int i = 0; i < promptTokens.length; i++) {
                    promptSeg.setAtIndex(ValueLayout.JAVA_INT, i, promptTokens[i]);
                }

                int decRes1 = context.decodeBatch(promptSeg, promptTokens.length, 0, 0, true);
                assertEquals(0, decRes1);
                assertEquals(4, context.getSeqPosMax(0));
                System.out.println("  - Java batch decoded. Initial seq_pos_max: " + context.getSeqPosMax(0));

                // 4. Automagic rollback verification
                int[] branchTokens = new int[] { 8, 9 }; // e, f starting at pos 2
                MemorySegment branchSeg = arena.allocate(ValueLayout.JAVA_INT, branchTokens.length);
                for (int i = 0; i < branchTokens.length; i++) {
                    branchSeg.setAtIndex(ValueLayout.JAVA_INT, i, branchTokens[i]);
                }

                int decRes2 = context.decodeBatch(branchSeg, branchTokens.length, 2, 0, true);
                assertEquals(0, decRes2);
                assertEquals(3, context.getSeqPosMax(0));
                System.out.println("  - Java prefix rollback verified in lockstep. New seq_pos_max: " + context.getSeqPosMax(0));

                // 5. Extended sampling verification (Deterministic Seeding)
                ArgusSamplerConfig sampleCfg = new ArgusSamplerConfig.Builder()
                    .temperature(0.7f)
                    .seed(42)
                    .build();
                int sampledToken = context.sampleToken(0, sampleCfg);
                assertTrue(sampledToken >= 0 && sampledToken < 64);
                System.out.println("  - Java extended sampler produced token: " + sampledToken);

                // Verify logits consumption: immediate subsequent sample without decode returns -2
                int reSample = context.sampleToken(0, sampleCfg);
                assertEquals(-2, reSample);
                System.out.println("  - Java logits consumption verified (returned -2 on repeated sample).");

                // 6. Multi-Sequence Logits Isolation Verification
                int[] s0Toks = new int[] { 1, 10 };
                MemorySegment s0Seg = arena.allocate(ValueLayout.JAVA_INT, s0Toks.length);
                for (int i = 0; i < s0Toks.length; i++) s0Seg.setAtIndex(ValueLayout.JAVA_INT, i, s0Toks[i]);
                assertEquals(0, context.decodeBatch(s0Seg, s0Toks.length, 0, 0, true));

                int[] s1Toks = new int[] { 1, 20 };
                MemorySegment s1Seg = arena.allocate(ValueLayout.JAVA_INT, s1Toks.length);
                for (int i = 0; i < s1Toks.length; i++) s1Seg.setAtIndex(ValueLayout.JAVA_INT, i, s1Toks[i]);
                assertEquals(0, context.decodeBatch(s1Seg, s1Toks.length, 0, 1, true));

                // Sampling seq 0 must return -2 because seq 1 was decoded last
                assertEquals(-2, context.sampleToken(0, sampleCfg));
                System.out.println("  - Java cross-sequence logits contamination prevented (-2 returned for seq 0).");

                // Sampling seq 1 succeeds
                int s1Token = context.sampleToken(1, sampleCfg);
                assertTrue(s1Token >= 0 && s1Token < 64);
                System.out.println("  - Java seq 1 sampled successfully: " + s1Token);

                // 7. Stale Logits Invalidation on Partial KV Cache Mutation
                assertEquals(0, context.decodeBatch(s0Seg, s0Toks.length, 0, 0, true));
                context.clearCacheSlot(0, 1, -1);
                int invalidatedSample = context.sampleToken(0, sampleCfg);
                assertEquals(-2, invalidatedSample, "Partial KV mutation must invalidate pending logits (-2)");
                System.out.println("  - Java stale logits invalidation verified upon KV cache mutation.");

                // 8. Logit steering bias verification
                int[] steerToks = new int[] { 1, 4 };
                MemorySegment steerSeg = arena.allocate(ValueLayout.JAVA_INT, steerToks.length);
                for (int i = 0; i < steerToks.length; i++) steerSeg.setAtIndex(ValueLayout.JAVA_INT, i, steerToks[i]);
                assertEquals(0, context.decodeBatch(steerSeg, steerToks.length, 0, 0, true));

                MemorySegment biasSeg1 = arena.allocate(cc.projectargus.libargus.internal.ArgusLayouts.LOGIT_BIAS, 1);
                biasSeg1.setAtIndex(ValueLayout.JAVA_INT, 0, 10);
                biasSeg1.setAtIndex(ValueLayout.JAVA_FLOAT, 1, 1000.0f);

                int biasedToken1 = context.sampleTokenWithBias(0, sampleCfg, biasSeg1, 1);
                assertEquals(10, biasedToken1);
                System.out.println("  - Java logit bias steering produced forced token: " + biasedToken1);

                assertEquals(0, context.decodeBatch(steerSeg, steerToks.length, 0, 0, true));
                MemorySegment biasSeg2 = arena.allocate(cc.projectargus.libargus.internal.ArgusLayouts.LOGIT_BIAS, 1);
                biasSeg2.setAtIndex(ValueLayout.JAVA_INT, 0, 15);
                biasSeg2.setAtIndex(ValueLayout.JAVA_FLOAT, 1, 1000.0f);

                int biasedToken2 = context.sampleTokenWithBias(0, sampleCfg, biasSeg2, 1);
                assertEquals(15, biasedToken2);
                System.out.println("  - Java logit bias steering dynamically updated to token: " + biasedToken2);

                // 9. Stochastic Distribution Sampling & Entropy Divergence
                java.util.Set<Integer> distinctToks = new java.util.HashSet<>();
                for (int seed = 1; seed <= 10; seed++) {
                    assertEquals(0, context.decodeBatch(steerSeg, steerToks.length, 0, 0, true));
                    ArgusSamplerConfig distCfg = new ArgusSamplerConfig.Builder()
                        .temperature(1.5f)
                        .topK(50)
                        .topP(1.0f)
                        .seed(seed)
                        .build();
                    int t = context.sampleToken(0, distCfg);
                    assertTrue(t >= 0);
                    distinctToks.add(t);
                }
                assertTrue(distinctToks.size() >= 2, "High-temperature distribution sampling across seeds must produce divergent tokens");
                System.out.println("  - Java stochastic distribution entropy verified: " + distinctToks.size() + " distinct tokens.");

                // 10. Deterministic Seeding vs Entropy Verification
                java.util.List<Integer> run1 = new java.util.ArrayList<>();
                java.util.List<Integer> run2 = new java.util.ArrayList<>();
                ArgusSamplerConfig seedCfg = new ArgusSamplerConfig.Builder()
                    .temperature(0.8f)
                    .topK(10)
                    .seed(777)
                    .build();

                // Run 1
                context.clearCacheSlot(0, 0, -1);
                context.resetSampler(0);
                assertEquals(0, context.getSamplerHistoryCount(0));
                assertFalse(context.hasSamplerPending(0));

                int[] seedPrompt = new int[] { 1, 4, 5 };
                MemorySegment spSeg = arena.allocate(ValueLayout.JAVA_INT, seedPrompt.length);
                for (int i = 0; i < seedPrompt.length; i++) spSeg.setAtIndex(ValueLayout.JAVA_INT, i, seedPrompt[i]);
                assertEquals(0, context.decodeBatch(spSeg, seedPrompt.length, 0, 0, true));

                for (int i = 0; i < 4; i++) {
                    assertFalse(context.hasSamplerPending(0));
                    assertEquals(i, context.getSamplerHistoryCount(0));

                    int t = context.sampleToken(0, seedCfg);
                    assertTrue(t >= 0);
                    assertTrue(context.hasSamplerPending(0));
                    assertEquals(i, context.getSamplerHistoryCount(0));

                    run1.add(t);
                    MemorySegment nextSeg = arena.allocate(ValueLayout.JAVA_INT, 1);
                    nextSeg.setAtIndex(ValueLayout.JAVA_INT, 0, t);
                    assertEquals(0, context.decodeBatch(nextSeg, 1, 3 + i, 0, true));

                    assertFalse(context.hasSamplerPending(0));
                    assertEquals(i + 1, context.getSamplerHistoryCount(0));
                }
                assertEquals(4, context.getSamplerHistoryCount(0));

                // Run 2 (same seed 777)
                context.clearCacheSlot(0, 0, -1);
                context.resetSampler(0);
                assertEquals(0, context.decodeBatch(spSeg, seedPrompt.length, 0, 0, true));

                for (int i = 0; i < 4; i++) {
                    int t = context.sampleToken(0, seedCfg);
                    assertTrue(t >= 0);
                    run2.add(t);
                    MemorySegment nextSeg = arena.allocate(ValueLayout.JAVA_INT, 1);
                    nextSeg.setAtIndex(ValueLayout.JAVA_INT, 0, t);
                    assertEquals(0, context.decodeBatch(nextSeg, 1, 3 + i, 0, true));
                }

                assertEquals(run1, run2, "Seed 777 should produce deterministic token stream across runs");
                System.out.println("  - Java seed reproducibility & monotonic history growth verified: " + run1);

                // 11. Mismatched Pending Sample Rejection
                context.clearCacheSlot(0, 0, -1);
                context.resetSampler(0);
                assertEquals(0, context.decodeBatch(spSeg, seedPrompt.length, 0, 0, true));
                int sampT = context.sampleToken(0, seedCfg);
                assertTrue(sampT >= 0);
                assertTrue(context.hasSamplerPending(0));
                assertEquals(0, context.getSamplerHistoryCount(0));

                int mismatchT = (sampT + 1) % 64;
                MemorySegment mmSeg = arena.allocate(ValueLayout.JAVA_INT, 1);
                mmSeg.setAtIndex(ValueLayout.JAVA_INT, 0, mismatchT);
                assertEquals(0, context.decodeBatch(mmSeg, 1, 3, 0, true));
                assertFalse(context.hasSamplerPending(0));
                assertEquals(1, context.getSamplerHistoryCount(0));
                System.out.println("  - Java mismatched pending sample reconciliation verified.");

                // 12. Decoupled Priming Persistence Across KV Rollback
                context.clearCacheSlot(0, 0, -1);
                context.resetSampler(0);
                int[] primedToks = new int[] { 10, 11, 12, 13, 14, 15 };
                MemorySegment primedSeg = arena.allocate(ValueLayout.JAVA_INT, primedToks.length);
                for (int i = 0; i < primedToks.length; i++) primedSeg.setAtIndex(ValueLayout.JAVA_INT, i, primedToks[i]);
                assertEquals(0, context.primeSampler(0, primedSeg, primedToks.length));
                assertEquals(6, context.getSamplerHistoryCount(0));

                int[] promptD = new int[] { 1, 4, 5, 6 };
                MemorySegment pDSeg = arena.allocate(ValueLayout.JAVA_INT, promptD.length);
                for (int i = 0; i < promptD.length; i++) pDSeg.setAtIndex(ValueLayout.JAVA_INT, i, promptD[i]);
                assertEquals(0, context.decodeBatch(pDSeg, promptD.length, 0, 0, true));
                assertEquals(6, context.getSamplerHistoryCount(0));

                int sTok1 = context.sampleToken(0, sampleCfg);
                assertTrue(sTok1 >= 0);
                assertTrue(context.hasSamplerPending(0));
                MemorySegment c1Seg = arena.allocate(ValueLayout.JAVA_INT, 1);
                c1Seg.setAtIndex(ValueLayout.JAVA_INT, 0, sTok1);
                assertEquals(0, context.decodeBatch(c1Seg, 1, 4, 0, true));
                assertFalse(context.hasSamplerPending(0));
                assertEquals(7, context.getSamplerHistoryCount(0));

                int sTok2 = context.sampleToken(0, sampleCfg);
                assertTrue(sTok2 >= 0);
                assertTrue(context.hasSamplerPending(0));
                MemorySegment c2Seg = arena.allocate(ValueLayout.JAVA_INT, 1);
                c2Seg.setAtIndex(ValueLayout.JAVA_INT, 0, sTok2);
                assertEquals(0, context.decodeBatch(c2Seg, 1, 5, 0, true));
                assertFalse(context.hasSamplerPending(0));
                assertEquals(8, context.getSamplerHistoryCount(0));

                int[] branchD = new int[] { 20, 21 };
                MemorySegment brSeg = arena.allocate(ValueLayout.JAVA_INT, branchD.length);
                for (int i = 0; i < branchD.length; i++) brSeg.setAtIndex(ValueLayout.JAVA_INT, i, branchD[i]);
                assertEquals(0, context.decodeBatch(brSeg, branchD.length, 2, 0, true));
                assertEquals(8, context.getSamplerHistoryCount(0));
                System.out.println("  - Java coordinate-decoupled rollback verified (primed tokens preserved across KV rollback).");

                // 13. Sampler Priming & Lifecycle
                int[] primeToks = new int[] { 12, 13, 14 };
                MemorySegment primeSeg = arena.allocate(ValueLayout.JAVA_INT, primeToks.length);
                for (int i = 0; i < primeToks.length; i++) primeSeg.setAtIndex(ValueLayout.JAVA_INT, i, primeToks[i]);
                assertEquals(0, context.primeSampler(0, primeSeg, 3));
                assertEquals(11, context.getSamplerHistoryCount(0));
                context.truncateSampler(0, 1);
                assertEquals(1, context.getSamplerHistoryCount(0));
                context.resetSampler(0);
                assertEquals(0, context.getSamplerHistoryCount(0));
                System.out.println("  - Java sampler lifecycle (prime, truncate, reset) verified.");

                // 14. Transactional Cancellation & Retry Invariant
                context.clearCacheSlot(0, 0, -1);
                context.resetSampler(0);
                int[] abortBatch = new int[] { 1, 2, 3 };
                MemorySegment abortSeg = arena.allocate(ValueLayout.JAVA_INT, abortBatch.length);
                for (int i = 0; i < abortBatch.length; i++) abortSeg.setAtIndex(ValueLayout.JAVA_INT, i, abortBatch[i]);
                try (ArgusAbortFlag abortFlag = new ArgusAbortFlag()) {
                    abortFlag.abort();
                    int abortRet = context.decodeBatch(abortSeg, abortBatch.length, 0, 0, true, abortFlag);
                    assertEquals(-2, abortRet, "Pre-aborted decode should return -2");
                    assertEquals(0, context.getSamplerHistoryCount(0), "No tokens should be committed to history on abort");
                    assertFalse(context.hasSamplerPending(0), "No pending sample should exist on aborted decode");

                    // Retry with cleared abort flag should succeed cleanly
                    abortFlag.reset();
                    int retryRet = context.decodeBatch(abortSeg, abortBatch.length, 0, 0, true, abortFlag);
                    assertEquals(0, retryRet, "Retry after clearing abort flag must succeed");
                }
                System.out.println("  - Java transactional decode cancellation & retry invariant verified.");

                // 15. Ghost Token Elimination & Canonical Discard
                int sampledTok = context.sampleToken(0, sampleCfg);
                assertTrue(sampledTok >= 0);
                assertTrue(context.hasSamplerPending(0));
                assertEquals(0, context.getSamplerHistoryCount(0));

                assertTrue(context.discardPendingSample(0), "discardPendingSample should return true when pending sample exists");
                assertFalse(context.hasSamplerPending(0), "Pending sample must be cleared after discard");
                assertEquals(0, context.getSamplerHistoryCount(0), "Discarded token must not be added to history");
                assertFalse(context.discardPendingSample(0), "Subsequent discard must return false");

                // Sampling without decoding must fail with -2
                assertEquals(-2, context.sampleToken(0, sampleCfg), "Sampling without new logits must return -2");
                System.out.println("  - Java ghost token elimination & canonical discard verified.");
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testBackendFeaturesBitmask() {
        System.out.println("[Java Test] Validating build features bitmask and backend status...");
        ArgusBackend.init();
        try {
            assertTrue(ArgusBackend.isInitialized(), "Backend must report initialized");
            long features = ArgusBackend.getBuildFeatures();
            assertTrue(features != 0, "Build features bitmask must be non-zero");
            assertTrue(ArgusBackend.hasFeature(ArgusBackend.FEATURE_CPU_ACCEL), 
                "CPU acceleration must be enabled in standard build");
            System.out.println("  - Detected build features bitmask: 0x" + Long.toHexString(features));
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testSpatialBoundsValidation() {
        System.out.println("[Java Test] Validating spatial bounds enforcement via ArgusValidation...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            java.nio.file.Path root = java.nio.file.Paths.get("").toAbsolutePath();
            while (root != null && !java.nio.file.Files.exists(root.resolve("tests/data/tiny.gguf"))) {
                root = root.getParent();
            }
            assertNotNull(root);
            java.nio.file.Path modelPath = root.resolve("tests/data/tiny.gguf");
            ArgusModel model = ArgusModel.load(arena, modelPath, 0, false);
            ArgusContextConfig config = ArgusContextConfig.createDefault(512);

            try (ArgusContext context = ArgusContext.init(model, config)) {
                // 1. decodeBatch: token buffer smaller than nTokens * sizeof(int)
                MemorySegment tooSmallTokens = arena.allocate(ValueLayout.JAVA_INT, 2); // 8 bytes
                assertThrows(IllegalArgumentException.class, () -> {
                    context.decodeBatch(tooSmallTokens, 10, 0, 0, false); // requires 40 bytes
                }, "Passing undersized token buffer must throw IllegalArgumentException");

                // 2. decodeBatch: negative position or seqId
                assertThrows(IllegalArgumentException.class, () -> {
                    context.decodeBatch(tooSmallTokens, 2, -1, 0, false);
                }, "Negative startPos must throw IllegalArgumentException");

                // 3. getEmbeddings: output buffer too small for requested floats
                MemorySegment tooSmallEmbeddings = arena.allocate(ValueLayout.JAVA_FLOAT, 5); // 20 bytes
                assertThrows(IllegalArgumentException.class, () -> {
                    context.getEmbeddings(0, tooSmallEmbeddings, 100); // requires 400 bytes
                }, "Undersized embeddings buffer must throw IllegalArgumentException");

                // 4. sampleTokenWithBias: negative biasCount
                MemorySegment dummyBias = arena.allocate(16);
                assertThrows(IllegalArgumentException.class, () -> {
                    context.sampleTokenWithBias(0, 0.7f, 1.1f, dummyBias, -5);
                }, "Negative biasCount must throw IllegalArgumentException");

                // 5. sampleTokenWithBias: biasSegment smaller than biasCount * sizeof(argus_logit_bias_t)
                assertThrows(IllegalArgumentException.class, () -> {
                    context.sampleTokenWithBias(0, 0.7f, 1.1f, dummyBias, 10); // requires 80 bytes
                }, "Undersized bias buffer must throw IllegalArgumentException");

                // 6. primeSampler: tokensSeg smaller than nTokens * sizeof(int)
                assertThrows(IllegalArgumentException.class, () -> {
                    context.primeSampler(0, tooSmallTokens, 20); // requires 80 bytes
                }, "Undersized prime sampler buffer must throw IllegalArgumentException");
            } finally {
                model.close();
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testIdempotentAutoCloseableLifecycle() {
        System.out.println("[Java Test] Validating idempotent AutoCloseable double-close across all wrappers...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            java.nio.file.Path root = java.nio.file.Paths.get("").toAbsolutePath();
            while (root != null && !java.nio.file.Files.exists(root.resolve("tests/data/tiny.gguf"))) {
                root = root.getParent();
            }
            assertNotNull(root);
            java.nio.file.Path modelPath = root.resolve("tests/data/tiny.gguf");

            // 1. ArgusAbortFlag idempotence
            ArgusAbortFlag abortFlag = new ArgusAbortFlag();
            assertFalse(abortFlag.isClosed());
            abortFlag.abort();
            assertTrue(abortFlag.isAborted());
            abortFlag.close();
            assertTrue(abortFlag.isClosed());
            // Double close must be no-op
            abortFlag.close();
            assertTrue(abortFlag.isClosed());

            // 2. ArgusModel & ArgusContext idempotence
            ArgusModel model = ArgusModel.load(arena, modelPath, 0, false);
            ArgusContextConfig config = ArgusContextConfig.createDefault(512);
            ArgusContext context = ArgusContext.init(model, config);

            assertFalse(context.isClosed());
            assertFalse(model.isClosed());

            // Close context first
            context.close();
            assertTrue(context.isClosed());
            // Double close context
            context.close();
            assertTrue(context.isClosed());
            // Context operations must throw IllegalStateException after close
            assertThrows(IllegalStateException.class, () -> context.getNThreads());

            // Context closure does not close the model!
            assertFalse(model.isClosed());

            // Close model
            model.close();
            assertTrue(model.isClosed());
            // Double close model
            model.close();
            assertTrue(model.isClosed());
            assertThrows(IllegalStateException.class, model::unsafeBorrowedHandle);

            // 3. ArgusInputChunks idempotence
            ArgusInputChunks chunks = ArgusInputChunks.init();
            assertFalse(chunks.isClosed());
            chunks.close();
            assertTrue(chunks.isClosed());
            chunks.close();
            assertTrue(chunks.isClosed());
            assertThrows(IllegalStateException.class, chunks::unsafeBorrowedHandle);

            // 4. ArgusBitmap idempotence
            MemorySegment rgbData = arena.allocate(3);
            ArgusBitmap bitmap = ArgusBitmap.fromRgb(1, 1, rgbData);
            assertFalse(bitmap.isClosed());
            bitmap.close();
            assertTrue(bitmap.isClosed());
            bitmap.close();
            assertTrue(bitmap.isClosed());
            assertThrows(IllegalStateException.class, bitmap::unsafeBorrowedHandle);
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testSharedArenaMultiThreadedConcurrency() throws Exception {
        System.out.println("[Java Test] Validating context shared arena and lifecycleLock across concurrent threads...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            java.nio.file.Path root = java.nio.file.Paths.get("").toAbsolutePath();
            while (root != null && !java.nio.file.Files.exists(root.resolve("tests/data/tiny.gguf"))) {
                root = root.getParent();
            }
            assertNotNull(root);
            java.nio.file.Path modelPath = root.resolve("tests/data/tiny.gguf");
            ArgusModel model = ArgusModel.load(arena, modelPath, 0, false);
            int numThreads = 4;
            int iterationsPerThread = 10;
            ArgusContextConfig config = new ArgusContextConfig.Builder(512)
                .seqMax(numThreads)
                .build();

            // Context created on Thread 1 (main) owns a private shared arena (Arena.ofShared())
            try (ArgusContext context = ArgusContext.init(model, config)) {
                ExecutorService pool = Executors.newFixedThreadPool(numThreads);
                CountDownLatch latch = new CountDownLatch(numThreads);
                AtomicReference<Throwable> errorRef = new AtomicReference<>(null);

                for (int t = 0; t < numThreads; t++) {
                    final int seqId = t;
                    pool.submit(() -> {
                        try {
                            try (Arena workerArena = Arena.ofConfined()) {
                                MemorySegment tokenSeg = workerArena.allocate(ValueLayout.JAVA_INT, 2);
                                tokenSeg.setAtIndex(ValueLayout.JAVA_INT, 0, 1); // BOS
                                tokenSeg.setAtIndex(ValueLayout.JAVA_INT, 1, 4 + seqId);

                                ArgusSamplerConfig samplerConfig = new ArgusSamplerConfig.Builder()
                                    .temperature(0.8f)
                                    .seed(100 + seqId)
                                    .build();

                                for (int i = 0; i < iterationsPerThread; i++) {
                                    // Worker threads downcall into context methods from separate threads.
                                    // Single-context logits evaluation (decode -> sample) requires transactional serialization,
                                    // while shared unmanaged memory layout access (Arena.ofShared()) runs without WrongThreadException.
                                    synchronized (context) {
                                        int decodeRes = context.decodeBatch(tokenSeg, 2, 0, seqId, true);
                                        assertEquals(0, decodeRes);

                                        int sampled = context.sampleToken(seqId, samplerConfig);
                                        assertTrue(sampled >= 0);

                                        context.clearCacheSlot(seqId, 0, -1);
                                        context.resetSampler(seqId);
                                    }

                                    // Concurrent lock-free / thread-safe queries from worker thread without locks
                                    assertTrue(context.getNThreads() > 0);
                                    assertNotNull(context.tokenToPiece(1));
                                }
                            }
                        } catch (Throwable t1) {
                            errorRef.compareAndSet(null, t1);
                        } finally {
                            latch.countDown();
                        }
                    });
                }

                boolean finished = latch.await(15, TimeUnit.SECONDS);
                pool.shutdown();
                assertTrue(finished, "Worker threads timed out");
                if (errorRef.get() != null) {
                    fail("Worker thread failed with exception", errorRef.get());
                }
                System.out.println("  - Successfully executed " + (numThreads * iterationsPerThread) + 
                    " multi-threaded context decode/sample operations without WrongThreadException or data races.");
            } finally {
                model.close();
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testFeatureBitAlignment() {
        System.out.println("[Java Test] Validating ArgusBackend feature bit alignments...");
        assertEquals(1L << 0, ArgusBackend.FEATURE_CPU);
        assertEquals(1L << 1, ArgusBackend.FEATURE_CUDA);
        assertEquals(1L << 2, ArgusBackend.FEATURE_ROCM);
        assertEquals(1L << 3, ArgusBackend.FEATURE_VULKAN);
        assertEquals(1L << 4, ArgusBackend.FEATURE_METAL);

        // Introspect active binary's compiled feature flags
        long buildFeatures = ArgusBackend.getBuildFeatures();
        assertTrue((buildFeatures & ArgusBackend.FEATURE_CPU) != 0, "CPU feature flag must always be present");
    }

    @Test
    public void testNativeDiagnosticExtraction() {
        System.out.println("[Java Test] Validating C ABI diagnostic extraction...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            // Attempt to load non-existent model to trigger C ABI error recording
            RuntimeException ex = assertThrows(RuntimeException.class, () -> {
                ArgusModel.load(arena, Paths.get("non-existent-path-libargus-diagnostic.gguf"), 0, false);
            });
            assertNotNull(ex.getMessage());
            System.out.println("  - Extracted native error: " + ex.getMessage());
            assertTrue(ex.getMessage().contains("non-existent-path-libargus-diagnostic.gguf") ||
                       ex.getMessage().contains("failed to open") ||
                       ex.getMessage().contains("returned NULL"));
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testDeterministicHandleLeaseOperationVsCloseRace() throws Exception {
        System.out.println("[Java Test] Validating deterministic handle lease vs close concurrency gate...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            java.nio.file.Path root = java.nio.file.Paths.get("").toAbsolutePath();
            while (root != null && !java.nio.file.Files.exists(root.resolve("tests/data/tiny.gguf"))) {
                root = root.getParent();
            }
            assertNotNull(root);
            java.nio.file.Path modelPath = root.resolve("tests/data/tiny.gguf");
            ArgusModel model = ArgusModel.load(arena, modelPath, 0, false);

            CountDownLatch leaseAcquired = new CountDownLatch(1);
            CountDownLatch closeInitiated = new CountDownLatch(1);
            CountDownLatch closeCompleted = new CountDownLatch(1);
            AtomicReference<Throwable> threadError = new AtomicReference<>(null);

            // Thread 1 acquires a read lease and holds it
            Thread holderThread = new Thread(() -> {
                try {
                    try (ArgusNativeResource.Lease lease = model.lease()) {
                        assertNotNull(lease.handle());
                        leaseAcquired.countDown();
                        // Wait for thread 2 to initiate close
                        assertTrue(closeInitiated.await(5, TimeUnit.SECONDS));
                        // While lease is held, model must NOT be marked closed
                        assertFalse(model.isClosed());
                        // Hold the lease for 100ms to ensure close thread is actually blocked in write lock
                        Thread.sleep(100);
                    }
                } catch (Throwable t) {
                    threadError.compareAndSet(null, t);
                }
            });

            // Thread 2 calls close()
            Thread closerThread = new Thread(() -> {
                try {
                    assertTrue(leaseAcquired.await(5, TimeUnit.SECONDS));
                    closeInitiated.countDown();
                    // This close() call must block until Thread 1 releases the lease!
                    model.close();
                    closeCompleted.countDown();
                } catch (Throwable t) {
                    threadError.compareAndSet(null, t);
                }
            });

            holderThread.start();
            closerThread.start();

            boolean finished = closeCompleted.await(5, TimeUnit.SECONDS);
            holderThread.join(2000);
            closerThread.join(2000);

            assertTrue(finished, "Close call did not complete in expected window");
            if (threadError.get() != null) {
                fail("Concurrency lease test encountered exception", threadError.get());
            }

            assertTrue(model.isClosed());
            assertThrows(IllegalStateException.class, model::lease);
            assertThrows(IllegalStateException.class, model::unsafeBorrowedHandle);
            System.out.println("  - Deterministic handle lease vs close verified without race or memory leak.");
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testCompositeResourceLeasing() {
        System.out.println("[Java Test] Validating composite resource leasing...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            java.nio.file.Path root = java.nio.file.Paths.get("").toAbsolutePath();
            while (root != null && !java.nio.file.Files.exists(root.resolve("tests/data/tiny.gguf"))) {
                root = root.getParent();
            }
            assertNotNull(root);
            java.nio.file.Path modelPath = root.resolve("tests/data/tiny.gguf");
            ArgusModel model = ArgusModel.load(arena, modelPath, 0, false);
            ArgusContextConfig config = ArgusContextConfig.createDefault(512);
            ArgusContext context = ArgusContext.init(model, config);

            // Test abort flag leasing during decode
            ArgusAbortFlag abortFlag = new ArgusAbortFlag();
            MemorySegment tokensSeg = arena.allocate(ValueLayout.JAVA_INT, 1);
            tokensSeg.setAtIndex(ValueLayout.JAVA_INT, 0, 1);
            
            int res = context.decodeBatch(tokensSeg, 1, 0, 0, false, abortFlag);
            assertEquals(0, res);

            // Close abort flag
            abortFlag.close();
            assertTrue(abortFlag.isClosed());

            // Passing closed abort flag must fail safely with IllegalStateException
            assertThrows(IllegalStateException.class, () -> {
                context.decodeBatch(tokensSeg, 1, 1, 0, false, abortFlag);
            });

            context.close();
            model.close();
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testPanamaCriticalDowncallAllowlist() {
        System.out.println("[Java Test] Validating Panama critical downcall allowlist constraints...");
        assertNotNull(ArgusBindings.CRITICAL_ALLOWLIST);
        assertEquals(4, ArgusBindings.CRITICAL_ALLOWLIST.size());
        assertTrue(ArgusBindings.CRITICAL_ALLOWLIST.contains("argus_build_features"));
        assertTrue(ArgusBindings.CRITICAL_ALLOWLIST.contains("argus_abort_flag_is_requested"));
        assertTrue(ArgusBindings.CRITICAL_ALLOWLIST.contains("argus_last_error_code"));
        assertTrue(ArgusBindings.CRITICAL_ALLOWLIST.contains("argus_clear_error"));

        // Note: Package-private bindCritical and descriptor validation is tested in ArgusInternalResourceTest
    }

    @Test
    public void testIndependentContextLifetime() {
        System.out.println("[Java Test] Validating independent context lifetime after model close...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            java.nio.file.Path root = java.nio.file.Paths.get("").toAbsolutePath();
            while (root != null && !java.nio.file.Files.exists(root.resolve("tests/data/tiny.gguf"))) {
                root = root.getParent();
            }
            assertNotNull(root);
            java.nio.file.Path modelPath = root.resolve("tests/data/tiny.gguf");
            ArgusModel model = ArgusModel.load(arena, modelPath, 0, false);
            assertFalse(model.isClosed());

            ArgusContextConfig config = ArgusContextConfig.createDefault(512);
            ArgusContext context = ArgusContext.init(model, config);
            assertFalse(context.isClosed());

            // Close the Java ArgusModel wrapper
            // Native context retains model reference, so context operations must remain functional
            model.close();
            assertTrue(model.isClosed());

            // 1. Token to piece using context's model reference
            String piece = context.tokenToPiece(1);
            assertNotNull(piece, "Token to piece must succeed using context's model reference");
            assertEquals("<s>", piece);

            // 2. Decode batch using context
            MemorySegment tokenSeg = arena.allocate(ValueLayout.JAVA_INT, 1);
            tokenSeg.setAtIndex(ValueLayout.JAVA_INT, 0, 1);
            int decodeStatus = context.decodeBatch(tokenSeg, 1, 0, 0, true, (ArgusAbortFlag) null);
            assertEquals(0, decodeStatus, "Decode batch must succeed with closed model wrapper");

            // 3. Sample token
            int sampledToken = context.sampleToken(0, 0.8f, 1.1f);
            assertTrue(sampledToken >= 0, "Sample token must return valid token id");

            // 4. Token to piece on sampled token
            String sampledPiece = context.tokenToPiece(sampledToken);
            assertNotNull(sampledPiece);

            // 5. Tokenize downcall routing test: verify context routes downcall to native model reference
            MemorySegment textSeg = arena.allocateFrom("abc");
            MemorySegment outTokensSeg = arena.allocate(ValueLayout.JAVA_INT, 16);
            assertThrows(ArgusNativeException.class, () -> {
                context.tokenize(textSeg, outTokensSeg, false);
            });

            // 5. Close context
            context.close();
            assertTrue(context.isClosed());

            // Idempotent double close
            context.close();
            assertTrue(context.isClosed());
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testTransactionalContextConstructionFailure() {
        System.out.println("[Java Test] Validating transactional context construction cleanup on failure...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            java.nio.file.Path root = java.nio.file.Paths.get("").toAbsolutePath();
            while (root != null && !java.nio.file.Files.exists(root.resolve("tests/data/tiny.gguf"))) {
                root = root.getParent();
            }
            assertNotNull(root);
            java.nio.file.Path modelPath = root.resolve("tests/data/tiny.gguf");
            ArgusModel model = ArgusModel.load(arena, modelPath, 0, false);

            ArgusContextConfig invalidConfig = new ArgusContextConfig.Builder()
                .contextLength(-1)
                .build();

            assertThrows(ArgusNativeException.class, () -> {
                ArgusContext.init(arena, model, invalidConfig);
            });

            // Model remains usable after failed context construction
            assertFalse(model.isClosed());
            model.close();
            assertTrue(model.isClosed());
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testStructuredDiagnosticsOnLoadFailure() {
        System.out.println("[Java Test] Validating structured diagnostics on model load failure...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            java.nio.file.Path nonExistent = java.nio.file.Paths.get("does_not_exist_model.gguf");

            ArgusNativeException ex = assertThrows(ArgusNativeException.class, () -> {
                ArgusModel.load(arena, nonExistent, 0, false);
            });

            assertNotEquals(0, ex.getErrorCode(), "Native error code must be non-zero on load failure");
            assertNotNull(ex.getMessage());
            assertTrue(ex.getMessage().contains("argus_model_load"), "Message should contain operation name");

            // Verify thread-local error state was cleared by throwLastError
            try {
                int clearedCode = (int) ArgusBindings.argus_last_error_code.invokeExact();
                assertEquals(0, clearedCode, "argus_clear_error must have reset the error code");
            } catch (Throwable t) {
                fail("Failed to query argus_last_error_code: " + t.getMessage());
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testArgusVideoItemIdempotenceAndConcurrency() {
        System.out.println("[Java Test] Validating ArgusVideoItem idempotence and concurrency protection...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            ArgusVideoItem item = new ArgusVideoItem();
            assertFalse(item.isClosed());

            // Normal update
            item.update(MemorySegment.NULL, "initial text");
            assertEquals("initial text", item.text());
            assertNull(item.bitmap());

            // Idempotent close
            item.close();
            assertTrue(item.isClosed());
            item.close(); // second close must be safe no-op
            assertTrue(item.isClosed());

            // Post-close calls must throw IllegalStateException
            assertThrows(IllegalStateException.class, () -> item.update(MemorySegment.NULL, "after close"));
            assertThrows(IllegalStateException.class, item::bitmap);
            assertThrows(IllegalStateException.class, item::takeBitmap);
            assertThrows(IllegalStateException.class, item::text);

            // Concurrency validation with active item
            ArgusVideoItem concurrentItem = new ArgusVideoItem();
            ExecutorService exec = Executors.newFixedThreadPool(4);
            CountDownLatch latch = new CountDownLatch(1);
            AtomicReference<Throwable> failure = new AtomicReference<>(null);

            for (int i = 0; i < 4; i++) {
                final int threadIdx = i;
                exec.submit(() -> {
                    try {
                        latch.await();
                        for (int j = 0; j < 50; j++) {
                            concurrentItem.update(MemorySegment.NULL, "thread-" + threadIdx + "-val-" + j);
                            String t = concurrentItem.text();
                            assertNotNull(t);
                        }
                    } catch (Throwable t) {
                        failure.compareAndSet(null, t);
                    }
                });
            }

            latch.countDown();
            exec.shutdown();
            assertTrue(exec.awaitTermination(5, TimeUnit.SECONDS));
            assertNull(failure.get(), "Concurrent access to ArgusVideoItem produced an unexpected error");

            concurrentItem.close();
            assertTrue(concurrentItem.isClosed());

            // Ownership transfer via takeBitmap() with live native bitmaps
            byte[] rgb = new byte[4 * 4 * 3];
            ArgusBitmap bmp1 = ArgusBitmap.fromRgb(4, 4, rgb);
            ArgusBitmap bmp2 = ArgusBitmap.fromRgb(4, 4, rgb);
            ArgusBitmap taken1 = null;
            try (ArgusVideoItem transferItem = new ArgusVideoItem()) {
                assertNull(transferItem.takeBitmap());
                transferItem.update(bmp1.unsafeBorrowedHandle(), "frame-1");
                taken1 = transferItem.takeBitmap();
                assertNotNull(taken1);
                assertNull(transferItem.bitmap(), "takeBitmap() must clear internal bitmap reference");
                assertNull(transferItem.takeBitmap(), "Second takeBitmap() on same frame must return null");

                // Replacing frame & closing item must NOT close the transferred bitmap
                transferItem.update(bmp2.unsafeBorrowedHandle(), "frame-2");
                assertFalse(taken1.isClosed(), "Advancing ArgusVideoItem must not close taken bitmap");
                taken1.setMergeable(true);

                // Atomic move under concurrency: exactly one thread claims bmp2
                ExecutorService raceExec = Executors.newFixedThreadPool(4);
                CountDownLatch raceLatch = new CountDownLatch(1);
                java.util.concurrent.atomic.AtomicInteger winners = new java.util.concurrent.atomic.AtomicInteger(0);
                AtomicReference<ArgusBitmap> claimed = new AtomicReference<>();
                for (int i = 0; i < 4; i++) {
                    raceExec.submit(() -> {
                        try {
                            raceLatch.await();
                            ArgusBitmap b = transferItem.takeBitmap();
                            if (b != null) {
                                winners.incrementAndGet();
                                claimed.set(b);
                            }
                        } catch (InterruptedException ie) {
                            Thread.currentThread().interrupt();
                        }
                    });
                }
                raceLatch.countDown();
                raceExec.shutdown();
                assertTrue(raceExec.awaitTermination(5, TimeUnit.SECONDS));
                assertEquals(1, winners.get(), "Exactly one thread must win atomic takeBitmap() transfer");
                assertNotNull(claimed.get());
                claimed.get().close();
            } finally {
                if (taken1 != null) {
                    assertFalse(taken1.isClosed(), "Closing ArgusVideoItem must not close transferred bitmap");
                    taken1.close();
                }
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            fail("Interrupted during concurrency test");
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testLeaseWrongThreadCloseFailsDeterministically() throws Exception {
        System.out.println("[Java Test] Validating wrong-thread Lease.close() rejection...");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dummyPtr = arena.allocate(16);
            TestNativeResource res = new TestNativeResource(dummyPtr);

            ArgusNativeResource.Lease lease = res.lease();
            AtomicReference<Throwable> threadError = new AtomicReference<>();
            CountDownLatch latch = new CountDownLatch(1);

            Thread wrongThread = new Thread(() -> {
                try {
                    lease.close();
                } catch (Throwable t) {
                    threadError.set(t);
                } finally {
                    latch.countDown();
                }
            });

            wrongThread.start();
            assertTrue(latch.await(2, TimeUnit.SECONDS));

            assertNotNull(threadError.get(), "Wrong-thread lease.close() must throw IllegalStateException");
            assertTrue(threadError.get() instanceof IllegalStateException, "Expected IllegalStateException, got: " + threadError.get());

            // Lease is still held, releaseCount is 0
            assertEquals(0, res.getReleaseCount());
            assertFalse(res.isClosed());

            // Owning thread can still successfully close the lease
            assertDoesNotThrow(lease::close);

            // Double close by owner is idempotent
            assertDoesNotThrow(lease::close);

            // Resource can now close cleanly without deadlocks
            res.close();
            assertTrue(res.isClosed());
            assertEquals(1, res.getReleaseCount());
            assertEquals(dummyPtr.address(), res.getReleasedHandle().address());
        }
    }

    @Test
    public void testSelfUpgradeDeadlockThrowsDeterministically() {
        System.out.println("[Java Test] Validating same-thread close() deadlock prevention...");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dummyPtr = arena.allocate(16);
            TestNativeResource res = new TestNativeResource(dummyPtr);

            try (ArgusNativeResource.Lease lease = res.lease()) {
                IllegalStateException ex = assertThrows(IllegalStateException.class, res::close);
                assertTrue(ex.getMessage().contains("self-upgrade deadlock prevention") ||
                           ex.getMessage().contains("active lease"));
                assertFalse(res.isClosed());
                assertEquals(0, res.getReleaseCount());
            }

            // Once lease is closed, resource can close cleanly
            res.close();
            assertTrue(res.isClosed());
            assertEquals(1, res.getReleaseCount());
        }
    }

    @Test
    public void testCrossThreadOperationVsCloseRace() throws Exception {
        System.out.println("[Java Test] Validating cross-thread public operation vs close synchronization gate...");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dummyPtr = arena.allocate(16);
            TestNativeResource res = new TestNativeResource(dummyPtr);

            AtomicBoolean opCompleted = new AtomicBoolean(false);
            AtomicBoolean closeCompleted = new AtomicBoolean(false);
            AtomicReference<Throwable> threadError = new AtomicReference<>();

            // Thread 1: Enters real public operation on res and pauses inside withHandle()
            Thread opWorker = new Thread(() -> {
                try {
                    res.executeBlockingOperation();
                    opCompleted.set(true);
                } catch (Throwable t) {
                    threadError.set(t);
                }
            });

            opWorker.start();
            assertTrue(res.getEnterLatch().await(2, TimeUnit.SECONDS), "Operation must enter read lease");

            // At this point, opWorker is actively holding the read lock inside withHandle
            assertFalse(res.isClosed());
            assertEquals(0, res.getReleaseCount());

            // Thread 2: Attempts to close the resource. Must block because opWorker holds the read lock
            Thread closeWorker = new Thread(() -> {
                try {
                    res.close();
                    closeCompleted.set(true);
                } catch (Throwable t) {
                    threadError.set(t);
                }
            });

            closeWorker.start();

            try {
                res.awaitQueued(closeWorker);
            } catch (Throwable failure) {
                res.getReleaseLatch().countDown();
                opWorker.join(2000); closeWorker.join(2000);
                throw failure;
            }

            // Assert that while operation is active, close has NOT completed and release has NOT fired
            assertFalse(closeCompleted.get(), "Close must be blocked while public operation is executing");
            assertFalse(res.isClosed(), "Resource must remain open while public operation is executing");
            assertEquals(0, res.getReleaseCount(), "Native release must not be invoked while operation is executing");

            // Now release the operation in opWorker
            res.getReleaseLatch().countDown();

            opWorker.join(2000);
            assertFalse(opWorker.isAlive(), "Operation worker should terminate normally");
            assertTrue(opCompleted.get(), "Public operation must have completed successfully");

            closeWorker.join(2000);
            assertFalse(closeWorker.isAlive(), "Close worker should unblock and finish");
            assertTrue(closeCompleted.get(), "Close must complete after operation exits");
            assertTrue(res.isClosed(), "Resource must now be closed");
            assertEquals(1, res.getReleaseCount(), "Native release must execute exactly once");

            if (threadError.get() != null) {
                fail("Thread worker threw unexpected exception: " + threadError.get());
            }
        }
    }

    @Test
    public void testPublicAbortFlagDecode() throws Exception {
        ArgusBackend.init();
        try (Arena arena = Arena.ofShared()) {
            Path root = Paths.get("").toAbsolutePath();
            while (root != null && !Files.exists(root.resolve("tests/data/tiny.gguf"))) root = root.getParent();
            assertNotNull(root);
            try (ArgusModel model = ArgusModel.load(arena, root.resolve("tests/data/tiny.gguf"), 0, false);
                 ArgusContext context = ArgusContext.init(model, ArgusContextConfig.createDefault(512));
                 ArgusAbortFlag abort = new ArgusAbortFlag()) {
                MemorySegment tokens = arena.allocateFrom(ValueLayout.JAVA_INT, 1, 4, 5);
                var failure = new AtomicReference<Throwable>();
                Thread worker = new Thread(() -> {
                    try { assertEquals(0, context.decodeBatch(tokens, 3, 0, 0, false, abort)); }
                    catch (Throwable t) { failure.set(t); }
                });
                worker.start(); worker.join(5000);
                assertFalse(worker.isAlive()); assertNull(failure.get());
                abort.abort();
                int before = context.getSeqPosMax(0);
                assertEquals(-2, context.decodeBatch(tokens, 3, 3, 0, false, abort));
                assertEquals(before, context.getSeqPosMax(0));
            }
        } finally { ArgusBackend.free(); }
    }

    private static boolean isFfprobeAvailable() {
        try {
            Process p = new ProcessBuilder("ffprobe", "-version").redirectErrorStream(true).start();
            return p.waitFor() == 0;
        } catch (Exception e) {
            return false;
        }
    }

    @Test
    public void testVideoMultimodalContextLifetimeDecoupling() throws Exception {
        System.out.println("[Java Test] Validating video to multimodal context decoupled refcounting...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            Path root = Paths.get("").toAbsolutePath();
            while (root != null && !Files.exists(root.resolve("media/video.mp4"))) {
                root = root.getParent();
            }
            Path videoPath = root != null ? root.resolve("media/video.mp4") : null;
            Path modelPath = root != null ? root.resolve("models/qwen2-vl-2b-it-Q4_K_M.gguf") : null;
            Path mmprojPath = root != null ? root.resolve("models/qwen2-vl-2b-it-mmproj.gguf") : null;

            if (videoPath != null && Files.exists(videoPath) &&
                modelPath != null && Files.exists(modelPath) &&
                mmprojPath != null && Files.exists(mmprojPath) &&
                isFfprobeAvailable()) {

                ArgusModel baseModel = ArgusModel.load(arena, modelPath, 0, false);
                ArgusMultimodalContext mctx = ArgusMultimodalContext.init(arena, baseModel, mmprojPath, 2, false);

                ArgusVideo video = ArgusVideo.loadFile(arena, mctx, videoPath, 1.0f, 1000);
                assertNotNull(video);

                // Closing multimodal context does NOT invalidate the active video iterator!
                mctx.close();
                assertTrue(mctx.isClosed());
                assertFalse(video.isClosed());

                // Video reading remains safe because native mctx was retained
                try (ArgusVideoItem item = new ArgusVideoItem()) {
                    boolean hasNext = video.readNext(item);
                    assertTrue(hasNext);
                }

                video.close();
                assertTrue(video.isClosed());
                baseModel.close();
                System.out.println("  - ArgusVideo decoupled lifecycle with retained native context verified.");
            } else {
                System.out.println("  - Video assets or ffprobe not found; validating boundary null/rejection safety.");
                assertThrows(NullPointerException.class, () -> ArgusVideo.loadFile(arena, null, Paths.get("dummy.mp4"), 1.0f, 1000));
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testArgusVideoConcurrentReadNextThreadSafety() throws Exception {
        System.out.println("[Java Test] Validating ArgusVideo concurrent readNext thread safety...");
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            Path root = Paths.get("").toAbsolutePath();
            while (root != null && !Files.exists(root.resolve("media/video.mp4"))) {
                root = root.getParent();
            }
            Path videoPath = root != null ? root.resolve("media/video.mp4") : null;
            Path modelPath = root != null ? root.resolve("models/qwen2-vl-2b-it-Q4_K_M.gguf") : null;
            Path mmprojPath = root != null ? root.resolve("models/qwen2-vl-2b-it-mmproj.gguf") : null;

            if (videoPath != null && Files.exists(videoPath) &&
                modelPath != null && Files.exists(modelPath) &&
                mmprojPath != null && Files.exists(mmprojPath) &&
                isFfprobeAvailable()) {

                ArgusModel baseModel = ArgusModel.load(arena, modelPath, 0, false);
                ArgusMultimodalContext mctx = ArgusMultimodalContext.init(arena, baseModel, mmprojPath, 2, false);
                ArgusVideo video = ArgusVideo.loadFile(arena, mctx, videoPath, 1.0f, 1000);

                int numWorkers = 4;
                ExecutorService exec = Executors.newFixedThreadPool(numWorkers);
                CountDownLatch startLatch = new CountDownLatch(1);
                CountDownLatch doneLatch = new CountDownLatch(numWorkers);
                AtomicReference<Throwable> failure = new AtomicReference<>();

                for (int i = 0; i < numWorkers; i++) {
                    exec.submit(() -> {
                        try (ArgusVideoItem item = new ArgusVideoItem()) {
                            startLatch.await();
                            for (int j = 0; j < 5; j++) {
                                video.readNext(item);
                            }
                        } catch (Throwable t) {
                            failure.compareAndSet(null, t);
                        } finally {
                            doneLatch.countDown();
                        }
                    });
                }

                startLatch.countDown();
                assertTrue(doneLatch.await(10, TimeUnit.SECONDS));
                exec.shutdown();
                assertNull(failure.get(), "Concurrent video readNext failed: " + failure.get());

                video.close();
                mctx.close();
                baseModel.close();
                System.out.println("  - ArgusVideo concurrent readNext serialized successfully via native mutex.");
            } else {
                System.out.println("  - Heavy model files not found; video concurrency stress skipped.");
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testCausalAttentionAndEmbeddingPipeline() {
        Path root = Paths.get(".").toAbsolutePath();
        while (root != null && !Files.exists(root.resolve("tests/data/tiny.gguf"))) {
            root = root.getParent();
        }
        assertNotNull(root, "Could not locate project root containing tests/data/tiny.gguf");
        Path modelPath = root.resolve("tests/data/tiny.gguf");

        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined();
             ArgusModel model = ArgusModel.load(arena, modelPath, 0, false)) {

            // 1. Default config (causalAttn not explicitly set)
            ArgusContextConfig defaultConfig = new ArgusContextConfig.Builder(512)
                .cpuThreads(2)
                .build();
            assertNull(defaultConfig.causalAttn(), "causalAttn should be null when not set in builder");

            try (ArgusContext ctx = ArgusContext.init(arena, model, defaultConfig)) {
                assertTrue(ctx.isCausalAttn(), "Default context should default to causal attention (true)");
            }

            // 2. Explicit non-causal config and state mutations
            ArgusContextConfig config = new ArgusContextConfig.Builder(512)
                .cpuThreads(2)
                .causalAttn(false)
                .build();
            assertEquals(Boolean.FALSE, config.causalAttn());

            try (ArgusContext ctx = ArgusContext.init(arena, model, config)) {
                assertFalse(ctx.isCausalAttn(), "Context should be non-causal as configured");

                ctx.setCausalAttn(true);
                assertTrue(ctx.isCausalAttn(), "Context should be causal after mutation");

                ctx.setCausalAttn(false);
                assertFalse(ctx.isCausalAttn(), "Context should be non-causal after mutation");

                // Verify perf timings reallocation fields
                ArgusPerfTimings timings = ctx.getPerfTimings();
                assertNotNull(timings);
                assertTrue(timings.nReallocsSame() >= 0, "nReallocsSame should be non-negative");
                assertTrue(timings.nReallocsDiff() >= 0, "nReallocsDiff should be non-negative");

                // Verify post-close throws
                ctx.close();
                assertThrows(IllegalStateException.class, ctx::isCausalAttn);
                assertThrows(IllegalStateException.class, () -> ctx.setCausalAttn(true));
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testExtractEmbeddingsHelper() throws Throwable {
        Path root = Paths.get(".").toAbsolutePath();
        while (root != null && !Files.exists(root.resolve("tests/data/tiny-embed.gguf"))) {
            root = root.getParent();
        }
        assertNotNull(root, "Project root containing tests/data/tiny-embed.gguf not found");
        Path embedPath = root.resolve("tests/data/tiny-embed.gguf");
        assertTrue(Files.exists(embedPath), "Mandatory release-gate fixture tests/data/tiny-embed.gguf is missing");

        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined();
             ArgusModel model = ArgusModel.load(arena, embedPath, 0, false)) {

            ArgusContextConfig config = new ArgusContextConfig.Builder(256)
                .cpuThreads(2)
                .embeddings(true)
                .causalAttn(false)
                .typeK(ArgusContextConfig.KV_TYPE_F16)
                .typeV(ArgusContextConfig.KV_TYPE_F16)
                .build();

            try (ArgusContext ctx = ArgusContext.init(arena, model, config)) {
                assertSame(model, ctx.getModel(), "ArgusContext.getModel() must return underlying ArgusModel");
                int dim = ctx.nEmbd();
                assertEquals(32, dim, "Embedding dimension for tiny-embed must be 32");

                MemorySegment outSeg = arena.allocate(ValueLayout.JAVA_FLOAT, dim);
                String prompt = "Testing libargus deterministic synthetic embedding extraction helper.";
                int written = ctx.extractEmbeddings(arena, prompt, outSeg);
                assertEquals(dim, written, "Written floats must equal model dimension");

                // Check L2 norm is positive and finite
                double sumSq = 0.0;
                for (int i = 0; i < dim; i++) {
                    float val = outSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i);
                    assertFalse(Float.isNaN(val), "Embedding float must not be NaN");
                    assertFalse(Float.isInfinite(val), "Embedding float must not be infinite");
                    sumSq += val * val;
                }
                assertTrue(sumSq > 0.0, "Embedding vector must not be all zeros");

                // Convenience float[] overload
                float[] floats = ctx.extractEmbeddings(prompt);
                assertNotNull(floats);
                assertEquals(dim, floats.length);

                // Check dot product between segment and array extraction
                double dot = 0.0;
                for (int i = 0; i < dim; i++) {
                    dot += floats[i] * outSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i);
                }
                assertTrue(dot > 0.0, "Array and segment embeddings should correlate");

                // Test zero-allocation evalEmbeddings overload
                MemorySegment tokenSeg = arena.allocate(ValueLayout.JAVA_INT, 3);
                tokenSeg.setAtIndex(ValueLayout.JAVA_INT, 0, 1); // <s>
                tokenSeg.setAtIndex(ValueLayout.JAVA_INT, 1, 4); // a
                tokenSeg.setAtIndex(ValueLayout.JAVA_INT, 2, 5); // b
                MemorySegment evalOutSeg = arena.allocate(ValueLayout.JAVA_FLOAT, dim);
                int evalWritten = ctx.evalEmbeddings(tokenSeg, 3, evalOutSeg);
                assertEquals(dim, evalWritten, "evalEmbeddings must extract full dimension");

                // Fanged deterministic numerical assertion against expected analytical coordinates
                float[] expectedVecA = new float[] {
                    0.012607f, 0.008028f, 0.004507f, -0.023824f, 0.000028f, -0.013474f, 0.001769f, -0.006316f,
                    -0.000113f, 0.000781f, 0.000226f, -0.019436f, -0.001485f, 0.004716f, -0.013539f, 0.005747f,
                    -0.004355f, -0.003777f, -0.001283f, -0.001102f, 0.000275f, -0.000012f, 0.005550f, -0.016983f,
                    0.025341f, 0.001413f, -0.002965f, 0.000518f, 0.002365f, -0.010931f, 0.030305f, -0.000967f
                };
                for (int i = 0; i < dim; i++) {
                    assertEquals(expectedVecA[i], evalOutSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i), 1e-4f,
                        "evalEmbeddings float at index " + i + " must match deterministic baseline");
                }

                // Test high-level String tokenizer convenience overloads and parity (F-02)
                String[] testStrings = {
                    "",
                    "Hello, World!",
                    "Testing libargus tokenizer convenience overload",
                    "こんにちは世界! 🚀",
                    "🔥🔬🧠💻",
                    "prefix\u0000suffix",
                    "Long text repeated ".repeat(20)
                };
                for (String s : testStrings) {
                    for (boolean addBos : new boolean[]{true, false}) {
                        int[] ctxTokens = ctx.tokenize(s, addBos);
                        int[] modelTokens = model.tokenize(s, addBos);
                        assertArrayEquals(ctxTokens, modelTokens,
                            "Context and Model tokenize must agree exactly on string: '" + s + "' (addBos=" + addBos + ")");

                        MemorySegment ctxTokenSeg = ctx.tokenize(arena, s, addBos);
                        MemorySegment modelTokenSeg = model.tokenize(arena, s, addBos);
                        assertEquals(ctxTokenSeg.byteSize(), modelTokenSeg.byteSize(),
                            "Context and Model segment tokenization must agree on byteSize for string: '" + s + "'");
                        assertEquals(ctxTokens.length, (int)(ctxTokenSeg.byteSize() / ValueLayout.JAVA_INT.byteSize()));
                    }
                }

                // Verify context tokenization survives when Java ArgusModel wrapper is closed
                int[] expectedTokensBeforeClose = ctx.tokenize("Context tokenizer persists across model closure", false);
                try (ArgusModel tempModel = ArgusModel.load(arena, embedPath, 0, false)) {
                    try (ArgusContext tempCtx = ArgusContext.init(arena, tempModel, config)) {
                        tempModel.close(); // Explicitly close Java ArgusModel wrapper
                        int[] tokensAfterClose = tempCtx.tokenize("Context tokenizer persists across model closure", false);
                        assertArrayEquals(expectedTokensBeforeClose, tokensAfterClose,
                            "Context tokenization must remain fully operational and bit-identical after ArgusModel is closed");
                    }
                }

                // Test tokenizer undersized capacity retry protocol
                MemorySegment undersizedBuf = arena.allocate(ValueLayout.JAVA_INT, 1);
                MemorySegment longTextSeg = arena.allocateFrom("Long text that requires multiple tokens to encode");
                int required = ctx.tokenize(longTextSeg, undersizedBuf, true);
                assertTrue(required < 0, "Undersized buffer must return negative required token count");
                int neededTokens = -required;
                assertTrue(neededTokens > 1, "Needed tokens count must exceed undersized buffer");
                MemorySegment properlySizedBuf = arena.allocate(ValueLayout.JAVA_INT, neededTokens);
                int retryTokens = ctx.tokenize(longTextSeg, properlySizedBuf, true);
                assertEquals(neededTokens, retryTokens, "Re-tokenization with required buffer size must succeed");

                // Test validation: empty text string rejected
                assertThrows(IllegalArgumentException.class, () -> ctx.extractEmbeddings(arena, "", outSeg));
                assertThrows(IllegalArgumentException.class, () -> ctx.extractEmbeddings(""));

                // Test validation: insufficient output buffer capacity
                MemorySegment tooSmallSeg = arena.allocate(ValueLayout.JAVA_FLOAT, dim - 1);
                assertThrows(IllegalArgumentException.class, () -> ctx.extractEmbeddings(arena, prompt, tooSmallSeg));
                assertThrows(IllegalArgumentException.class, () -> ctx.evalEmbeddings(tokenSeg, 3, tooSmallSeg));

                // Test exception on closed context
                ctx.close();
                assertThrows(IllegalStateException.class, () -> ctx.extractEmbeddings(prompt));
                assertThrows(IllegalStateException.class, () -> ctx.evalEmbeddings(tokenSeg, 3, evalOutSeg));
            }

            // Test Generational Multi-Sequence Embedding Isolation on 2-sequence context
            ArgusContextConfig multiSeqConfig = new ArgusContextConfig.Builder(256)
                .cpuThreads(2)
                .seqMax(2)
                .embeddings(true)
                .build();
            try (ArgusContext multiCtx = ArgusContext.init(arena, model, multiSeqConfig)) {
                int dim = multiCtx.nEmbd();
                MemorySegment tokensA = arena.allocate(ValueLayout.JAVA_INT, 3);
                tokensA.setAtIndex(ValueLayout.JAVA_INT, 0, 1);
                tokensA.setAtIndex(ValueLayout.JAVA_INT, 1, 4);
                tokensA.setAtIndex(ValueLayout.JAVA_INT, 2, 5);

                MemorySegment tokensB = arena.allocate(ValueLayout.JAVA_INT, 3);
                tokensB.setAtIndex(ValueLayout.JAVA_INT, 0, 1);
                tokensB.setAtIndex(ValueLayout.JAVA_INT, 1, 4);
                tokensB.setAtIndex(ValueLayout.JAVA_INT, 2, 6);

                MemorySegment outA = arena.allocate(ValueLayout.JAVA_FLOAT, dim);
                MemorySegment outB = arena.allocate(ValueLayout.JAVA_FLOAT, dim);

                // Step 1: Evaluate sequence 0
                int writtenA = multiCtx.evalEmbeddings(tokensA, 3, 0, outA);
                assertEquals(dim, writtenA);

                // Step 2: Evaluate sequence 1
                int writtenB = multiCtx.evalEmbeddings(tokensB, 3, 1, outB);
                assertEquals(dim, writtenB);

                // Step 3: Query sequence 0 via getEmbeddings: MUST RETURN -1 with ERROR_INVALID_STATE (10)
                MemorySegment staleSeg = arena.allocate(ValueLayout.JAVA_FLOAT, dim);
                int resStale = multiCtx.getEmbeddings(0, staleSeg, dim);
                assertEquals(-1, resStale, "Querying superseded sequence 0 must fail with -1");
                int lastErr = (int) ArgusBindings.argus_last_error_code.invokeExact();
                assertEquals(ArgusNativeException.ERROR_INVALID_STATE, lastErr,
                    "Native error code must be set to ERROR_INVALID_STATE (10)");

                // Step 4: Query sequence 1 via getEmbeddings: MUST SUCCEED
                int writtenSeq1 = multiCtx.getEmbeddings(1, staleSeg, dim);
                assertEquals(dim, writtenSeq1);
                for (int i = 0; i < dim; i++) {
                    assertEquals(outB.getAtIndex(ValueLayout.JAVA_FLOAT, i),
                        staleSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i), 1e-6f);
                }
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testExtractEmbeddingsWithClosedModelWrapper() {
        Path root = Paths.get(".").toAbsolutePath();
        while (root != null && !Files.exists(root.resolve("tests/data/tiny-embed.gguf"))) {
            root = root.getParent();
        }
        assertNotNull(root, "tests/data/tiny-embed.gguf not found");
        Path embedPath = root.resolve("tests/data/tiny-embed.gguf");

        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            ArgusModel model = ArgusModel.load(arena, embedPath, 0, false);
            ArgusContextConfig config = new ArgusContextConfig.Builder(256)
                .cpuThreads(2)
                .embeddings(true)
                .causalAttn(false)
                .build();

            ArgusContext ctx = ArgusContext.init(arena, model, config);

            // Explicitly close the Java model wrapper! Context retains native model ref.
            model.close();
            assertTrue(model.isClosed(), "ArgusModel Java wrapper must be closed");

            // Extracting embeddings must succeed seamlessly via retained native model
            int dim = ctx.nEmbd();
            assertEquals(32, dim);
            float[] vec = ctx.extractEmbeddings("Extracting embeddings after model wrapper closure");
            assertNotNull(vec);
            assertEquals(32, vec.length);

            ctx.close();
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testNonCausalOversizedBatchRejection() {
        Path root = Paths.get(".").toAbsolutePath();
        while (root != null && !Files.exists(root.resolve("tests/data/tiny-embed.gguf"))) {
            root = root.getParent();
        }
        assertNotNull(root, "tests/data/tiny-embed.gguf not found");
        Path embedPath = root.resolve("tests/data/tiny-embed.gguf");

        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined();
             ArgusModel model = ArgusModel.load(arena, embedPath, 0, false)) {

            // Configure non-causal attention with physical micro-batch ceiling of 4 tokens
            ArgusContextConfig config = new ArgusContextConfig.Builder(256)
                .cpuThreads(2)
                .embeddings(true)
                .causalAttn(false)
                .uBatch(4)
                .build();

            try (ArgusContext ctx = ArgusContext.init(arena, model, config)) {
                // Batch of 4 tokens (<= u_batch): succeeds
                MemorySegment tokens4 = arena.allocate(ValueLayout.JAVA_INT, 4);
                for (int i = 0; i < 4; i++) tokens4.setAtIndex(ValueLayout.JAVA_INT, i, i + 1);
                MemorySegment outSeg = arena.allocate(ValueLayout.JAVA_FLOAT, ctx.nEmbd());
                int written = ctx.evalEmbeddings(tokens4, 4, outSeg);
                assertEquals(32, written);

                // Batch of 8 tokens (> u_batch): MUST fail with ArgusNativeException, ZERO process abort
                MemorySegment tokens8 = arena.allocate(ValueLayout.JAVA_INT, 8);
                for (int i = 0; i < 8; i++) tokens8.setAtIndex(ValueLayout.JAVA_INT, i, i + 1);
                ArgusNativeException ex = assertThrows(ArgusNativeException.class,
                    () -> ctx.evalEmbeddings(tokens8, 8, outSeg));
                assertEquals(ArgusNativeException.ERROR_INVALID_ARGUMENT, ex.getErrorCode());
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testCausalAttentionTransitionContract() {
        Path root = Paths.get(".").toAbsolutePath();
        while (root != null && !Files.exists(root.resolve("tests/data/tiny.gguf"))) {
            root = root.getParent();
        }
        assertNotNull(root, "tests/data/tiny.gguf not found");
        Path modelPath = root.resolve("tests/data/tiny.gguf");

        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined();
             ArgusModel model = ArgusModel.load(arena, modelPath, 0, false)) {

            ArgusContextConfig config = new ArgusContextConfig.Builder(256)
                .cpuThreads(2)
                .build();

            try (ArgusContext ctx = ArgusContext.init(arena, model, config)) {
                assertTrue(ctx.isCausalAttn(), "Default context should have causal attention enabled");

                // Switch while empty: succeeds
                ctx.setCausalAttn(false);
                assertFalse(ctx.isCausalAttn());
                ctx.setCausalAttn(true);
                assertTrue(ctx.isCausalAttn());

                // Populate KV cache with decode
                MemorySegment tokens = arena.allocate(ValueLayout.JAVA_INT, 4);
                for (int i = 0; i < 4; i++) tokens.setAtIndex(ValueLayout.JAVA_INT, i, i + 1);
                assertEquals(0, ctx.decodeBatch(tokens, 4, 0, 0, false));

                // Attempt to switch causal attention on populated context -> MUST fail with ERROR_INVALID_STATE
                ArgusNativeException ex = assertThrows(ArgusNativeException.class, () -> ctx.setCausalAttn(false));
                assertEquals(ArgusNativeException.ERROR_INVALID_STATE, ex.getErrorCode());

                // Reset context state: clear cache and reset sampler
                ctx.clearCacheSlot(0, 0, -1);
                ctx.resetSampler(0);

                // Now that state is cleared, switching succeeds
                ctx.setCausalAttn(false);
                assertFalse(ctx.isCausalAttn());
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testExtractEmbeddingsJinaExtended() {
        Path root = Paths.get(".").toAbsolutePath();
        while (root != null && !Files.exists(root.resolve("models/jina-embeddings-v3-Q4_K_M.gguf"))) {
            root = root.getParent();
        }
        org.junit.jupiter.api.Assumptions.assumeTrue(root != null, "Project root not found");
        Path jinaPath = root.resolve("models/jina-embeddings-v3-Q4_K_M.gguf");
        org.junit.jupiter.api.Assumptions.assumeTrue(
            Files.exists(jinaPath),
            "Skipping extended test: models/jina-embeddings-v3-Q4_K_M.gguf not found"
        );

        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined();
             ArgusModel model = ArgusModel.load(arena, jinaPath, 0, false)) {

            ArgusContextConfig config = new ArgusContextConfig.Builder(512)
                .cpuThreads(4)
                .embeddings(true)
                .causalAttn(false)
                .build();

            try (ArgusContext ctx = ArgusContext.init(arena, model, config)) {
                int dim = ctx.nEmbd();
                assertTrue(dim > 0);

                MemorySegment outSeg = arena.allocate(ValueLayout.JAVA_FLOAT, dim);
                String prompt = "text-matching: Testing libargus extended Jina embedding extraction.";
                int written = ctx.extractEmbeddings(arena, prompt, outSeg);
                assertEquals(dim, written);

                float[] floats = ctx.extractEmbeddings(prompt);
                assertNotNull(floats);
                assertEquals(dim, floats.length);
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testBitmapMergeable() {
        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rgbData = arena.allocate(16 * 16 * 3);
            try (ArgusBitmap bitmap = ArgusBitmap.fromRgb(16, 16, rgbData)) {
                assertNotNull(bitmap);
                assertDoesNotThrow(() -> bitmap.setMergeable(true));
                assertDoesNotThrow(() -> bitmap.setMergeable(false));
            }
            try (ArgusVideoItem item = new ArgusVideoItem()) {
                assertDoesNotThrow(() -> item.setMergeable(true));
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testEmbeddingGemma2ProjectedDimensions() {
        Path root = Paths.get(".").toAbsolutePath();
        while (root != null && !Files.exists(root.resolve("tests/data/tiny-gemma-embed2.gguf"))) {
            root = root.getParent();
        }
        assertNotNull(root, "tests/data/tiny-gemma-embed2.gguf not found");
        Path gemma2Path = root.resolve("tests/data/tiny-gemma-embed2.gguf");

        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined()) {
            ArgusModel model = ArgusModel.load(arena, gemma2Path, 0, false);
            assertEquals(16, model.nEmbd(), "nEmbd() must return projected output dimension (16)");
            assertEquals(16, model.nEmbdOut(), "nEmbdOut() must return projected output dimension (16)");
            assertEquals(32, model.nEmbdInp(), "nEmbdInp() must return internal backbone dimension (32)");
            assertEquals(256L, model.kvBytesPerToken(1, 1), "kvBytesPerToken(F16, F16) must use nEmbdInp (32) rather than nEmbdOut (16)");
            assertEquals(-1L, model.kvBytesPerToken(-1, 1), "kvBytesPerToken must reject invalid typeK");
            assertEquals(model.modelSize() + 2560L, model.estimateVramBytes(10, 1, 1));

            ArgusContextConfig config = new ArgusContextConfig.Builder(128)
                .cpuThreads(2)
                .embeddings(true)
                .causalAttn(false)
                .build();

            try (ArgusContext ctx = ArgusContext.init(arena, model, config)) {
                assertEquals(16, ctx.nEmbd());
                assertEquals(16, ctx.nEmbdOut());
                assertEquals(32, ctx.nEmbdInp());

                // gemma-embedding2 is a no-KV-cache architecture: canShift and shiftCacheSlot must return false
                assertFalse(ctx.canShift());
                assertFalse(ctx.shiftCacheSlot(0, 0, -1, -1));

                float[] vec = ctx.extractEmbeddings("Testing EmbeddingGemma2 projected output");
                assertNotNull(vec);
                assertEquals(16, vec.length);
                double sumSq = 0.0;
                for (float v : vec) {
                    assertFalse(Float.isNaN(v) || Float.isInfinite(v));
                    sumSq += (double) v * (double) v;
                }
                assertTrue(sumSq > 0.0, "EmbeddingGemma2 vector must have strictly positive energy");

                float[] vec2 = ctx.extractEmbeddings("Testing EmbeddingGemma2 projected output");
                assertArrayEquals(vec, vec2, 1e-6f);

                // Close Java model wrapper and verify retained native model dimension queries still succeed
                model.close();
                assertTrue(model.isClosed());
                assertEquals(16, ctx.nEmbdOut());
                assertEquals(32, ctx.nEmbdInp());
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testShiftCacheSlotSlidingWindowRingBuffer() {
        Path root = Paths.get(".").toAbsolutePath();
        while (root != null && !Files.exists(root.resolve("tests/data/tiny.gguf"))) {
            root = root.getParent();
        }
        assertNotNull(root, "tests/data/tiny.gguf not found");
        Path modelPath = root.resolve("tests/data/tiny.gguf");

        ArgusBackend.init();
        try (Arena arena = Arena.ofConfined();
             ArgusModel model = ArgusModel.load(arena, modelPath, 0, false)) {

            assertEquals(32, model.nEmbd());
            assertEquals(32, model.nEmbdOut());
            assertEquals(32, model.nEmbdInp());

            ArgusContextConfig config = new ArgusContextConfig.Builder(64)
                .cpuThreads(2)
                .build();

            try (ArgusContext ctx = ArgusContext.init(arena, model, config)) {
                assertTrue(ctx.canShift());
                assertTrue(ctx.shiftCacheSlot(0, 0, -1, 0), "delta == 0 must be a valid no-op");
                assertFalse(ctx.shiftCacheSlot(0, 2, -1, -5), "Shifting below position 0 must be rejected");
                assertThrows(IllegalArgumentException.class, () -> ctx.shiftCacheSlot(-1, 0, -1, -1));

                // Decode 6 tokens at [0..5]
                MemorySegment promptSeg = arena.allocate(ValueLayout.JAVA_INT, 6);
                int[] promptTokens = { 1, 4, 5, 6, 7, 8 };
                for (int i = 0; i < promptTokens.length; i++) {
                    promptSeg.setAtIndex(ValueLayout.JAVA_INT, i, promptTokens[i]);
                }
                assertEquals(0, ctx.decodeBatch(promptSeg, 6, 0, 0, true));
                assertEquals(0, ctx.getSeqPosMin(0));
                assertEquals(5, ctx.getSeqPosMax(0));

                // Sample token and decode continuation at pos 6
                int sampled = ctx.sampleToken(0, 0.0f, 1.1f);
                assertTrue(sampled >= 0);
                MemorySegment contSeg = arena.allocate(ValueLayout.JAVA_INT, 1);
                contSeg.setAtIndex(ValueLayout.JAVA_INT, 0, sampled);
                assertEquals(0, ctx.decodeBatch(contSeg, 1, 6, 0, true));
                assertEquals(6, ctx.getSeqPosMax(0));
                assertEquals(1, ctx.getSamplerHistoryCount(0));

                // Reject positive shift that would exceed nCtx (6 + 58 >= 64)
                assertFalse(ctx.shiftCacheSlot(0, 0, -1, 58));

                // Evict [2, 4) and shift [4, -1) left by -2
                assertTrue(ctx.clearCacheSlot(0, 2, 4));
                assertTrue(ctx.shiftCacheSlot(0, 4, -1, -2));
                assertEquals(0, ctx.getSeqPosMin(0));
                assertEquals(4, ctx.getSeqPosMax(0));
                assertEquals(1, ctx.getSamplerHistoryCount(0));

                // Continue decoding at startPos = 5
                contSeg.setAtIndex(ValueLayout.JAVA_INT, 0, 9);
                assertEquals(0, ctx.decodeBatch(contSeg, 1, 5, 0, true));
                assertEquals(5, ctx.getSeqPosMax(0));
                assertTrue(ctx.sampleToken(0, 0.0f, 1.1f) >= 0);
            }
        } finally {
            ArgusBackend.free();
        }
    }

    @Test
    public void testV210ParityLoadFdGenerateAndPrimitiveOverloads() throws Exception {
        Path root = Paths.get(".").toAbsolutePath();
        while (root != null && !Files.exists(root.resolve("tests/data/tiny-embed.gguf"))) {
            root = root.getParent();
        }
        assertNotNull(root, "tests/data/tiny-embed.gguf not found");
        Path modelPath = root.resolve("tests/data/tiny-embed.gguf");

        ArgusBackend.init();
        try {
            assertThrows(IllegalArgumentException.class, () -> ArgusModel.loadFd(-1, 0, false));
            assertThrows(ArgusNativeException.class, () -> ArgusModel.loadFd(999999, 0, false));

            try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(modelPath.toFile(), "r")) {
                raf.seek(64);
                java.lang.reflect.Field fdField = java.io.FileDescriptor.class.getDeclaredField("fd");
                fdField.setAccessible(true);
                int fd = fdField.getInt(raf.getFD());

                try (ArgusModel fdModel = (fd >= 0)
                        ? ArgusModel.loadFd(fd, 0, false)
                        : ArgusModel.load(modelPath, 0, false)) {
                    assertTrue(raf.getFD().valid(), "Caller FD must remain valid after loadFd");
                    assertEquals(32, fdModel.nEmbd());

                    byte[] pieceBytes = fdModel.tokenToPieceBytes(4);
                    assertTrue(pieceBytes.length > 0);
                    byte[] intoBuf = new byte[64];
                    int written = fdModel.tokenToPieceInto(4, intoBuf, 2, 32);
                    assertEquals(pieceBytes.length, written);
                    for (int i = 0; i < written; i++) {
                        assertEquals(pieceBytes[i], intoBuf[2 + i]);
                    }

                    ArgusContextConfig cfg = new ArgusContextConfig.Builder(128)
                        .cpuThreads(2)
                        .embeddings(true)
                        .build();
                    try (ArgusContext ctx = ArgusContext.init(fdModel, cfg)) {
                        int[] tokens = ctx.tokenize("Hello world", true);
                        assertEquals(0, ctx.decodeBatch(tokens, tokens.length, 0, 0, true));
                        assertEquals(0, ctx.primeSampler(0, tokens, tokens.length));

                        float[] outEmbd = new float[32];
                        ctx.clearCacheSlot(0, 0, -1);
                        assertEquals(32, ctx.evalEmbeddings(tokens, tokens.length, 0, outEmbd));

                        java.util.List<String> pieces = new java.util.ArrayList<>();
                        String generated = ctx.generate("Hello", 3, ArgusSamplerConfig.greedy(), pieces::add);
                        assertNotNull(generated);
                        assertEquals(String.join("", pieces), generated);
                    }
                }
            }
        } finally {
            ArgusBackend.free();
        }
    }
}


