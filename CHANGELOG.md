# Changelog

All notable changes to `libargus` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.5.0] - 2026-12-09

### Added
- **Standalone Published Synthetic Fixtures (`cc.projectargus:libargus-test-fixtures:2.5.0`):**
  - Published `cc.projectargus.libargus.testfixtures.ArgusSyntheticTestFixtures` as a first-class `--release 17` Maven Central artifact (pure `java.base`, zero `java.desktop` / `javax.imageio` / `javax.sound`, Android API 26+ compatible) with full Sources and Javadoc JARs.
  - Replaced `BufferedImage`/`ImageIO` PNG synthesis with a byte-deterministic pure-`java.base` PNG encoder (`Deflater` + `CRC32`) and delegated WAV synthesis to `ArgusAudioCodec`.
  - Added `generateTinyEmbeddingModel(Path)`, `generateTinyGemmaEmbedding2Model(Path)`, and `generateTestVideoY4m(Path, String)` for 100% offline modality coverage (Causal LLM, Bidirectional & Projected Embeddings, Vision/Audio/Video Multimodal, Whisper ASR, and Spectral Vocoder TTS).
- **Promoted Public Primitives in `:libargus-common` (`--release 17`, Android API 26+):**
  - `cc.projectargus.libargus.security.ArgusMediaSecurity`: Immutable fail-safe `Policy` + static helpers for bounded Base64 decoding, binary payload checks, and local-file sandbox confinement (`URI` and `Path` overloads).
  - `cc.projectargus.libargus.text.ArgusThinkingParser`: Generalized BPE-boundary-safe reasoning FST supporting custom tags (e.g. `<think>`/`</think>`, Gemma 4 `<|thought|>`/`<|/thought|>`, `<|channel>thought`/`<channel|>`), optional non-accumulating O(tag-length) streaming mode, `reset(boolean)`, and dual-consumer overloads.
  - `cc.projectargus.libargus.text.ArgusUtf8StreamDecoder` & `ArgusStopSequenceDetector`: Graduated out of `.internal` into the stable public `cc.projectargus.libargus.text` package.
  - `cc.projectargus.libargus.audio.ArgusAudioCodec`: Pure-Java RIFF/WAVE + raw PCM codec, public arbitrary-rate `resample(float[], int, int)`, slice-aware `encodeMonoPcm16Wav(float[], int, int, int)`, and zero-copy `padForWhisperMinWindow(float[], int)`.
- **Ownership-Transfer Video Frame Extraction:** Added `ArgusVideoItem#takeBitmap()` identically across `:libargus-core` (Panama FFM) and `:libargus-jni` (JNI), atomically transferring `ArgusBitmap` ownership under `lifecycleLock.writeLock()` so callers can retain frames across reusable `ArgusVideoItem` iterations without deprecation warnings.
- **Automated GitHub Release Notes:** Added `scripts/release/changelog.py` + `preflight.py` verification + `publish.py`/`destinations.py` integration to include the exact version's `CHANGELOG.md` release notes automatically in published GitHub Releases while preserving the machine-readable `argus-state` provenance marker.

### Changed
- **Audio DSP Upgrade:** Upgraded `ArgusAudioCodec` resampling from unweighted integer-window averaging (which introduced periodic phase/gain modulation at 44.1 kHz → 16 kHz) to an L1-cache-resident (~12.3 KB static LUT, $M = 12$ lobes, $\beta = 6.5$, $f_c = 0.90$) Kaiser-windowed sinc FIR filter achieving > 50 dB anti-aliasing stopband rejection and unity DC gain with zero runtime `Math.sin()` calls.
- **Audio Container Spec Compliance:** `ArgusAudioCodec` now handles RIFF/WAVE files with `data` appearing before `fmt `, validates all 14 fixed trailing bytes of `WAVE_FORMAT_EXTENSIBLE` SubFormat GUIDs, enforces saturating decoded memory limits without a 16 MiB floor bypass, and supports `;rate=<hz>` and `;endianness=big` on raw PCM MIME hints.
- **`:libargus-langchain4j` DRY Consolidation:** Removed duplicate package-private `LibArgusThinkingParser` and `LibArgusAudioCodec`, delegated `LibArgusMediaSupport` / `LibArgusAudioTranscriptionModel` / `LibArgusTextToSpeechModel` directly to `:libargus-common`, and migrated video frame loops off deprecated `ArgusVideo#readNext()` onto `ArgusVideoItem#takeBitmap()`.
- **Build & Release Pipeline Hardening:** Isolated internal Markdown doctest tooling into unpublished `:libargus-doctest-harness`, gated Maven publishing/signing/NMCP to an explicit `publishedJavaModules` allowlist, eliminated cross-project Gradle `evaluationDependsOn` / `sourceSets["test"].output` hacks, derived candidate JAR (`39`) and release asset (`47` manifest / `49` GitHub) counts dynamically from `catalog.py`, and updated `scripts/AllocationProbe.java` to profile the recycled `ArgusVideoItem` path.

### Security
- **Windows UNC / SMB SSRF Defense (`ArgusMediaSecurity`):** Rejected non-empty URI authorities/hosts (`file://host/share`), queries, fragments, and raw UNC paths (`\\host\share`).
- **TOCTOU-Hardened Local File Reads:** Replaced unbounded `Files.readAllBytes` with `Files.newInputStream(..., LinkOption.NOFOLLOW_LINKS)` capped at `maxMediaBytes + 1` bytes.
- **Base64 OOM & MIME Precision:** Eliminated pre-check `data:` prefix `substring`/`toLowerCase` heap spikes and replaced approximate length checks with a zero-allocation exact 2-pass Base64 decoder (eliminating ~2.6% false rejections on legal MIME-wrapped payloads at exact `maxMediaBytes`).
- **CWE-209 Path Redaction & Existence-Oracle Collapse:** Omitted resolved host paths from `SecurityException` messages and collapsed non-existent out-of-root paths into the same redacted confinement error.

### Fixed
- **TTS Voice-Seed `0` / `Integer.MIN_VALUE` Edge Case:** Clamped zero-masked string hashes (`"polygenelubricants"`, `"f5a5a608"`) in `LibArgusTextToSpeechModel#resolveVoiceSeed` to `1` so non-numeric voice names never silently fall back to non-deterministic `LLAMA_DEFAULT_SEED`, and documented the `voice_seed <= 0` contract in `include/libargus.h`.
- **`ArgusVideo#readNext(ArgusVideoItem)` Error Hygiene:** Cleared stale carrier state on non-EOF native errors across both `:libargus-core` and `:libargus-jni`.
- **Native Mutation Harness Drift:** Updated stale `gate_cv.wait_for` expectations in `scripts/release/mutation_check.py` to match `tests/test_concurrency.cc`'s deadline assertion so all 6 native fault-injection checks pass.

### Deprecated
- `cc.projectargus.libargus.internal.ArgusUtf8StreamDecoder` and `cc.projectargus.libargus.internal.ArgusStopSequenceDetector` are annotated `@Deprecated(since = "2.5.0", forRemoval = true)` and retained as thin forwarding shims delegating to `cc.projectargus.libargus.text.*` for 100% binary and source compatibility with `2.4.0`.

---

## [2.4.0] - 2026-11-15

### Added
- Upgraded `:libargus-langchain4j` to **LangChain4j `1.23.0`** (remediating transitive Jackson 2.18.x CVEs via 2.22.4) while preserving pure `--release 17` / Android API 26+ bytecode.
- Added `LibArgusAudioTranscriptionModel` (Whisper ASR with sub-1.0s silence window padding), `LibArgusTextToSpeechModel` (Speech-LLM + WavTokenizer synthesis), and pure-Java RIFF/WAVE + PCM audio decoding/encoding.
- Added `<think>...</think>` reasoning separation (`returnThinking`), bounded `VideoContent` ingestion, `ArgusAbortFlag`-backed `StreamingHandle`, `PartialResponseContext` dispatch, `ChatModelListener`/`EmbeddingModelListener` observability, `EmbeddingInputType` + Matryoshka dimensions, and GPU-affinity-safe `CompletableFuture` + `Flow.Publisher` async execution.
- Migrated macOS Apple Silicon CI runner from retired `macos-14` to `macos-26` and linked the Spring Boot 3.5 + LangChain4j 1.23.0 reference workbench.

---

## [2.3.1] - 2026-10-22

### Fixed
- Guarded POSIX `FileDescriptor.fd` reflection on Windows JVMs inside Android FD doctest shims.

---

## [2.3.0] - 2026-10-22

### Added
- Introduced `:libargus-langchain4j` (`ChatModel`, `StreamingChatModel`, `EmbeddingModel`, `TokenCountEstimator`) working over both `:libargus-core` and `:libargus-jni`.
- Added executable Markdown doctest runner (`ArgusDocSnippetRunner`) and deterministic synthetic neural fixtures (`tiny-whisper.bin`, `tiny-mmproj-omni.gguf`, `tiny-vocoder.gguf`, `tiny-causal-260.gguf`).

---

## [2.2.0] - 2026-10-20

### Changed
- Consolidated shared pure-Java primitives into `:libargus-common` (`ArgusTextGenerator`, `ArgusStopSequenceDetector`, `ArgusSequenceSlotPool`, `ArgusCommonValidation`) with full `generateUntil` and array-slice parity across Panama FFM and JNI.
- Split repository documentation into `AGENTS.md` and focused guides under `docs/`.

---

## [2.1.1] - 2026-10-20

### Fixed
- Bridged Windows `ucrtbase` file descriptors into the static CRT via `DuplicateHandle` and contained UCRT invalid-FD parameter traps in `argus_model_load_fd`.

---

## [2.1.0] - 2026-10-19

### Added
- Compiled JNI bridge (`src/jni/argus_jni.cc`) directly into the single unified `libargus` shared binary with Android 16 KB page-size alignment flags and macOS export lists.
- Published `:libargus-common` (`--release 17`) and `:libargus-jni` (`--release 17` / Android API 26+) to Maven Central with 100% API parity against `:libargus-core` (Panama FFM), including `ArgusModel.loadFd`, `ArgusUtf8StreamDecoder`, zero-copy `DirectByteBuffer` overloads, and Standard UTF-8 `byte[]` JNI transport.
- Retargeted all 8 `:libargus-native-*` SPI provider artifacts to `--release 17` and eliminated `GetPrimitiveArrayCritical` GC-pinning stalls.

---

## [2.0.6] - 2026-10-17

### Fixed
- Enabled MSVC `/EHs` exception unwinding across `extern "C"` boundaries on Windows and short-circuited synthetic TTS test tokenization.

---

## [2.0.5] - 2026-10-16

### Fixed
- Resolved KV cache sizing against `argus_model_n_embd_inp` with quantization validation and 64-bit overflow checks in `argus_model_estimate_vram_bytes`.
- Installed RAII Sequence-0 cleanup guards and pre-vocoder workspace validation in `argus_synthesize_speech_n`.
- Pruned invalidated KV cells `[n_past, -1)` and committed sampler history while preserving primed tokens (`kv_pos == -1`) in `argus_eval_multimodal_chunks`.
- Fixed exact-fit bounded UTF-8 copy-out (`argus_utf8_truncate_incomplete_tail`) and unified `argus_audio_context` under `argus_guard` and `argus_execution_lock`.

---

## [2.0.4] - 2026-10-15

### Added & Fixed
- Added `argus_kv_cache_seq_add` / `ArgusContext.shiftCacheSlot` with synchronized draft context and sampler `kv_pos` tracking.
- Resolved projected embedding dimensions via `llama_model_n_embd_out` (`nEmbdOut` / `nEmbdInp`) and added the `tiny-gemma-embed2.gguf` fixture.
- Replaced `llama_batch_init`/`free` with RAII contiguous-slab `argus_owned_batch` and wrapped TTS sampler/vocoder handles in RAII scope guards.
- Hardened release publish global concurrency, monotonic `make_latest` semantics, and tag provenance inspection.

---

## [2.0.3] - 2026-10-13

### Fixed
- Enforced side-effect-free preflight validation in `argus_eval_embeddings` and `argus_decode_batch` before any KV/sampler mutation.
- Eliminated trailing NUL byte injection in Java `String` tokenization via zero-allocation off-heap UTF-8 slicing (`ArgusValidation.allocateUtf8Text`).
- Hardened `llama_batch_init` scratch allocation error paths against `malloc` failures.

---

## [2.0.2] - 2026-10-13

### Added & Fixed
- Added atomic `argus_eval_embeddings` / `ArgusContext.evalEmbeddings` holding the context mutex across preflight, KV prune, chunked decode, and copy-out, with generational `embedding_generation` ownership tracking.
- Preallocated context-owned `batch_scratch` for zero-allocation steady-state token chunking and added `tokenize(String, boolean)` convenience overloads.
- Hardened Panama FFM tokenizer retry math against `Integer.MIN_VALUE` negation overflow (CWE-190).

---

## [2.0.1] - 2026-10-12

### Added & Fixed
- Added `ARGUS_ERROR_INVALID_STATE (10)`, guarded `argus_context_set_causal_attn` against active KV states or attached drafters, and added zero-allocation `ArgusContext.evalEmbeddings(MemorySegment, int, MemorySegment)`.
- Hardened `ArgusBackend` retired-arena reaper handoff and sequence embedding validity tracking (`has_embeddings`).

---

## [2.0.0] - 2026-10-12

### Added & Changed
- Pinned upstream `llama.cpp` to `b11576` (`358a420ec`) and `whisper.cpp` to `v1.9.5` (`d1be6fde1`), adding `EmbeddingGemma 2` (`gemma-embedding2`) support and unified GGML 0.21.0 layouts.
- Expanded `argus_perf_timings_t` to 56 bytes (8-byte aligned) with `n_reallocs_same` and `n_reallocs_diff` reallocation counters.
- Added bidirectional non-causal attention controls (`argus_context_set_causal_attn` / `ArgusContextConfig.Builder.causalAttn`), high-level `ArgusContext.extractEmbeddings`, and temporal video frame merging (`argus_bitmap_set_mergeable` / `ArgusVideoItem.setMergeable`).

---

## [1.x] - 2026-08-10 to 2026-10-12

Summary of major `v1.x` milestones (see [GitHub Releases](https://github.com/ProjectArgus-cc/libargus.cc/releases) for per-patch release history):
- **`v1.9.0`–`v1.9.5`:** Hybrid/recurrent topology introspection (`isHybrid`, `isRecurrent`, `isDiffusion`, `canShift`), atomic `-3` rollback rejection, zero-rollback sequence slot forking (`forkSlot`/`freeSlot`) with clone-pool partitioning, and strict Panama upcall quiescence hardening.
- **`v1.8.0`:** Structured diagnostic logging (`ARGUS_LOG_*`, `LIBARGUS_LOG_LEVEL`, exception-contained log callbacks), `ArgusPerfTimings`, and stream-isolated classifier verification.
- **`v1.7.0`–`v1.7.11`:** `AbstractNativeResource` read/write handle leasing, Panama `CRITICAL_ALLOWLIST`, independent native model refcounting, canonical ABI header hashing, isolated MSVC static runtime on Windows, and sealed cryptographic release candidates (`manifest.json` + 8-target matrix).
- **`v1.6.0`–`v1.6.5`:** M-RoPE / automagic KV prefix rollback, persistent zero-allocation per-slot sampler chains, coordinate-decoupled `kv_pos` history, monotonic RNG continuity, and speculative KV synchronization.
- **`v1.0.0`–`v1.5.2`:** Initial stable C ABI + Project Panama FFM release, modular OS × accelerator SPI native classifiers, Maven Central Portal publication, KV-cache VRAM budgeting (`kvBytesPerToken`, `estimateVramBytes`), dynamic CPU thread scaling (`setNThreads`), auto-chunked prefill, and cooperative cancellation (`ArgusAbortFlag`).

[2.5.0]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.4.0...v2.5.0
[2.4.0]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.3.1...v2.4.0
[2.3.1]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.3.0...v2.3.1
[2.3.0]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.1.1...v2.2.0
[2.1.1]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.0.6...v2.1.0
[2.0.6]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.0.5...v2.0.6
[2.0.5]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.0.4...v2.0.5
[2.0.4]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.0.3...v2.0.4
[2.0.3]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.0.2...v2.0.3
[2.0.2]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.0.1...v2.0.2
[2.0.1]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/ProjectArgus-cc/libargus.cc/compare/v1.9.5...v2.0.0
