/**
 * @file libargus.h
 * @brief Unified unmanaged C API for Vision, Audio, Speech-to-Text,
 *        and LLM execution, engineered for allocation-free steady-state
 *        inference paths where documented.
 * @version 2.5.0
 * 
 * libargus provides an optimized, model-agnostic unmanaged orchestration layer over 
 * GGML compute primitives. This file defines a strict, flat C Application Binary 
 * Interface (ABI) featuring deterministic structural memory tracking for modern 
 * off-heap Java/JVM Project Panama binding frameworks.
 * 
 * Copyright (c) 2026 Project Argus Open-Source Core.
 */

#ifndef LIBARGUS_H
#define LIBARGUS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #if defined(ARGUS_BUILDING_DLL)
    #define ARGUS_API __declspec(dllexport)
  #else
    #define ARGUS_API __declspec(dllimport)
  #endif
#else
  #if defined(__GNUC__) || defined(__clang__)
    #define ARGUS_API __attribute__((visibility("default")))
  #else
    #define ARGUS_API
  #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

// =========================================================================
// Opaque Structural Core Context Types
// =========================================================================

/**
 * @brief Opaque handler representing loaded GGUF model weights in memory.
 */
typedef struct argus_model argus_model_t;

/**
 * @brief Opaque handler representing an active execution session context.
 */
typedef struct argus_context argus_context_t;

/**
 * @brief Opaque handler representing the active Whisper ASR processing runtime.
 */
typedef struct argus_audio_context argus_audio_context_t;

/**
 * @brief Opaque reference-counted atomic cancellation object.
 */
typedef struct argus_abort_flag argus_abort_flag_t;

// =========================================================================
// Error Handling & Diagnostic Status
// =========================================================================

/**
 * @brief Structured error status codes exposed across the unmanaged C ABI boundary.
 */
typedef enum argus_error_code {
    ARGUS_SUCCESS                = 0,  /**< Operation completed successfully */
    ARGUS_ERROR_INVALID_ARGUMENT = 1,  /**< Null pointer, out-of-range dimension, or invalid count */
    ARGUS_ERROR_OUT_OF_MEMORY    = 2,  /**< Native host or device allocation failure */
    ARGUS_ERROR_BACKEND          = 3,  /**< Device driver or compute backend failure */
    ARGUS_ERROR_MODEL_LOAD       = 4,  /**< GGUF weight parsing or compatibility error */
    ARGUS_ERROR_DECODE           = 5,  /**< Compute graph evaluation failure */
    ARGUS_ERROR_CANCELLED        = 6,  /**< Evaluation was aborted via cancellation handle */
    ARGUS_ERROR_BUSY             = 7,  /**< Resource is currently locked or cannot be released */
    ARGUS_ERROR_INTERNAL         = 8,  /**< Uncaught native runtime error */
    ARGUS_ERROR_ROLLBACK_FAILED  = 9,  /**< KV cache sequence rollback rejected by model topology */
    ARGUS_ERROR_INVALID_STATE    = 10  /**< Operation is invalid for current resource, context, or sequence state */
} argus_error_code_t;

#define ARGUS_DECODE_SUCCESS          0
#define ARGUS_DECODE_ERROR           -1
#define ARGUS_DECODE_CANCELLED       -2
#define ARGUS_DECODE_ROLLBACK_FAILED -3

/**
 * @brief Retrieves the last error code recorded on the calling thread.
 * @return Thread-local error status code.
 */
ARGUS_API argus_error_code_t argus_last_error_code(void);

/**
 * @brief Retrieves the last error diagnostic message recorded on the calling thread.
 * @return Null-terminated diagnostic string (thread-local fixed storage).
 */
ARGUS_API const char * argus_last_error_message(void);

/**
 * @brief Copies the last error diagnostic message into caller-provided bounded memory.
 * @param out Destination character buffer
 * @param capacity Maximum byte capacity of destination buffer
 * @return Number of characters copied excluding terminator, or -1 on invalid argument.
 */
ARGUS_API int32_t argus_last_error_message_copy(char * out, int32_t capacity);

/**
 * @brief Clears the last error state recorded on the calling thread.
 */
ARGUS_API void argus_clear_error(void);

// =========================================================================
// Diagnostic Logging & Verbosity Control
// =========================================================================

/**
 * @brief Diagnostic log level matching ggml severity tiers.
 */
typedef enum argus_log_level {
    ARGUS_LOG_NONE  = 0, /**< Completely silent; no log emissions */
    ARGUS_LOG_DEBUG = 1, /**< Fine-grained diagnostic and debug telemetry */
    ARGUS_LOG_INFO  = 2, /**< Informational status (e.g. model geometry, timings) */
    ARGUS_LOG_WARN  = 3, /**< Warning conditions */
    ARGUS_LOG_ERROR = 4, /**< Critical errors and execution failures */
    ARGUS_LOG_CONT  = 5  /**< Continuation chunk of previous log line */
} argus_log_level_t;

/**
 * @brief User-defined callback signature for custom log routing.
 *
 * @param level Severity level of the log message.
 * @param text Null-terminated text buffer containing the formatted log fragment.
 * @param user_data Opaque pointer supplied during registration.
 */
typedef void (*argus_log_callback_t)(argus_log_level_t level, const char * text, void * user_data);

/**
 * @brief Sets the global minimum log severity threshold.
 *
 * Messages below this severity tier are discarded with zero I/O overhead.
 * Defaults to ARGUS_LOG_WARN (or respects environment variable LIBARGUS_LOG_LEVEL / ARGUS_LOG_LEVEL).
 *
 * @param level The minimum severity tier to process. Set to ARGUS_LOG_NONE to silence completely.
 */
ARGUS_API void argus_set_log_level(argus_log_level_t level);

/**
 * @brief Retrieves the active global minimum log severity threshold.
 * @return Current log level threshold.
 */
ARGUS_API argus_log_level_t argus_get_log_level(void);

/**
 * @brief Registers a custom log handler callback.
 *
 * If callback is NULL, output matching the active log level threshold is routed to stderr.
 *
 * @note Asynchronous Replacement Contract:
 * Replacing or unregistering a callback does not act as a synchronous quiescence barrier
 * for concurrent native dispatch. Log dispatch snapshots the active callback and user_data
 * under internal mutex synchronization and invokes the handler outside the mutex.
 * Consequently, invocations that captured the prior registration may continue executing
 * after this function returns. The caller must guarantee that the previous callback code
 * (or foreign-function upcall stub trampoline) and user_data context memory remain valid
 * until argus_log_in_flight_count() reaches 0.
 *
 * @param callback Target handler function, or NULL to restore default stderr formatting.
 * @param user_data Opaque caller context forwarded to every invocation.
 */
ARGUS_API void argus_set_log_callback(argus_log_callback_t callback, void * user_data);

/**
 * @brief Returns the number of log callback invocations currently in flight across native threads.
 *
 * Used by foreign-function bridges (e.g. Java Project Panama FFM) and unmanaged callers to ensure
 * executable upcall stubs, unmanaged closures, and user_data allocations remain valid until
 * native execution has completely quiesced.
 *
 * @return Count of concurrent callback executions actively in progress.
 */
ARGUS_API int32_t argus_log_in_flight_count(void);

// =========================================================================
// Compile-Time Build Capability Bitmasks
// =========================================================================

#define ARGUS_FEATURE_CPU    (1ULL << 0)  /**< CPU baseline backend enabled */
#define ARGUS_FEATURE_CUDA   (1ULL << 1)  /**< NVIDIA CUDA acceleration compiled */
#define ARGUS_FEATURE_HIP    (1ULL << 2)  /**< AMD ROCm/HIP acceleration compiled */
#define ARGUS_FEATURE_VULKAN (1ULL << 3)  /**< Vulkan compute acceleration compiled */
#define ARGUS_FEATURE_METAL  (1ULL << 4)  /**< Apple Silicon Metal acceleration compiled */

/**
 * @brief Retrieves the compiled acceleration features bitmask of the native binary.
 * @return Bitmask combining ARGUS_FEATURE_* flags.
 */
ARGUS_API uint64_t argus_build_features(void);

/** Copies newline-separated key=value build identity into a bounded buffer.
 * Returns required bytes excluding NUL; truncates and terminates if capacity > 0.
 * out=NULL, capacity=0 queries length. Invalid arguments return -1.
 * Does not initialize any backend. */
ARGUS_API int32_t argus_build_info_copy(char * out, int32_t capacity);


// =========================================================================
// Memory-Aligned Configuration & Transaction Layouts
// =========================================================================

/**
 * @brief GGML tensor type representations for KV cache quantization settings.
 */
typedef enum argus_kv_type {
    ARGUS_KV_TYPE_F16  = 0,  /**< 16-bit float (default) */
    ARGUS_KV_TYPE_Q8_0 = 8,  /**< 8-bit quantization */
    ARGUS_KV_TYPE_Q4_0 = 2,  /**< 4-bit quantization (type 0) */
    ARGUS_KV_TYPE_Q4_1 = 3,  /**< 4-bit quantization (type 1) */
} argus_kv_type_t;

/**
 * @brief Parameters for configuring and loading the GGUF model weights.
 */
typedef struct argus_model_params {
    const char * model_path;              /**< Path to the target GGUF file (8 bytes) */
    int32_t      gpu_layers;              /**< Compute layers offloaded to VRAM (4 bytes) */
    bool         use_mlock;               /**< Force OS page locking (1 byte) */
    uint8_t      reserved_padding[3];     /**< Align struct layout boundary (3 bytes) */
} argus_model_params_t;

/**
 * @brief Parameters for configuring the execution session context.
 */
typedef struct argus_context_params {
    const argus_model_t * draft_model;     /**< Optional draft model for speculative decoding (8 bytes) */
    int32_t               context_length;  /**< Context allocation capacity (4 bytes) */
    int32_t               cpu_threads;     /**< Threads reserved for calculations (4 bytes) */
    int32_t               type_k;          /**< Key cache quantization format (argus_kv_type_t) (4 bytes) */
    int32_t               type_v;          /**< Value cache quantization format (argus_kv_type_t) (4 bytes) */
    int32_t               spec_draft_n_max;/**< Max speculative draft tokens to check (4 bytes) */
    int32_t               u_batch;         /**< Physical micro-batch size (0 = default/auto) (4 bytes) */
    int32_t               n_seq_max;       /**< Maximum sequence slots (0 = auto-detect) (4 bytes) */
    bool                  enable_draft_mtp;/**< Enable Multi-Token Prediction draft head (1 byte) */
    bool                  embeddings;      /**< Enable embeddings output (1 byte) */
    bool                  kv_unified;      /**< Dynamic KV cache sharing across sequences (1 byte) */
    uint8_t               reserved_padding[1];/**< Struct alignment padding (1 byte) */
} argus_context_params_t;

/**
 * @brief Parameters for configuring the Whisper speech-to-text decoder context.
 */
typedef struct argus_audio_params {
    const char * whisper_model_path;      /**< Path to the Whisper model file (8 bytes) */
    int32_t      cpu_threads;             /**< Thread allocation cap for acoustic math (4 bytes) */
    int32_t      gpu_layers;              /**< Total encoder/decoder blocks shifted to GPU space (4 bytes) */
} argus_audio_params_t;

/**
 * @brief Transactional payload metadata representing an evaluation turn batch step.
 */
typedef struct argus_token_batch {
    const int32_t      * tokens;               /**< Pointer targeting an aligned array of token IDs (8 bytes) */
    int32_t              n_tokens;             /**< Token count to evaluate (4 bytes) */
    int32_t              start_pos;            /**< Offsets in KV cache (4 bytes) */
    int32_t              seq_id;               /**< Target sequence slot tracking ID (4 bytes) */
    bool                 request_logits;       /**< Evaluate output logits on terminal slot (1 byte) */
    uint8_t              reserved_padding[3];  /**< Alignment padding securing 4-byte boundaries (3 bytes) */
    argus_abort_flag_t * abort_flag;           /**< Optional pointer targeting a native atomic cancellation handle (8 bytes) */
} argus_token_batch_t;

/**
 * @brief Parameters for configuring the multimodal projector.
 */
typedef struct argus_multimodal_params {
    const char * mmproj_path;             /**< Path to the GGUF mmproj file (8 bytes) */
    int32_t      cpu_threads;             /**< Thread allocation cap for projection (4 bytes) */
    bool         use_gpu;                 /**< Enable GPU offloading of projector (1 byte) */
    uint8_t      reserved_padding[3];     /**< Align struct layout boundary (3 bytes) */
} argus_multimodal_params_t;

/**
 * @brief Representation of a single token logit steering bias.
 */
typedef struct argus_logit_bias {
    int32_t token;                        /**< Target vocabulary token ID (4 bytes) */
    float   bias;                         /**< Logit adjustment bias weight multiplier (4 bytes) */
} argus_logit_bias_t;

/**
 * @brief Extended sampling configuration parameters.
 */
typedef struct argus_sampler_params {
    float    temperature;          /**< Entropy control value (<= 0.0f = greedy) (4 bytes) */
    float    repeat_penalty;       /**< Repetition penalty factor (<= 1.0f = disabled) (4 bytes) */
    int32_t  repeat_last_n;        /**< Last n tokens to penalize (0 = default 64) (4 bytes) */
    float    frequency_penalty;    /**< Frequency penalty factor (0.0f = disabled) (4 bytes) */
    float    presence_penalty;     /**< Presence penalty factor (0.0f = disabled) (4 bytes) */
    float    top_p;                /**< Nucleus sampling threshold (>= 1.0f = disabled) (4 bytes) */
    float    min_p;                /**< Minimum probability threshold (<= 0.0f = disabled) (4 bytes) */
    int32_t  top_k;                /**< Top-K sampling cap (<= 0 = disabled) (4 bytes) */
    float    dry_multiplier;       /**< DRY repetition penalty multiplier (0.0f = disabled) (4 bytes) */
    float    dry_base;             /**< DRY exponential base (1.75f default) (4 bytes) */
    int32_t  dry_allowed_length;   /**< DRY allowed n-gram length before penalty (2 default) (4 bytes) */
    int32_t  dry_penalty_last_n;   /**< DRY penalty lookback window (-1 = full context) (4 bytes) */
    uint32_t seed;                 /**< RNG seed for distribution sampling (0xFFFFFFFF = random) (4 bytes) */
    uint8_t  reserved_padding[4];  /**< Reserved bytes; struct size 56, alignment 4 (4 bytes) */
} argus_sampler_params_t;

/**
 * @brief Performance telemetry metrics for context execution turns.
 */
typedef struct argus_perf_timings {
    double   t_start_ms;          /**< Absolute start timestamp in milliseconds (8 bytes) */
    double   t_load_ms;           /**< Model loading duration in milliseconds (8 bytes) */
    double   t_p_eval_ms;         /**< Prompt prefill processing duration in milliseconds (8 bytes) */
    double   t_eval_ms;           /**< Autoregressive token evaluation duration in milliseconds (8 bytes) */
    int32_t  n_p_eval;            /**< Evaluated prompt token count (4 bytes) */
    int32_t  n_eval;              /**< Evaluated generation token count (4 bytes) */
    int32_t  n_reused;            /**< Reused graph compute iterations count (4 bytes) */
    int32_t  n_reallocs_same;     /**< Graph reallocations during inference with unchanged size (4 bytes) */
    int32_t  n_reallocs_diff;     /**< Graph reallocations during inference with changed size (4 bytes) */
    uint8_t  reserved_padding[4]; /**< Explicit reserved alignment padding securing 8-byte boundaries (4 bytes) */
} argus_perf_timings_t;

// =========================================================================
// 1. Process-Global Subsystem Lifecycle Control
// =========================================================================

/**
 * @brief Initializes process-wide unmanaged backends and loads device drivers.
 * Must be executed exactly once per runtime lifespan prior to model instantiations.
 * @return true if compute nodes are successfully prepared, false otherwise.
 */
ARGUS_API bool argus_backend_init(const char * custom_plugin_path);

/**
 * @brief Retrieves the compiled library version.
 * @return Null-terminated project version string (e.g. "0.2.3").
 */
ARGUS_API const char * argus_version(void);

/**
 * @brief Deallocates global hardware device links and cleans process space.
 */
ARGUS_API void argus_backend_free(void);

/**
 * @brief Checks if process-wide backends have been successfully initialized.
 * @return true if initialized, false otherwise.
 */
ARGUS_API bool argus_backend_is_initialized(void);

/**
 * @brief Gets the total count of registered hardware acceleration backends.
 * @return Total backend count.
 */
ARGUS_API int32_t argus_backend_get_count(void);

/**
 * @brief Gets the name of a registered hardware acceleration backend.
 * @param index Registry index.
 * @return Null-terminated driver registry name string.
 */
ARGUS_API const char * argus_backend_get_name(int32_t index);

// =========================================================================
// 2. Model & Context Lifecycle Managers
// =========================================================================

/**
 * @brief Loads a GGUF model from the specified parameters.
 * @param params Configurations detailing file path, mlock, and GPU offloading.
 * @return Opaque model pointer, or NULL on failure.
 */
ARGUS_API argus_model_t * argus_model_load(const argus_model_params_t * params);

/**
 * @brief Loads a GGUF model from an open OS file descriptor (e.g. Android SAF ParcelFileDescriptor or memfd).
 * Duplicates the file descriptor internally and closes the duplicated handle before returning;
 * the caller retains ownership of the original file descriptor.
 * @param fd Open POSIX/OS file descriptor with read access.
 * @param params Configurations detailing mlock and GPU offloading (model_path is ignored).
 * @return Opaque model pointer, or NULL on failure.
 */
ARGUS_API argus_model_t * argus_model_load_fd(int32_t fd, const argus_model_params_t * params);

/**
 * @brief Retains an active reference to the loaded GGUF model weights.
 * Thread-safe atomic operation.
 * @param model Reference model pointer.
 * @return true if successfully retained, false if model is NULL.
 */
ARGUS_API bool argus_model_retain(argus_model_t * model);

/**
 * @brief Releases a reference to the loaded GGUF model weights.
 * Deallocates underlying weights when ref count drops to zero.
 * @param model Reference model pointer.
 */
ARGUS_API void argus_model_release(argus_model_t * model);

/**
 * @brief Frees loaded GGUF model resources (delegates to argus_model_release).
 * @param model Reference model pointer.
 */
ARGUS_API void argus_model_free(argus_model_t * model);

/**
 * @brief Initializes an active execution session context on the model.
 * @param model Target loaded model.
 * @param params Context parameters (KV cache size, quantization, threads).
 * @return Opaque context session pointer, or NULL on failure.
 */
ARGUS_API argus_context_t * argus_context_init(argus_model_t * model, const argus_context_params_t * params);

/**
 * @brief Releases execution context structures.
 * @param ctx Target execution context.
 */
ARGUS_API void argus_context_free(argus_context_t * ctx);

/**
 * @brief Retrieves the primary model weights retained by this execution context.
 * Enables independent-context lifetime where context convenience queries (tokenization,
 * vocab lookup) operate directly on the context's retained model reference.
 * @param ctx Target execution context.
 * @return Retained model pointer, or NULL if context is invalid.
 */
ARGUS_API const argus_model_t * argus_context_get_model(const argus_context_t * ctx);

/**
 * @brief Sets CPU thread counts for an existing context session.
 * Automatically updates main evaluation, speculative draft, and vocoder contexts if present.
 * @param ctx Target execution context.
 * @param n_threads Number of threads for single-token generation decoding.
 * @param n_threads_batch Number of threads for prompt and batch token processing.
 */
ARGUS_API void argus_set_n_threads(argus_context_t * ctx, int32_t n_threads, int32_t n_threads_batch);

/**
 * @brief Queries active thread count for single-token generation decoding.
 * @param ctx Target execution context.
 * @return Number of allocated generation threads, or -1 if context is invalid.
 */
ARGUS_API int32_t argus_get_n_threads(argus_context_t * ctx);

/**
 * @brief Queries active thread count for prompt and batch token processing.
 * @param ctx Target execution context.
 * @return Number of allocated batch threads, or -1 if context is invalid.
 */
ARGUS_API int32_t argus_get_n_threads_batch(argus_context_t * ctx);

/**
 * @brief Retrieves unmanaged performance execution telemetry for the active context session.
 *
 * Populates caller-allocated timing and token execution metrics. Thread-safe against concurrent decodes.
 *
 * @param ctx Target execution context.
 * @param out_timings Caller-allocated destination struct.
 * @return true if successfully populated, false on invalid pointer or context.
 */
ARGUS_API bool argus_context_get_perf(const argus_context_t * ctx, argus_perf_timings_t * out_timings);

/**
 * @brief Resets performance execution telemetry counters on the context.
 *
 * @param ctx Target execution context.
 */
ARGUS_API void argus_context_reset_perf(argus_context_t * ctx);

/**
 * @brief Configures whether the context enforces causal attention masking.
 *
 * For standard autoregressive generation, causal attention is true.
 * For bidirectional embedding models (e.g. embeddinggemma2), set to false.
 *
 * @param ctx Target execution context.
 * @param causal True for causal masking, false for bidirectional attention.
 * @return true on success, false on invalid pointer or context.
 */
ARGUS_API bool argus_context_set_causal_attn(argus_context_t * ctx, bool causal);

/**
 * @brief Queries whether the context is currently operating in causal attention mode.
 *
 * @param ctx Target execution context.
 * @param out_causal Pointer to boolean receiving the active causal attention state.
 * @return true on success, false on invalid pointer or context.
 */
ARGUS_API bool argus_context_get_causal_attn(const argus_context_t * ctx, bool * out_causal);

/**
 * @brief Checks if speculative decoding draft context is initialized and active on this context session.
 * @param ctx Target execution context.
 * @return true if speculative draft context is active, false otherwise.
 */
ARGUS_API bool argus_context_has_draft(const argus_context_t * ctx);

/**
 * @brief Queries the maximum number of sequence slots allocated for the execution context.
 * @param ctx Target execution context.
 * @return Number of allocated sequence slots, or -1 if context is invalid.
 */
ARGUS_API int32_t argus_context_get_seq_max(const argus_context_t * ctx);

// =========================================================================
// Native Atomic Cancellation Controls
// =========================================================================

/**
 * @brief Allocates an unmanaged, reference-counted atomic cancellation object.
 * Initial state is not requested (false).
 * @return Active cancellation handle, or NULL on allocation failure.
 */
ARGUS_API argus_abort_flag_t * argus_abort_flag_create(void);

/**
 * @brief Sets the cancellation flag, signaling active compute loops to abort.
 * Thread-safe atomic operation.
 * @param flag Cancellation handle.
 */
ARGUS_API void argus_abort_flag_request(argus_abort_flag_t * flag);

/**
 * @brief Resets the cancellation flag back to non-aborted state.
 * Thread-safe atomic operation.
 * @param flag Cancellation handle.
 */
ARGUS_API void argus_abort_flag_reset(argus_abort_flag_t * flag);

/**
 * @brief Queries whether the cancellation flag has been requested.
 * Thread-safe atomic operation.
 * @param flag Cancellation handle.
 * @return true if cancellation requested, false otherwise.
 */
ARGUS_API bool argus_abort_flag_is_requested(const argus_abort_flag_t * flag);

/**
 * @brief Retains a reference to the cancellation handle.
 * Thread-safe atomic operation.
 * @param flag Cancellation handle.
 */
ARGUS_API bool argus_abort_flag_retain(argus_abort_flag_t * flag);

/**
 * @brief Releases a reference to the cancellation handle.
 * Deallocates the object when ref count reaches zero.
 * Thread-safe atomic operation.
 * @param flag Cancellation handle.
 */
ARGUS_API void argus_abort_flag_release(argus_abort_flag_t * flag);

// =========================================================================
// 3. Core Text Inference & Native Codec Speech Synthesis (TTS)
// =========================================================================

/**
 * @brief Parses and converts a raw character string into an array of token IDs.
 * This is a read-only concurrent operation on the model vocabulary.
 * @param model Reference model containing the vocabulary mapping.
 * @param text Absolute address pointing to the null-terminated UTF-8 input string.
 * @param out_tokens Destination buffer memory segment to receive integer token IDs.
 * @param max_tokens Allocation ceiling size limit of the provided output segment.
 * @param add_bos Prepend the model's explicit Beginning-Of-Sentence token metadata.
 * @return The absolute number of parsed tokens stored inside the buffer, or negative on failure.
 */
ARGUS_API int32_t argus_tokenize(const argus_model_t * model, const char * text, int32_t * out_tokens, int32_t max_tokens, bool add_bos);

/**
 * @brief Parses and converts a character string with explicit byte length into an array of token IDs.
 * Bypasses strlen() scanning to eliminate unbounded reads on off-heap memory segments.
 * This is a read-only concurrent operation on the model vocabulary.
 * @param model Reference model containing the vocabulary mapping.
 * @param text Absolute address pointing to the UTF-8 input string.
 * @param text_len Byte length of the input text string.
 * @param out_tokens Destination buffer memory segment to receive integer token IDs.
 * @param max_tokens Allocation ceiling size limit of the provided output segment.
 * @param add_bos Prepend the model's explicit Beginning-Of-Sentence token metadata.
 * @return The absolute number of parsed tokens stored inside the buffer, or negative on failure.
 */
ARGUS_API int32_t argus_tokenize_n(const argus_model_t * model, const char * text, size_t text_len, int32_t * out_tokens, int32_t max_tokens, bool add_bos);

/**
 * @brief Converts a standalone single token primitive back into raw text bytes.
 * This is a read-only concurrent operation on the model vocabulary.
 * @param model Reference model containing the vocabulary mapping.
 * @param token Raw numerical token identifier.
 * @param out_buf Destination character array buffer to populate.
 * @param buf_size Sizing constraint capacity limits of the provided target output buffer.
 * @return Written character byte length count inside the buffer segment.
 */
ARGUS_API int32_t argus_token_to_piece(const argus_model_t * model, int32_t token, char * out_buf, int32_t buf_size);

/**
 * @brief Retrieves the Beginning-Of-Sentence (BOS) token ID.
 * @param model Reference model containing the vocabulary mapping.
 * @return The BOS token ID, or -1 if not defined/failed.
 */
ARGUS_API int32_t argus_vocab_bos(const argus_model_t * model);

/**
 * @brief Retrieves the End-Of-Sentence (EOS) token ID.
 * @param model Reference model containing the vocabulary mapping.
 * @return The EOS token ID, or -1 if not defined/failed.
 */
ARGUS_API int32_t argus_vocab_eos(const argus_model_t * model);

/**
 * @brief Retrieves the End-Of-Turn (EOT) token ID.
 * @param model Reference model containing the vocabulary mapping.
 * @return The EOT token ID, or -1 if not defined/failed.
 */
ARGUS_API int32_t argus_vocab_eot(const argus_model_t * model);

/**
 * @brief Retrieves the Padding (PAD) token ID.
 * @param model Reference model containing the vocabulary mapping.
 * @return The PAD token ID, or -1 if not defined/failed.
 */
ARGUS_API int32_t argus_vocab_pad(const argus_model_t * model);

/**
 * @brief Retrieves the total size of the vocabulary.
 * @param model Reference model containing the vocabulary mapping.
 * @return The total token count, or -1 on failure.
 */
ARGUS_API int32_t argus_vocab_n_tokens(const argus_model_t * model);

/**
 * @brief Checks if a token is an End-Of-Generation (EOG) token.
 * @param model Reference model containing the vocabulary mapping.
 * @param token The token ID to inspect.
 * @return True if the token is an EOG token, false otherwise.
 */
ARGUS_API bool argus_vocab_is_eog(const argus_model_t * model, int32_t token);

/**
 * @brief Extracts model GGUF metadata string values by key name.
 * @param model Reference model containing the metadata.
 * @param key Null-terminated string key to look up.
 * @param buf Output character buffer to populate.
 * @param buf_size Character size capacity limits of the provided target output buffer.
 * @return String character length written, or negative on failure.
 */
ARGUS_API int32_t argus_model_meta_val_str(const argus_model_t * model, const char * key, char * buf, int32_t buf_size);

/**
 * @brief Extracts model GGUF metadata string values by length-bearing key name.
 * @param model Reference model containing the metadata.
 * @param key Pointer to UTF-8 key string.
 * @param key_len Exact byte length of the key string.
 * @param buf Output character buffer to populate.
 * @param buf_size Character size capacity limits of the provided target output buffer.
 * @return String character length written, or negative on failure.
 */
ARGUS_API int32_t argus_model_meta_val_str_n(const argus_model_t * model, const char * key, size_t key_len, char * buf, int32_t buf_size);

/**
 * @brief Retrieves the total count of metadata entries in the GGUF model.
 * @param model Reference model containing the metadata.
 * @return The total number of key-value pairs, or negative on failure.
 */
ARGUS_API int32_t argus_model_meta_count(const argus_model_t * model);

/**
 * @brief Retrieves the metadata key name at a specified index.
 * @param model Reference model containing the metadata.
 * @param index Registry index.
 * @param buf Output character buffer to populate.
 * @param buf_size Character size capacity limits of the provided target output buffer.
 * @return String character length written, or negative on failure.
 */
ARGUS_API int32_t argus_model_meta_key_by_index(const argus_model_t * model, int32_t index, char * buf, int32_t buf_size);

/**
 * @brief Retrieves the metadata value string at a specified index.
 * @param model Reference model containing the metadata.
 * @param index Registry index.
 * @param buf Output character buffer to populate.
 * @param buf_size Character size capacity limits of the provided target output buffer.
 * @return String character length written, or negative on failure.
 */
ARGUS_API int32_t argus_model_meta_val_str_by_index(const argus_model_t * model, int32_t index, char * buf, int32_t buf_size);

/**
 * @brief Retrieves the model's effective output embedding dimension.
 * For models with an output projection head (e.g. EmbeddingGemma2, Matryoshka embeddings,
 * or sequence classifiers), this returns the projected output dimension (n_embd_out);
 * otherwise it returns the internal transformer hidden dimension (n_embd).
 * @param model Reference model weights handler.
 * @return The effective output embedding dimension length, or -1 on failure/not defined.
 */
ARGUS_API int32_t argus_model_n_embd(const argus_model_t * model);

/**
 * @brief Retrieves the model's explicit output embedding dimension (llama_model_n_embd_out).
 * @param model Reference model weights handler.
 * @return The output embedding dimension length, or -1 on failure/not defined.
 */
ARGUS_API int32_t argus_model_n_embd_out(const argus_model_t * model);

/**
 * @brief Retrieves the model's internal input/hidden transformer embedding dimension (llama_model_n_embd_inp / llama_model_n_embd).
 * @param model Reference model weights handler.
 * @return The internal input/hidden embedding dimension length, or -1 on failure/not defined.
 */
ARGUS_API int32_t argus_model_n_embd_inp(const argus_model_t * model);

/**
 * @brief Retrieves the model's training context length limit.
 * @param model Reference model weights handler.
 * @return The training context size ceiling, or -1 on failure/not defined.
 */
ARGUS_API int32_t argus_model_n_ctx_train(const argus_model_t * model);

/**
 * @brief Retrieves the model's transformer layer count.
 * @param model Reference model weights handler.
 * @return The transformer layer count, or -1 on failure/not defined.
 */
ARGUS_API int32_t argus_model_n_layer(const argus_model_t * model);

/**
 * @brief Retrieves the model's attention query head count.
 * @param model Reference model weights handler.
 * @return The attention query head count, or -1 on failure/not defined.
 */
ARGUS_API int32_t argus_model_n_head(const argus_model_t * model);

/**
 * @brief Retrieves the model's attention key-value head count.
 * @param model Reference model weights handler.
 * @return The attention key-value head count, or -1 on failure/not defined.
 */
ARGUS_API int32_t argus_model_n_head_kv(const argus_model_t * model);

/**
 * @brief Retrieves the model's total parameter count.
 * @param model Reference model weights handler.
 * @return The total parameter count, or 0 on failure.
 */
ARGUS_API uint64_t argus_model_n_params(const argus_model_t * model);

/**
 * @brief Checks if the loaded GGUF model contains an encoder stack or non-causal topology.
 * @param model Reference model weights handler.
 * @return True if the model has an encoder architecture, false otherwise.
 */
ARGUS_API bool argus_model_has_encoder(const argus_model_t * model);

/**
 * @brief Retrieves the number of rotary position embedding dimensions per token (e.g. 4 for M-RoPE, 1 for standard 1D-RoPE).
 * @param model Reference model weights handler.
 * @return Number of position dimensions per token (e.g. 4 or 1), or -1 on failure.
 */
ARGUS_API int32_t argus_model_n_pos_per_embd(const argus_model_t * model);

/**
 * @brief Checks whether the loaded GGUF model uses Multimodal Rotary Position Embeddings (M-RoPE / IM-RoPE).
 * @param model Reference model weights handler.
 * @return True if model uses M-RoPE architecture, false otherwise.
 */
ARGUS_API bool argus_model_is_mrope(const argus_model_t * model);

/**
 * @brief Checks whether the loaded GGUF model uses a recurrent architecture (e.g. Mamba, RWKV).
 * @param model Reference model weights handler.
 * @return True if the model is recurrent, false otherwise.
 */
ARGUS_API bool argus_model_is_recurrent(const argus_model_t * model);

/**
 * @brief Checks whether the loaded GGUF model uses a hybrid attention-recurrent architecture (e.g. Qwen 3.5, Jamba, Granite).
 * @param model Reference model weights handler.
 * @return True if the model is hybrid, false otherwise.
 */
ARGUS_API bool argus_model_is_hybrid(const argus_model_t * model);

/**
 * @brief Checks whether the loaded GGUF model uses a diffusion architecture (e.g. LLaDA, Dream).
 * @param model Reference model weights handler.
 * @return True if the model is diffusion-based, false otherwise.
 */
ARGUS_API bool argus_model_is_diffusion(const argus_model_t * model);

/**
 * @brief Retrieves total loaded memory size of model weights in bytes.
 * @param model Reference model weights handler.
 * @return Total weight footprint in bytes, or 0 on failure.
 */
ARGUS_API uint64_t argus_model_size(const argus_model_t * model);

/**
 * @brief Retrieves human-readable model architecture description string.
 * @param model Reference model weights handler.
 * @param buf Output buffer array to populate.
 * @param buf_size Sizing constraint capacity limits of out buffer.
 * @return Character length written, or negative on failure.
 */
ARGUS_API int32_t argus_model_desc(const argus_model_t * model, char * buf, int32_t buf_size);

/**
 * @brief Calculates the KV cache memory cost in bytes per token for a loaded model.
 * Takes into account transformer layer count, KV head count, head dimension, and
 * KV cache quantization precision (type_k, type_v).
 * 
 * @param model Reference model handler.
 * @param type_k Key cache quantization type (argus_kv_type_t / ggml_type).
 * @param type_v Value cache quantization type (argus_kv_type_t / ggml_type).
 * @return Bytes required per token for the entire model KV cache stack, or -1 on error.
 */
ARGUS_API int64_t argus_model_kv_bytes_per_token(
    const argus_model_t * model, 
    int32_t type_k, 
    int32_t type_v
);

/**
 * @brief Calculates total estimated memory requirement (Model Weights + KV Cache) for a target context length.
 * 
 * @param model Reference model handler.
 * @param context_length Proposed context size in tokens (e.g. 65536).
 * @param type_k Key cache quantization type.
 * @param type_v Value cache quantization type.
 * @return Total estimated VRAM bytes required, or -1 on error.
 */
ARGUS_API int64_t argus_model_estimate_vram_bytes(
    const argus_model_t * model,
    int32_t context_length,
    int32_t type_k,
    int32_t type_v
);

/**
 * @brief Gets byte size for a block of elements of the specified GGML quantization type.
 * @param type GGML quantization type identifier (argus_kv_type_t / ggml_type).
 * @return Block size in bytes, or 0 for invalid type.
 */
ARGUS_API size_t argus_quant_type_size(int32_t type);

/**
 * @brief Gets element count per block for the specified GGML quantization type.
 * @param type GGML quantization type identifier (argus_kv_type_t / ggml_type).
 * @return Element count per block, or 0 for invalid type.
 */
ARGUS_API int32_t argus_quant_block_size(int32_t type);

/**
 * @brief Evaluates an unmanaged batch payload through the model's compute graph.
 * This is a synchronized mutating context operation.
 *
 * Window Contract:
 * Callers must satisfy start_pos >= 0, n_tokens > 0, and start_pos + n_tokens <= n_ctx.
 * Even on interleaved sliding-window attention (ISWA) architectures, dense full-attention
 * layers remain bounded by the physical context capacity n_ctx. For long-horizon streaming
 * beyond n_ctx on shift-capable architectures (where argus_kv_cache_can_shift(ctx) is true),
 * evict old prefix ranges via argus_kv_cache_clear_slot() and shift surviving positions down
 * via argus_kv_cache_seq_add() before decoding subsequent tokens.
 *
 * @param ctx Reference execution context.
 * @param batch The specific structural collection of tokens, offsets, and sequence bindings.
 * @return Status code mapping (0 denotes clean execution, non-zero alerts structural errors).
 */
ARGUS_API int32_t argus_decode_batch(argus_context_t * ctx, const argus_token_batch_t * batch);

/** Direct-buffer equivalent of argus_decode_batch; all borrowed pointers must remain
 * alive for this synchronous call. FFM callers pass buffers as address arguments so
 * the linker can protect their scopes. No additional token-buffer copy is performed.
 * Enforces the same start_pos + n_tokens <= n_ctx window contract as argus_decode_batch. */
ARGUS_API int32_t argus_decode_tokens(argus_context_t * ctx, const int32_t * tokens,
    int32_t n_tokens, int32_t start_pos, int32_t seq_id, bool request_logits,
    argus_abort_flag_t * abort_flag);


/**
 * @brief Retrieves the embeddings vector for a specific sequence ID.
 * This is a synchronized context operation.
 * @param ctx Reference execution context.
 * @param seq_id Target sequence tracking ID.
 * @param out_embeddings Flat floating-point buffer to receive the embedding vector.
 * @param max_floats Size of the output buffer in float elements.
 * @return Number of floats written to out_embeddings, or negative on failure.
 */
ARGUS_API int32_t argus_get_embeddings(argus_context_t * ctx, int32_t seq_id, float * out_embeddings, int32_t max_floats);

/**
 * @brief Evaluates an input token sequence and copies out the resulting embedding vector
 * atomically under a single context-level critical section.
 *
 * This guarantees that concurrent callers cannot interleave evaluations or retrieve
 * an embedding vector belonging to another evaluation or sequence.
 *
 * @param ctx Reference execution context.
 * @param tokens Array of input token IDs.
 * @param n_tokens Number of tokens in the input array.
 * @param seq_id Target sequence ID (typically 0).
 * @param out_embeddings Flat floating-point buffer to receive the embedding vector.
 * @param max_floats Size of the output buffer in float elements.
 * @return Number of floats written to out_embeddings, or negative on failure.
 */
ARGUS_API int32_t argus_eval_embeddings(argus_context_t * ctx, const int32_t * tokens, int32_t n_tokens, int32_t seq_id, float * out_embeddings, int32_t max_floats);

/**
 * @brief Samples a single token from the last computed layer logits matrix.
 * This is a synchronized mutating context operation.
 * @param ctx Reference execution context.
 * @param seq_id Target sequence track being sampled.
 * @param temperature Mathematical extraction entropy control value (<= 0.0f = greedy).
 * @param repeat_penalty Token frequency suppression multiplier factor (<= 1.0f = disabled).
 * @return The resolved token ID primitive, -1 on invalid args, or -2 if logits unavailable for seq_id.
 */
ARGUS_API int32_t argus_sample_token(argus_context_t * ctx, int32_t seq_id, float temperature, float repeat_penalty);

/**
 * @brief Samples a single token applying specified logit bias weightings.
 * This is a synchronized mutating context operation.
 * @param ctx Reference execution context.
 * @param seq_id Target sequence track being sampled.
 * @param temperature Mathematical extraction entropy control value (<= 0.0f = greedy).
 * @param repeat_penalty Token frequency suppression multiplier factor (<= 1.0f = disabled).
 * @param biases Contiguous unmanaged array containing target tokens and bias values.
 * @param bias_count Total count of biased tokens in the array.
 * @return The resolved token ID primitive, -1 on invalid args, or -2 if logits unavailable for seq_id.
 */
ARGUS_API int32_t argus_sample_token_with_bias(
    argus_context_t          * ctx, 
    int32_t                    seq_id, 
    float                      temperature, 
    float                      repeat_penalty, 
    const argus_logit_bias_t * biases, 
    int32_t                    bias_count
);

/**
 * @brief Samples a single token using the extended sampling hyperparameter envelope with zero-allocation caching.
 * This is a synchronized mutating context operation.
 * @param ctx Reference execution context.
 * @param seq_id Target sequence track being sampled.
 * @param sparams Extended sampler configuration parameters (top_p, min_p, top_k, temp, penalties, dry, seed).
 * @param biases Optional array of logit bias weightings.
 * @param bias_count Count of biased tokens.
 * @return The resolved token ID primitive, -1 on invalid args, or -2 if logits unavailable for seq_id.
 */
ARGUS_API int32_t argus_sample_token_ext(
    argus_context_t              * ctx,
    int32_t                        seq_id,
    const argus_sampler_params_t * sparams,
    const argus_logit_bias_t     * biases,
    int32_t                        bias_count
);

/**
 * @brief Resets the sampler state and clears penalty/DRY token history for a sequence slot.
 * This is a synchronized mutating context operation.
 * @param ctx Target execution context.
 * @param seq_id Target sequence slot (-1 for all sequences).
 * @return 0 on success, negative on failure.
 */
ARGUS_API int32_t argus_sampler_reset(argus_context_t * ctx, int32_t seq_id);

/**
 * @brief Primes a sequence slot's stateful sampler history with prompt or external tokens.
 * Accepted tokens are tracked for repetition penalties and DRY n-gram suppression.
 * This is a synchronized mutating context operation.
 * @param ctx Target execution context.
 * @param seq_id Target sequence slot.
 * @param tokens Array of token IDs to prime into history.
 * @param n_tokens Number of tokens in the array.
 * @return 0 on success, negative on failure.
 */
ARGUS_API int32_t argus_sampler_prime(argus_context_t * ctx, int32_t seq_id, const int32_t * tokens, int32_t n_tokens);

/**
 * @brief Truncates a sequence slot's sampler token history to the specified length.
 * Resets the sampler chain and replays the surviving prefix.
 * This is a synchronized mutating context operation.
 * @param ctx Target execution context.
 * @param seq_id Target sequence slot.
 * @param new_length Retained history token length.
 * @return 0 on success, negative on failure.
 */
ARGUS_API int32_t argus_sampler_truncate(argus_context_t * ctx, int32_t seq_id, int32_t new_length);

/**
 * @brief Queries the number of tokens currently retained in a sequence slot's sampler history (primed + committed).
 * @param ctx Target execution context.
 * @param seq_id Target sequence slot.
 * @return Number of retained history tokens, or -1 on invalid argument.
 */
ARGUS_API int32_t argus_sampler_get_history_count(const argus_context_t * ctx, int32_t seq_id);

/**
 * @brief Queries whether a sequence slot has an uncommitted pending sample awaiting decode.
 * @param ctx Target execution context.
 * @param seq_id Target sequence slot.
 * @return 1 if a pending sample exists, 0 if no pending sample, or -1 on invalid argument.
 */
ARGUS_API int32_t argus_sampler_has_pending(const argus_context_t * ctx, int32_t seq_id);

/**
 * @brief Explicitly discards an uncommitted pending sample from a sequence slot.
 * Purges the pending token from internal sampler penalty filters via chain rebuild,
 * preserves the active RNG stream, and leaves committed history and KV cache untouched.
 * This is a synchronized mutating context operation.
 * @param ctx Target execution context.
 * @param seq_id Target sequence slot.
 * @return 1 if a pending sample was discarded, 0 if no pending sample existed, or negative on failure.
 */
ARGUS_API int32_t argus_sampler_discard_pending(argus_context_t * ctx, int32_t seq_id);

/**
 * @brief Prunes targeted token chains out of the active unmanaged L1 VRAM sequence cache.
 * Automatically synchronizes pruning across speculative draft contexts if present.
 * This is a synchronized mutating context operation.
 * @param ctx Reference execution context.
 * @param seq_id Target sequence track context slot to alter.
 * @param p0 Starting position offset cell parameter (-1 represents infinite tracking boundary bounds).
 * @param p1 Terminating position offset cell parameter.
 * @return True if the sequence was successfully cleared or pruned, false if rejected or invalid.
 */
ARGUS_API bool argus_kv_cache_clear_slot(argus_context_t * ctx, int32_t seq_id, int32_t p0, int32_t p1);

/**
 * @brief Checks whether the active context KV cache memory supports position shifting (RoPE K-shift).
 * When speculative decoding is enabled, returns true only if both primary and draft KV memories support shifting.
 * @param ctx Reference execution context.
 * @return True if the memory supports shifting, false otherwise.
 */
ARGUS_API bool argus_kv_cache_can_shift(const argus_context_t * ctx);

/**
 * @brief Adds a relative position delta to all KV cache tokens in [p0, p1) for a specific sequence slot.
 * Automatically synchronizes position shifts across speculative draft contexts (if present) and
 * updates coordinate-linked sampler history/pending kv_pos metadata.
 * Requires argus_kv_cache_can_shift(ctx) == true.
 * This is a synchronized mutating context operation.
 * @param ctx Reference execution context.
 * @param seq_id Target sequence slot tracking ID (must be >= 0).
 * @param p0 Starting position offset inclusive (negative is clamped to 0).
 * @param p1 Ending position offset exclusive (negative represents +infinity).
 * @param delta Relative position shift to add to each matching cell in [p0, p1).
 * @return True if the shift succeeded, false if unsupported by architecture or invalid arguments.
 */
ARGUS_API bool argus_kv_cache_seq_add(argus_context_t * ctx, int32_t seq_id, int32_t p0, int32_t p1, int32_t delta);

/**
 * @brief Copies all tokens that belong to a source sequence to a destination sequence as a full snapshot.
 * Synchronizes across speculative draft contexts if present and clones the persistent sampler
 * state machine (penalty history, DRY suppression, pending sample state, and RNG continuity).
 * Sequence copying is an atomic full-snapshot operation: p0 must be <= 0 and p1 must be < 0.
 * Partial range copies return false with ARGUS_ERROR_INVALID_ARGUMENT.
 * This is a synchronized mutating context operation.
 * @param ctx Reference execution context.
 * @param seq_id_src Source sequence slot.
 * @param seq_id_dst Destination sequence slot.
 * @param p0 Starting position offset parameter (must be <= 0 for full snapshot).
 * @param p1 Terminating position offset parameter (must be < 0 for full snapshot).
 * @return True on success, false on invalid arguments or failure.
 */
ARGUS_API bool argus_kv_cache_seq_cp(argus_context_t * ctx, int32_t seq_id_src, int32_t seq_id_dst, int32_t p0, int32_t p1);

/**
 * @brief Queries the highest position offset currently allocated in the KV cache for a sequence slot.
 * This is a synchronized context operation.
 * @param ctx Reference execution context.
 * @param seq_id Target sequence slot tracking ID.
 * @return Largest position present in memory for sequence, or -1 if sequence slot is empty or invalid.
 */
ARGUS_API int32_t argus_kv_cache_seq_pos_max(const argus_context_t * ctx, int32_t seq_id);

/**
 * @brief Queries the lowest position offset currently allocated in the KV cache for a sequence slot.
 * This is a synchronized context operation.
 * @param ctx Reference execution context.
 * @param seq_id Target sequence slot tracking ID.
 * @return Smallest position present in memory for sequence, or -1 if sequence slot is empty or invalid.
 */
ARGUS_API int32_t argus_kv_cache_seq_pos_min(const argus_context_t * ctx, int32_t seq_id);

/**
 * @brief Evaluates and normalizes raw text input straight into an audio wave segment.
 * Generates speech natively via unified unmanaged Speech-LLM multi-codecs.
 * This is a synchronized context operation.
 * @param ctx Reference execution context containing loaded OuteTTS model states.
 * @param wavtokenizer_model Reference model containing the WavTokenizer vocoder.
 * @param text Null-terminated conversational stream string to read aloud.
 * @param voice_seed Integer layout seed determining vocal timbre and speaker baseline (> 0 selects a deterministic seed; <= 0 selects LLAMA_DEFAULT_SEED random entropy).
 * @param out_pcm Flat floating-point buffer array segment to hold 16kHz/24kHz normalized sample data.
 * @param max_samples Sizing ceiling constraints of the destination floating-point data buffer segment.
 * @return Absolute element sample count written directly to the memory address.
 */
ARGUS_API int32_t argus_synthesize_speech(argus_context_t * ctx, const argus_model_t * wavtokenizer_model, const char * text, int32_t voice_seed, float * out_pcm, int32_t max_samples, float * workspace, int64_t workspace_size_floats);

/**
 * @brief Evaluates and normalizes raw text input with explicit byte length into an audio wave segment.
 * Generates speech natively via unified unmanaged Speech-LLM multi-codecs.
 * This is a synchronized context operation.
 * @param ctx Reference execution context containing loaded OuteTTS model states.
 * @param wavtokenizer_model Reference model containing the WavTokenizer vocoder.
 * @param text Conversational stream string to read aloud.
 * @param text_len Exact byte length of the input text.
 * @param voice_seed Integer layout seed determining vocal timbre and speaker baseline (> 0 selects a deterministic seed; <= 0 selects LLAMA_DEFAULT_SEED random entropy).
 * @param out_pcm Flat floating-point buffer array segment to hold normalized sample data.
 * @param max_samples Sizing ceiling constraints of the destination floating-point data buffer segment.
 * @param workspace Optional off-heap SIMD workspace scratch buffer.
 * @param workspace_size_floats Size of workspace buffer in floats.
 * @return Absolute element sample count written directly to the memory address.
 */
ARGUS_API int32_t argus_synthesize_speech_n(argus_context_t * ctx, const argus_model_t * wavtokenizer_model, const char * text, size_t text_len, int32_t voice_seed, float * out_pcm, int32_t max_samples, float * workspace, int64_t workspace_size_floats);

// =========================================================================
// 4. Audio Stream Transcription Subsystem (ASR / STT)
// =========================================================================

/**
 * @brief Allocates and initializes an independent Whisper acoustic evaluation framework.
 * @param params Parameters configuring model locations and processing boundaries.
 * @return Reference pointer to an active opaque instance handler, or NULL on failure.
 */
ARGUS_API argus_audio_context_t * argus_audio_init(const argus_audio_params_t * params);

/**
 * @brief Safely dismantles whisper memory graphs and releases system handlers.
 * @param ctx Reference pointer to the targeted audio engine context handler.
 */
ARGUS_API void argus_audio_free(argus_audio_context_t * ctx);

/**
 * @brief Sets CPU thread count for an existing Whisper audio context session.
 * @param ctx Reference pointer to the targeted audio engine context handler.
 * @param n_threads Number of threads for acoustic matrix calculations.
 */
ARGUS_API void argus_audio_set_n_threads(argus_audio_context_t * ctx, int32_t n_threads);

/**
 * @brief Queries active CPU thread count for Whisper audio context session.
 * @param ctx Reference pointer to the targeted audio engine context handler.
 * @return Number of allocated acoustic threads, or -1 if context is invalid.
 */
ARGUS_API int32_t argus_audio_get_n_threads(argus_audio_context_t * ctx);

/**
 * @brief Processes floating-point audio data arrays directly through Whisper networks.
 * This is a synchronized context operation.
 * @param ctx Reference whisper audio engine context handler.
 * @param pcm_data Pointer to contiguous array of normalized 32-bit floating-point samples (16kHz).
 * @param sample_count The total number of audio samples contained inside the array payload.
 * @param out_text Target text buffer to populate with transcribed conversational string segments.
 * @param max_chars Safety character constraint limit of the text array buffer.
 * @return Realized string length count written inside the buffer.
 */
ARGUS_API int32_t argus_transcribe_audio(argus_audio_context_t * ctx, const float * pcm_data, int32_t sample_count, char * out_text, int32_t max_chars);

// =========================================================================
// 5. Bleeding-Edge Multimodal LLM Operations (Phase 3)
// =========================================================================

/**
 * @brief Opaque handler representing an active multimodal projector session context.
 */
typedef struct argus_multimodal argus_multimodal_t;

/**
 * @brief Opaque handler representing raw/parsed media content in memory.
 */
typedef struct argus_bitmap argus_bitmap_t;

/**
 * @brief Opaque handler representing an active video decoder pipe.
 */
typedef struct argus_video argus_video_t;

/**
 * @brief Opaque handler representing a list of tokenized prompt chunks.
 */
typedef struct argus_input_chunks argus_input_chunks_t;

/**
 * @brief Initializes and loads a multimodal vision/audio/video projector.
 * @param model Reference to the pre-loaded base GGUF model.
 * @param params Projector configuration parameters.
 * @return Multimodal context pointer, or NULL on failure.
 */
ARGUS_API argus_multimodal_t * argus_multimodal_init(const argus_model_t * model, const argus_multimodal_params_t * params);

/**
 * @brief Releases multimodal projector resources.
 * @param mctx Target multimodal context pointer.
 */
ARGUS_API void argus_multimodal_free(argus_multimodal_t * mctx);

/**
 * @brief Increments the reference count of the multimodal context.
 * @param mctx Target multimodal context pointer.
 * @return true if successfully retained, false if invalid.
 */
ARGUS_API bool argus_multimodal_retain(argus_multimodal_t * mctx);

/**
 * @brief Decrements the reference count of the multimodal context and frees when count reaches 0.
 * @param mctx Target multimodal context pointer.
 */
ARGUS_API void argus_multimodal_release(argus_multimodal_t * mctx);

/**
 * @brief Checks if the loaded multimodal context supports vision/image inputs.
 */
ARGUS_API bool argus_multimodal_support_vision(const argus_multimodal_t * mctx);

/**
 * @brief Checks if the loaded multimodal context supports audio inputs.
 */
ARGUS_API bool argus_multimodal_support_audio(const argus_multimodal_t * mctx);

/**
 * @brief Checks if the loaded multimodal context supports video inputs.
 */
ARGUS_API bool argus_multimodal_support_video(const argus_multimodal_t * mctx);

/**
 * @brief Returns the expected audio sample rate of the projector (e.g. 16000).
 */
ARGUS_API int32_t argus_multimodal_get_audio_sample_rate(const argus_multimodal_t * mctx);

/**
 * @brief Creates a raw RGB image bitmap (RGBRGB... format).
 * @param width Image width.
 * @param height Image height.
 * @param rgb_data Contiguous array of raw 24-bit RGB values.
 * @return Bitmap pointer, or NULL on failure.
 */
// Dimensions must be positive; width * height * 3 must not exceed INT32_MAX.
ARGUS_API argus_bitmap_t * argus_bitmap_from_rgb(uint32_t width, uint32_t height, const uint8_t * rgb_data);

/**
 * @brief Creates a raw float PCM audio sample bitmap.
 * @param pcm_data Contiguous array of 32-bit floating point audio samples.
 * @param n_samples Total count of audio samples.
 * @return Bitmap pointer, or NULL on failure.
 */
ARGUS_API argus_bitmap_t * argus_bitmap_from_pcm(const float * pcm_data, int32_t n_samples);

/**
 * @brief Automatically loads and processes media (image/audio) from a local file.
 * @param mctx Active multimodal projector context.
 * @param path Local path to the media file.
 * @param placeholder If true, creates a placeholder bitmap for counting tokens without decoding.
 * @return Bitmap pointer, or NULL on failure.
 */
ARGUS_API argus_bitmap_t * argus_bitmap_load_file(argus_multimodal_t * mctx, const char * path, bool placeholder);

/**
 * @brief Automatically loads and processes media (image/audio) from an in-memory buffer.
 * @param mctx Active multimodal projector context.
 * @param buffer Contiguous byte array holding the media file.
 * @param size Total count of bytes in the buffer.
 * @param placeholder If true, creates a placeholder bitmap for counting tokens without decoding.
 * @return Bitmap pointer, or NULL on failure.
 */
ARGUS_API argus_bitmap_t * argus_bitmap_load_buffer(argus_multimodal_t * mctx, const uint8_t * buffer, int32_t size, bool placeholder);

/**
 * @brief Releases unmanaged bitmap memory resources.
 * @param bitmap Target bitmap pointer.
 */
ARGUS_API void argus_bitmap_free(argus_bitmap_t * bitmap);

/**
 * @brief Marks a bitmap as temporally mergeable by supported video models (e.g. Qwen-VL).
 *
 * Consecutive mergeable frames are merged into composite visual tokens during tokenization.
 *
 * @param bitmap Target bitmap pointer.
 * @param mergeable True to permit temporal merging, false otherwise.
 * @return true on success, false on invalid pointer.
 */
ARGUS_API bool argus_bitmap_set_mergeable(argus_bitmap_t * bitmap, bool mergeable);

/**
 * @brief Prepares a video processing session from a file.
 * @param mctx Active multimodal projector context.
 * @param path Local path to the video file.
 * @param fps_target Target frame extraction rate (<= 0 for native video FPS).
 * @param timestamp_interval_ms Interval for inserting timestamp text chunks (<= 0 to disable).
 * @return Video context pointer, or NULL on failure.
 */
ARGUS_API argus_video_t * argus_video_load_file(argus_multimodal_t * mctx, const char * path, float fps_target, int64_t timestamp_interval_ms);

/**
 * @brief Prepares a video processing session from an in-memory buffer.
 * @param mctx Active multimodal projector context.
 * @param buffer Contiguous byte array holding the video file contents.
 * @param size Total count of bytes in the buffer.
 * @param fps_target Target frame extraction rate (<= 0 for native video FPS).
 * @param timestamp_interval_ms Interval for inserting timestamp text chunks (<= 0 to disable).
 * @return Video context pointer, or NULL on failure.
 */
ARGUS_API argus_video_t * argus_video_load_buffer(argus_multimodal_t * mctx, const uint8_t * buffer, int32_t size, float fps_target, int64_t timestamp_interval_ms);

/**
 * @brief Releases video decoder context.
 *
 * Concurrency Contract:
 * argus_video_free() must NOT be invoked concurrently with any other operation
 * (including argus_video_read_next()) on the same video handle. Callers at the C ABI
 * boundary must coordinate destruction lifetimes, or rely on higher-level bindings
 * (such as Java's ArgusVideo) that enforce write-lock exclusion via ArgusNativeResource.
 *
 * @param video Target video pointer.
 */
ARGUS_API void argus_video_free(argus_video_t * video);

/**
 * @brief Iterates the video stream to extract the next bitmap frame or text timestamp chunk.
 * Exactly one of out_bitmap or out_text will be set per successful invocation.
 *
 * Concurrency Contract:
 * Multiple concurrent callers to argus_video_read_next() on the same alive video handle
 * are internally serialized via an internal C++ mutex.
 *
 * @param video Active video pointer.
 * @param out_bitmap Destination address to receive the newly decoded frame bitmap pointer.
 * @param out_text Destination address to write any timestamp text strings.
 * @param max_chars Safety character constraint limit of the out_text buffer.
 * @return 0 on success, -1 on EOF, -2 on decoding error.
 */
ARGUS_API int32_t argus_video_read_next(argus_video_t * video, argus_bitmap_t ** out_bitmap, char * out_text, int32_t max_chars);

/**
 * @brief Allocates an empty input chunks container list.
 * @return Input chunks container pointer.
 */
ARGUS_API argus_input_chunks_t * argus_input_chunks_init(void);

/**
 * @brief Frees the input chunks container and all populated chunks inside it.
 * @param chunks Target chunks container pointer.
 */
ARGUS_API void argus_input_chunks_free(argus_input_chunks_t * chunks);

/**
 * @brief Tokenizes the text prompt and media bitmaps into unified sequential chunks.
 * Replaces prompt markers (default: "<__media__>") with media embeddings/token grids.
 * @param mctx Active multimodal projector context.
 * @param output Destination chunks container pointer.
 * @param text The input prompt text.
 * @param add_bos Prepend the model's Beginning-Of-Sentence token.
 * @param bitmaps Array of media bitmaps to replace markers in order.
 * @param n_bitmaps Count of bitmaps in the array.
 * @return 0 on success, non-zero on tokenization/preprocessing failure.
 */
ARGUS_API int32_t argus_multimodal_tokenize(
    argus_multimodal_t * mctx,
    argus_input_chunks_t * output,
    const char * text,
    bool add_bos,
    const argus_bitmap_t ** bitmaps,
    int32_t n_bitmaps);

/**
 * @brief Tokenizes the text prompt and media bitmaps with explicit text byte length into unified sequential chunks.
 * @param mctx Active multimodal projector context.
 * @param output Destination chunks container pointer.
 * @param text The input prompt text.
 * @param text_len Byte length of the prompt text.
 * @param add_bos Prepend the model's Beginning-Of-Sentence token.
 * @param bitmaps Array of media bitmaps to replace markers in order.
 * @param n_bitmaps Count of bitmaps in the array.
 * @return 0 on success, non-zero on tokenization/preprocessing failure.
 */
ARGUS_API int32_t argus_multimodal_tokenize_n(
    argus_multimodal_t * mctx,
    argus_input_chunks_t * output,
    const char * text,
    size_t text_len,
    bool add_bos,
    const argus_bitmap_t ** bitmaps,
    int32_t n_bitmaps);

/**
 * @brief Evaluates the tokenized chunks through both multimodal projectors and LLM decoders.
 * Runs GPU batch encoding for media and schedules correct M-RoPE/Attention attention grids.
 * Serializes mutable projector state even when shared by different text contexts.
 * Lock order is projector then text context. Callers must retain all handles during use.
 * Projector and text context must share the same base model. Output is written only
 * on success; failure can leave partial KV work, and invalidates logits ownership.
 * @param mctx Active multimodal projector context.
 * @param ctx Active text execution context.
 * @param chunks Populated input chunks container pointer.
 * @param n_past Current KV cache offset position.
 * @param seq_id Target sequence tracking ID.
 * @param n_batch Batch evaluation size constraint.
 * @param logits_last Request logits calculation solely on the terminal token.
 * @param out_new_n_past Destination address to write the updated KV cache offset.
 * @return 0 on success, non-zero on evaluation failure.
 */
ARGUS_API int32_t argus_eval_multimodal_chunks(
    argus_multimodal_t * mctx,
    argus_context_t * ctx,
    const argus_input_chunks_t * chunks,
    int32_t n_past,
    int32_t seq_id,
    int32_t n_batch,
    bool logits_last,
    int32_t * out_new_n_past);

#ifdef __cplusplus
}
#endif

#endif // LIBARGUS_H
