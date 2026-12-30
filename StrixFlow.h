/* StrixFlow.h - step-level C surface over the FastFlowLM engine and StrixFlow's diffusion engine (images, songs,
 * videos).
 * Plain C: int status returns (0 = ok, negative = error), text through sf_last_error(),
 * no STL and no exceptions across the boundary. One model per handle, one thread per handle.
 *
 * The NPU runs one job at a time: two contexts with commands in flight time each other out in the driver. Every
 * call that runs the NPU, or loads or frees a model, holds a lock that all processes using this library share
 * (a named mutex of the session), so models in several processes take turns call by call: a token of a chat
 * between two steps of an image. A call waits while a call of another process runs. The callbacks a call takes
 * (sf_text_callback, sf_cancel_callback, sf_image_progress_callback, sf_speech_audio_callback) run on the calling
 * thread while it holds that lock: they must return quickly and must not wait for another sf_* call, of this process
 * or another, or every process that uses the NPU waits with them.
 *
 * Paths are UTF-8. FastFlowLM opens the files of a language or speech model and an image model's tokenizer folder
 * with narrow paths of the process code page: run with UTF-8 as the active code page (the application manifest's
 * activeCodePage) for folder names the code page cannot hold. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef SF_API_BUILD
#define SF_API __declspec(dllexport)
#else
#define SF_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define SF_OK 0
#define SF_ERR_ARGUMENT -1      /* bad argument or handle */
#define SF_ERR_LOAD -2          /* model could not be loaded */
#define SF_ERR_ENGINE -3        /* the engine threw */
#define SF_ERR_CONTEXT_FULL -4  /* the call would write past the context capacity */
#define SF_ERR_UNSUPPORTED -5   /* the engine library exports no such call */
#define SF_ERR_BUFFER -6        /* output buffer too small; the needed size is returned in the count argument */
#define SF_ERR_CANCELLED -7     /* the caller's cancel callback stopped the call */

typedef struct sf_model sf_model;       /* one loaded model: tokenizer + engine + NPU device */
typedef struct sf_saved_state sf_saved_state; /* one saved context of one engine */
typedef struct sf_whisper sf_whisper;         /* one loaded Whisper speech recognition model */
/* one loaded diffusion model (image, song or video): weights, kernels and NPU contexts */
typedef struct sf_image sf_image;

/* Called with each piece of text as it becomes final, while the call holds the NPU lock. */
typedef void (*sf_text_callback)(const char* text_utf8, void* user);
/* Polled during a long call, while it holds the NPU lock; return non-zero to stop it. */
typedef int (*sf_cancel_callback)(void* user);

/* Text of the last error on the calling thread; never NULL. */
SF_API const char* sf_last_error(void);

/* ---- runtime ------------------------------------------------------------------------------- */

/* Bumped on any change to this surface; a caller built for another value must not use the library. */
#define SF_API_VERSION 15
SF_API int sf_api_version(void);

/* The FastFlowLM version this library was built from, e.g. "1.0.15". The engine libraries beside it must
 * come from the same release. */
SF_API const char* sf_upstream_version(void);

/* The folder that holds the runtime's data files: xclbins\, model_info.json and model_list.json.
 * FastFlowLM looks for them next to the host executable; call this before the first load when the
 * library lives somewhere else. */
SF_API int sf_set_runtime_directory(const char* directory_utf8);

/* ---- load ---------------------------------------------------------------------------------- */

/* Load by catalog tag (as `flm run <tag>`): model_list.json and the models directory are found
 * the way flm.exe finds them. context_length <= 0 takes the catalog default. */
SF_API int sf_model_load_tag(const char* tag, int context_length, sf_model** out);

/* Load from a model folder and its model_list.json entry (JSON text). */
SF_API int sf_model_load(const char* model_path, const char* model_info_json, int context_length, sf_model** out);

SF_API void sf_model_free(sf_model* model);

/* ---- tokenizer ----------------------------------------------------------------------------- */

/* Both follow the same buffer rule: *count is the capacity on entry and the needed size on return;
 * SF_ERR_BUFFER when the capacity was too small (nothing written). The buffer may be NULL when the result is empty;
 * SF_ERR_ARGUMENT for a result larger than an int counts. */
SF_API int sf_tokenize(sf_model* model, const char* text_utf8, int32_t* ids, int* count);
SF_API int sf_detokenize(sf_model* model, const int32_t* ids, int n, char* text_utf8, int* count);

/* The bytes one token adds to the output (may be part of a UTF-8 character). Same buffer rule. */
SF_API int sf_token_text(sf_model* model, int32_t id, char* text, int* count);

SF_API int sf_vocab_size(sf_model* model);
SF_API int sf_bos_id(sf_model* model);                           /* -1 when the model has none */
SF_API int sf_eos_ids(sf_model* model, int32_t* ids, int* count); /* buffer rule */
SF_API int sf_chat_template(sf_model* model, char* text, int* count); /* Jinja source; buffer rule */

/* Diagnostic: the prompt FastFlowLM itself renders for a conversation, to compare a caller's own formatting against.
 * messages_json is an array of {role, content}; tools_json an array of tool definitions or NULL;
 * enable_thinking 1 / 0, or -1 to leave the model's setting. Buffer rule. */
SF_API int sf_chat_render(sf_model* model, const char* messages_json, const char* tools_json, int enable_thinking, char* text, int* count);

/* ---- decode -------------------------------------------------------------------------------- */

/* Run n tokens through the engine on top of the current context, chunked at the model's max
 * prefill length. *logits points at the bf16 row of the last token (n_logits values), valid until
 * the next call on this handle. */
SF_API int sf_prefill(sf_model* model, const int32_t* ids, int n, const uint16_t** logits, int* n_logits);

/* One forward step. Same logits rule. */
SF_API int sf_decode(sf_model* model, int32_t id, const uint16_t** logits, int* n_logits);

/* ---- media ---------------------------------------------------------------------------------- */

/* An image or audio clip handed over as a buffer, for sf_chat_prefill and the speech calls. The data is read during
 * the call only. */
#define SF_MEDIA_RGB8 1 /* an image: height rows of width x 3 bytes, R G B */
#define SF_MEDIA_PCM 2  /* audio: frames x channels float samples, interleaved, in -1..1 */
#define SF_MEDIA_FILE 3 /* an encoded file of `bytes` bytes: PNG, JPEG or WebP, or WAV, FLAC, MP3 or Ogg */
typedef struct sf_media {
    int32_t kind;        /* SF_MEDIA_* */
    const void* data;
    int64_t bytes;       /* SF_MEDIA_FILE */
    int32_t width;       /* SF_MEDIA_RGB8 */
    int32_t height;      /* SF_MEDIA_RGB8 */
    int32_t frames;      /* SF_MEDIA_PCM */
    int32_t channels;    /* SF_MEDIA_PCM */
    int32_t sample_rate; /* SF_MEDIA_PCM */
} sf_media;

/* ---- chat prompt ---------------------------------------------------------------------------- */

/* What sf_chat_prefill left for the caller to continue from. Exactly one of the two is given:
 *  - logits: the bf16 row of the last token the engine ran, when FastFlowLM feeds tokens of its own after the
 *    prompt (a thinking preamble). Those tokens are in `preamble`; they were run and belong to the response.
 *  - first_token: the first response token, sampled by FastFlowLM with the request's sampler settings, when the
 *    prompt ends where the response starts. It has not been run: pass it to sf_decode.
 * The pointers are valid until the next call on the model. */
typedef struct sf_chat_result {
    int32_t prompt_tokens;    /* tokens of the whole prompt, images and audio included */
    int32_t cached_tokens;    /* of those, tokens the context already held */
    int32_t context_length;   /* tokens the engine holds now */
    int32_t first_token;      /* -1 when logits are given */
    int32_t preamble_count;
    int32_t logit_count;      /* 0 when first_token is given */
    int32_t thinking_open;    /* 1 when the prompt itself ends inside an opened <think> block: the response starts as reasoning */
    const int32_t* preamble;
    const uint16_t* logits;
} sf_chat_result;

/* Render a conversation with the model's own chat template, prepare its images and audio, and run the part the
 * context does not hold yet. FastFlowLM keeps the conversation between calls: a prompt that continues the previous
 * one only runs what is new, anything else starts again. After this call the response is generated with sf_decode.
 * request_json:
 *   { "messages": [ { "role": "user", "content": "...", "images": [0], "audios": [1] },
 *                   { "role": "assistant", "content": "...", "tool_calls": [...] }, { "role": "tool", "content": "..." } ],
 *     "tools": [ ...OpenAI style tool definitions... ],          optional
 *     "thinking": true,                                          optional, models with a thinking switch
 *     "sampler": { "top_k": 20, "top_p": 0.95, "min_p": 0, "temperature": 0.7, "seed": 1 },   optional
 *     "parameters": { "reasoning_effort": "low", "img_pre_resize": 2, "image_max_tokens": 280 } optional, per model }
 * An entry of "images" or "audios" is the index of one of the media_count buffers in media (RGB8 or FILE for an image,
 * PCM or FILE for audio), or a base64 encoded file (PNG, JPEG or WebP; WAV, FLAC, MP3 or Ogg). media may be NULL when
 * no entry is an index. The same buffer gives the same prompt, so a conversation that sends its earlier images again
 * reuses the context.
 * is_cancelled may be NULL; it is polled between the pieces a long prompt is run in.
 * SF_ERR_CONTEXT_FULL when the prompt does not fit the context capacity: result->prompt_tokens is the size of the
 *   rendered prompt without what its images and audio add. Either nothing ran and the context is as it was, or the
 *   prompt ran and only the tokens FastFlowLM leaves for the start of the response (a thinking preamble) do not fit;
 *   the context is consistent either way. Grow the context and call again: a prompt that ran is found in it.
 * SF_ERR_CANCELLED and any other error: the context is cleared, a prompt that stops part way can not be continued. */
SF_API int sf_chat_prefill(sf_model* model, const char* request_json, const sf_media* media, int media_count,
                            sf_cancel_callback is_cancelled, void* user, sf_chat_result* result);

/* ---- speech recognition --------------------------------------------------------------------- */


/* Whether the loaded model transcribes speech itself (the r2t2 family): 1 / 0. */
SF_API int sf_transcribe_supported(sf_model* model);

/* Transcribe audio (SF_MEDIA_PCM, or SF_MEDIA_FILE: WAV, FLAC, MP3, Ogg) with a model for which
 * sf_transcribe_supported is 1.
 * language: a name or ISO 639-1 code, NULL or "" to detect. context: optional hot words. Buffer rule for text.
 * chunk_ms > 0 runs the model the way it runs live: the audio is fed in steps of chunk_ms and on_text gets each
 * piece of text once it can no longer change; 0 transcribes the clip in one go and on_text gets the text at the end. */
SF_API int sf_transcribe(sf_model* model, const sf_media* audio, const char* language, const char* context,
                          int chunk_ms, sf_text_callback on_text, sf_cancel_callback is_cancelled, void* user,
                          char* text, int* count);

/* Whisper is a separate engine with its own handle. model_info_json is its model_list.json entry. An entry of the
 * family "cohere-transcribe2" loads Cohere Transcribe through the same handle (its folder holds config.json,
 * model.safetensors, tokenizer.json and alignment_tokenizer\tokenizer.json; its kernels are FastFlowLM's, in the
 * runtime's xclbins folder): it takes a language or detects it, and reads neither prompt nor timestamps. */
SF_API int sf_whisper_load(const char* model_path, const char* model_info_json, sf_whisper** out);
SF_API void sf_whisper_free(sf_whisper* whisper);

/* Transcribe audio (SF_MEDIA_PCM or SF_MEDIA_FILE). language: ISO 639-1 code, NULL or "" to detect. prompt: optional
 * text the transcript continues from. timestamps non-zero keeps the <|t.tt|> time marks in the text. Buffer rule for text. */
SF_API int sf_whisper_transcribe(sf_whisper* whisper, const sf_media* audio, const char* language,
                                  const char* prompt, int timestamps, char* text, int* count);

/* ---- context ------------------------------------------------------------------------------- */

SF_API int sf_context_length(sf_model* model);   /* tokens the engine holds */
SF_API int sf_context_capacity(sf_model* model); /* tokens the context can hold */
SF_API int sf_context_clear(sf_model* model);

/* Probe only: drop the rows from `length` on with engine->set_context_length(length). Not every engine supports it
 * (qwen3.5 refuses, gpt-oss generates garbage afterwards); a conversation is rewound by sf_chat_prefill, which
 * uses the engine's checkpoint. SF_ERR_ARGUMENT when length is past the current length. */
SF_API int sf_context_truncate(sf_model* model, int length);

/* Whether this model's engine is on the in place allow list: 1 / 0. The list holds the engines that were
 * run and kept their rows; the others crash, clear the context, have a fixed context or were not tried. */
SF_API int sf_context_resize_supported(sf_model* model);

/* Grow in place: engine->update_max_length(capacity), rows kept. SF_ERR_UNSUPPORTED when the engine is not on
 * the allow list (use save / sf_engine_recreate / load); SF_ERR_ARGUMENT when capacity is not larger than the
 * current one (no engine shrinks in place). */
SF_API int sf_context_resize(sf_model* model, int capacity);

/* The same call without the allow list, for probing an engine. It can crash the process or empty the context. */
SF_API int sf_context_resize_unchecked(sf_model* model, int capacity);

/* Tear the engine down and build it again at capacity (the context is lost; save it first). When it fails the
 * handle has no engine: the calls that need one return SF_ERR_LOAD until the model is freed and loaded again. */
SF_API int sf_engine_recreate(sf_model* model, int capacity);

/* The engine's single checkpoint: both return the context length, or negative. */
SF_API int sf_checkpoint(sf_model* model);
SF_API int sf_restore(sf_model* model);

/* ---- saved state (the engine library's flm_state_api) ---------------------------------------- */

SF_API int sf_state_supported(sf_model* model); /* 1 / 0 */

/* Host bytes a state of the current context with K/V rows from `from` on would hold. */
SF_API int sf_state_size(sf_model* model, int from, uint64_t* bytes);

/* Copy the live context (K/V rows from `from` on; 0 = self-contained) into a new state. */
SF_API int sf_state_save(sf_model* model, int from, sf_saved_state** out);

/* Put a state back; returns the context length written, or negative. SF_ERR_ARGUMENT for a state saved from a model
 * of another engine library. */
SF_API int sf_state_load(sf_model* model, const sf_saved_state* state);
/* Put back only its K/V rows; returns the state's context length, or negative. */
SF_API int sf_state_load_kv(sf_model* model, const sf_saved_state* state);

SF_API int sf_state_length(const sf_saved_state* state);
SF_API void sf_state_free(sf_saved_state* state);

/* ---- image generation ------------------------------------------------------------------------ */

/* Image models are not FastFlowLM's: the engine (diffusion\, adapted from OpenFlowLM-Next) replays a model folder
 * (model.config, a zip of the bundle's bundle.json, schedules and tables, beside the packed weights, tokenizer.json and
 * the files of its CPU parts) on a kernel set made for it (the same layout): diffusion_kernels.json and an ELF per
 * square size, and / or flex_kernels.json and its token buckets. Each family's kernel set is built into this library; a
 * folder overrides it (sf_image_load). The denoising steps run on the NPU; the text encoder and the decoder run on the
 * NPU or, for some models, on the CPU. A model folder is untrusted input: what its files say is checked before it is
 * used, and a model that does not hold together is refused with SF_ERR_LOAD (or, for a size, SF_ERR_ENGINE). */

/* Called as each part of an image starts. stage is "text" (the prompt), "encode" (the reference of an edit), "step"
 * or "decode" (the VAE); for "step", index is the step about to run, from 0, and count the number of steps, both
 * are 0 otherwise. Return non-zero to stop the image: the call returns SF_ERR_CANCELLED once the part that was
 * running has completed. For a video, "decode" is reported repeatedly, index of count being the decoder's progress
 * (thousandths). It runs while the call holds the NPU lock (it may call sf_image_preview). */
typedef int (*sf_image_progress_callback)(const char* stage, int index, int count, void* user);

/* How the denoising steps of an image, song or video are sampled; all zero is the model as it is distilled or
 * tuned. guidance is the classifier-free guidance scale: 0 takes the model's own (sf_image_sampling_info), up to 1
 * is none, above 1 runs every step twice, with the prompt and with negative_utf8 (NULL or "": the model's empty
 * condition), and follows negative + guidance (prompt - negative). */
#define SF_SAMPLER_DEFAULT 0        /* the model's: Euler */
#define SF_SAMPLER_EULER 1
#define SF_SAMPLER_DPMPP_2M 2       /* DPM-Solver++ (2M): second order, from the last two steps */
/* The samplers of stable-diffusion.cpp that suit flow models (DDIM is Euler for them). The stochastic ones (*) draw
 * their noise from the request's seed. Those of two model evaluations a step (+) run up to about 25 steps (at most
 * 50 evaluations; the refusal names the count) and not on a model of a fixed step grid. The CFG++ ones need guidance
 * above 1, without it they are Euler and Euler ancestral. */
#define SF_SAMPLER_EULER_A 3        /* * Euler ancestral */
#define SF_SAMPLER_HEUN 4           /* + */
#define SF_SAMPLER_DPM2 5           /* + */
#define SF_SAMPLER_DPMPP_2S_A 6     /* *+ DPM++ 2S ancestral */
#define SF_SAMPLER_DPMPP_2M_V2 7
#define SF_SAMPLER_IPNDM 8
#define SF_SAMPLER_IPNDM_V 9
#define SF_SAMPLER_LCM 10           /* * */
#define SF_SAMPLER_TCD 11           /* * gamma 0.3 */
#define SF_SAMPLER_RES_MULTISTEP 12
#define SF_SAMPLER_RES_2S 13        /* + */
#define SF_SAMPLER_ER_SDE 14        /* * */
#define SF_SAMPLER_EULER_CFG_PP 15
#define SF_SAMPLER_EULER_A_CFG_PP 16 /* * */
#define SF_SAMPLER_EULER_GE 17      /* gradient estimation */
#define SF_SAMPLER_DPMPP_2M_SDE 18  /* * */
#define SF_SAMPLER_DPMPP_2M_SDE_BT 19 /* * the noise of one Brownian path per seed */
#define SF_SAMPLER_LMS 20
#define SF_SCHEDULER_DEFAULT 0      /* the model's own sigmas */
#define SF_SCHEDULER_SMOOTHSTEP 1   /* its sigmas at smoothstep-spaced times: more steps at both ends */
/* stable-diffusion.cpp's schedulers on the model's own time-to-sigma map (so its shift stays); not with a model of a
 * fixed step grid */
#define SF_SCHEDULER_DISCRETE 2
#define SF_SCHEDULER_KARRAS 3
#define SF_SCHEDULER_EXPONENTIAL 4
#define SF_SCHEDULER_SGM_UNIFORM 5
#define SF_SCHEDULER_SIMPLE 6
#define SF_SCHEDULER_KL_OPTIMAL 7
#define SF_SCHEDULER_LCM 8
#define SF_SCHEDULER_BONG_TANGENT 9
#define SF_SCHEDULER_BETA 10
typedef struct sf_sampling {
    const char* negative_utf8;
    float guidance;
    int32_t sampler;
    int32_t scheduler;
} sf_sampling;

/* One image of width x height pixels; steps 0 takes the model's own step count. reference is NULL for text to
 * image, or the reference images of an edit: reference_count images (0 counts as 1) of width x height x 3 RGB8
 * each (rows top to bottom), one after the other. */
typedef struct sf_image_request {
    const char* prompt_utf8;
    int32_t width;
    int32_t height;
    int32_t steps;
    uint64_t seed;
    const uint8_t* reference;
    int32_t reference_count;
    sf_sampling sampling;
    /* Image to image: start_image (width x height x 3 RGB8; NULL for none) is the picture to
     * start from and strength (above 0, up to 1) how much of it is made anew: the last steps x strength of the
     * steps run, 1 is all of them. With references too, the edit starts from the picture (an inpaint of an edit
     * model: the mask keeps the picture, the reference shows the model what it is). */
    const uint8_t* start_image;
    float strength;
    /* Inpainting: mask (width x height bytes; NULL for none, with a start_image only) is 255 where the picture is
     * made anew and 0 where the start image stays, values between mix the two. The whole picture comes back; its
     * kept parts went through the VAE, so a caller that wants them untouched composites by the mask. */
    const uint8_t* mask;
} sf_image_request;

/* Load a model folder. kernels_path is the folder of its kernel set; NULL or "" takes the set of the model's family
 * built into this library (with environment variable STRIXFLOW_LOCAL_KERNELS set, not empty and not "0", open_kernels\
 * in the model folder first: a kernel set under test). SF_ERR_LOAD names what is missing or does not match. */
SF_API int sf_image_load(const char* model_path, const char* kernels_path, sf_image** out);
/* sf_image_load with the way the model holds its memory. SF_MEMORY_KEEP (sf_image_load's): everything stays loaded
 * for the next run. SF_MEMORY_LOW: a part of the model (its text encoder, its transformer, its decoder) is loaded
 * when a run comes to it and let go of when the run is past it, so the model takes what its largest part takes
 * instead of their sum, nothing between two runs, and every run the time to load its parts again. A prompt's
 * encoding is kept either way (see sf_image_generate), so the same prompt again does not load the text encoder. */
#define SF_MEMORY_KEEP 0
#define SF_MEMORY_LOW 1
SF_API int sf_image_load_memory(const char* model_path, const char* kernels_path, int memory, sf_image** out);
/* sf_image_load_memory with component folders. A model folder holds model.config (a zip of bundle.json, the schedules
 * and tables; pack-model.py) or those files loose, and the model's weight files (transformer*.bin, text_*.bin,
 * vae_decoder*.bin, vae_encoder*.bin) and tokenizer.json / tokenizer_t5.json. A weight file or tokenizer the model
 * folder does not hold is looked for in component_dirs[0], then [1] ... (count folders; NULL with count 0 for none).
 * Where model.config records the weight files (files.json), each one found must hold the bytes the model uses and
 * match their fingerprint, else SF_ERR_LOAD names the file, the folder it was found in and what is wrong. A file it
 * records as optional (files.json "optional": a feature's own, as an edit's weights or an audio encoder) is checked
 * the same way when it is there; without it the model loads with that feature off (sf_image_sampling_info,
 * sf_audio_tasks, sf_video_audio_info say so). Paths UTF-8.
 * The image, audio and video models all load through these calls. */
SF_API int sf_image_load_paths(const char* model_path, const char* kernels_path, const char* const* component_dirs,
                               int count, int memory, sf_image** out);
SF_API void sf_image_free(sf_image* image);

/* ---- a user's transformer (interface 15) ---------------------------------------------------------
 * A model's transformer from a checkpoint of it alone (a fine-tune, a quantization, another layout of the same
 * weights): a safetensors file, the shards of one (a folder with its *.safetensors.index.json, the folder of them, or
 * one shard "<name>-00001-of-00003.safetensors" of a set) or a GGUF file. Its names may be diffusers', ComfyUI's,
 * BFL's (FLUX.2 [klein]) or the GGUF converters', under any of the usual prefixes (model.diffusion_model. ...).
 * Types read: F32, F16, BF16, F8_E4M3 and F8_E5M2 (ComfyUI's per-tensor scaled FP8 and torchao's per-row scaled FP8
 * of unsloth's files too; a block-scaled one, NVFP4 and int8 files are refused by name), and in GGUF F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 and the K-quants Q2_K,
 * Q3_K, Q4_K, Q5_K and Q6_K. The base model is a model folder of the same family (its text encoder, VAE, tokenizer and
 * schedules run with the user's transformer); the family must have a pack map in its kernel set (Z-Image Turbo and
 * Z-Image, FLUX.2 [klein] 4B, Qwen Image 2.1, Krea 2, FLUX.3 [klein], Anima, Ideogram 4.6, MOSS-Image, MiniMax-H3-Image;
 * its modulation, mod_6.bin, is computed from the checkpoint, pruned or official): sf_transformer_check says "family not
 * supported yet" for the others. Tensors of the checkpoint the model's CPU text path reads (Anima's LLM adapter,
 * Ideogram's llm_cond_norm / llm_cond_proj and indicators, MOSS-Image's text embedder, MiniMax-H3's context_embedder
 * and token_refiner) are
 * packed too (transformer_text.bin, read in place of the base's): a folder sf_transformer_pack writes for such a
 * family needs this library, a released one refuses it. A feature whose weights come from the same checkpoint (FLUX.3's edit: transformer_edit.bin,
 * transformer_edit_host.bin, params_edit.bin) is packed from the file when it has them, else it is off for that file
 * (never the base's weights): sf_image_sampling_info reports no SF_SAMPLING_REFERENCE and an edit fails saying why. The packed files
 * (transformer.bin, transformer_host.bin, params.bin, what the base has of them) are made once and kept in a cache
 * folder: cache_dir if given, else the root of sf_set_cache_dir, else beside the checkpoint ("<file>.npu-cache\"), else
 * %LOCALAPPDATA%\StrixFlow\npu-cache\; under it "<name>-<hash of the path>\<family>-<hash of the base>" (beside the file:
 * "<file>.npu-cache\<family>-<hash of the base>"). The cache is keyed on the checkpoint's files (name, size, write
 * time, the SHA-256 of their first MiB), the family, the kernel layout, the pack map, the base's bundle.json and
 * params.bin and the packing's format, so a changed file, base or kernel set packs again; a load of the same file
 * by two processes at once packs it once (a named mutex). Packing takes about a minute and the memory of one packed
 * weight; the checkpoint is mapped, not read into memory. Deleting the cache folder is safe at any time no model of
 * it is loaded. Paths UTF-8. */

/* Called between the weights of a packing: done of total; return non-zero to stop it (the call then returns
 * SF_ERR_CANCELLED). Runs on the calling thread, without the NPU lock. */
typedef int (*sf_pack_progress_callback)(int done, int total, void* user);

/* The cache root of every packing of this process that names no cache_dir (and of the packed caches of the GGUF
 * music models, "<root>\<name>-<hash of the path>\"): NULL or "" restores the default places. */
SF_API int sf_set_cache_dir(const char* directory_utf8);

/* sf_image_load_paths of base_model_path (and its component folders) with its transformer packed from transformer_file
 * (from the cache when it is there). SF_ERR_LOAD names what does not fit (another family, another size of the model,
 * a tensor missing or of a type not read); SF_ERR_CANCELLED when progress stopped the packing. A LoRA merges into it as
 * into the base's own. */
SF_API int sf_image_load_override(const char* base_model_path, const char* kernels_path, const char* const* component_dirs,
                                  int count, const char* transformer_file, const char* cache_dir, int memory,
                                  sf_pack_progress_callback progress, void* user, sf_image** out);

/* Whether transformer_file runs on base_model_path (NULL: which family of the library's it is), reading only the
 * file's header and the base's small files. report (buffer rule, JSON, not NUL-terminated): {"ok", "problem" (when
 * not ok), "family", "base_family", "format" ("safetensors" / "gguf"), "layout" ("diffusers", "ComfyUI", "BFL"),
 * "prefix", "types" {type: tensors}, "notes" [the schedule the base's sampling gives it ...], "cache" (the cache folder
 * of this file and base), "cache_ready" (packed already), and (additive) "features" {feature: on} and "features_off"
 * {feature: why} for the base's features a section of the pack map packs ("edit")}. SF_OK when it runs, SF_ERR_LOAD when not (sf_last_error
 * says why, as "problem" does: "family not supported yet", "the file is FLUX.2 [klein] (...), the base model is ...",
 * "its tensor ... is [4096, 4096] where the model's ... is [3072, 3072] (another size of the model?)" ...). */
SF_API int sf_transformer_check(const char* transformer_file, const char* base_model_path, const char* const* component_dirs,
                                int count, const char* cache_dir, char* report, int* report_count);

/* A model folder of its own in out_dir from transformer_file and base_model_path: the packed transformer files,
 * model.config (the base's entries with this params.bin, files.json recording the packed files and the base's
 * others) and the base's LICENSE.md. With SF_PACK_COPY_SHARED the base's other weight files (text encoder, VAE,
 * tokenizer...) are added too (hard links where the volume allows, else copies) and the folder loads alone; without,
 * it loads with sf_image_load_paths and the base folder (and the base's component folders) as component folders. */
#define SF_PACK_COPY_SHARED 1
SF_API int sf_transformer_pack(const char* transformer_file, const char* base_model_path, const char* const* component_dirs,
                               int count, const char* out_dir, int flags, sf_pack_progress_callback progress, void* user);

/* What a folder holds, from its model.config or bundle.json ("kind"): SF_MODEL_IMAGE, SF_MODEL_AUDIO, SF_MODEL_VIDEO,
 * or SF_MODEL_NONE (no bundle: a language or speech model's folder, or no folder). SF_ERR_LOAD (negative) when its
 * model.config or bundle.json cannot be read, or names a kind this library does not know (a newer model).
 * A file (interface 13): SF_MODEL_UPSCALE when it is an upscaler sf_upscale_load runs (sf_upscale_check says why
 * not), else SF_MODEL_NONE. A GGUF file of audio.cpp's (or a folder holding exactly one and no bundle): SF_MODEL_AUDIO
 * for Stable Audio 3 and for the music models with a language model (HeartMuLa 3B, ACE Music V1 Flash; YuE2 3B: its
 * folder of two GGUF files, or its model GGUF), SF_MODEL_SPEECH (interface 14) for OmniVoice and Reverb TTS, SF_MODEL_ASR (interface 14) for the
 * speech recognizers of our own (Whisper-architecture models, Granite Speech 5.0 TurboCTC).
 * Why not (additive, interface 14): when the path is a GGUF file (or a folder of exactly one and no bundle) and the
 * result is SF_MODEL_NONE, sf_last_error() says why: the reason of the reader whose model family the file is (a family
 * or a size no kernel set or port of this library runs), tensors quantized in a type the reader does not take (Q4_K
 * and the other block types but Q8_0 and Q4_0: such a file is SF_MODEL_NONE even when its family is one this library runs), or
 * the architecture and family its header names. Otherwise sf_last_error() is "" after the call. sf_image_load_paths of
 * a GGUF file no reader takes fails (SF_ERR_LOAD) with the same reason instead of "Model folder not found"; of a file
 * with such tensors, naming the first tensor it cannot read. */
#define SF_MODEL_NONE 0
#define SF_MODEL_IMAGE 1
#define SF_MODEL_AUDIO 2
#define SF_MODEL_VIDEO 3
#define SF_MODEL_UPSCALE 4
#define SF_MODEL_SPEECH 5
#define SF_MODEL_ASR 6
SF_API int sf_model_kind(const char* model_path);

/* The square sizes the model's bundle has schedules of whole kernels for (its "resolutions", or "edits"), to make
 * images at (edit 0) or edit at (edit 1), ascending. Buffer rule. A kernel set with token buckets runs other sizes as
 * well, see sf_image_limits. */
SF_API int sf_image_sizes(sf_image* image, int edit, int32_t* sizes, int* count);
/* Any other size: a kernel set with token buckets runs every width x height that is a multiple of *step pixels
 * each way, *min_side or more, of up to *max_tokens image tokens (width / 16 x height / 16). Every reference
 * image of an edit takes as many tokens as the image, and the image and its references must fit the largest bucket,
 * which may be larger than *max_tokens (FLUX.2 [klein]: images of up to 8192 tokens, edits of up to 32768 tokens
 * with the references: 1024 x 1024 with seven); the reference count has no other limit. A model with edit
 * configurations of its own (FLUX.3 and Ideogram 4.6) has its own limit. sf_image_size_supported says what runs.
 * The transformer runs in the smallest bucket that holds the tokens. *max_tokens is 0 for a kernel set without
 * buckets. */
SF_API int sf_image_limits(sf_image* image, int32_t* step, int32_t* min_side, int32_t* max_tokens);
/* SF_OK when the model makes images of width x height (references 0) or edits them from `references` reference
 * images, else SF_ERR_ARGUMENT and sf_last_error says what it supports (references on a model that does not edit
 * included). The same rule sf_image_generate applies. The image calls (this one, sf_image_tokenize, sf_image_prepare,
 * sf_image_generate) return SF_ERR_UNSUPPORTED for a song's or a video's model. */
SF_API int sf_image_size_supported(sf_image* image, int width, int height, int references);
/* The model's own step count, and the most it runs: a model distilled to a fixed step grid (MiniMax-H3, LTX-2.5)
 * runs that grid's steps only, both values are its count. */
SF_API int sf_image_default_steps(sf_image* image);
SF_API int sf_image_max_steps(sf_image* image);
SF_API int sf_image_max_prompt_tokens(sf_image* image);
/* What the model takes of sf_sampling: the guidance it runs at by default (1 for a distilled model) and which of
 * SF_SAMPLING_* it can do. Either may be NULL. A request that asks for more is refused with SF_ERR_ARGUMENT. */
#define SF_SAMPLING_GUIDANCE 1      /* guidance above 1, with a negative prompt */
#define SF_SAMPLING_SCHEDULER 2     /* a scheduler and step count of the caller's choice (not a fixed step grid) */
#define SF_SAMPLING_IMAGE 4         /* start_image: the model's folder has a VAE encoder */
#define SF_SAMPLING_REFERENCE 8     /* reference: the model edits */
SF_API int sf_image_sampling_info(sf_image* image, float* guidance, int32_t* flags);

/* The tokens of a prompt as the model reads it, the model's own template around the text. Buffer rule. They are
 * not cut: an image reads the first sf_image_max_prompt_tokens of them. */
SF_API int sf_image_tokenize(sf_image* image, const char* prompt_utf8, int32_t* ids, int* count);

/* Open the NPU context of a size and allocate its buffers, which the first image of a size otherwise does. A
 * model holds one size at a time beside its weights, the buffers of the last size are released first. FLUX.2
 * klein 4B: 7.6 GB of weights, with a size 10 GB at 512, 13.8 GB at 1024, 11.3 GB and 17.5 GB for edits at 512
 * and 1024; references as sf_image_size_supported's. SF_ERR_ARGUMENT for a size the model does not have. Nothing in
 * SF_MEMORY_LOW, where a run loads what it needs. */
SF_API int sf_image_prepare(sf_image* image, int width, int height, int references);

/* Merge LoRA files (safetensors) into the model, each at its strength (1 is the LoRA as trained); count 0 takes
 * them out again. Every call replaces the LoRAs of the last one, and the images after it are made with them.
 * A LoRA is merged into the weights its keys name, in the diffusers, ComfyUI or kohya layout: *merged gets the
 * number of weight pairs merged and *skipped the number of modules that have no place in the model (either may
 * be NULL). SF_ERR_LOAD for a file that cannot be read, the model then stays as it was. */
SF_API int sf_image_set_loras(sf_image* image, const char* const* paths, const float* strengths, int count,
                               int* merged, int* skipped);

/* The image the model is heading for, as a small picture: width x height x 3 bytes, RGB8, two pixels per image token
 * each way (an eighth of the image; a sixteenth for MiniMax-H3). For the progress callback of sf_image_generate, at a
 * "step" with index 1 or more and at "decode"; SF_ERR_UNSUPPORTED before that. Buffer rule on count (*width x
 * *height x 3 bytes). */
SF_API int sf_image_preview(sf_image* image, uint8_t* rgb, int* count, int32_t* width, int32_t* height);

/* Generate one image into rgb: width x height x 3 bytes, RGB8, rows top to bottom. Buffer rule on count, checked
 * before anything runs. on_progress may be NULL. The prompt is cut at sf_image_max_prompt_tokens tokens.
 * SF_ERR_ARGUMENT for a size or step count the model does not have. A model whose text encoder runs on the CPU
 * keeps what it made of the last prompt (and negative prompt) until it is freed: the same prompt again is not read
 * again; this holds for songs and videos too. */
SF_API int sf_image_generate(sf_image* image, const sf_image_request* request, sf_image_progress_callback on_progress,
                              void* user, uint8_t* rgb, int* count);

/* ---- Audio ----------------------------------------------------------------------------------------------------------
 * A model folder whose bundle has "kind" "audio" (ACE-Step 1.5) loads with sf_image_load and makes songs with
 * these: the caption and lyrics through its text encoder on the CPU, the denoising steps on the NPU, the latents
 * through its audio decoder on the CPU. */

/* One song of `seconds`: caption_utf8 describes the music, lyrics_utf8 its words (NULL or "" for an instrumental),
 * language the lyrics' language code (NULL or "": "en"); bpm 0 and NULL or blank keyscale / timesignature leave them
 * to the model; steps 0 takes the model's own step count. */
typedef struct sf_audio_request {
    const char* caption_utf8;
    const char* lyrics_utf8;
    const char* language;
    float seconds;
    int32_t bpm;
    const char* keyscale;
    const char* timesignature;
    int32_t steps;
    uint64_t seed;
    sf_sampling sampling;
    /* A song from audio (sf_audio_tasks says what the model takes). Audio is float32 with the model's channels
     * interleaved at the model's sample rate (sf_audio_info: resample and upmix before the call), its count in
     * samples a channel.
     * task SF_AUDIO_REPAINT: source is kept but for the window [repaint_start, repaint_end) seconds, which is made
     * anew (repaint_end 0 or less: to the song's end). The song is as long as the source, or `seconds` if that is
     * longer: what is past the source is made anew too, so repaint_start = the source's length extends it.
     * task SF_AUDIO_COVER: a new song led by the source's melody and structure, as long as the source (`seconds` is
     * not read). cover_strength: 0 or 1, the whole of it; a value between is refused for now.
     * reference, with any task: the song takes its timbre (30 s of it are read).
     * The song's length is the source's whole latent frames (1920 samples each) where it comes from the source. */
    int32_t task;
    const float* source;
    int32_t source_samples;
    float repaint_start;
    float repaint_end;
    float cover_strength;
    const float* reference;
    int32_t reference_samples;
    /* The base model's tasks (interface 14; sf_audio_tasks SF_AUDIO_TASK_EXTRACT, _LEGO, _COMPLETE): this field is read
     * only for them, so a caller of an earlier interface, whose struct ends before it, is read as before.
     * task SF_AUDIO_EXTRACT: one track of the source (track_utf8, e.g. "vocals"; NULL or "": the model's own choice),
     *   as long as the source (`seconds` is not read).
     * task SF_AUDIO_LEGO: a track (track_utf8) made in the window [repaint_start, repaint_end) over the whole source
     *   as its context, as long as the source or `seconds` if that is longer.
     * task SF_AUDIO_COMPLETE: the source with tracks added (track_utf8: the track classes to add, separated by '|' or
     *   ',', e.g. "drums|bass"; NULL or "": any), as long as the source; source NULL: a song of `seconds` from text.
     * The track names the model knows: woodwinds, brass, fx, synth, strings, percussion, keyboard, guitar, bass,
     * drums, backing_vocals, vocals. */
    const char* track_utf8;
} sf_audio_request;

#define SF_AUDIO_TEXT 0             /* text to music: no source */
#define SF_AUDIO_REPAINT 1
#define SF_AUDIO_COVER 2
#define SF_AUDIO_EXTRACT 3          /* the base model's tasks (interface 14) */
#define SF_AUDIO_LEGO 4
#define SF_AUDIO_COMPLETE 5

/* An audio model's sample rate, channels and longest song, in seconds; SF_ERR_UNSUPPORTED for a model that does
 * not make songs. Any argument may be NULL. */
SF_API int sf_audio_info(sf_image* model, int32_t* sample_rate, int32_t* channels, float* max_seconds);

/* What an audio model does with audio: which of SF_AUDIO_TASK_* its folder has the parts for. */
#define SF_AUDIO_TASK_REPAINT 1     /* task SF_AUDIO_REPAINT: the folder has the audio encoder */
#define SF_AUDIO_TASK_COVER 2       /* task SF_AUDIO_COVER: and the audio tokenizer */
#define SF_AUDIO_TASK_REFERENCE 4   /* reference: the audio encoder (ACE-Step's; Stable Audio 3 reads no reference) */
#define SF_AUDIO_TASK_EXTRACT 8     /* task SF_AUDIO_EXTRACT: a base model (ACE-Step 1.5 base) with the audio encoder */
#define SF_AUDIO_TASK_LEGO 16       /* task SF_AUDIO_LEGO: the same */
#define SF_AUDIO_TASK_COMPLETE 32   /* task SF_AUDIO_COMPLETE: the same */
SF_API int sf_audio_tasks(sf_image* model, int32_t* flags);

/* Generate one song into samples: float32, the channels interleaved, at the model's sample rate, peak-normalized as
 * the pipeline writes it. Buffer rule on count, in floats (the song's latent frames, 25 a second rounded up or the
 * source's, times the decoder's 1920 samples a frame, times the channels), checked before anything runs: a call with
 * a count of 0 returns SF_ERR_BUFFER and the count of the request's song. on_progress may be NULL; its stages are
 * "text", "encode" (the source and reference audio), "step" and "decode", as sf_image_generate's. SF_ERR_ARGUMENT
 * for a length, step count or task the model does not have.
 * A music model with a language model (HeartMuLa 3B from audio.cpp's GGUF, interface 14, additive) runs its language
 * model's token steps and its codec's flow blocks on the NPU where the library has their kernels (each takes the NPU
 * lock for itself), the rest on the CPU: caption_utf8 its music tags (comma separated, e.g. "pop,piano,female vocal"),
 * lyrics_utf8 its lyrics (required; section tags such as [Verse] in the text), seconds the most it makes (0: 120, up to
 * 600), steps its codec's flow steps (0: 10, up to 100), sampling.guidance its language model's classifier-free guidance
 * (0: 1.5); language, bpm, key, time signature, the negative prompt, the sampler and the tasks from audio are not read
 * (SF_AUDIO_TEXT only: sf_audio_tasks reports none). The count of the buffer rule is the most the request makes; the
 * song ends where the model ends it, so on SF_OK *count is the floats made (stereo, 48 kHz), which can be fewer.
 * Progress: "text", "step" (language model frames, index of the most), "decode" (the codec's flow steps, then its
 * chunks); non-zero cancels (SF_ERR_CANCELLED).
 * ACE Music V1 Flash from audio.cpp's GGUF (interface 14, additive) runs its language model's token steps, its DiT's
 * matrix products and its decoder's blocks on the NPU where the library has their kernels (they take the NPU lock for
 * themselves), the rest on the CPU: caption_utf8 the description, lyrics_utf8 the lyrics (NULL or "": an instrumental),
 * language the lyrics' language code (NULL, "" or "auto": the model's plan's), seconds 0.08 to 600 (0: 30), steps the
 * DiT's steps (0: 15, up to 100); sampling.guidance must be 0 or 1 (it runs without guidance); bpm, key and time
 * signature are its plan's, not read; SF_AUDIO_TEXT only.
 * The song may end early as HeartMuLa's (*count the floats made). Progress: "text" (its plan and text encoders),
 * "step" (music tokens, index of the most), "decode" (DiT evaluations and decoder tiles, against an estimate).
 * YuE2 3B from audio.cpp's GGUF files (interface 14, additive; CC BY-NC 4.0) runs its acoustic flow and its language
 * model's token steps on the NPU where the library has their kernels, the rest on the CPU: the model path
 * is its folder (the model GGUF yue2-3b-q8_0.gguf or -q4_0.gguf, the VAE GGUF yue2-vae-f16.gguf, yue2-qwen.tiktoken and
 * the yue2-*-config.json sidecars, beside them or in sidecars\; of two model files the Q8_0 one) or the model GGUF
 * itself. caption_utf8 its style (required: genre, instruments, mood, voice), lyrics_utf8 its lyrics (NULL or "": an
 * instrumental; section tags such as [Verse] in the text), track_utf8 its planning route (read for this model only:
 * NULL, "" or "full": a chord-annotated ABC score first, "melody": a melody-only score, "off": no score), seconds the
 * most it makes (0: the model's own end, at most 360; 25 music tokens a second), steps the acoustic flow's midpoint
 * steps (0: 8, up to 64), sampling.guidance the music tokens' classifier-free guidance (0: 1, the route off's 1.01; up
 * to 20); language, bpm, key, time signature and the negative prompt are not read; SF_AUDIO_TEXT only. The song ends
 * where the model ends it (*count the floats made: stereo at 48 kHz). Progress: "text" (score tokens, index of the
 * most), "step" (music tokens, index of the most, then the flow's steps), "decode" (VAE tiles of 1024 frames). */
SF_API int sf_audio_generate(sf_image* model, const sf_audio_request* request, sf_image_progress_callback on_progress,
                              void* user, float* samples, int* count);

/* ---- Speech (interface 14) ------------------------------------------------------------------------------------------
 * Text to speech from audio.cpp's GGUF file of OmniVoice or Reverb TTS (sf_model_kind: SF_MODEL_SPEECH), loaded with
 * sf_image_load_paths like a music model (the file, or a folder of it alone; component folders are not read). The
 * generator's layers run on the NPU, its embeddings, audio heads and sampling, the text rules and the audio codec
 * (Higgs Audio v2) on the CPU. The first load packs the weights into a cache beside the file ("<file>.npu-cache",
 * or under %LOCALAPPDATA%\StrixFlow\npu-cache when that folder cannot be written). The handle's image, audio and video
 * calls return SF_ERR_UNSUPPORTED. Only OmniVoice and Reverb run on the NPU: the other speech models below run wholly
 * on the CPU, load without a kernel set or an NPU (kernels_path is not read) and do not take the NPU lock.
 * NeuTTS 2E (audio.cpp's neutts GGUF) runs wholly on the CPU (a Qwen3 token generator
 * and the NeuCodec decoder): its nine preset voices only (no cloning), English only, instruction_utf8 one of its
 * emotions (angry, disgusted, sad, happy, fearful, neutral, surprised; NULL or "" neutral). Chatterbox Turbo
 * (audio.cpp's chatterbox_turbo GGUF) runs wholly on the CPU too (a GPT-2 token generator, S3Gen's two-step flow and
 * the HiFT vocoder): its built-in voice only ("default"; no cloning), English only, the model's tags ([laugh], [sigh],
 * [cough], [whispering], ...) written in text_utf8, the seed its sampling's. Libra TTS (audio.cpp's libra_tts GGUF) runs
 * wholly on the CPU too (two Qwen3 token generators and the Qwen3 TTS speech tokenizer's decoder): its eight preset voices
 * (no cloning), 16 languages (language NULL, "" or "auto" detects each chunk's by its script, Latin script as English),
 * instruction_utf8 a speaking style (warm, cheerful, excited, sad, frightened, calm, serious, wry, tender, whispering,
 * dramatic, documentary, or one of the model's trained phrases), speed below 1 slow and above 1 fast (a pace: it needs a
 * style), tags such as <laugh> or <sigh> written in text_utf8, the seed its sampling's. MagpieTTS Multilingual 357M
 * (audio.cpp's magpie_tts GGUF) runs wholly on the CPU (an encoder-decoder with an autoregressive local transformer and
 * NanoCodec, 22.05 kHz): its five baked voices (Aria, Jason, John, Leo, Sofia, or their index; no cloning), language one
 * of ar-AE, ar-MSA, ar-SA, de, en (default), es, fr, hi, it, ko, pt-BR, vi, zh (spoken as given, not detected), guidance
 * its classifier-free guidance (default 2.5), the seed its sampling's. VoxMel 0.6B (audio.cpp's voxmel_tts GGUF) runs
 * wholly on the CPU (a Qwen2 backbone, flow heads, two residual tiers and Vocos): English and Mandarin as the text is
 * written (language is not read), no preset voices: without voice_audio a voice of its own, with voice_audio and its
 * exact reference_text_utf8 that voice; steps its Euler steps (default 32, up to 256), guidance its text guidance
 * (default 3.5), the seed its noise's. Qwen3 TTS (audio.cpp's qwen3_tts GGUF: the 1.7B and 0.6B CustomVoice and the
 * VoiceDesign checkpoints, and the 1.7B and 0.6B Base, which clone) runs on the CPU, its talker's token steps on the NPU
 * where the library has a program of its shape (a Qwen3 talker, its code
 * predictor and the Qwen3 TTS speech tokenizer's decoder; Base also its encoder and the ECAPA-TDNN speaker encoder):
 * Base (flags SF_SPEECH_CLONE | SF_SPEECH_REFERENCE_TEXT | SF_SPEECH_LANGUAGE) requires voice_audio, and with its exact
 * reference_text_utf8 clones in context, without it from the reference's x-vector only (no voice, no instruction);
 * CustomVoice its nine speakers (voice required: aiden,
 * dylan, eric, ono_anna, ryan, serena, sohee, uncle_fu, vivian, any case; dylan and eric speak Beijing and Sichuan
 * dialect when the language is Chinese or auto), VoiceDesign no presets (the voice comes from instruction_utf8);
 * instruction_utf8 the style or the voice described in words, language NULL, "" or "auto" (the model's guess) or one of
 * chinese, english, japanese, korean, german, french, russian, portuguese, spanish, italian (or their ISO codes), the
 * seed its sampling's; no speed. tiny-voca (audio.cpp's tiny_voca GGUF, 4.5M parameters) runs wholly on the CPU: English
 * only (language NULL, "", en, en-us or English), voices M2 (default) and F2, speed 0.25 to 4, the seed its noise's.
 * Voxtral TTS (audio.cpp's voxtral_tts GGUF, CC BY-NC 4.0) runs on the CPU, its token generator's steps on the NPU
 * where the library has a program of its shape (a Ministral token generator, an
 * acoustic flow transformer and its causal codec, 24 kHz): its 20 preset voices (default casual_male; no cloning, no
 * instruction, no speed), language one of en, de, es, fr, it, nl, pt, ar, hi (it only picks the default voice,
 * <language>_male, when voice is empty: the text is spoken as written), steps the flow's Euler steps (default 7, up to
 * 64), guidance its classifier-free guidance (default 1.2), the seed its noise's. Higgs Audio v3 TTS (audio.cpp's
 * higgs_audio_tts GGUF, research and non-commercial licence) runs on the CPU, its token generator's steps on the NPU
 * where the library has a program of its shape (a Qwen3 4B token generator and the
 * Higgs Audio v2 codec, 24 kHz): no preset voices (the seed's voice), voice_audio clones with or without its
 * reference_text, the model's tags (<|emotion:elation|>, <|style:whispering|>, <|prosody:pause|>, <|sfx:laughter|>, ...)
 * written in text_utf8, instruction_utf8 comma separated tag names put before the text (elation, whispering,
 * speed_slow, ...); language is not read, no speed, the seed its sampling's. VoxCPM2 (audio.cpp's voxcpm2 GGUF,
 * Apache-2.0) runs on the CPU, its two token generators' steps on the NPU where the library has a program of their
 * shape (two MiniCPM token generators, a local DiT and the AudioVAE, 48 kHz): no preset
 * voices (the seed's voice), instruction_utf8 a voice described in words (put before the text in parentheses),
 * voice_audio clones (up to 15 s; with its exact reference_text_utf8 also as a continuation prompt), steps its Euler
 * steps (default 10, up to 64), guidance its classifier-free guidance (default 2), its 30 languages as the text is
 * written (language is not read), no speed, the seed its noise's. Supertonic 3 (audio.cpp's supertonic GGUF, BigScience
 * OpenRAIL-M) runs wholly on the CPU (a 66M-parameter flow-matching model and its vocoder, 44.1 kHz): voices M1 (default)
 * to M5 and F1 to F5 (any case; no cloning, no instruction: <laugh>, <breath>, <sigh> written in text_utf8), language one
 * of en (default), ko, ja, ar, bg, cs, da, de, el, es, et, fi, fr, hi, hr, hu, id, it, lt, lv, nl, pl, pt, ro, ru, sk, sl,
 * sv, tr, uk, vi (or its English name), speed 0.25 to 4 (0: the model's 1.05), steps its Euler steps (default 8, up to
 * 128), the seed its noise's; guidance is fixed (not read). GigaEdge TTS (audio.cpp's gigaedge_tts GGUF, MIT) runs wholly
 * on the CPU (a VITS with a one-layer BERT, the GigaEdge SDK's Russian text stage, 24 kHz): Russian only (language NULL,
 * "", "auto", ru or Russian; numbers, dates, units, abbreviations and Latin words are read out by its normalizer, '+'
 * before a vowel sets its stress), voices voice_1 (default) and voice_2, speed 0.25 to 4, the seed its noise's (two seeds
 * a sentence); no steps, no guidance, no cloning, no instruction. */

/* A request. size: sizeof(sf_speech_request) (the struct may grow; a smaller size reads the fields before it).
 * text_utf8: what is said (spoken form works best: numbers as words). language: an ISO code (OmniVoice: its 600 and
 * more languages, sf_speech_info's list; Reverb: de, en, es, fr, it, pl, pt), NULL or "" to leave it to the model (Reverb:
 * the voice's). voice: a preset voice of sf_speech_info's voices (Reverb), NULL or "" for the default. voice_audio: a
 * voice to clone, mono float PCM at voice_sample_rate (any rate: resampled), voice_samples of it, NULL for none;
 * reference_text_utf8: its exact transcript (both models need it to clone). instruction_utf8: voice design (OmniVoice:
 * comma separated items of male / female, child / teenager / young adult / middle-aged / elderly, very low ... very high
 * pitch, whisper, an English accent or a Chinese dialect), NULL or "" for none. speed: 0 or 1 for the model's pace,
 * above 1 faster. duration: seconds of speech, 0 to estimate from the text. seed: the same seed gives the same speech.
 * steps: 0 for the model's (sf_speech_info). guidance: OmniVoice's classifier-free guidance, below 0 for the model's.
 * on_audio: the speech while it is made (below), NULL for only the whole clip at the end; audio_user its last argument.
 * Both are read only when size covers them. */

/* Finished audio while the request runs: mono float32 at the model's sample rate, in order, each sample once; samples are
 * valid during the call only. Called on the thread of sf_speech_generate, which waits for it: it must return quickly.
 * Non-zero cancels (SF_ERR_CANCELLED). */
typedef int (*sf_speech_audio_callback)(const float* samples, int count, void* user);

typedef struct sf_speech_request {
    int32_t size;
    const char* text_utf8;
    const char* language;
    const char* voice;
    const float* voice_audio;
    int32_t voice_samples;
    int32_t voice_sample_rate;
    const char* reference_text_utf8;
    const char* instruction_utf8;
    float speed;
    float duration;
    uint64_t seed;
    int32_t steps;
    float guidance;
    sf_speech_audio_callback on_audio;
    void* audio_user;
} sf_speech_request;

#define SF_SPEECH_CLONE 1           /* voice_audio: clones a voice */
#define SF_SPEECH_INSTRUCTION 2     /* instruction_utf8: voice design */
#define SF_SPEECH_REFERENCE_TEXT 4  /* a cloned voice needs reference_text_utf8 */
#define SF_SPEECH_PRESETS 8         /* voice: preset voices (voices) */
#define SF_SPEECH_SPEED 16
#define SF_SPEECH_DURATION 32
#define SF_SPEECH_GUIDANCE 64
#define SF_SPEECH_LANGUAGE 128      /* language (languages) */

/* What a speech model does. size: sizeof(sf_speech_traits), set by the caller. The strings are the handle's, valid until
 * it is freed: voices and languages are names separated by "\n" ("" for none), default_voice "" without presets.
 * npu: 1 when the generator runs on the NPU, 0 on the CPU. */
typedef struct sf_speech_traits {
    int32_t size;
    int32_t sample_rate;
    int32_t flags;              /* SF_SPEECH_* */
    int32_t default_steps;
    int32_t max_steps;
    float default_guidance;
    const char* voices;
    const char* languages;
    const char* default_voice;
    const char* model;          /* "omnivoice" / "reverb" / "neutts" / "chatterbox_turbo" / "libra_tts" /
                                   "magpie_tts" / "voxmel_tts" / "qwen3_tts" / "tiny_voca" / "voxtral_tts" /
                                   "higgs_tts" / "voxcpm2" / "supertonic" / "gigaedge_tts" */
    int32_t npu;
} sf_speech_traits;

SF_API int sf_speech_info(sf_image* model, sf_speech_traits* info);

/* Speak a request into samples: mono float32 at sf_speech_info's sample rate. Buffer rule on count, in floats, with the
 * most the request can make: a call with a count below it (0) returns SF_ERR_BUFFER and that count, checked before
 * anything runs (an empty text, an unknown voice or language, a clone without its transcript fail here with
 * SF_ERR_ARGUMENT). On SF_OK count is the samples made. A long text is spoken in pieces of about 15 s, joined.
 * on_progress (may be NULL): stages "encode" (the voice to clone), "step" (index of count generator passes) and "decode";
 * non-zero cancels (SF_ERR_CANCELLED). The NPU is shared with other processes pass by pass.
 * With the request's on_audio the speech is handed over while it is made, for a player that starts with the first samples
 * it gets; the clip then begins shortly before its first sound. The speech the model makes without it is handed over a few
 * frames at a time by Qwen3 TTS, Libra and GigaEdge, a sentence at a time by tiny-voca. The others are given the text cut
 * at its sentence ends, so their speech differs from the request's without on_audio (as another seed's would): Voxtral and
 * Higgs Audio v3 hand over the frames of a sentence as they are made, the rest whole sentences. A model that is slower
 * than its speech lets the player wait between two sentences rather than inside one; a faster one keeps its first sentence
 * until the next one will be there in time. samples may be NULL with on_audio (no buffer rule, nothing is asked for
 * first): *count is set to the samples made, also when the request is cancelled. With a buffer as well it holds exactly
 * what was handed over. */
SF_API int sf_speech_generate(sf_image* model, const sf_speech_request* request, sf_image_progress_callback on_progress,
                               void* user, float* samples, int* count);

/* ---- Speech recognition of our own (interface 14) -------------------------------------------------------------------
 * Speech to text from audio.cpp's GGUF file of a Whisper-architecture model (audio.cpp's crisperwhisper family:
 * Whisper Large v3 Turbo and its fine-tunes, CrisperWhisper 2.0), of Granite Speech 5.0 TurboCTC, Cohere Transcribe 2.0
 * (Nano), Parakeet TDT 0.6B v3, Canary 180M Flash or Cohere Transcribe 03-2026, or from a Whisper GGUF with Hugging
 * Face's tensor names and the checkpoint's config.json, tokenizer.json and generation_config.json beside it (Whisper
 * medium) (sf_model_kind: SF_MODEL_ASR), loaded with sf_image_load_paths (the file, or a folder of it alone; component
 * folders are not read).
 * Whisper: the encoder's layers on the NPU, the mel front end, the convolution stem and the decoder on the CPU; long
 * audio in windows of up to 30 s, each starting where the last kept word of the one before ends (audio.cpp's rules).
 * Granite, Cohere Transcribe and the FastConformer models (Parakeet, Canary): the encoder's GEMMs on the NPU, the rest
 * and the decoders on the CPU; Granite 30 s chunks, Cohere 35 s, Canary 40 s, Parakeet up to 120 s at once (longer in
 * 100 s windows with 10 s of context each side). The first load packs the NPU's weights
 * into a cache beside the file ("<file>.npu-cache", or under %LOCALAPPDATA%\StrixFlow\npu-cache). These are not
 * FastFlowLM's engines (sf_whisper_*). The handle's image, audio, video and speech calls return SF_ERR_UNSUPPORTED. */

#define SF_ASR_TIMESTAMPS 1     /* word times */
#define SF_ASR_LANGUAGE 2       /* the request chooses the language (languages) */
#define SF_ASR_DETECT 4         /* or the model detects it (language NULL, "" or "auto") */
#define SF_ASR_TRANSLATE 8      /* task SF_ASR_TASK_TRANSLATE (to English) */
#define SF_ASR_PROMPT 16        /* prompt_utf8: text the transcript continues from, or the model's kind of hint */
#define SF_ASR_SPEAKERS 32      /* the result's segments are speaker turns: segment_speakers labels them */

#define SF_ASR_TASK_TRANSCRIBE 0
#define SF_ASR_TASK_TRANSLATE 1

/* What a speech recognizer does. size: sizeof(sf_asr_traits), set by the caller. The strings are the handle's, valid
 * until it is freed: languages are ISO codes separated by "\n" ("" when the model takes none). npu: 1 when the encoder
 * runs on the NPU. */
typedef struct sf_asr_traits {
    int32_t size;
    int32_t sample_rate;        /* the model's (16000; VibeVoice ASR 24000); a request's audio at any rate is resampled */
    int32_t flags;              /* SF_ASR_* */
    int32_t window_seconds;     /* the audio a window takes (30) */
    const char* languages;
    const char* default_language;   /* "" when the model detects it or takes none */
    const char* model;          /* "whisper" / "granite" / "cohere" / "parakeet" / "canary" / "cohere0326" / "qwen3asr" /
                                   "confucius" / "mossdiarize" / "gigaam" / "granitespeech" / "voxtral" /
                                   "higgs" / "vibevoice" */
    int32_t npu;
} sf_asr_traits;

SF_API int sf_asr_info(sf_image* model, sf_asr_traits* info);

/* A request. size: sizeof(sf_asr_request) (the struct may grow; a smaller size reads the fields before it).
 * samples: mono float PCM, count of them at sample_rate (any rate). language: an ISO code of sf_asr_info's languages,
 * NULL, "" or "auto" for the model's default (Whisper: detected from the first window; Cohere Transcribe 2.0: detected,
 * per chunk; Granite and Parakeet take none; Canary and Cohere 03-2026: English). task:
 * SF_ASR_TASK_*. timestamps non-zero: the result's words carry times. prompt_utf8: text the transcript continues from
 * (Whisper), NULL for none. max_tokens: a window's tokens at most, 0 for the model's (Whisper and Cohere 03-2026 256,
 * Cohere Transcribe 2.0 512, Canary the chunk's encoder frames + 50; Parakeet's is its frames times 10 and not set);
 * at most 448, or the model's default where that is more (Cohere Transcribe 2.0 and Granite Speech 5.0 2B 512, Higgs
 * 1024, VibeVoice 32768, Qwen3 ASR and MOSS their generation config's), else SF_ERR_ARGUMENT naming the limit.
 * A recognizer that runs wholly on the CPU (sf_asr_info's npu 0) loads and transcribes without the NPU lock.
 * The language models of Qwen3 ASR, Confucius4 R2T2, MOSS Transcribe Diarize, Granite Speech 5.0 2B, Voxtral Realtime,
 * Higgs Audio v3 STT and VibeVoice ASR make their tokens on the NPU where the library has a program of their shape
 * (npu 1), not in low memory mode.
 * Granite Speech 5.0 2B (model "granitespeech"): language one of its six or none (the model writes what it hears),
 * the translate task (to English), prompt_utf8 keywords separated by commas, max_tokens 512 a piece; one pass up to
 * 60 s, longer audio in pieces cut at pauses.
 * Voxtral Realtime (model "voxtral"): no language (it writes the language it hears), no prompt; the whole clip in one
 * pass, a token every 80 ms of audio, max_tokens counting the text tokens; after 8192 tokens (11 minutes of audio) its
 * steps go on on the CPU.
 * Higgs Audio v3 STT (model "higgs"): no language; prompt_utf8 is the instruction in place of the model's
 * ("Transcribe the speech. Output only the spoken words in lowercase with no punctuation."); max_tokens 1024 a piece;
 * one pass up to 30 s, longer audio in pieces cut at pauses.
 * VibeVoice ASR (model "vibevoice"): no language; the segments are turns with their speaker and times
 * (SF_ASR_SPEAKERS; "S01" is the model's speaker 0, a turn without speech such as "[Silence]" has none); prompt_utf8
 * is context the model reads (names, terms); max_tokens 0 is 32768; one pass up to 20 minutes. */
typedef struct sf_asr_request {
    int32_t size;
    const float* samples;
    int32_t count;
    int32_t sample_rate;
    const char* language;
    int32_t task;
    int32_t timestamps;
    const char* prompt_utf8;
    int32_t max_tokens;
} sf_asr_request;

/* A word with its time in seconds of the request's audio; confidence in [0, 1], or -1 where the model gives none. */
typedef struct sf_asr_word {
    const char* text;
    float start;
    float end;
    float confidence;
} sf_asr_word;

/* A window's committed text and its time span. */
typedef struct sf_asr_segment {
    const char* text;
    float start;
    float end;
} sf_asr_segment;

/* A transcript, the library's until sf_asr_result_free. words is empty without timestamps. */
typedef struct sf_asr_result {
    const char* text;
    const char* language;       /* the language transcribed in */
    int32_t word_count;
    const sf_asr_word* words;
    int32_t segment_count;
    const sf_asr_segment* segments;
    int32_t windows;
    float audio_seconds;
    float encode_seconds;       /* the encoder's time, summed over the windows (the mel front end included) */
    float decode_seconds;       /* the decoder's */
    /* Added in interface 14 (read only when SF_ASR_SPEAKERS is set): segment_count labels, one per segment ("S01",
     * "S02", ... as the model numbers the speakers it hears), NULL when the model gives none. */
    const char* const* segment_speakers;
} sf_asr_result;

/* Transcribe a request. on_progress (may be NULL): stage "window" with the window's index and an estimate of their
 * count, before each window; non-zero cancels (SF_ERR_CANCELLED). The NPU is shared with other processes window by
 * window. SF_ERR_ARGUMENT for an unknown language or a task the model has not. On SF_OK *out is the result. */
SF_API int sf_asr_transcribe(sf_image* model, const sf_asr_request* request, sf_image_progress_callback on_progress,
                             void* user, sf_asr_result** out);
SF_API void sf_asr_result_free(sf_asr_result* result);

/* ---- Video ----------------------------------------------------------------------------------------------------------
 * A model folder whose bundle has "kind" "video" (LTX-2.5, MiniMax-H3-Video) loads with sf_image_load and makes
 * videos with these: the prompt through its text encoder on the CPU, the denoising steps on the NPU, the latents
 * through its video decoder (the CPU; MiniMax-H3-Video's blocks on the NPU when its kernel set has them).
 * sf_image_limits gives its size step and largest size; sf_image_default_steps its step count. */

/* One video: width x height pixels (multiples of sf_image_limits' step), frames the model's first frames plus a
 * multiple of its frame step, frame_rate the rate the frames are timed at (0: the model's), steps 0 for the model's
 * own. */
typedef struct sf_video_request {
    const char* prompt_utf8;
    int32_t width;
    int32_t height;
    int32_t frames;
    float frame_rate;
    int32_t steps;
    uint64_t seed;
    sf_sampling sampling;
} sf_video_request;

/* A video model's frame rule (a video is first_frames + frame_step k frames: LTX-2.5 1 + 8 k, MiniMax-H3-Video
 * 5 + 17 k), its most latent tokens (latent frames x (height / 32) x (width / 32)) and the frame rate it times frames
 * at by default; SF_ERR_UNSUPPORTED for a model that is not a video model. Any argument may be NULL. */
SF_API int sf_video_info(sf_image* model, int32_t* first_frames, int32_t* frame_step, int32_t* max_tokens,
                          float* frame_rate);

/* Generate one video into rgb: frames x height x width x 3 bytes, RGB8, frame after frame, rows top to bottom. Buffer
 * rule on count, checked before anything runs. on_progress may be NULL; its stages are "text", "step" and "decode";
 * "decode" comes repeatedly, index of count being the decoder's progress (thousandths). SF_ERR_ARGUMENT for a size,
 * length or step count the model does not have. A model with sound decodes it after the frames (sf_video_audio). */
SF_API int sf_video_generate(sf_image* model, const sf_video_request* request, sf_image_progress_callback on_progress,
                              void* user, uint8_t* rgb, int* count);

/* A video model's sound (MiniMax-H3-Video whose folder has its audio decoder, vae_decoder_audio.bin): its sample rate
 * (32000), its channels (2) and the samples a channel of the sound of a video of `frames` frames (frames 0 or less:
 * 0); a video of F frames at the model's 24 fps has round(F x 40 / 24) audio latents of 800 samples, so its sound is
 * as long as the frames give or up to 1/80 s longer. SF_ERR_UNSUPPORTED for a model that makes no sound (LTX-2.5, a
 * folder without the decoder). Any pointer may be NULL. */
SF_API int sf_video_audio_info(sf_image* model, int32_t frames, int32_t* sample_rate, int32_t* channels,
                               int32_t* samples);

/* The sound of the video the last sf_video_generate made, decoded with its frames (under a second of CPU for 5 s of
 * video): float32 in [-1, 1], the channels interleaved, at sf_video_audio_info's rate, as the pipeline returns it (no
 * normalization). Buffer rule on count, in floats (sf_video_audio_info's samples x channels): 0 before the first video
 * and after a run that failed or was cancelled; a call refused before it runs (SF_ERR_ARGUMENT, SF_ERR_BUFFER) leaves
 * the last sound as it was. SF_ERR_UNSUPPORTED for a model that makes no sound. sf_video_request and
 * sf_video_generate are as they were: a caller that does not ask for the sound gets the frames as before. */
SF_API int sf_video_audio(sf_image* model, float* samples, int* count);

/* ---- Upscale (interface 13) -----------------------------------------------------------------------------------------
 * Image upscalers of the RRDBNet family (ESRGAN, Real-ESRGAN and the models trained on it: 64 features, 32 growth
 * channels, any number of blocks, x4 or x2, 3 channels in and out) on the NPU, from their published file: GGUF (F32,
 * F16 or BF16 tensors, as stable-diffusion.cpp's converter writes them) or safetensors, with BasicSR's tensor names
 * (conv_first, body.N.rdbM.convK, conv_body, conv_up1, conv_up2, conv_hr, conv_last) or old ESRGAN's (model.N). One
 * kernel set (ESRGAN-NPU2) runs them all; the weights are packed for it when the file is loaded (a second or two,
 * nothing is written to disk). An image runs in tiles that overlap and are blended, so any size runs. */
typedef struct sf_upscaler sf_upscaler;

/* NULL, or all zero, takes the defaults. tile: a tile size of the kernel set (input pixels a side; 0: its first, 128);
 * overlap: input pixels a tile reads past the part of the image it gives, each side (0: the kernel set's, 16; the
 * outer half of it is left out of the blend, the inner half ramps); memory: SF_MEMORY_KEEP (SF_MEMORY_LOW is taken as
 * KEEP for now: the model holds its packed weights, 60 MB for 23 blocks, and a tile's buffers, 0.2 GB at 128). */
typedef struct sf_upscale_options {
    int32_t tile;
    int32_t overlap;
    int32_t memory;
} sf_upscale_options;

/* Whether model_path is an upscaler this library runs: SF_OK, else SF_ERR_LOAD and sf_last_error says why (not a
 * GGUF or safetensors file, not an RRDBNet of 64 / 32, a x1 model, a quantized tensor type). Reads the file's
 * header only; nothing of the NPU. */
SF_API int sf_upscale_check(const char* model_path);

/* Load an upscaler from its file on the kernel set in kernels_path (a folder with flex_kernels.json of format
 * tensorstack-esrgan-kernels-v1; NULL: the one built into this library). SF_ERR_LOAD names what is wrong. */
SF_API int sf_upscale_load(const char* model_path, const char* kernels_path, const sf_upscale_options* options,
                           sf_upscaler** out);
SF_API void sf_upscale_free(sf_upscaler* upscaler);

/* The model's scale (4 or 2) and blocks, the tile size and overlap it runs with and the largest side of an input
 * image. Any argument may be NULL. */
SF_API int sf_upscale_info(sf_upscaler* upscaler, int32_t* scale, int32_t* blocks, int32_t* tile, int32_t* overlap,
                           int32_t* max_side);

/* Upscale one image: rgb is height rows of width x 3 bytes (RGB8, rows top to bottom), out gets (height x scale) rows
 * of (width x scale) x 3 bytes. Buffer rule on count, checked before anything runs. Any size from 1 x 1 up to
 * max_side a side (and an output under 2 GB) runs; a side under the tile size is padded by reflection for the
 * network (the result then differs from the network on the whole image near those edges). on_progress (may be NULL)
 * is called with stage "tile" before each tile, index the tiles done and count the tiles, and once more at the end
 * with index = count; non-zero stops the image (SF_ERR_CANCELLED, out unwritten). The NPU lock is taken per tile,
 * so another process's call runs between two tiles. */
SF_API int sf_upscale_image(sf_upscaler* upscaler, const uint8_t* rgb, int32_t width, int32_t height,
                            sf_image_progress_callback on_progress, void* user, uint8_t* out, int* count);

#ifdef __cplusplus
}
#endif
