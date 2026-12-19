/* StrixFlow.h - step-level C surface over the FastFlowLM engine and StrixFlow's diffusion engine (images, songs,
 * videos).
 * Plain C: int status returns (0 = ok, negative = error), text through sf_last_error(),
 * no STL and no exceptions across the boundary. One model per handle, one thread per handle.
 *
 * The NPU runs one job at a time: two contexts with commands in flight time each other out in the driver. Every
 * call that runs the NPU, or loads or frees a model, holds a lock that all processes using this library share
 * (a named mutex of the session), so models in several processes take turns call by call: a token of a chat
 * between two steps of an image. A call waits while a call of another process runs. The callbacks a call takes
 * (sf_text_callback, sf_cancel_callback, sf_image_progress_callback) run on the calling thread while it holds that
 * lock: they must return quickly and must not wait for another sf_* call, of this process or another, or every
 * process that uses the NPU waits with them.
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
#define SF_API_VERSION 10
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

/* Whisper is a separate engine with its own handle. model_info_json is its model_list.json entry. */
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
 * match their fingerprint, else SF_ERR_LOAD names the file, the folder it was found in and what is wrong. Paths UTF-8.
 * The image, audio and video models all load through these calls. */
SF_API int sf_image_load_paths(const char* model_path, const char* kernels_path, const char* const* component_dirs,
                               int count, int memory, sf_image** out);
SF_API void sf_image_free(sf_image* image);

/* What a folder holds, from its model.config or bundle.json ("kind"): SF_MODEL_IMAGE, SF_MODEL_AUDIO, SF_MODEL_VIDEO,
 * or SF_MODEL_NONE (no bundle: a language or speech model's folder, or no folder). SF_ERR_LOAD (negative) when its
 * model.config or bundle.json cannot be read, or names a kind this library does not know (a newer model). */
#define SF_MODEL_NONE 0
#define SF_MODEL_IMAGE 1
#define SF_MODEL_AUDIO 2
#define SF_MODEL_VIDEO 3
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
} sf_audio_request;

/* An audio model's sample rate, channels and longest song, in seconds; SF_ERR_UNSUPPORTED for a model that does
 * not make songs. Any argument may be NULL. */
SF_API int sf_audio_info(sf_image* model, int32_t* sample_rate, int32_t* channels, float* max_seconds);

/* Generate one song into samples: float32, the channels interleaved, at the model's sample rate, peak-normalized as
 * the pipeline writes it. Buffer rule on count, in floats (the song's latent frames, 25 a second rounded up, times
 * the decoder's 1920 samples a frame, times the channels), checked before anything runs. on_progress may be NULL; its
 * stages are "text", "step" and "decode", as sf_image_generate's. SF_ERR_ARGUMENT for a length or step count the
 * model does not have. */
SF_API int sf_audio_generate(sf_image* model, const sf_audio_request* request, sf_image_progress_callback on_progress,
                              void* user, float* samples, int* count);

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
 * length or step count the model does not have. */
SF_API int sf_video_generate(sf_image* model, const sf_video_request* request, sf_image_progress_callback on_progress,
                              void* user, uint8_t* rgb, int* count);

#ifdef __cplusplus
}
#endif
