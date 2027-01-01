---
parent: high-level-design
prefix: REG
---

# Registration

## Context and Design Philosophy

Registration is everything vLLM sees of this plugin before a request arrives: the entry point,
the architecture key, how the Hub checkpoint's configuration and tokenizer become a served
configuration, and the engine settings the model refuses. Its job is to make a misconfigured
server fail at startup with a message naming the setting, rather than serve wrong transcripts or
fail on the first stream.

Two principles govern it:
- **Coexist without touching the offline plugin.** The Hub card names `Nemotron3_5AsrForRNNT`,
  which is the offline plugin's architecture key. This plugin registers a different key and never
  writes the offline key or its configuration hook.
- **Check the surface actually used, where it is used.** Startup checks test for the calls the
  plugin makes, in the process that makes them, so a check failure means the plugin genuinely
  cannot run.

## Entry point and `register()`

The distribution `vllm-nemotron-asr-streaming` exposes one `vllm.general_plugins` entry point,
`nemotron_asr_streaming`. vLLM calls it once per process. In the API server it runs before
argument parsing and model configuration, so the parser and tokenizer mode exist when
`--config-format` and `--tokenizer-mode` are resolved; engine-core and worker processes receive
the resolved configuration and load the plugin so the architecture and model hooks are
registered before the model is built. When `VLLM_PLUGINS` is set it is an allowlist of
entry-point names and must include `nemotron_asr_streaming`; otherwise the parser and tokenizer
mode below do not exist and core rejects `--config-format nemotron_asr_streaming` as unknown.

`register()` performs the following, and changes no registry until the core check has passed:
1. **Core check.** The installed vLLM must carry the state-layer surface the model uses:
   `ModelState` defines the six model-state hooks of vllm#67583 (Core hooks, below) and
   `take_failed_requests`; `MambaManager.layer_config` accepts `recomputable`, the parameter
   through which a state layer declares a KV-cache group that its tokens cannot rebuild;
   `MambaAttentionBackendEnum` has the member `PERSISTENT_STATE`;
   and `vllm.model_executor.models.interfaces` defines `SupportsPersistentState` with the setting
   `persistent_state_stream_mode`. v0.2.0rc4 checks every item but the last; the check of
   `persistent_state_stream_mode`, which would refuse stage 1 and stage 2 cores by name, waits for a later plugin release (README, Future roadmap). The core-route design (the `transcription`
   design) would add `SpeechToTextConfig`'s field `stream_chunk_samples`, which the release core
   lacks. None of these checks
   imports a model class module. A missing item raises, naming each and stating that the plugin
   needs a vLLM build with RFC 1's state layer, its input-driven stream mode and vllm#67583's
   model-state hooks. The whole
   model-adapter dependency table is checked again when the model class is imported
   (Model-adapter dependencies). `register()` checks no client call: on the target core
   `AsyncLLM.generate` admits a persistent-state stream without an admission argument, and the
   session factory checks its own calls (the `session` design). `register()` initializes no device
   and loads no model; the imports it needs may pull in engine modules transitively.
2. **Architecture.** `ModelRegistry.register_model("Nemotron3_5AsrStreamingForRNNT",
   "vllm_nemotron_asr_streaming:Nemotron3_5AsrStreamingForRNNT")`, a lazy reference to the
   package. The package resolves that name on first access through a module `__getattr__`,
   which imports `vllm_nemotron_asr_streaming.model` and returns its class, so importing the
   package still imports no model module. The reference names the package because of core's
   model-info cache. Core records what it reads of a registered class (its interfaces and its
   persistent-state settings, such as `persistent_state_stream_mode`) under
   `$VLLM_CACHE_ROOT/modelinfos`, keyed on a hash of the referenced module's file. When that file
   is a package's `__init__.py`, the hash covers every `.py` file under the package
   (`_LazyRegisteredModel._get_modelinfo_module_hash`). The class is defined in
   `nemotron_asr/nemotron_asr.py`, and `model.py` only re-exports it. A reference to
   `vllm_nemotron_asr_streaming.model` would therefore key the cache on `model.py` alone. A class
   setting changed in a later version of the plugin would then be read from the earlier
   version's entry, and core would configure the engine from the stale value (REG-003, REG-019,
   REG-020).
3. **Configuration hook.** `MODELS_CONFIG_MAP["Nemotron3_5AsrStreamingForRNNT"]` set to the
   plugin's verify-and-update class (post-override validation, below).
4. **Config parser.** `register_config_parser("nemotron_asr_streaming")` installs the card parser.
5. **Tokenizer mode.** Registers the tokenizer mode `nemotron_asr_streaming` (below).
6. **Offline-key guard.** The offline registry entry and its `MODELS_CONFIG_MAP` entry are
   compared before and after; any change raises.

`register()` is idempotent within a process. The model-adapter dependencies (below) are checked
when the model class is imported in the worker, before any weights load.

### Logging

Each module that logs names its logger by its module path (`logging.getLogger(__name__)` or
vLLM's `init_logger(__name__)`). When the package is imported, it makes vLLM's `vllm` logger the
parent of its root logger, `vllm_nemotron_asr_streaming`, and keeps that logger's handlers, level
and `propagate` (REG-021). Unless an existing logging configuration named it, the logger has
Python's defaults: no handler, level `NOTSET` and `propagate` true. Assigning `parent` does not
clear the level decisions that loggers cache, so a module logger that checked a level before the
import would keep the old answer; the package sets the root logger's level to its current value,
which clears every logger's cache. Under core's default logging
configuration, with no override for a plugin logger, a record from any module logger then reaches
the handlers of the `vllm` logger once and follows its level, which `VLLM_LOGGING_LEVEL` sets, so
the plugin's INFO lines appear under `vllm serve` without additional logging configuration.
vLLM-Omni assigns the parent the same way for `vllm_omni` (`vllm_omni/logger.py`), and also
clears that logger's handlers and resets its `propagate` and level. The plugin does not, because
logging configuration may already exist when the package is imported, and a reset would discard
what it set for `vllm_nemotron_asr_streaming`. The target core configures logging explicitly
(`configure_logging_from_args` in the CLI); its order relative to plugin loading depends on the
entry path (the CLI loads plugins while it builds the `serve` parser, before it configures
logging). The step needs only
`logging.getLogger("vllm")`, so importing the package still imports no vLLM module.

Core's default logging configuration attaches a handler to the `vllm` logger alone, with
`propagate` false; a logger outside that hierarchy gets no handler under `vllm serve`. Under that
configuration the re-parented logger holds no handler of its own, so it keeps reaching whatever handler vLLM
installs when it reconfigures logging in a process. Python documents `Logger.parent` as
read-only; the package assigns it directly, following vLLM-Omni's pattern.

The guarantee holds for core's default configuration only, which sets `disable_existing_loggers`
to false. A custom configuration (`VLLM_LOGGING_CONFIG_PATH`) applied with `dictConfig` disables
every logger that exists at that moment and that it neither names nor holds as a dotted-name child
of a named logger, unless it sets `disable_existing_loggers` to false; the plugin's loggers are
children of `vllm` by `parent` only. Loggers created afterward are not disabled, and a disabled
logger does not stop records that an enabled descendant propagates through it, so which plugin
lines such a configuration suppresses depends on import order. To avoid that, a custom
configuration sets `disable_existing_loggers` to false or names `vllm_nemotron_asr_streaming`. A custom
configuration that gives both `vllm` and Python's root logger a handler and lets `vllm` propagate
prints each plugin line twice, as it does each core line. With `VLLM_CONFIGURE_LOGGING=0`, core
installs no handler, and the application's own logging configuration decides where the plugin's
lines go.

Rejected alternatives: logging straight to the `vllm` logger, as some platform plugins do, which
loses each module's logger name, so a logging configuration cannot set a level or handler for the
plugin's modules apart from core's; copying vLLM's handlers onto the package logger, which must be repeated after each
reconfiguration; and a logger named under `vllm` that is not a vLLM module, which no core logger
does.

## Card parser

The Hub card's `model_type` (`nemotron3_5_asr`) has no vLLM configuration class, and its
`architectures` names the offline key. The served configuration is produced by a config parser
selected with `--config-format nemotron_asr_streaming`.

`parse(model, trust_remote_code, revision, code_revision, **kwargs)` loads `config.json` and
`processor_config.json` from the local path or the requested Hub revision, and accepts one of two
inputs:
- **A Hub card** (has `encoder_config`): translated as below.
- **An already-translated configuration** (its `architectures` is the streaming key, and it has no
  `encoder_config`): used as is.
Anything else raises, naming the expected inputs. For both inputs the parser stores the locale
table from `processor_config.json` in the configuration as `prompt_dictionary` (an already-translated
configuration that stores its own table must agree with the file), and both pass the same schema
check: the control-token layout, `eos_token_id` and `vocab_size`; a positive integer `num_prompts`
(the size of the model's prompt embedding table) that `processor_config.json` repeats; a non-empty
locale table whose values are integer rows in `0 … num_prompts − 1`, where several locale names may
share a row (aliases such as `en` and `en-US`) and some rows may be unused; a non-empty
`card_num_lookahead_tokens` drawn from the five implemented right contexts; and, when present, a
`card_default_num_lookahead_tokens` that is one of `card_num_lookahead_tokens`. Post-override
validation repeats this check on the final configuration, since overrides can change any of these
fields.

The returned `PretrainedConfig` is an instance of the model's configuration class
(`NemotronASRConfig`), which supplies the model's remaining fields and defaults. In particular its
`hidden_size` is the stream carrier row width (17,927), the width core's architecture conversion
reads, and `num_asr_labels` is `blank`. The configuration carries no top-level `sliding_window`:
core would cap the derived context at it, and the encoder's attention window is the model's own
`att_context_left`.

The parser is a function of the checkpoint alone. It does not read `hf_overrides`: core passes it
only the flat overrides, applies them again to the returned configuration, applies dictionary-valued
overrides such as `language_locales` later still, and also calls the parser with no overrides at all
when it derives a generation configuration from a checkpoint that has no `generation_config.json`.
Every rule that depends on launch options runs in post-override validation (below). A callable
`hf_overrides` given to the parser is refused with a message to use the dictionary form.

Translation of a card:
- requires `encoder_config`, `vocab_size == blank_token_id + 1` (labels are `0 … blank-1`),
  `encoder_config.supported_num_lookahead_tokens` and `encoder_config.default_num_lookahead_tokens`;
- mints the control tokens after the blank (see the `transcription` design for the table) as
  these served configuration fields: `eos_token_id` = `blank + 1`, the only EOS, a token no row
  emits; `audio_chunk_token_id` = `blank + 2`, the stream chunk carrier; `eou_token_id` =
  `blank + 3`; and `file_carrier_token_id` = `blank + 4` and `continuation_token_id` = `blank + 5`,
  two reserved IDs that no component schedules or emits. The fields keep the names that
  already-translated configurations carry, so such a configuration passes the schema check
  unchanged; a reserved field's name states no role. Translation sets `vocab_size = blank + 6` and
  the model's logit width to `vocab_size`;
- maps the encoder fields, each required to be an integer: `hidden_size` → `d_model`,
  `num_hidden_layers` → `n_layers`, `conv_kernel_size` → `conv_kernel`, `sliding_window` →
  `att_context_left` (`sliding_window − 1`), `num_mel_bins` → `n_mels`; maps
  `decoder_hidden_size` → `pred_hidden` and `num_decoder_layers` → `pred_rnn_layers` when present;
  refuses a `prompt_intermediate_size` other than `2 × hidden_size`; carries no other encoder
  field; writes the streaming architecture key; and drops `model_type` and `is_encoder_decoder`;
- keeps the card's `num_prompts` (the prompt embedding table has that many rows, which can exceed
  the number of distinct rows the locale table uses);
- sets `max_position_embeddings` to 2^24. The model has no positional limit; this value only lifts
  core's derived context ceiling, so the deployment's `max_model_len` is the effective bound;
- records the card's lookahead set as `card_num_lookahead_tokens` and the card's default lookahead
  (`encoder_config.default_num_lookahead_tokens`; 3, which is 320 ms, on the published card) as
  `card_default_num_lookahead_tokens`; drops `default_prompt_id` (the default locale is the rule in
  the `session` and `transcription` designs) and any top-level `default_num_lookahead_tokens`,
  `num_lookahead_tokens` and `supported_num_lookahead_tokens` the card carries, so that only the
  card's encoder configuration and `--hf-overrides` choose the geometry; the copy of the default
  in `processor_config.json` is not read;
- declares the default segment arms (Segment arms, below): `encoder_execution_arm =
  "dense-graphed"` and `decode_dispatch_arm = "dense-graphed"`.

Every component (the session, the packer, the chunk prompts and the model) takes control-token
IDs from the served configuration, never from constants. The row bound, the most tokens one row
emits (141 for the implemented geometries: 14 encoder frames at 1120 ms of at most 10 labels each,
plus one EOU), has one definition in the geometry manifest module, `SESSION_LIMITS["queue_capacity"]`
(`nemotron_asr/manifests.py:150-156`). The class attributes `persistent_state_max_row_output_tokens`
and `realtime_max_tokens` both take it (Input-driven streams).

Values the translation computes (control-token IDs, `eos_token_id`, vocabulary, logit width,
architecture) win over any same-named card key. Post-override validation refuses a final
configuration in which a computed token or vocabulary value differs from the computed layout,
which catches an override of one. An override of `architectures` selects a different model, whose
own hook runs instead; this plugin does not govern it.

The parser returns the translated dictionary and a `PretrainedConfig` built from it. A generation
configuration derived from it carries only `blank + 1` as EOS and no length limit.

## Tokenizer mode

The card's tokenizer has a base vocabulary of the label pieces (IDs `0 … blank − 1`; some, such as
the language tags, are special), and may already carry added special tokens at and after `blank`:
the published card has `<pad>` at `blank` and `<blank>` at `blank + 1`. Core detokenizes every
emitted token, and `skip_special_tokens` drops only tokens the tokenizer marks special.

The tokenizer mode `nemotron_asr_streaming` (selected with `--tokenizer-mode nemotron_asr_streaming`)
loads the card's tokenizer and takes `blank` from `blank_token_id` in the `config.json` beside the
tokenizer (so `--tokenizer`, when given, must name the checkpoint, and an already-translated
configuration keeps `blank_token_id`). It requires the base vocabulary size to equal `blank`, and
every token the card already has at an ID of `blank` or more to be special and at most `blank + 5`.
It keeps those tokens and appends special tokens for the remaining IDs up to `blank + 5`, so that
IDs `blank … blank + 5` are the blank placeholder, EOS, stream chunk carrier, EOU and two reserved
IDs, all special in both senses core's detokenizers use: flagged special in the tokenizer
backend (the fast incremental path) and listed in `all_special_ids` (the slow path). The published
card's `<blank>` is flagged special but not listed, so the mode lists it. It sets the token at `blank + 1` as the tokenizer's EOS (`eos_token_id =
blank + 1`), whatever its name. Core takes a request's primary EOS from the tokenizer and tests
each emitted token against it (PSTATE-END-008); no row emits `blank + 1`, so this binding gives
core an EOS that never ends a stream, where a label as EOS would end one at that label. Loading fails if any of these conditions does not hold,
if any token lands at an unexpected ID, or if the tokenizer reports any other EOS.

## Server geometry

The model implements five encoder geometries, `80ms`, `160ms`, `320ms`, `560ms` and `1120ms`
(left context 56 frames, right context 0, 1, 3, 6 and 13). The card declares the lookaheads it was
trained for (0, 3, 6 and 13) and a default among them (3). A server serves exactly one geometry,
fixed at startup, as a model loaded in Hugging Face Transformers is fixed by its
`num_lookahead_tokens`; every stream, a file on core's route included, runs at it.

The launch option is a flat `--hf-overrides` key, which core applies to the served configuration:
`num_lookahead_tokens`. The retired key `experimental_native_burst` is refused when true (Engine
settings).

- **Resolution.** The server's lookahead is `num_lookahead_tokens` when the final configuration has
  it (from `--hf-overrides`, or stored by an already-translated configuration), else
  `card_default_num_lookahead_tokens`. One function, `lookahead.served_lookahead(hf_config)`, reads
  those two fields in that order and returns the right context; it raises when neither is present
  or the value is not one of the five implemented right contexts. Every consumer of the geometry
  calls it on the served configuration (One geometry source, below). Translation requires the
  card's default, so a missing lookahead (both fields absent) can arise only from an
  already-translated configuration that stores neither.
- **Implemented, not declared.** Any of the five implemented right contexts is accepted, including
  lookahead 1 (160 ms), which the card does not declare; a value outside the card's set is logged
  as a geometry the checkpoint does not declare. The card's set therefore limits nothing; it is
  recorded for that log line and for the schema check.
- **No served set.** A server serves one geometry, and `supported_num_lookahead_tokens` names a set
  of them. A final configuration that has it is refused, with the remedy to remove it and
  select the geometry with `num_lookahead_tokens`. Translation removes the key from a Hub card, so
  only `--hf-overrides` or an already-translated configuration can supply it.
- **Nominal context.** Validation sets the configuration's `att_context_right` to the server's
  lookahead.
- **Transaction graphs.** The transaction-graph option captures for the server's geometry, any of
  the five; its configuration checks are the `transaction-graph` design's, which validation calls
  (Post-override validation).

## Post-override validation

The configuration hook runs twice during startup:
- `verify_and_update_model_config(model_config)` runs at the end of model configuration, after
  core has applied every override. It resolves the server's geometry (above), sets
  `att_context_right`, and checks: a lookahead is present and is one of the five right contexts;
  no `supported_num_lookahead_tokens` is present; the
  control-token layout, `eos_token_id` and `vocab_size` equal the computed values;
  `language_locales`, when given, maps language codes to locales of that language in the locale
  table (a locale's language is the lowercase letters before the first `-` or uppercase letter,
  when there are two or three of them; `auto` has none); and
  `max_model_len ≥ 3`, the floor of an input-driven model that reads no positions: core admits an
  input only when the frontier token, the input's one token and the one token core reserves for
  sampling fit (`vllm/v1/core/sched/input_driven.py:287-296`; PSTATE-INPUT-026). A row's emitted
  labels are not positions of the request, so the row bound does not enter the floor. It repeats
  the parser's schema check, and checks the generation configuration's EOS. Request EOS and stop
  tokens come from `model_config.try_get_generation_config()`, which loads the checkpoint's
  `generation_config.json` under both `--generation-config auto` and `vllm` (a directory selects
  another file): any `eos_token_id` there must be `blank + 1` alone, because core merges any other
  EOS into the stream's stop tokens (PSTATE-DECL-031) and tests each emitted token against them
  (PSTATE-END-008), so a label ID there would end the stream at that label; the remedy is
  `--generation-config <dir>` naming a directory whose generation configuration has no other EOS.
  A default `max_tokens` from the generation configuration is accepted: core applies no token
  limit to an input-driven stream (PSTATE-DECL-027). It logs each language
  that complete-file transcription cannot map (several distinct rows, no locale named for the
  language itself, and no `language_locales` entry). On a configuration it accepts, it then sets
  the multimodal processor cache's size to 0 (Engine settings, Multimodal processor cache).
- `verify_and_update_config(vllm_config)` runs once while the engine configuration is resolved,
  after `verify_and_update_model_config`, and refuses the engine settings below. It also calls the
  transaction-graph component's configuration checks (`transaction_graph_config_errors`; the
  `transaction-graph` design, Configuration checks and Where the checks run) on the engine
  configuration, whose geometry is the one resolved above, and includes every condition they
  return. Those checks own every rule of the option; this design does not duplicate them. Settings that core resolves only later are
  re-checked, with the option's checks, when the model state is constructed.

Both raise `ValueError` listing every violated condition, so a misconfiguration fails in the API
server before any worker starts.

Validation never changes `encoder_execution_arm`, `decode_dispatch_arm` or
`encoder_capture_sizes`: a value given in `--hf-overrides` is the served value.
`verify_and_update_model_config` also checks `encoder_capture_sizes` and the retired
`encoder_population_bucketing` and `chunk_bucket_graph_populations` (Segment arms, Encoder
capture sizes).

## Engine settings

The persistent-state model needs one copy of each session's state and a single device. It
accepts asynchronous scheduling in every setting (`async_scheduling` `True`, `False` or unset),
with transaction graphs on or off. Core runs an input-driven stream one input per step, in order
(PSTATE-INPUT-007), and under asynchronous scheduling issues a step before it has processed the
outputs of up to `max_concurrent_batches − 1` earlier steps. The model never waits for a step's
result on the host: each row reports its labels, their count and its failure on the device through
the model's sampler, into ring slots that the step selects by its index modulo
`max_concurrent_batches` (Input-driven streams, Output ring), and a failed row marks its
stream's page so that a later row of the stream, one already launched included, reads the mark on
the device and commits nothing (PSTATE-FAIL-005). A request that leaves the engine (finish, abort,
error; core never preempts a request whose state cannot be recomputed) reaches the model state
through `remove_request`, which core calls when it applies the next step's finished request IDs,
also on a step with no forward work; the model state retires the request within that call
(State-slot access, Retirement). A retired request's rows still in flight write only its old page,
and core drops their outputs (PSTATE-PAGE-008); every step's device work runs in launch order on
the runner's CUDA stream, so those rows finish before a later step initializes the page for a new
owner. The plugin refuses:
- a non-empty `masked_token_ids`, in the configuration hook, with "masked_token_ids is not
  supported for this model": the model's sampler ignores logits, so a mask core fills into them
  would change nothing;
- `experimental_native_burst` true, at model construction and in the configuration hook, naming
  the option as retired: an input-driven row already returns every label its input yields;
- while transaction graphs are on, the `transaction-graph` design's configuration checks, among
  them a core whose `ModelState` lacks `state_group_layouts` (TXG-CFG-016); and a
  population above core's admission limit (`--max-num-active-seqs`, or `max_num_seqs` when it is
  unset), which no step can reach (TXG-CFG-020); and a `--num-gpu-blocks-override` below the
  admission limit plus one, which core's scheduler would refuse only after both captures
  (TXG-CFG-005);
- prefix caching: `enable_prefix_caching = True` in the resolved configuration. An unset command-line
  option arrives already `False`: `EngineArgs` resolves it from the model, which reports prefix
  caching as unsupported when it declares persistent state. A configuration built directly with
  `True` is refused by core's own check before this rule runs (Core's checks first, below);
- speculative decoding, KV transfer, dual-batch overlap, sleep mode, the cumem allocator,
  hierarchical sparse attention, fault tolerance (`parallel_config.enable_fault_tolerance`;
  `--fault-tolerance-config` turns it on, and the refusal names that cause) and elastic expert
  parallelism (`parallel_config.enable_elastic_ep`, whose reconfiguration reruns the worker's
  warmup and so would call the serving capture again over live state pages; A second serving
  capture, below). Core refuses several of these settings itself, before the configuration hook
  (Core's checks first, below). Moving execution preparation into core's profiling step does not
  make sleep mode or the cumem allocator usable: both stay refused, so there is no wake-up
  re-preparation;
- any tensor, pipeline, data, decode-context or prefill-context parallel size other than 1 (a
  setting the build does not have counts as 1);
- a runner configuration other than the two of Runner configurations, below.

Chunked prefill stays off. An input-driven model applies each input whole in one row
(PSTATE-INPUT-007), core refuses `persistent_state_chunked_prefill` for it (PSTATE-DECL-020;
`vllm/model_executor/models/registry.py:1114-1118`), and core's own check refuses an explicit
`--enable-chunked-prefill` for a persistent-state model that does not declare that setting
(`vllm/config/vllm.py:3324-3359`). The plugin neither sets nor changes `enable_chunked_prefill`,
`max_num_batched_tokens` or `max_num_seqs`. With an unset `--max-num-batched-tokens`, core caps
its default budget at `max_num_seqs × max_model_len` (`vllm/engine/arg_utils.py:3246-3249`); one
step schedules at most one token per row, so a budget of at least `max_num_seqs` tokens schedules
every row (README serve command, below). Core sizes per-token buffers from the budget, among them
`inputs_embeds` (the budget times the carrier width, 17,927 values), so a small `max_model_len`
also keeps that buffer small.

The model state's construction re-checks these rules against the final engine configuration, where
an unset `cudagraph_mode` or compilation mode is not accepted.

**Core's checks first.** While core builds the engine configuration (`VllmConfig.__post_init__`),
its persistent-state check (`_verify_persistent_state_config`) runs before the configuration hook
(`try_verify_and_update_config`) and raises `ValueError` with the message `<option> is not
supported for this model` for the first setting it finds of: `enable_prefix_caching`;
`enable_chunked_prefill`; a KV
connector (`kv_transfer_config`); an EC connector (`ec_transfer_config`); speculative decoding
(`speculative_config`); a pipeline, data or tensor parallel size above 1; multi-dimensional rotary
positions (M-RoPE), which this model does not use; fault tolerance's `request_failure_policy`
`recompute`; and, because the model declines synthetic warmup (below), `enable_fault_tolerance`
and `enable_elastic_ep`. For these settings the operator sees core's message, which names one
setting; the configuration hook does not run. The plugin keeps its own rules for them (REG-ENG-002
to REG-ENG-004), which list every failed check when the hook is called directly on such a
configuration. Core's check does not cover decode-context and
prefill-context parallelism, dual-batch overlap, sleep mode, the cumem allocator or hierarchical
sparse attention; for them the configuration hook's refusal is the operator's message.

### Multimodal processor cache

The plugin turns core's multimodal processor cache off for this model:
`verify_and_update_model_config` sets `model_config.multimodal_config.mm_processor_cache_gb` to 0
on every configuration it accepts and logs one INFO line saying so (REG-ENG-037, REG-ENG-038).
Pete decided this default on 2026-12-05. The cache exists to avoid processing a repeated
multimodal item again, such as an image sent again in a multi-turn chat; that purpose does not
apply to streaming audio, and real-time streaming audio least of all. For this plugin no processor
or IPC reuse occurs: the processor bypasses the cache's lookup and insertion, and the realtime
route never retrieves a payload from the engine core's copy of the cache. Rows identical across
streams could still share carrier embeddings in core's encoder cache while the cache's content
hash names them; how often that happens and what it saves are unmeasured. With core's default
size of 4 GiB, the cache cost this plugin about 4.1 GiB more engine-core memory, and full
(generation 2) garbage collections took 233 to 339 ms once it was full, against about 5 to 12 ms
with it off, on the target core. Transcripts were equal with the cache on and off, and no stable
latency effect was established. With the cache at 0 and prefix caching off (core resolves prefix
caching off for this model), core supplies a per-request identifier for each multimodal item that
has no explicit `multi_modal_uuids` entry, instead of hashing the item's audio content
(`vllm/renderers/base.py:939-967`, `_process_mm_uuids`). An explicit identifier, such as the one
every unit of every plugin producer carries (the `session` design, Packer), stays unchanged, and processor options can still be hashed
with an identifier.

Core reads no per-model setting for the cache's size. It does force the size to 0 for every
encoder-decoder model in `ModelConfig.__post_init__` (`vllm/config/model.py`), and the plugin
follows that precedent for the mechanism. Core's `EngineArgs` passes the size to `ModelConfig` as
an init-only value and records no source for it, so the hook cannot tell an explicit
`--mm-processor-cache-gb 4` from the default; the override is therefore unconditional, as core's
is, and the log names any nonzero value it replaced. `--mm-processor-cache-gb` has no effect for
this model, and the README's serve command does not set it (REG-ENG-007, REG-ENG-039).

The override sits in `verify_and_update_model_config`, which core calls at the end of
`ModelConfig.__post_init__`, after it has built `multimodal_config`. That is before
`VllmConfig.__post_init__` runs `verify_and_update_config`, and before every consumer of the
size: the processor cache and the processor-only cache (`processor_cache_from_config` and
`processor_only_cache_from_config` in `vllm/multimodal/cache/factories.py`, built by the API
server's renderer and by the encoder budget), the engine core's receiver cache
(`engine_receiver_cache_from_config`, in `EngineCore.__init__`), the workers' shared-memory
receiver cache, and the renderer's choice between a content hash and a per-request identifier.
The engine core and the workers receive the API server's `VllmConfig` object rather than
rebuilding it, so they read the same value. `verify_and_update_config` would also run before
those consumers, but it leaves a `ModelConfig` built without a `VllmConfig` with the cache on,
and it is further from core's precedent. Three other places touch the size:
- `ModelConfig.__post_init__` refuses `--renderer-num-workers` above 1 with the cache on before
  the hook runs, but only for a pooling runner, which this model does not use, so the override
  changes no outcome there.
- `vllm serve` sets the size to 0 itself when it serves through its Rust frontend, before it
  builds the configuration; the hook leaves 0 unchanged.
- The Mooncake EC connector refuses its cross-encoder cache when the size is 0, but core refuses
  every EC connector for this model before the configuration hook (Core's checks first), so that
  check never runs for it.
The size is outside the compilation hash (`MultiModalConfig.compile_factors`), so the override
invalidates no compiled artifact.

The INFO line goes through the module logger of `streaming_config`, which the package places
under vLLM's `vllm` logger (Entry point and `register()`, Logging), so vLLM's handler and
`VLLM_LOGGING_LEVEL` apply to it.

### Synthetic warmup

The model declines core's synthetic warmup (`persistent_state_accepts_synthetic_warmup = False`,
Supported tasks). Core's `warmup_kernels` adds warmup requests through the model state's
`add_request`, each scheduling two tokens with non-greedy sampling. The worker runs them whenever
JIT warmup or the extensible KV cache is on, and runs the extensible KV cache's sizing warmup, also
through the model state, whenever that cache is on. The extensible KV cache defaults on for CUDA,
so both would run under `--enforce-eager` too, where JIT warmup is off. The model state records
every request `add_request` delivers and refuses a real row that schedules more than one token, so
a warmup request would fail startup; recognizing warmup requests would need a contract that names
them, which core does not have. With the declaration core runs neither warmup, and the profiling
run is the only startup step that runs the model's transaction; the profile transaction at its
maximum shape (Execution memory) is the model's transient peak there. Core's `kernel_warmup` dummy
runs, which add no request through the model state, still run (Execution memory, Repeated dummy
steps). The cost is that the sampler's and other JIT-compiled kernels compile on the first serving
steps; that latency is unmeasured.

### Runner configurations

The model's forward plans each step on the host. It builds each step's row plan as CPU tensors
from host values and branches on them, stages inputs into device tensors, and replays its own
graphs. A runner graph of core's records a
forward once and replays it without running its Python, and a full graph replays without calling
the forward at all, so none of this host work would run on replay; and CUDA does not allow the
model to capture its own graphs inside a capture of core's. The model therefore owns every graph
it runs, and core captures no graph over its forward in any accepted configuration.

The model state states this to core in the standard way: its `get_additional_cg_support` returns
`AttentionCGSupport.NEVER`, with the name `nemotron_asr_streaming model state (captures its own
graphs)`. Core's mode resolution takes the least capable of the model's backends, so it reduces
every graphed `cudagraph_mode` it can reduce to NONE and logs the reduction; FULL, whose
mixed-batch full graphs it cannot reduce, it refuses. (A piecewise mode under any compilation mode but `VLLM_COMPILE`, with breakable graphs off,
loses its piecewise part already when the engine configuration is built, because no compiled
region exists to split: PIECEWISE becomes NONE and FULL_AND_PIECEWISE becomes FULL_DECODE_ONLY.)
The model class carries no
`@support_torch_compile`, so no compilation mode compiles any of it except `STOCK_TORCH_COMPILE`,
under which the runner compiles the whole model with `fullgraph=True`.

Breakable CUDA graphs and the compilation mode interact through core's configuration: core sets
`use_breakable_cudagraph` from `VLLM_USE_BREAKABLE_CUDAGRAPH` when it is set, and otherwise from
automatic rules that cannot select this model (its architecture is not on core's default list, and
batch invariance enables breakable graphs only for bf16); when it enables them, and when
`TORCH_COMPILE_DISABLE=1` is set, it sets the compilation mode to NONE.

Two runner configurations are accepted:
- `--enforce-eager`. Core normalizes `cudagraph_mode` to `NONE` and runs none of the three
  graph-capture hooks; the model captures its own segment
  graphs on the first profiling dummy step (Execution memory). Every segment arm is accepted.
- **The hook configuration**: `enforce_eager` off, on CUDA. Core captures every graph the model
  runs through the model-state capture hook, and none is captured on the profiling dummy step.
  Its conditions, each with the remedy the refusal names:
  - **graph mode**: `cudagraph_mode` is not FULL. Core cannot reduce FULL and would refuse it
    itself only after the weights load (remedy `-cc.cudagraph_mode none`, or leave the option
    unset). NONE, PIECEWISE, FULL_DECODE_ONLY and FULL_AND_PIECEWISE all resolve to NONE for
    this model, subject to the next condition.
  - **breakable piecewise**: `cudagraph_mode` is not PIECEWISE while breakable graphs are on.
    Breakable graphs give core a piecewise capture path without compilation, so PIECEWISE would
    survive resolution and core would capture the forward as one breakable segment (remedy
    `VLLM_USE_BREAKABLE_CUDAGRAPH=0`, or `-cc.cudagraph_mode none`). With breakable graphs on, the
    compilation mode is NONE, so FULL_AND_PIECEWISE resolves to NONE and is accepted.
  - **compilation mode**: not `STOCK_TORCH_COMPILE` as the mode the runner will see. A requested
    `STOCK_TORCH_COMPILE` is accepted when core will set the mode to NONE (breakable graphs on, or
    `TORCH_COMPILE_DISABLE=1`), and refused otherwise (remedy `-cc.mode none`, or leave the option
    unset). NONE, `DYNAMO_TRACE_ONCE` and `VLLM_COMPILE` compile nothing in the model.
  - **platform**: CUDA (remedy `--enforce-eager`).
  - **hook-captured graphs**: at least one graph the hook captures: a graphed encoder arm (the
    `eager-graphed` encoder or the compiled `dense-graphed` encoder), the `dense-graphed`
    decoder, or transaction graphs (remedy: select a graphed encoder arm or the `dense-graphed`
    decoder, or `--enforce-eager`). The eager arms alone capture nothing, so they need
    `--enforce-eager`. Another plugin's configuration class declares that its model captures a graph
    by setting the class attribute `hook_captured_graph`; it is read from the class, so an
    `--hf-overrides` key, which core sets on the instance, selects nothing.

`enforce_eager` is not core's default, so the hook configuration is the configuration a serve
command without runner options selects. A refusal names each unmet condition with its remedy;
every remedy that names `--enforce-eager` also names removing `transaction_graph_populations`
when it is set (the option is refused under `--enforce-eager`).

Transaction graphs change none of these conditions or remedies (TXG-CFG-018): every mode this
section accepts, an unset one included, is accepted with them on, and the resolved-mode check at
`initialize_kv_cache` (REG-ENG-017) is the one check that core's runner captures no graph over
the forward.

One function in `engine_flags` holds these conditions. Three stages apply it, each to what core
has settled by then:

| Stage | Runs | Modes it sees | What it judges |
| --- | --- | --- | --- |
| Configuration hook (`verify_and_update_config`) | in the API server, while core builds the engine configuration, before core resolves scheduling, eager mode, breakable graphs and the mode defaults | the requested `cudagraph_mode` and compilation mode, either possibly unset | every condition; an unset mode passes; breakable graphs are predicted from `VLLM_USE_BREAKABLE_CUDAGRAPH`, and the compilation mode core will set from breakable graphs and `TORCH_COMPILE_DISABLE`, as core will apply them |
| Model and model-state construction | in the worker, after core filled every default and normalized the configuration; model construction first | both modes set; breakable graphs resolved | every condition again; an unset mode is refused; a `STOCK_TORCH_COMPILE` still present here is refused, since core would have set it to NONE if it were going to |
| The model state's `initialize_kv_cache` | after core resolves the runner mode, before any capture, in the profiling and the serving KV-cache initialization alike (also under a budget fixed through `--kv-cache-memory-bytes`) | the resolved `cudagraph_mode` | that it is NONE; otherwise startup fails naming the resolved mode |

So an unset mode whose optimization-level default is PIECEWISE (`-O1`) under breakable graphs is
refused at model construction, where the default is known; the configuration hook does not
duplicate core's table of defaults. Behind the three stages, every path by which core would
capture the forward passes through the model state before the forward runs, and the model state
refuses each: `prepare_dummy_inputs` (core's capture inputs) and `prepare_attn` for a capture or
a FULL step raise, naming the mode and stating that the model supports no runner graph.

While `enforce_eager` is not set, on its first `initialize_kv_cache` call in the process the model
state logs once that core's runner captures no graph over the model's forward and that the model
captures its own graphs through the hook, naming the `cudagraph_mode` and compilation mode its
construction saw and the resolved `cudagraph_mode`; core's own log names the mode it reduced.
`prepare_execution_memory` and the profiling dummy step run before core resolves the mode, so
neither depends on the resolved mode.

A mode that is not NONE after core's configuration build (FULL_DECODE_ONLY; PIECEWISE and
FULL_AND_PIECEWISE under `VLLM_COMPILE`; FULL_AND_PIECEWISE with breakable graphs on), and that
core therefore reduces only when it initializes the KV cache, is not identical to an explicit NONE at startup: the
engine configuration sizes core's graph capture sizes from the requested mode, and core's
profiling KV-cache initialization, with it the state group of the profiling capture,
holds `min(max_num_seqs, the largest capture size) or 1` pages, where an explicit NONE, or a
mode reduced while the configuration is built, has no capture sizes and so holds one. A set
`num_gpu_blocks_override` replaces that count, so the profiling KV cache then holds the override's
block count, the serving page count (`may_override_num_blocks` in
`vllm/v1/core/kv_cache_planning.py`). The model's graphs and its serving state pages do not
change; the profiling capture's transient memory does (Future roadmap 3). Transaction-graph cells
capture over block 0 alone, under either count: every capture row names block 0 and is rejected,
so the cells read the null page, store to no page and never address the other profiling pages,
and the profiling KV cache's page count does not limit them.

### Qualification of the runner configurations

Accepting a configuration and qualifying it are separate. Acceptance is decided at startup by the
rule above. Qualification has two parts.

The CPU tier shows, for every accepted combination of `cudagraph_mode`, compilation mode and
breakable setting, that core's own resolution, run on the normalized configuration with the
model's reported support and with piecewise capture available exactly when breakable graphs are
on (the model has no compiled submodule), yields NONE, and
that the model's graph inventory (its segment-graph entry keys: encoder capture sizes and decoder
tiers) does not depend on either mode: the model decides what it captures from the served
configuration alone.

The GPU tier runs on an A40 at every chunk size the model configuration allows (80, 160, 320, 560
and 1120 ms; one per server, fixed at startup), on the realtime workload: the first 200
LibriSpeech test-clean utterances in the harness's fixed order through `/v1/realtime`, paced at
real time, 32 concurrent sessions, with the same segment arms, `--max-num-seqs`,
`--max-model-len`, dtype and budget setting in every server of a chunk size. Its reference is
`--enforce-eager --no-async-scheduling`. Each server's startup record shows core's runner graph
count (zero), the model's graph inventory and the modes its construction saw. The comparisons:
- explicit NONE (`-cc.cudagraph_mode none -cc.mode none --no-async-scheduling`) and a serve
  command whose only scheduling or runner flag is `--no-async-scheduling` (FULL_AND_PIECEWISE
  requested under `VLLM_COMPILE`, the defaults) produce the reference's final transcripts;
- asynchronous scheduling, with no runner flag and under `--enforce-eager`, produces the
  reference's final transcripts;
- under `VLLM_BATCH_INVARIANT=1`, one server with no runner flag and `--max-num-seqs` of at least
  32 gives each utterance the same final transcript at 32 concurrent sessions, at 8, and, for the
  first 20 utterances, at 1. At float32 core enables no breakable graphs for batch invariance, so
  the runner conditions are unchanged under it.
Outside batch-invariant mode the comparisons presume, as every earlier tier observed at float32,
that transcripts do not change with batch composition; a mismatch there fails the tier and is
investigated against the batch-invariant run. The plugin's `gpu` test tier, which covers stream
aborts, files on core's route and steps with only finished requests, also runs under asynchronous
scheduling. A configuration that fails its tier is refused with
its reason and remedy, and its gap becomes a Future roadmap item, until a fix passes.

### Core hooks

The plugin needs #67583's model-state hooks in every configuration: `prepare_execution_memory`,
`needs_cudagraph_capture`, `capture_cudagraphs`, `clear_cudagraphs`, `post_warmup` and `shutdown`
(`engine_flags.MODEL_STATE_GRAPH_HOOKS`). `verify_and_update_config` refuses a core whose
`ModelState` does not define each of them, naming every missing hook and #67583, and the
model-adapter dependency check (below) lists them, so a worker on such a core also fails before
any weights load. Under `--enforce-eager` core still calls `prepare_execution_memory`,
`post_warmup` and `shutdown`.

While transaction graphs are on, the model also needs core's state-group layout accessor,
`ModelState.state_group_layouts`, through which their cells reach the state pages (the
`transaction-graph` design, Rules of the capture call). Model construction checks it as a
conditional dependency (Model-adapter dependencies), and the configuration checks refuse the
option on a core without it (TXG-CFG-016).

### README serve command

The README's serve command is the default configuration: the default segment arms and the
checkpoint's default lookahead (3, which is 320 ms, on the published card), so it sets no `num_lookahead_tokens` and no
`supported_num_lookahead_tokens`. It shows `--dtype float32`, `--config-format
nemotron_asr_streaming`, `--tokenizer-mode nemotron_asr_streaming`, an explicit `--max-num-seqs`
that tier 2's serving checks verified to fit the A40 at 320 ms in the command's own configuration
(64), and `--max-model-len 3`. It sets no runner flag and no scheduling flag: on the target
core an unset runner flag resolves to `cudagraph_mode` NONE with the hook configuration's
segment-graph entries (REG-ENG-012), and an unset `--async-scheduling` resolves to asynchronous
scheduling. `--enforce-eager` is a reference configuration, which the README names and the user
manual explains how to select. No latency tier is met with asynchronous scheduling, and the README
says so (REG-ENG-007).

One server serves streams and files at that length (Pete, 2026-12-12). The value comes from the
command's own flags: it is the floor, 3 (Post-override validation), unless the command sets
`--max-num-batched-tokens`, in which case it is at least ⌈budget / `max_num_seqs`⌉, so that core's
cap of the budget at `max_num_seqs × max_model_len` leaves the explicit budget as given. The
README's command sets no budget, so core's default budget (2,048 tokens on an A40 or an A100 in
the balanced performance mode, `vllm/engine/arg_utils.py:3024-3029`) is capped at 64 × 3 = 192
tokens per step, above the 64 rows a step can schedule. No file length enters the value: core's
route streams a file into the model one chunk per input, and no token count limits an
input-driven stream (the `transcription` design, Length and memory). The README states core's
route limits as core's: 25 MiB per upload, 600 s and 256 MiB decoded (`vllm/envs.py:82-84`).

The README names the deployment's process manager as the owner of a restart after engine death or
a failed startup, and of draining the server before a stop; neither the plugin nor core restarts
an engine (notes `docs/intent/persistent-state/design/consumers.md:124-126`).

Beside the command the README links the user manual's Serving configurations section
(`docs/manual.md`), which states how `num_lookahead_tokens` selects one of the other four
geometries, the derivation of `--max-model-len` above, and that, under `--enforce-eager`, encoder
graph memory grows faster than linearly with `--max-num-seqs` (core's split limit in the profiling
step), while under the serve command retained memory grows about linearly and startup time faster
than linearly; the
`--hf-overrides` that select the eager arms and the `--enforce-eager` they need; that the
default compiled encoder (`dense-graphed`) runs under the serve command and compiles a singleton
frame and one batch-dynamic frame at startup, and the override that selects the uncompiled
graphed encoder (`encoder_execution_arm` `eager-graphed`); and that a fixed
`--kv-cache-memory-bytes` must leave room for the segment graphs. The transaction-graph section of
the user manual belongs to that component. The README carries the overview, the current release's builds, this serve
command and a performance summary; the user manual defines the earlier builds and states the session
factory's qualification (REG-DOC-006); acceptance claims and their figures are in `docs/evidence.md` (REG-DOC-002, REG-DOC-004).

The plain default's tier 2 serving checks verified `--max-num-seqs` 64 (evidence, Second round:
split limit and plain default), so the serve command carries no interim value.

## Segment arms

The encoder and the RNN-T decoder each have execution arms, selected by `encoder_execution_arm`
and `decode_dispatch_arm` in the served configuration:
- encoder: `eager`, `compiled-static` (compiled, warmed, not graphed), `dense-graphed` (compiled
  and captured at the encoder capture sizes) and `eager-graphed` (the uncompiled transition,
  captured at the same sizes); every arm runs the first pointwise convolution with batch and
  frames folded into one axis;
- decoder: `dense-eager` and `dense-graphed` (captured at padded population tiers), and the
  `compact-eager` dispatch.

Translation declares the default arms, the compiled `dense-graphed` encoder and the
`dense-graphed` decoder: the pair measured fastest with equal transcripts (HLD, Approach section 5). Core applies `--hf-overrides` after the
parser, so an override of either key selects another arm, and validation keeps it. The eager arms
(`eager` and `dense-eager`) are the reference the graphed arms are tested against; they capture
nothing and so need `--enforce-eager` (Engine settings). An already-translated configuration is
used as it stands: an absent `encoder_execution_arm` is the configuration class's `eager`.

**Segment graphs** are the graphs of the graphed arms: the encoder at each encoder capture size and
the decoder at each tier, both for the server's one geometry. Graphed execution is configured
exactly when `decode_dispatch_arm` is `dense-graphed` or `encoder_execution_arm` is
`dense-graphed` or `eager-graphed`. Both graphed encoder arms are captured in either runner
configuration: on the profiling dummy step under `--enforce-eager`, through core's capture hook
otherwise.

**Compiled encoder frames.** The compiled arms (`compiled-static` and `dense-graphed`) compile the
transition with Inductor's own CUDA graphs off, with batch-invariant mode on or off, as one
singleton frame per geometry (1 row) plus, when `max_num_seqs` is at least 2, one batch-dynamic
frame whose population axes (batch rows of the inputs and caches) are dynamic from 2 to
`max_num_seqs`. A counting compiler backend refuses any further frame and any frame requested
outside warm-up, so a recompile fails startup instead of compiling inside a capture or a serving
step, and sealing checks that warm-up compiled exactly that inventory, so a startup with
compilation disabled (`TORCHDYNAMO_DISABLE`, `TORCH_COMPILE_DISABLE`) fails instead of running
eagerly under the compiled arm's name. `prepare_execution_memory` warms every listed size, and so
compiles the frames, before core profiles or captures; the profiling dummy step under the hook
configuration runs the compiled transition uncaptured, and each capture call stages and captures
every encoder capture size from those frames with recompilation an error. Once
warm-up seals, a compiled arm logs one INFO line attributing its compile time: each frame's wall
seconds, Dynamo's compile times, the Inductor and AOT-autograd cache hits and misses, the
generated kernel count and Inductor's compile threads (a reading this torch lacks logs as
unavailable). Each
captured graph is checked at startup, bit for bit, against the compiled frame it captures at the
same size. The check's inputs stay within a fixed range at every row count, so that they do not
overflow the FP16 encoder, and a check whose uncaptured run is not finite fails startup, because
such a run cannot confirm a graph (REG-MEM-040). Batch-invariant mode adds selective decomposition, which keeps eager pointwise
rounding (PORT-PREC-026); outside it Inductor fuses as it does by default, so the frames'
kernels may round differently from the eager transition's, and transcript equality with
`eager-graphed` is a GPU-tier comparison, not a startup check. A GPU test also bounds the
difference between the compiled and the eager encoder's outputs.

### Encoder capture sizes

The hf-config key `encoder_capture_sizes` selects the row counts at which a graphed encoder arm
warms, stages and captures:
- `"vllm"`, the default when the key is absent: every value of core's default capture grid (1, 2,
  4; 8 to 248 in steps of 8; 256 upward in steps of 16) below `max_num_seqs`, then `max_num_seqs`.
  Core's `_set_cudagraph_sizes` (`vllm/config/vllm.py`) builds the same grid, appends
  `max_num_seqs`, and bounds it by the platform's ceiling (512, or 1024 on capability family
  100), the token budget and the performance mode; for `max_num_seqs` up to 512 at the default
  budget and mode its list truncated at `max_num_seqs` equals this one. Core clears its list under
  `--enforce-eager` and with `cudagraph_mode` NONE, so the plugin cannot read it. At
  `max_num_seqs` 64, 128, 256 and 512 the list has 11, 19, 35 and 51 sizes.
- `"exact"`: every count from 1 to `max_num_seqs`.

One function, `encoder_capture_sizes(max_num_seqs, mode)`, computes the list, and one,
`capture_size_for(n, sizes)`, the smallest size at least `n`; both are pure and import no vLLM.
Warm-up, staging and capture run only at the listed sizes. Each geometry has one *bank*, staging
storage of `max_num_seqs` rows, and every entry of the geometry stages into the bank's leading
rows, with batch-invariant mode on or off. A served CHUNK bucket of `n` rows replays the graph of
size `s = capture_size_for(n)`. The guarded transition stages the `n` rows into rows `0..n-1` of the
entry and writes rows `n..s-1` as *masked rows*: zero mel, caches, output offsets and prompt index,
`valid` 0, `out_lengths` 0 and `mel_lengths` the full mel width. It replays, copies back rows
`0..n-1` of the caches and returns rows `0..n-1` of `raw` and `conditioned`. When `s = n` it stages
no pad. A replay failure raises with the domain intact, as the exact path does; the padded path
never discards the domain.

A CUDA graph has no value-dependent control flow, so the startup bitwise check at `s` rows covers
a replay with any finite pad values. Pad rows hold fixed values for determinism (a pad row's
compute never depends on an earlier step) and finiteness: every query of a masked row is dead, so
the masked softmax gives 0. Every encoder operation is row-local: the subsampling convolution
runs per image with a per-row mask (`encoder.py:172-225`); the folded first pointwise convolution
runs along the folded B·F axis with kernel width 1 (`:902-959`); the relative shift stays inside
each (head, batch) block (`:734-773`); the convolution module's norm is LayerNorm (`:436`);
attention and its mask are per row; the language conditioning is per row (`lid.py:57-110`). A pad
row's values therefore cannot enter a live row (REG-MEM-032 tests it); the batch dimension changes
only kernel choice and reduction order. State pages are gathered and scattered at `n` rows outside
the encoder, the decoder receives `n` rows and resolves its tier from `n`, and batch statistics
count the bucket's positions, so a pad row reaches no page, decode or statistic.

The list does not depend on the geometry, the runner configuration or modes, batch invariance,
chunked prefill or `max_num_batched_tokens`; every CHUNK bucket has at most `max_num_seqs` rows,
because core schedules at most `max_num_seqs` requests. The encoder size and the decoder tier are
each a function of the bucket's count alone. The `dense-graphed` encoder uses the same list; the
`compiled-static` arm, which captures no graph, warms every count from 1 to `max_num_seqs`
whatever the key. Where REG-MEM-028's stand-in wrapper serves the entries, the same staging
applies and the stand-in runs the transition eagerly at `s` rows. With transaction graphs on, a
covered step's `Pre(S)` stages its rows and masked rows into the same entries in the same way, and
the step replays the entry of size `S` as its own launch (the `transaction-graph` design), so
transaction graphs run with either value. No transaction-graph capture runs the encoder
uncaptured at a row count: the model keeps no per-count uncaptured encoder transition for nested
capture. The profiling dummy step's uncaptured run of the profile transaction at its maximum shape
(Execution memory) is a separate path and stays.
`encoder_population_bucketing` is retired: a configuration that carries it is refused, naming
`encoder_capture_sizes`. `chunk_bucket_graph_populations`, which captured the whole CHUNK
transition at three exact counts at 160 ms, is retired too: a non-empty value is refused, naming
transaction graphs (`transaction_graph_populations`) as its replacement; an empty value selects
nothing and is accepted. Validation never changes `encoder_capture_sizes`, and any value other
than the two strings is refused. Each refusal is a condition of REG-VAL-009, which the
model-configuration hook raises with the others.

**Decoder options.** `experimental_decode_compile` and `experimental_decode_gate` select a variant of
the `dense-graphed` decode function: compiled by `torch.compile`, or with one label trip captured into
a CUDA graph conditional WHILE node, so that the device skips the trips after one in which no row
emitted. Both are off by default, and at most one may be on (REG-VAL-010). They have no effect with
another `decode_dispatch_arm`. Batch-invariant mode keeps the eager decode function (REG-VAL-011).

**`--enforce-eager`.** The reference path is unchanged: the eager arms capture nothing and run
every bucket at its own count. The graphed arms under `--enforce-eager` capture the same list on
the profiling dummy step. Fewer captures run under core's split limit there, but a listed size
whose intermediate falls in the limit's band still adds one band (216 rows at 320 ms is in the
band the FFN tensor predicts, 214-223); removing the band is a separate change.

**Batch invariance.** Graph keys keep their mode tag. 1 row is captured at 1, so no bucket pads
into or out of the singleton; REG-MEM-034 checks padded against unpadded rows bit for bit.

## Execution memory

The model's execution retains device memory (long-lived working buffers and the segment graphs),
and its largest transaction needs transient memory beyond that. Core sizes the KV cache, whose one
group is the model's state group, from the memory profile of its profiling run, and binds the
group's pages to the state layer (`MambaBase.bind_kv_cache`) only after it allocates them; the
model state checks that binding in `initialize_kv_cache` (State-slot access). #67583 divides model
execution memory between two hooks, and the model keeps them apart: long-lived working memory
outside any graph belongs to `prepare_execution_memory`, which every profiled budget counts; graphs
captured through `capture_cudagraphs` are counted by core's graph-memory estimate, which runs only
with a profiled budget, the estimate enabled and the extensible KV cache off, or, under the
extensible KV cache, by core's reading of free memory after the captures, from which it sizes the
KV cache, whatever the budget or estimate setting; with the extensible KV cache off and either a
fixed budget or the estimate disabled, core counts them nowhere. Under
`--enforce-eager`, where core runs no capture hook, the model captures its segment graphs on core's
profiling dummy step, inside the profiled budget.

The model prepares in three places, by runner configuration:

| Where | `--enforce-eager` | Hook configuration |
| --- | --- | --- |
| `prepare_execution_memory()` | Allocates long-lived working memory and warms uncaptured execution (static encoder execution, compilation of a compiled arm's frames, the only place any encoder frame compiles). Captures nothing. | The same. |
| First profiling dummy step | Captures the segment graphs, verifies the inventory, then, with every graph retained, runs the profile transaction at its maximum shape. | Verifies the uncaptured inventory and runs the profile transaction once at its maximum shape over the arms' uncaptured paths (the graphed encoder binding's uncaptured transition, already compiled for `dense-graphed`, and the dense decoder's uncaptured decode, at that shape's row count). Captures nothing. |
| `capture_cudagraphs()` | Not called. | Captures the segment graphs (below). |

The profile transaction's maximum shape is `max_num_seqs` rows at the server's geometry;
transaction graphs add no shape to it, and
`max_num_seqs` is always an encoder capture size. It sizes the option-off transaction's transient use and its use of core's
workspace, which core locks after the serving capture.

- **Step classification.** Core gives the model state no record of why it runs a step, so the
  model state's `prepare_inputs` classifies each step by the requests it holds at that moment
  (State-slot access): a step with a row whose request the
  model state does not hold, because it never recorded the request or has retired it, is a
  *dummy step* (core's dummy batches carry fresh request IDs), every other step is a *real step*,
  and a dummy step for which core called
  no `prepare_attn` since the previous `prepare_inputs` is a *profiling dummy step* (core's
  profiling run builds no attention metadata). A dummy step's projection reads no page
  (`no_page_io`).
- **One owner per stage.** The model's forward on the first profiling dummy step is the only place
  that runs the profile transaction, and under `--enforce-eager` the only place that captures. It
  returns the dummy output core expects. The forward runs no forward-time profile of an
  unprepared encoder: none can run once the inventory is sealed.
- **Dummy output.** The forward's dummy output is the forward-return buffer (Input-driven streams,
  Output ring) sliced to the step's token count, as on every other path. Core's profiling run and
  its warm-up after capture call `_dummy_sampler_run` (`vllm/v1/worker/gpu/model_runner.py:1090-1112`),
  which first calls the model state's `dummy_sampler_run`; the override writes nothing (no slot
  and no scratch row) and returns true, so core computes no logits and runs neither sampler pass.
  The logits buffer that `compute_sample_logits` returns (Model-state interface) is allocated in
  `prepare_execution_memory`, before profiling, so the profiled budget counts it.
- **Repeated dummy steps.** Core runs one profiling run per worker, but its kernel warm-up
  (`kernel_warmup`) may run further dummy steps after the state pages are bound (FlashInfer
  autotuning on recent GPUs), with real token IDs and possibly attention metadata, several times.
  Whether or not the model state classifies such a step as a profiling dummy step, the forward
  returns the dummy output with no capture, no profile transaction and no page access; a later profiling dummy step also checks the inventory
  (under the hook configuration, segment graphs not yet captured by the serving capture are
  accepted as pending).
- **Other dummy steps.** On a dummy step the model reads no page, no recorded request and nothing
  left from an earlier real step. Core's dummy batches carry only fresh request IDs, so no row of
  a dummy step names a request the model state holds.
- **No state page needed.** Preparation, capture and profiling use model-owned scratch state built
  from the model's state layout (`StateLayout`, built from the checkpoint's state manifest):
  segment graphs copy state into and out of their own static buffers, and the gather from and
  scatter to the pages run outside any segment graph, so neither preparation, the profile
  transaction nor segment-graph capture reads the state layer's views, a page or its address, in
  either runner configuration. Transaction-graph cells reach the pages from inside their graphs,
  through `state_group_layouts`; the `transaction-graph` design owns that access.
- **Once per worker.** A failure of preparation marks the worker failed, discards partial execution
  state and raises, so startup fails; the next attempt is a fresh worker.
- **Readiness on every real step.** The model refuses any real step that runs model execution unless
  preparation succeeded in this worker, whatever the execution arm; a cleanup-only step (no scheduled
  rows) is allowed. It never prepares lazily during serving. Normal startup cannot admit a request
  before preparation, because core profiles and initializes caches before it constructs the scheduler.
- **Serving guard for graphs.** Before a serving step uses graphed execution, the model checks that every
  expected segment-graph entry is captured in its graph wrapper (the wrapper's entry holds a graph), not
  only listed in the model's inventory and not merely that preparation ran, and raises otherwise rather
  than capturing during serving, where the memory is not budgeted. `post_warmup` makes the same check
  once before the worker serves (below). A transaction-graph cell without its graph follows the
  `transaction-graph` design's own rules (TXG-COV-006, TXG-EXEC-013), not this guard.
- **Budget.** Core measures the profile only when it computes the budget itself. When the operator
  sets `kv_cache_memory_bytes`, core still runs the profiling step, so preparation happens, but
  takes the given budget as is; the operator then leaves room for the model's execution memory and,
  under the hook configuration, for its segment graphs, which core does not charge then.
  Core's elastic expert-parallel scale-up launch skips profiling and is not supported: the plugin
  refuses elastic expert parallelism and any data-parallel size other than 1, and the serving
  guard stops a step that reaches serving unprepared. Core's no-KV-cache path also skips profiling,
  and cannot apply, because the model declares a state layer. When the model declines synthetic
  warmup, core runs no sizing warmup for an extensible KV cache either (Synthetic warmup).
- **State pages.** Core sizes the state group's block count from the KV-cache budget as for any
  `MambaSpec` group, unless the operator overrides the block count. A request holds one block,
  because the block size is `max_model_len`. The scheduler fails construction unless the group
  holds a page for every request that can be active (`max_num_active_seqs`, by default
  `max_num_seqs`) besides core's null block; the README's
  serve command at 320 ms and 64 rows yielded 6,441 KV blocks ([evidence](../../evidence.md#second-round-split-limit-and-plain-default)). Core builds the scheduler after the model's graph captures, so
  a block count that is too small fails only after them; while transaction graphs are on, the
  plugin refuses such an override in the configuration hook and, under a fixed or profiled
  budget, such a page count at the serving capture's pool access (TXG-CFG-005, TXG-CAP-008);
  under the extensible KV cache the pool access sees the reservation capacity, the final count is
  known only after the capture, and core's scheduler refuses a final count too small.
- **Graph runtime.** Graph capture uses core's graph-capture context, forward context and the
  platform's static graph wrapper. Under the hook configuration every capture runs on the `stream`
  core passes, inside `vllm.compilation.cudagraph_pool.capture_pool` with the `graph_pool` core
  passes; the model creates no stream and no graph pool of its own. The target core has
  no capture-enabled switch, so the model's graph runtime has none;
  capture legality is the model's own ordering above.
- **Platforms without static graphs.** Where vLLM's platform reports no static graph mode
  (`support_static_graph_mode()`), or a graph entry's device is not the platform's device type,
  the graphed arms keep their inventory, staging, readiness checks and serving path. Each entry's
  wrapper is a stand-in that holds a non-device graph from construction and runs the entry's
  runnable eagerly on every call; nothing is captured, pooled or synchronized. Outputs equal the
  eager arms'. The model logs one INFO line naming each graphed arm the stand-in serves, so a run
  that asked for graphed arms shows that it executes them eagerly. Only `--enforce-eager` reaches
  this case, because the hook configuration requires a CUDA platform.
- **Host staging.** The model's reusable pinned staging (`HostStaging`,
  `nemotron_asr/advance.py:1763-1931`) holds `B + 1` buffers per purpose, each sized for `P_max`
  rows, and records an event on the runner's CUDA stream behind each host-to-device copy; a
  buffer is reused only after its event has completed, and the host waits on that event only when
  all `B + 1` are pending. Where no staging is configured, each copy pins a fresh host tensor
  (Model-state interface, Steps in flight). The staging is long-lived working memory, allocated
  in `prepare_execution_memory`.
- **Output ring.** The output ring (Input-driven streams, Output ring) is long-lived working
  memory allocated in `prepare_execution_memory`, with transaction graphs on or off, and released
  in `shutdown`.
- **Transaction graphs on or off.** Whether transaction graphs are on is decided only by the
  `transaction-graph` design's `transaction_graphs_on` (TXG-CFG-014), which every check, hook and
  dependency gate here calls, so a malformed value such as `{}` is on, and refused, everywhere.
- **Memory diagnostics.** The target core reads no list of the options that enlarge the model's
  execution memory or graphs, so core's own failures of profiling, capture and capacity planning
  name none of them. The model's capture line and capture-failure message (Segment-graph memory)
  name the arms, the geometry, `max_num_seqs` and the remedies (Future roadmap 11).

### Segment-graph capture on the hook

Under the hook configuration the segment graphs follow #67583's capture lifecycle. The decoder's
tier entries are allocated before the encoder entries, because with transaction graphs on an
encoder entry copies its valid frame prefix into the decoder entry's input (the
`transaction-graph` design). The
`transaction-graph` design owns the transaction-graph part of each hook; the segment-graph part
below runs first in every capture call, after the transaction-graph entry checks (the
`transaction-graph` design, Rules of the capture call), which run at the call's entry while
transaction graphs are on. A call that an entry check refuses captures no
segment graph.

| Hook | Segment-graph behaviour |
| --- | --- |
| `needs_cudagraph_capture()` | True when the configuration selects a hook-captured graph (Engine settings) and the platform is CUDA. Configuration only, the same value for the model state's lifetime. |
| `capture_cudagraphs(profile_only=True)` | Runs only when core's graph-memory estimate runs, over core's minimal profiling KV cache and into the estimate's throwaway pool. Captures the segment graphs for the server's geometry, then the transaction-graph part; with transaction graphs off, it ends with the charged margin. Logs the capture line. |
| `clear_cudagraphs()` | Releases every segment graph and its buffers, after the transaction-graph part, and, with transaction graphs off, the margin the profiling capture created (with them on, the transaction-graph part releases it); keeps the profiling figures as host integers. Core calls it also when the profiling capture raised or was never reached, so it tolerates nothing captured. Core also clears every registered static graph wrapper after the estimate, so no profiling entry survives either way. The model state also drops the state layer's views (State-slot access, View lifetime), whether or not anything was captured. |
| `capture_cudagraphs(profile_only=False)` | The serving capture: rebuilds the segment graphs by the same procedure, into core's global graph pool, then the transaction-graph part; then the memory comparison. Logs the capture line. |
| `post_warmup()` | Before the worker serves: every expected segment-graph entry holds its graph; then the transaction-graph verification. The segment-graph check allocates nothing; neither part allocates device memory or replays a graph. Under `--enforce-eager` it makes the same segment-graph check. |
| `shutdown()` | Releases every segment graph and binding-owned buffer; tolerates a model state whose initialization did not complete. |

A serving capture is *attempted* once a serving call has passed every check at its entry (the
transaction-graph entry checks while transaction graphs are on, the checks below, and the
required-capture decision), whether or not the call then succeeds.

**Ordering.** A capture call of either kind while profiling segment graphs exist, or a profiling
capture after a serving capture was attempted, whether or not it succeeded, is a lifecycle defect
and raises at the call's entry, before capturing; while transaction graphs are on, the error names
`transaction_graph_populations`.

**A second serving capture.** A serving capture after a serving capture was attempted, whether or
not the attempt succeeded, raises at the call's entry, stating that recapture over live state
pages is not supported and that the recovery is an engine restart, and naming
`transaction_graph_populations` while transaction graphs are on. The refusal is keyed on the
attempt, not on segment graphs existing, because a failed attempt discards the graphs it captured.
Core reaches it only through an elastic expert-parallel reconfiguration, which the plugin refuses.

### Segment-graph memory

The capture rules are one procedure per capture call, the same with transaction graphs on or off;
with the option off the call holds only the segment graphs. The `transaction-graph` design
(Graph memory) states the procedure in full for a call that also holds cells; this section states
it for the option-off call, which does not depend on that component. The measurement, the charged
margin's allocation and retained charge, the required-capture predicate and the aggregate
comparison below have one implementation, owned here because the option-off call needs it; the
transaction-graph part calls it for its own spans (REG-MEM-027). With transaction graphs on, the
capture line's retained figure is the span of the call's segment-graph part.

- **Measurement.** A call's retained bytes are the drop in driver free memory
  (`torch.cuda.mem_get_info`) across it, each reading taken after synchronizing the capture stream
  and releasing the allocator's unused cached blocks; its capture time is wall time over the call.
  The measurement reads free memory only and resets no allocator peak statistics: under
  `--enforce-eager` the capture runs inside core's memory-profiling window, which reads them. (The
  transaction-graph procedure resets them in a capture hook call, outside that window.)
- **When core's estimate runs.** Core subtracts what the profiling capture retains, read when the
  hook returns. The profiling call ends with one **charged margin**, a device buffer held until
  `clear_cudagraphs`, whose retained charge `r` is measured around its allocation; it absorbs the
  allocator rounding by which a serving call can retain more than an identical profiling call. The
  margin is one per call, with the `transaction-graph` design's value (64 MiB until the first A40
  measurement sets it). After the serving capture, startup fails when the serving call's retained
  bytes exceed the profiling call's, which include `r`. The comparison is aggregate because core's
  charge is aggregate. Part of what the profiling call took is not returned by its release, and the
  serving call's reading leaves that part out. `clear_cudagraphs` therefore ends with one more
  reading, taken after everything the call created is released and while the profiling KV cache still
  exists: the **kept** memory is the free memory at the start of the profiling call less that reading.
  This relies on core calling the hook before it frees that cache. The figure is not clamped, so a
  value far below 0 shows that the order changed. The serving capture line reports it with the sum of
  kept and serving, and when that sum exceeds the profiling call's retained bytes, one WARNING gives
  the figures and the remedies and startup continues (`transaction-graph` design, Graph memory, for
  what was measured).
- **When core's estimate does not run.** At the serving capture the model decides from the
  worker's effective cache configuration whether a profiling capture was required: exactly when
  the effective `kv_cache_memory_bytes` is unset or 0, `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS`
  is not 0 and the extensible KV cache is off. Not required: the model checks the effective
  extensible KV cache first. With it on, whatever the budget or estimate setting, a startup
  plan's budget included, core sizes the KV cache from the memory left after the captures: one
  INFO line stating that, with the reason and the retained bytes. With it off and either a fixed
  budget or the estimate disabled, the graphs are uncharged: one WARNING that the segment graphs
  were not charged to the budget, with the reason, the retained bytes and that the budget must
  leave room for them. Required but absent: startup fails at the call's entry, before any segment
  graph is captured, naming the configuration that should have run the estimate.
- **Capture line.** Each capture of the segment graphs logs one INFO line naming the runner
  configuration and capture (profiling dummy step under `--enforce-eager`; profiling or serving
  capture under the hook configuration), the arms, `encoder_capture_sizes` with the number of
  encoder capture sizes and the largest, the geometry, `max_num_seqs`, the retained bytes and the
  capture time. The line's place in startup has four mutually exclusive cases,
  checked in this order: under `--enforce-eager`, the profiling dummy step's line precedes core's
  capacity planning; under the hook configuration with the extensible KV cache on, whatever the
  budget or estimate setting, the serving capture's line precedes core's sizing of the KV cache;
  under the hook configuration with the extensible KV cache off and core's estimate running, the
  profiling capture's line precedes capacity planning and the serving capture's line follows it;
  under the hook configuration with the extensible KV cache off and either a fixed budget or the
  estimate disabled, the serving capture's line follows capacity planning. A later capacity
  failure is core's own, and the logged line is its diagnosis.
- **Capture failure.** A segment-graph capture that cannot allocate, or any other failure while
  capturing segment graphs, discards what that call or step captured, synchronizes and raises an
  error chained from the original, with the message below. Under the hook configuration the
  cleanup covers the whole call: a failure after the segment graphs were captured, in the
  transaction-graph part or in the aggregate memory comparison, also discards every segment graph
  and segment-graph buffer the call created and synchronizes the capture stream, and the original
  error then propagates unchanged with its own diagnostics (the `transaction-graph` design, Capture
  failure messages, for the transaction-graph part; the serving-over-profiling failure, below, for
  the aggregate comparison), not with this message. Entry-check refusals keep their own messages
  (Ordering, A second serving capture). The message of a segment-graph capture failure names the
  arms, the geometry, `max_num_seqs`, the graph whose capture
  failed (encoder capture size or decoder tier), the bytes
  retained so far, the capture time so far, the budget setting, named by the one sizing
  function that REG-MEM-023 and TXG-MEM-019 share, and a complete remedy: a smaller
  `--max-num-seqs`; or `--hf-overrides` selecting `encoder_execution_arm` `eager` and
  `decode_dispatch_arm` `dense-eager` with `transaction_graph_populations` empty, together
  with `--enforce-eager`; under a fixed budget,
  also a smaller `--kv-cache-memory-bytes`; for a serving capture
  under a profiled budget with the extensible KV cache off, also a lower
  `--gpu-memory-utilization`, or, when
  `--num-gpu-blocks-override` fixes the block count (and with it the state pages), a smaller block
  count that still holds a page for every request that can be active and, while transaction graphs
  are on, for the largest population. The serving-over-profiling
  failure names both call totals, `r` and the excess, with the same remedies. Whatever the
  failure, the propagated error holds no reference to the tensors or graphs the capture created:
  the cleanup clears the local variables of the finished frames in its traceback and in the
  tracebacks of its cause and context, keeping the messages and traceback lines, so that a
  retained error does not keep the discarded memory alive.

## Model-state interface

Every `ModelState` method the model state overrides keeps the base signature at the target core,
because core's model runner calls them positionally; a test binds each override against the base
signature. In particular the profiling path reaches the forward through
`dummy_inputs_embeds(num_tokens, input_ids=None)`. The model state returns its pre-allocated
embeddings buffer sliced to `num_tokens` in both cases: when core passes randomized `input_ids`
the contents stay unused, because the model's dummy forward reads no embedding values and returns
the dummy output.

Core gives the model state no step record of its own; the model state rebuilds each step from
these overrides, which the runner calls on the worker:

| Method | What the model state does |
| --- | --- |
| `add_request(req_index, new_req_data)` | Records the request (its slot, admission generation, `NewRequestData` and the request-shape verdict of its first input; Request shape, below). Core calls it once per stream (PSTATE-INPUT-018) and once per plain request. |
| `remove_request(req_id)` | Retires the request within the call (State-slot access, Retirement). |
| `initialize_kv_cache(kv_cache_config, block_tables)` | Checks that the one KV-cache group holds exactly the state layer and that core bound its pages, then the resolved runner mode (REG-ENG-017). |
| `prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)` | Core calls it before `prepare_inputs` (`vllm/v1/worker/gpu/model_runner.py:2232`, `:2245`). Screens the step's rows (Error boundary, below): finds the rows that fail at planning, drops an encoder input only when its own item is one the encoder path refuses, then runs core's encoder and its gather over the rows that did not fail. It reads and writes no state page. |
| `prepare_inputs(input_batch, req_states)` | Classifies the step (Execution memory), takes a real step's output ring slot, reads each row's input as core delivered it (State-slot access, Later inputs), fails at planning a row whose input is not shaped as the processor builds it (Error boundary, below), runs the binding check, which binds the step's rows to their slots before any device work that reads or writes a state page (State-slot access, Binding check), and plans the step once. |
| `prepare_attn(...)` | Builds no attention metadata and returns `{}`; refuses a capture, a FULL step and a micro-batch (REG-ENG-029). |
| `custom_sampler(sampler)` | Returns the model's sampler, which reports each row's labels, their count and its failure from the step's output ring slot (Input-driven streams, Output ring). |
| `compute_sample_logits(hidden_states)` | Returns rows `0..P-1` of a fixed logits buffer (`[P_max, vocab_size]`, allocated in `prepare_execution_memory`; Input-driven streams, Output ring) for the step's `P` sampled rows, computing nothing and reading no device value on the host. The custom sampler ignores logits. The inherited projection would call the model's `compute_logits`, which reaches `forced_logits_rows`, whose range check reads `chosen.min()` and `chosen.max()` on the host (`nemotron_asr/rnnt.py:552`) and so waits for the device on every step. |
| `postprocess_state(...)` | Drops the step's host plan. It waits for no device work and reads no device value. |
| `take_failed_requests()` | Returns the requests the model state failed at planning, faults it knows on the host when the step is issued (PSTATE-FAIL-010), and clears the record. |

The six graph hooks, `get_additional_cg_support`, `prepare_dummy_inputs` and
`get_supported_generation_tasks` are described under Execution memory, Engine settings and
Supported tasks.

**Row failure.** A step can fail some of its rows and complete the others, through two channels
that core treats alike (PSTATE-FAIL-010):
- **On the device.** A row that the transaction rejects (its device-channel header checks, Error
  boundary below; the stream's failure mark; or a final tail already committed) sets its failure flag in the sampler's output, and the runner adds the
  row's request to `failed_req_ids` (PSTATE-FAIL-009). The transaction also writes the failure
  mark into the stream's page, so every later row of the stream, one launched before the host
  learns of the failure included, commits no state and emits no token (PSTATE-FAIL-005).
- **On the host.** A row that the model state fails at planning (a request-shape fault, a
  multi-token row, a unit at another geometry; Error boundary, below) stays in the row plan at its
  scheduled position as a row the transaction rejects, and its request is recorded for
  `take_failed_requests`, which the runner asks once per step after `postprocess_state`; it
  returns the recorded IDs and clears the record, or `None` when none is recorded, and a dummy step
  records none. The request's planning-failed flag fails its later rows at planning without a
  second report (Input-driven streams, Failure).

The IDs are the worker's request IDs, which are the IDs core's scheduler holds. Core ends each
such stream alone with a `GenerationError` of code `model_failure` (PSTATE-FAIL-002), and ignores
an ID it no longer holds. A row whose label count exceeds the row bound also sets its failure flag
and the stream's failure mark; core's runner derives the invalid-count flag from the count and
ends that stream with code `row_bound_exceeded` instead (Input-driven streams, Row bound). The failed request's record is retired like that of any finished request, from
core's `remove_request` (State-slot access). Neither channel adds a host synchronization. The
plugin's unit tests check the return-and-clear contract; the `gpu` test tier checks that a failed
stream ends with `model_failure` while the step's other streams continue.

**Error boundary.** The model state fails a request alone for every fault that the request's own
prompt or multimodal items can cause, because a direct engine client can send any of them and a
raise would end every stream on the server: a request not shaped as the model's processor builds it
(its prompt, features and items; Request shape, below), a row that schedules more than one token, a
unit at another geometry (the `session` design, Geometry check in the model), a malformed envelope
header, and an input that is a bare control token, such as the EOU token, rather than a unit.
Each such row fails at planning through the planning-failed set: it stays in the row plan at its
scheduled position as a row the transaction rejects (the `transaction-graph` design, Option and
configuration), and its request ends through `take_failed_requests`. A multi-token row's tokens are not classified; the step's other rows
read and write at their own token positions (the `transaction-graph` design, Option and
configuration), so the multi-token row fails its request alone. The model state raises for a
violation of core's contract with the model state, which means that core and the model disagree
about a request's state, so that no outcome confined to one request is safe: a `NewRequestData` that
does not carry exactly one block, a slot outside the bound pages, and an `add_request` for a request
the model state holds (State-slot access). It also raises for the configuration and lifecycle refusals of Engine settings and Execution memory. A
planning fault that no list here names takes its class by the same test: it fails the request when
the request's own prompt or multimodal items can cause it, and raises otherwise (REG-STATE-015).

**Steps in flight.** Under asynchronous scheduling core prepares a step before it has processed
the outputs of earlier steps, up to `B = max_concurrent_batches` steps in flight, and it processes
them in launch order. No buffer that a step's device work reads or writes is overwritten by a
later step before that work has run:
- **Outputs.** Each step writes its outputs into the ring slot its index selects (Input-driven
  streams, Output ring).
- **Host-to-device inputs.** Every pinned host buffer that a step's host-to-device copy reads is
  either a ring of `B + 1` buffers, each reused only after an event recorded behind the copy that
  last read it has completed, or a fresh `pin_memory()` allocation per call
  (`nemotron_asr/advance.py:1750-1760`). One pinned buffer per purpose, reused by the next step,
  is not allowed: the copy is non-blocking, so the next step's host packing would overwrite a
  plan whose copy has not run (Execution memory, Host staging). The rings are the model's
  `HostStaging`, allocated in `prepare_execution_memory`, and, while transaction graphs are on, the
  step arena's ring of `B + 1` pinned host buffers, which each capture call allocates with its
  cells and releases with them (the `transaction-graph` design, Host arena ring).
- **Forward return and logits.** The forward-return buffer and the logits buffer (Input-driven
  streams, Output ring) are shared by every step. The model writes neither after allocation and
  never reads either. Core reads the forward return only in its sampling gather
  (`hidden_states[input_batch.logits_indices]`, `vllm/v1/worker/gpu/model_runner.py:1861`) and
  writes the logits buffer only through its masked fill (`:1864-1865`, never reached, because the
  plugin refuses `masked_token_ids`), both on the runner's CUDA stream after the step's forward and
  before the next step's forward: the engine core runs each step's `execute_model` and its
  `sample_tokens` before the next `execute_model` (`vllm/v1/engine/core.py:891-919`), with one
  `execute_model_state` at a time. So no step's work on these buffers overlaps another's.
- **Host plan.** The plan a step builds is its own object. `PlanContextSlot`, which hands the plan
  from `prepare_inputs` to the forward, is host-only and lives within its step: the forward
  consumes it, and no device work reads it.

`prepare_inputs` therefore checks no earlier step, and `postprocess_state` waits for nothing. No
host call on the path from `prepare_inputs` through the forward, `compute_sample_logits` and the
sampler reads a device value. The `gpu` test tier checks the whole path with an injected device
delay: two steps in flight under asynchronous scheduling give outputs and resident state equal bit
for bit to the same steps run one at a time, and the host issues the second step before the first
step's delayed device work completes.

**Request identity.** A request's ID is also the client's: core's `add_request` checks only that it
is a string, and its msgpack decoder and `NewRequestData` keep it as sent, the empty string
included. The model state, the model and the transaction therefore accept any string as an ID and
tell requests apart only by ID equality; no ID serves as a sentinel, a default or a truth value
(REG-STATE-022). Core's scheduler holds one request per ID (`Scheduler.requests`; its `add_request`
treats a known ID as that request's next input), so a step's IDs are distinct, and a repeated ID
within one step is a fault of core's contract, which raises.

`add_request` checks each request core delivers against the shape the processor builds
(`request_shape_fault` in `nemotron_asr/plan.py`), and a stream CHUNK row's envelope header is
resolved from the request's multimodal feature that overlaps the row's scheduled token
(`resolve_row_envelope_header`). Core lets a direct engine client bypass the plugin's processor, so
the faults of the request's shape and of that resolution fall in both classes (REG-STATE-015):

| Fault | Class | Why |
| --- | --- | --- |
| a request whose prompt is not shaped as the processor builds it | fail the request | the request chooses its prompt's tokens and the positions of its features (Request shape, below) |
| a feature of the request not placed as the processor places it | fail the request | the request chooses each placeholder range's offset, length and embedding mask (Request shape, below) |
| a row whose input is not the carrier token | fail the request | the request's input is a bare token, a control token included, rather than a unit. A first input's token is checked on the host, at planning. Core keeps no host copy of a later input's token, so the transaction checks it on the device (`ROW_STATUS_ROLE_MISMATCH`): that row alone fails through its failure flag, the step's other rows commit, and nothing latches |
| a CHUNK row that no feature, or more than one, overlaps | fail the request | the request's prompt and items disagree on where the units are |
| an overlapping feature whose modality is not audio | fail the request | the request sent another modality |
| an overlapping feature with no kwargs payload or no envelope payload | fail the request | the request's item carries no envelope |
| a feature whose item is not shaped as the processor builds it | fail the request | the request chooses each field's class and each tensor's dtype (Request shape, below) |
| an envelope smaller than its header | fail the request | the request's item is truncated |
| an envelope wider than the carrier row (`hidden_size`) | fail the request | the request's item is oversized |
| a header slot the model reads (every slot but the reserved slot 5) that holds no finite integer value | fail the request | the request writes the header's values |
| an envelope version other than 2 or 3 | fail the request | the request writes the header's values (Input-driven streams, Sequence rule); version 2 is accepted for the transition (Future roadmap, item 18) |
| `valid_samples` below 0 or above the row's sample capacity, the envelope's length minus the 7-value header (at most 17,920) | fail the request | the request writes the count and chooses the envelope's length |
| `final_tail` other than 0 or 1 | fail the request | the request writes the header's values |
| `geometry_id` other than the server's geometry index | fail the request | the request writes the header's values (the `session` design, Geometry check in the model) |
| `prompt_index` outside `0 … num_prompts − 1`, the rows of the prompt embedding table | fail the request | the request writes the header's values; the locale table may name fewer distinct rows than `num_prompts`, and a row no locale names is accepted |
| `admission_ms_mod` outside `0 … 2^24 − 1` | fail the request | the request writes the header's values |
| a feature without position metadata | raise | core's msgpack decoder refuses a feature without a placeholder range |
| a non-CHUNK row with a scheduled encoder input | raise | core schedules encoder input only for a token that a feature covers |
| a CHUNK row with more than one scheduled encoder input | raise | a one-token window overlaps at most one scheduled input |
| a scheduled encoder input that names a feature other than the overlapping one | raise | core's scheduler and the request's positions disagree |
| an envelope payload that is not host-resident | raise | where the payload lives when the model state reads it is decided by core's multimodal delivery, not by the request |

A row that matches both a fail-the-request fault and a raise fault fails its request: the client
caused it.

The header rows above are the planning-channel header checks. The transaction checks two header
values again on the device and gives a failing row a nonzero status (Row failure, above): a
`geometry_id` other than the CHUNK bucket's geometry, a cross-check behind the planning check, and
a final tail whose `valid_samples` is not below one regular unit's samples, `1280 × (r + 1)` at
right context `r`. REG-INPUT-009 lists the nine header checks with their channels; every unit a
plugin producer packs passes them.

The model state screens a step's rows in `prepare_inputs_embeds`, before it runs core's encoder
(`execute_mm_encoder`) and gather (`gather_mm_embeddings`), so core never meets a request's fault: a
row that fails at planning and a request the shape rule refused included, is left out of the
gather. An encoder input is dropped
only when its own item is one the encoder path refuses (its modality, its shape, or an envelope
smaller than its header or wider than the carrier row); every other input runs, a failed row's
included (`encoder_item_fault` in `nemotron_asr/plan.py`). The shape rule includes one placement rule
(`feature_placement_fault`), which envelope resolution applies again at each row. Core's scheduler
encodes an item once and treats its identifier as cached for every request whose feature shares it,
in the same step or a later one, so a row failed for its prompt or its feature's placement must
still run its valid items; an item the encoder path refuses fails every request that carries it.

**Request shape.** The model serves one shape of input, the one its processor builds, and
`request_shape_fault` defines it in one place: one stream-carrier token with one feature on it,
carrying a stream unit's item (SESS-PACK-001). Every producer sends that shape: the session, core's
`/v1/realtime` and the chunk prompts of core's transcription route. A request's first input arrives
with `add_request` at `num_computed_tokens` 0; core delivers each later input into the kept worker
row as the compacted layout, the frontier token followed by the input, at `num_computed_tokens` 1,
with the input's features (State-slot access, Later inputs). So every row's input is exactly one
token, and every row is a unit row of one kind: there is no file row, no echo or replay row and no
flush row. Core's msgpack decoder, its encoder-input scheduling and its `NewRequestData` keep the
prompt tokens and the features' positions as a direct engine client sends them, so the client
chooses them. The rule therefore requires each input to hold exactly one token from its
`num_computed_tokens` on, the stream carrier, with exactly one feature on it, carrying a stream
unit's item; a bare EOU or other control token is a fault of the request, not a forced-EOU request,
and a multi-token input fails whole (core applies an input whole in one row, PSTATE-INPUT-007).
The model state checks the rule for each row's input before envelope resolution and fails the row
at planning (REG-STATE-015), so no envelope fault of that row raises. Without the rule, a row
whose token is not the stream carrier would carry no unit, and a stream carrier without its
feature, or a feature on another token, would run as a request the processor never builds. A feature's placement and its item complete
the rule.

Core's msgpack decoder rebuilds a feature's placeholder range with the `offset`, `length` and
`is_embed` the sender gives, so a direct engine client chooses a feature's placement. The processor
places each unit's feature on its one carrier token, at its prompt's first position, as a range of
length 1 with no embedding mask (`is_embed` `None`), and core moves a later turn's features past the
tokens before them, so a request's features sit at non-negative, increasing offsets. Core's
encoder-input scheduling and gather read all three fields: they search a request's features by
offset and assume that order, slice the encoder output by the mask's running count, and merge the
mask into the step's Boolean placement mask with a logical OR. Any other placement fails its request
(REG-STATE-015). Without that rule, an integer or floating-point mask makes core's gather raise for
the whole step; a range that starts before the prompt marks more positions than core gathers rows
for, so the model's merge raises; features out of offset order make core schedule two encoder inputs
for one token; and a range of no position, of two positions or with a Boolean mask reaches the
transaction as a request the processor never builds. A placement is the request's, not its item's, so its request's encoder inputs still run for
any request that shares their identifiers.

The decoder also rebuilds each field of an item from the factory name the sender gives and each
tensor with the dtype it was sent with, so a direct engine client chooses both. Core's encoder path
batches consecutive items with the same fields and field classes and stacks same-shape tensors into
the first one's dtype, and `embed_multimodal` reads a batch envelope by envelope. The encoder path
therefore takes only an item shaped as the model's processor builds it (a stream unit's row, the
`session` design's SESS-PACK-001): an audio item whose one field is `audio`, a batched field
holding a dense one-dimensional `float32` tensor. Any other item
fails its request (REG-STATE-015). Core's audio parser keeps the rank of an array that a request
lists (`{"audio": [array]}`), so the processor refuses audio that is not one-dimensional at input
processing (REG-STATE-021) and builds no item that the rule refuses. Another field class makes
`embed_multimodal` read a header's values or an envelope's samples as items, so it or core's output
check raises. Another dtype makes core's stacking raise (an integer tensor stacked first), round a
neighbour's envelope (a `float16` envelope stacked first, which also fails that neighbour), or
break the header conversion (a complex envelope). The rule reads only an item's metadata, never
its values, so an envelope payload that is not host-resident remains core's contract fault.

**Exceptions.** Core ends the engine when a model-state method or the forward raises, so every
raise is worker-fatal and no later step of the worker runs; outputs of earlier steps still in
flight are lost with the engine, and the deployment's process manager restarts it (README serve
command). The model never latches a raise as a recovery path. The planning-failed IDs a step
reports are recorded whole at its planning, so `take_failed_requests` never returns a partial set. Execution preparation and capture discard their partial state before they raise
(Execution memory; Segment-graph memory, Capture failure).

## State-slot access

The model's state is one page per request in one KV-cache group. The state layer
(`NemotronStateLayer`, a `MambaBase` layer registered under its prefix in the static forward
context) declares a `MambaSpec` whose states are the state layout's descriptors in manifest order,
with `state_alignment` 1 (the manifest publishes its padding explicitly; a core whose `MambaSpec`
has no such field packs the states back to back, which is the same layout), `block_size` equal to
`max_model_len` (so a request holds one block) and `mamba_type` `PERSISTENT_STATE`, and returns
`MambaManager.layer_config(spec, recomputable=False)` as its KV-cache configuration. The spec's
page size must equal the layout's page size. Core refuses a group its tokens cannot rebuild
unless the group's spec is a `MambaSpec` of `mamba_type` `PERSISTENT_STATE`, and it resolves that
type to its persistent-state attention backend, whose metadata the model never builds. Core
allocates the request's block when it first schedules the request, keeps it while a stream waits
for its next input, frees it when the request finishes, and never preempts the request. It binds
the group's memory through `MambaBase.bind_kv_cache`, one view per state with one row per block,
and binds it again when the extensible KV cache grows, so the layer rebuilds its views after every
binding (View lifetime, below). The extensible KV cache keeps every block at a fixed offset in its reservation, and it
grows once, while the engine initializes, before the worker serves; its only other growth is in
the synthetic warmup that the model declines. A rebinding therefore rebuilds the views over the
same addresses, and no page moves while a request holds it. While transaction graphs are on, the
state layer reports every binding after the serving capture to the transaction-graph binding,
which accepts views that fit the layout its cells captured, as the extensible KV cache's growth
binds them, and latches on any other (TXG-LIFE-009).

- **Slot.** A request's slot is its one block, `block_ids[0][0]` of the `NewRequestData` core
  delivers to `add_request`, whose `block_ids` must hold exactly one group of exactly one block;
  block 0 is core's null block, so a valid slot lies between 1 and the bound block count minus 1.
  The bound block count is the first dimension of the views core bound last, never the
  state-group layout's page count, because a transaction-graph cell's in-graph gathers carry no
  bound below the captured page count (REG-STATE-003, TXG-EXEC-017). For a layout that is not
  block-compact the extensible KV cache's growth rebinds nothing, so the bound views keep the
  reservation's page count, and core's scheduler, which assigns only block IDs below the final
  count, is then the only bound. That reliance is an assumption on core's contract with a narrow
  reach: the persistent-state backend declares no supported layouts, so core takes its default
  layout preference, whose first entry, LBNHC, is block-compact; only `VLLM_KV_CACHE_LAYOUT` set
  to LHBNC or BHLNC selects a layout that the growth leaves at the reservation's page count. The
  model state holds the runner's live `kv_cache_config`, whose `num_blocks` the growth updates in
  place.
  The model state pairs the slot with an admission generation from its own counter, new for every
  `add_request` (`SlotHandle`).
- **Fresh page.** A row is fresh when its `num_computed_tokens` is 0; core delivers that count
  exactly on the request's first step, the step on which its page is new. Core initializes a new
  page before the step's forward (`StatePageInitializer`, writing each state's entry of the spec's
  `initial_values`, zeros because the layer sets none). The model's forward then initializes each
  fresh row's page through the layer's `initialize_pages` before its transaction: it zeroes every
  byte and writes each descriptor's non-zero initializer (the book's `last_label`, the blank
  label). Both
  writes run on the current stream before any read of the page, whether or not the row later
  fails at planning or the transaction rejects it, an all-failed step included: the body finds a
  per-row rejection only on the device, and a fresh page must never expose an earlier request's
  state. The initializer zeroes the page's input counter
  (`frontend_counters[:, CTR_EXPECTED_CHUNK_SEQUENCE]`), its finalized counter and its failure mark,
  so a new stream on a reused slot counts from 0 and carries no earlier owner's end or failure
  (Input-driven streams, Failure and Sequence rule). The `gpu` test tier runs a fresh row on a
  recycled page whose mark is set and checks that the row commits. A rejected row's pages are then
  preserved as initialized, except the failure mark, which a row rejected on the device writes
  (Input-driven streams, Failure; the `transaction-graph` design, Fresh rows). The layout has no bytes outside
  its states, so core's zeroing and the layer's agree on every byte except the blank labels
  (Future roadmap 10).
- **Retirement.** Core calls `add_request` once per stream, at its first input, and
  `remove_request` once when the stream ends (finish, abort or error), also on a step with no
  forward work, and before it adds any request it calls `remove_request` for that request's ID.
  `remove_request` retires the request within the call, dropping its record and admission
  generation, so an idle engine keeps none. A `remove_request` for an ID the model state does not
  hold changes nothing. An `add_request` for a live request (one held with no removal since its
  `add_request`) raises, naming the request, whatever its `num_computed_tokens`, 0 included; so does
  an `add_request` with `num_computed_tokens` above 0, which core never sends for this model.
  Retirement does not wait for steps still in flight: their rows write only the retired request's
  old page, core drops their outputs (PSTATE-PAGE-008), and core initializes the page for a new
  owner only in `update_requests` of a step launched after the free, whose device work the
  runner's CUDA stream orders after theirs.
- **Views per step.** During a real step, the model reads state only through the layer's views
  as bound at that step (`component_pools`, read when the step's `StateBatch` is built), for the
  slots of the step's rows, and refuses a slot outside the bound pages before it reads any. The
  one other page it reads is the null page (block 0), from which a fresh row gathers its zero
  initial state (`transaction-graph`, TXG-MASK-001); it writes no null page (TXG-MASK-007).
- **View lifetime.** The layer holds its page view and its per-state views (`component_pools`)
  by reference: they are views of the storage core bound, never copies, so their addresses are
  the bound pages' addresses, which the transaction graphs' cells bake in. It keeps them in one
  cache keyed on the identity of the bound `kv_cache` object and drops the cache when core calls
  `bind_kv_cache`, when a read finds another object bound, and whenever core calls the model
  state's `clear_cudagraphs`; the next read rebuilds it from the bound `kv_cache`. A read of a
  current cache costs one identity comparison and no rebuild, and the model state reads the views
  a few times per step. The `clear_cudagraphs` drop removes the plugin's own references to core's
  profiling KV cache. When `clear_cudagraphs` returns, the plugin's objects hold that cache only
  through the references core installed: the layer's `kv_cache` and the model state's
  `_state_group_layouts`. Core's teardown of the cache, which follows the hook
  (`_teardown_profiling_state` in `vllm/v1/worker/gpu/cudagraph_utils.py`), clears both: it sets
  `_state_group_layouts` to an empty tuple, resets each layer's `kv_cache`
  (`clear_layer_kv_caches` in `vllm/v1/worker/utils.py`), then runs `gc.collect` and
  `empty_cache`. After that teardown no object of the plugin keeps the cache allocated
  (REG-STATE-018). Nothing reads the layer between that teardown and the serving binding, so an
  identity check alone would keep the profiling KV cache allocated until core rebinds the layer,
  after it has allocated the serving KV cache: peak and resident memory would exceed the budget by
  the profiling KV cache while both exist. The only model-state call core makes in that interval
  is `get_additional_cg_support()` (`initialize_kv_cache` in
  `vllm/v1/worker/gpu/model_runner.py`), a capability query that returns a constant (REG-ENG-016)
  and is neither a release point nor a measurement point, so the installed-engine check
  (REG-STATE-019) observes the release through a `StorageWeakRef` taken at the profiling binding,
  which must have expired by the serving binding. The serving
  block count would not change, because core sizes it from a memory reading
  taken before its graph-memory estimate. Core's `ModelState.clear_cudagraphs` contract releases
  whatever the model state kept from the profiling KV cache, and core calls it while that cache is
  still bound, after a successful and after a failed profiling capture, so the drop rests on an
  existing core contract and needs no core change. The hook covers every case in which a profiling
  KV cache exists. Core binds one only when its graph-memory estimate runs past its early returns
  (the estimate enabled, the extensible KV cache off, and a graph to capture), which for this
  plugin means the hook configuration under `--num-gpu-blocks-override` or with
  `enable_extensible_kv_cache` false. There the model state captures through the hook, since the
  hook configuration selects a hook-captured graph (REG-ENG-025), so core calls
  `clear_cudagraphs` before its teardown. Under `--enforce-eager`, with the estimate disabled,
  with the extensible KV cache on, or under `--kv-cache-memory-bytes`, core binds no profiling KV
  cache, and the drop releases nothing. Core also calls `clear_cudagraphs` before a wake
  recapture, with the serving KV cache still bound; sleep mode is refused (Engine settings), and
  the next read would rebuild the cache from the bound `kv_cache`.
- **Binding check.** In `prepare_inputs`, before the model launches any device work of the step
  that reads or writes a state page (the fresh-page initialization and the transaction), the model
  state checks, for each row `i`, that core's host mapping `input_batch.idx_mapping_np[i]` equals
  the `req_index` the row's request recorded at `add_request`; the row's block ID comes from that
  record. On a difference it raises before any such work, as for any violation of core's contract
  (Error boundary). Core's encoder and gather, which the model state runs from
  `prepare_inputs_embeds` before core calls `prepare_inputs`, precede the check and touch no state
  page. Core calls `add_request` and
  `remove_request` only at the start of a step, so the device work a step launches writes only the
  pages of the incarnations it planned. A host record outlives no step: the step's outputs reach
  core through its ring slot, and the model state keeps no status for a step after
  `postprocess_state`.
- **Projection.** The model's projection of the views into named state tensors
  (`project_nemotron_state_pools`) takes the views and the model's `StateLayout` and reads nothing
  else.
- **Later inputs.** Core sends no `add_request` for a stream's later inputs. It delivers each one
  into the kept worker row in `CachedRequestData` (`new_prompt_token_ids`, the compacted layout of
  the frontier token and the input, and `new_mm_features`, the input's features; PSTATE-INPUT-019),
  and the worker rewrites the row's tokens at `num_computed_tokens` 1 and replaces the row's
  encoder-cache feature list with the delivered features before the step's forward
  (PSTATE-INPUT-021; `vllm/v1/worker/gpu/model_runner.py:1450-1468`). The model state reads a row's
  feature and layout length from that worker state when it plans the step, and checks them on the
  host: the layout is the frontier token and one token (`prefill_len` 2), and one feature sits on
  position 1. The worker keeps the layout's tokens only on the device, so the check that the token
  at position 1 is the stream carrier runs in the transaction: a mismatch sets
  `ROW_STATUS_ROLE_MISMATCH`, and that row alone fails through its failure flag while the step's
  other rows commit (Error boundary). The model reads no position
  (`persistent_state_reads_positions = False`), and no compaction offset applies
  (PSTATE-INPUT-025). A row never reads a token the sampler produced, because the model's emitted
  labels never become input (PSTATE-DECL-022).

### Endpoint policy

A request carries an endpoint policy in its sampling parameters: `extra_args["endpoint_policy"]`,
either `{"mode": "window", "window_frames": T}` with `T` an `int` (not a `bool`) from 1 to 64, or
`{"mode": "disabled"}`. Core passes a request's sampling parameters to the model state with the
request (`NewRequestData.sampling_params`), so the model reads the policy when core delivers the
request and keeps it for the stream's life, since core fixes `extra_args` at the stream's admission
(PSTATE-DECL-028). A request without the key runs with endpointing disabled. Any other value (not a
mapping, `None` included, another mode, a missing or extra key, a `T` outside that range or of
another type) is the request's own fault: it fails that request alone (REG-STATE-015). The run-length mapping of earlier
revisions (`greedy_blank`, `threshold_frames`, `residue_frames`) is refused like any other mode. At
admission the host computes `K = (98 T + 99) // 100`, the smallest integer of at least 0.98 `T`,
and the window mask `(1 << T) − 1` as an `int64` bit pattern (`T = 64` gives all ones, −1); neither
is a request field. The row plan carries the row's `(T, K, mask)` in its `endpoint_window`,
`endpoint_min_blank` and `endpoint_mask` columns, `(0, 0, 0)` when endpointing is disabled, and a
transaction graph's step arena carries them per row (TXG-EXEC-005), so a step of rows with different
windows replays its cells. A client that serves Riva's `stop_history` maps it to
`T = max(1, (stop_history_ms + 40) // 80)`, the nearest whole 80 ms frame with halves rounded up.

The public Riva ASR proto (`riva/proto/riva_asr.proto` in the public `nvidia-riva/common`
repository) defines, for `EndpointingConfig`, a window of `stop_history` milliseconds and a fraction
`stop_threshold`; its comment states the end-of-utterance condition as that fraction of the window's
acoustic-model output having non-blank tokens, says the decoder is then reset, and gives no value
for either field. This detector reads the condition as a blank fraction and uses 0.98: both the
reading and the value are this plugin's choice, made for compatibility. On firing this plugin resets only the
detector's window state (`hist`, `seen`, `has_label`), never the decoder or encoder state; the
final-tail rule is also this plugin's choice. The
rule is restated for one unit at a time (PORT-SEG-002); NeMo's cache-aware RNN-T streaming (public
NVIDIA-NeMo/Speech) supplies the labels.
A frame is blank when its decode trip emitted no counted label. A counted label is any non-blank
output except a punctuation label without an opening mark: `▁` labels, special-token labels and
opening marks count. The punctuation set is NeMo's model set (public NVIDIA-NeMo:
`extract_punctuation_from_vocab` and the ASR inference wrapper's `supported_punctuation`): every
character of Unicode category P in a vocabulary piece that is not a special token and that NeMo
does not skip (no leading `▁`), minus the apostrophe. A punctuation label is a piece that, with a
leading `▁` removed, consists of one or more marks of the set (`...` is one); an opening mark is
`¿`, `¡` or a character of Unicode category Ps or Pi. Punctuation labels without an
opening mark count as blank, so that a sentence mark does not delay the end of an utterance. The model builds the per-ID table
once per vocabulary when it is constructed (REG-STATE-025): it reads the served tokenizer's `tokenizer.json` (the
tokenizer path and revision of the model configuration, through `transformers.utils.cached_file`
and the `tokenizers` library, no vLLM symbol), refuses a tokenizer without that file or with fewer
than `blank` pieces, and keeps the table as a non-persistent `bool` buffer over every ID the decode
emits, the blank included, which is never punctuation. On the served vocabulary the table holds 21
IDs (`.`, `,`, `?`, `!`, `"`, `-`, `...`, `▁.`, `▁,` and the Arabic, Devanagari, CJK and fullwidth
marks); `¿`, the apostrophe, `▁` and the locale tags count. The model logs the table's digest
(`sha256` over its size and sorted IDs) when it is built, and the geometry manifest names the
counted labels (`counted_labels`). The device gathers a unit's labels through the table, takes a
prefix sum over the row's labels and reads it at each frame's label bounds (the frames' emission
counts), so the lookup is a fixed-shape gather inside the captured cell. The page's endpoint book,
schema v3, holds `hist`, whose bit `i` is 1 iff the `(i + 1)`-th newest encoder frame since the
last reset was blank, `seen`, the frames since the last reset saturating at 64, and `has_label`,
set by a counted label; all three start at 0. After each unit of
`n_u` frames, `hist = (hist << n_u) | blank`, keeping the low 64 bits (bit `j` of `blank` is 1 iff
frame `n_u − 1 − j` was blank; `hist` is never shifted right), `seen = min(seen + n_u, 64)` and
`has_label` records a counted label. A clean regular unit fires when `has_label`, `seen >= T` and
`popcount(hist & mask) >= K`: the row emits the EOU token after its labels and resets `hist`, `seen`
and `has_label` to 0, so the next EOU waits for `T` frames after this one. The popcount is the SWAR
form on `int64`, whose right shifts are masked to clear bit 63 and whose multiply wraps, so every
shift behaves as a logical one. A final tail advances the book and never fires. A failed row keeps
its book. A row with endpointing disabled neither reads nor writes its book: with every shape
fixed, its gather reads the null page (block 0) instead of its own and its scatter is skipped, as a
failed row's is. The device checks each row's `(T, K, mask)` against a table of the admitted
`(K, mask)` by `T`, built on the host at model initialization and kept in a model buffer, and
flags a row whose triple differs as a decode invariant; it never computes `K`. The host refuses
such a row first, against the same table. Every quantity is a
fixed-shape per-row integer, so the decision runs inside a captured cell and depends only on its
row. Three integers replace v2's `(run, has_label)`, so the state layout and its fingerprint change.
A forced end of utterance is a session signal: the model has no forced-EOU path, and a unit the
session pads is an ordinary unit whose frames enter the window.

The `label_confidence` key of `extra_args`, a `bool`, opts a stream into per-label confidence
(Output ring, Per-label values); it is read and kept like the policy, and a value that is not a
`bool` fails that request alone.

## Supported tasks

The model class declares `supports_realtime` with `realtime_feeds_output_tokens = False`,
`SupportsTranscription` with `supports_transcription_only = False`, and `SupportsPersistentState`
with these settings, which core reads from the class:
- **`persistent_state_stream_mode = "input_driven"`.** A stream keeps its row and takes each input
  in place, and the tokens a row emits never become input: a row's state update and tokens depend
  only on the stream's page and the row's input (PSTATE-DECL-019, PSTATE-DECL-022;
  `vllm/model_executor/models/interfaces.py:1055`). This is the model's one mode (Input-driven
  streams).
- **`persistent_state_max_row_output_tokens`**, the row bound, 141 (Card parser; Input-driven
  streams, Row bound). Core sizes the sampler's output to it and refuses an input-driven model
  without it (PSTATE-DECL-020, PSTATE-DECL-023).
- **`persistent_state_reads_positions = False`.** The forward discards `positions` and reads every
  other value in the token-index space of the row's input. With the setting false, core adds no
  position offset and its admission length is the frontier token plus the input
  (PSTATE-INPUT-025, PSTATE-INPUT-026), which gives the `max_model_len` floor of 3 (Post-override
  validation).
- **`persistent_state_accepts_synthetic_warmup = False`.** The model state cannot serve core's
  warmup requests (Engine settings, Synthetic warmup).

The class declares neither `persistent_state_chunked_prefill`, which core refuses for an
input-driven model (PSTATE-DECL-020), nor `persistent_state_resumable_stops`, which core does not
read in this mode (PSTATE-DECL-021). `realtime_feeds_output_tokens = False` keeps core's
`/v1/realtime` from putting outputs on `input_stream` (PSTATE-DECL-032, PSTATE-DECL-033), and
`realtime_max_tokens` takes the row bound; core applies no `max_tokens` to an input-driven stream
(PSTATE-DECL-027).

Core would also infer `generate` from the presence of `compute_logits`, so the model's model
state overrides `get_supported_generation_tasks()` to return exactly
`("transcription", "realtime")`. A frontend requiring `realtime` loads; one that needs
complete-file transcription checks for `transcription`.

## Input-driven streams

The model serves every request as an input-driven stream: one admitted stream per session, per
core realtime connection and per file on core's transcription route, each input one packer unit,
applied whole in one row, in order (PSTATE-INPUT-007). Each input's completion report is its
outcome, so a stream keeps one `add_request` for its life and the model waits for no step on the
host. This section states what the model reports to core for each row and how the model keeps
each stream's position and failure.

### One row kind

Every row applies one unit: a regular chunk, or the final tail with `final_tail = 1`, possibly
empty. The final tail is its own input, the producer's close unit, so finalization needs no other
row. The close of a stream is a lifecycle signal with no row: core ends the stream after the last
input's completion report (PSTATE-END-006, PSTATE-END-007). A row returns every label its input
yields in its own report (Row bound), so no row reads the page's label queue; the page keeps it
until the layout shrinks (Future roadmap, item 19).

**Page layout.** Input-driven streams keep the page layout (Pete's ruling, 2026-12-13). The
state manifest (`nemotron_asr/manifests.py`) lays out each page in this order: the encoder layer
caches (`encoder.layers.*`), `frontend.raw_tail`, `frontend.mel_tail`, the label queue
`decode.layers.0.replay.queue`, a seven-field `int32` book, `int32` padding when it is not empty,
eight `int64` frontend counters, the predictor's `h` and `c` (`predictor.layers.0.lstm_state.*`)
and the three-field `int64` endpoint book `endpoint.book.{hist, seen, has_label}`, schema v3
(Endpoint policy), 24 bytes that start 8-byte aligned and end the page. The published checkpoint's page is
3,161,992 bytes with the encoder layer caches at FP16, the served default, and 6,307,720 bytes
with them at FP32 (Implementation notes, Precision):
- **Book.** `decode.layers.0.replay.book.{queue_head, queue_length, last_label, prompt, geometry,
  pending_echo, expected_label}` at book indices 0 to 6: `last_label` is predictor state,
  initialized to the blank label; `prompt` is the admitted prompt row and `geometry` the admitted
  geometry, which the transition reads. Book slot 5 (`pending_echo`) holds the stream's failure
  mark (`advance.BOOK_FAILURE_MARK`; Failure). No row reads the label queue or book slots 0, 1
  and 6; they stay zero until the layout shrinks (Future roadmap, item 19).
- **Counters.** `frontend.counters.*` in the order `total_valid_samples`, `committed_mel_frames`,
  `encoded_mel_frames`, `raw_tail_origin`, `raw_tail_length`, `mel_tail_length`,
  `expected_chunk_sequence`, `finalized`, indices `range(8)`, one contiguous run of same-dtype
  scalars, as the state profile's adjacent-matrix view requires
  (`nemotron_asr/state_profile.py:173`, `:254`).
- **Alignment.** The counters start 8-byte aligned. The manifest computes the `int32` padding
  over every component before the counters, which is 0 bytes at the published card (`n_layers` 24; `manifests.py:370-379`), and
  publishes no padding descriptor when the padding is empty.

The page size is the manifest's `total_page_bytes`; `tests/registration/test_state_layer.py:181`
checks the layer's page size against it, and `tests/transaction_graph/test_qualification_rules.py:512`
pins the published card's value. A bare EOU
token as input is a fault of the request (Model-state interface, Request shape); a forced end of
utterance, if one is needed, is a unit header flag, not a token.

### Row bound

One row emits at most `(r + 1) × 10` labels for right context `r` (at most 10 symbols per encoder
frame) plus one optional EOU, 141 at the largest implemented geometry
(`nemotron_asr/manifests.py:150-156`). The class declares 141 as
`persistent_state_max_row_output_tokens` for every geometry; the bound is the sampler output's
width, not a per-geometry quantity, and the final tail emits within it too. A row that would emit
more reports a count above the bound and sets its failure flag (PSTATE-DECL-023). Core's runner,
not the model, derives the invalid-count flag from that count, sets the row's count to 0 and ends
the stream with `row_bound_exceeded` (PSTATE-FAIL-011 to PSTATE-FAIL-014).

### Output ring

The model's sampler (`custom_sampler`) returns, for each row:
- `sampled_token_ids`, width the row bound, holding the row's labels in emission order, then pad;
- `num_sampled`, the number of labels, 0 to the bound, or a count above the bound (Row bound);
- a per-row failure flag (PSTATE-FAIL-009);
- `token_values`, `float32` `[rows, row bound, 2]`, the per-label values named by the model class's
  `token_value_names = ("confidence", "frame")`.

**Per-label values.** Row `i` of a request row's values belongs to its token `i`. For a label,
`frame` is the index within the unit of the encoder frame whose decode trip emitted it, and
`confidence` is NeMo's Tsallis entropy confidence with exponential normalization
(`entropy_tsallis_exp` in `nemo/collections/asr/parts/utils/asr_confidence_utils.py`, α 0.5,
`N = V + 1` classes with blank) of that trip's distribution, written only for a stream that set
`label_confidence` and 0.0 otherwise. The EOU token's row is `(0.0, −1)`. The decode step computes
the confidence for every trip of every row from the logits cast to `float32`, reducing each row in
an order that depends only on `N` (one Triton program per row on CUDA, the pairwise tree of
`bi_ops` on CPU), so a row's value is independent of the batch and a step has one shape whatever
its rows' opt-ins (`nemotron_asr/label_values.py`). The values share each ring slot and its
device-to-host copy with `sampled_token_ids`; the page holds none of them.

Core publishes one completion report per row that did not fail, carrying its `num_sampled` labels,
possibly none (PSTATE-REPORT-002, PSTATE-REPORT-006). The model emits only labels and, under an
endpoint policy, the EOU token; it emits no EOS or stop token, so core's per-token stop test never
ends a stream (PSTATE-END-008).

`P_max = min(max_num_seqs, max_num_batched_tokens)` is the largest step the model plans: core
schedules at most `max_num_seqs` rows, and each row schedules one token. Every per-step buffer
indexed by request row, in this design and in the `transaction-graph` design, is sized by this one
`P_max`. Buffers indexed by token position are sized by `max_num_batched_tokens`, because a
multi-token fault row (Model-state interface, Error boundary) can give a step more token
positions than rows.

The step writes its outputs into an **output ring** on the device, which this design owns:
- **Shape.** `B = max_concurrent_batches` slots (PSTATE-FAIL-006, PSTATE-FAIL-007), each holding,
  for rows `0..P_max-1`, the label payload, the per-label values, `num_sampled` (a count above
  the row bound marks a row over the bound), the failure flag and the row status, plus one scratch row at index
  `P_max`.
- **Slot order.** Every real step takes the next slot, round-robin, at its `prepare_inputs`, and
  nothing else advances the slot counter: a graphs-off step, a step a transaction-graph cell
  covers, a step that falls back and the all-failed bypass each take exactly one slot, and a dummy
  step takes none. Core's `_dummy_sampler_run` (`model_runner.py:1090-1112`) calls the model
  state's `dummy_sampler_run` before core's default pass; the override writes nothing and returns
  true, so core's sampler warm-up neither advances the slot counter nor writes a slot. Core processes steps in launch
  order (Model-state interface, Steps in flight), so with `B` slots no step in flight shares a
  slot with another. A test interleaves a sampler warm-up dummy run between real steps and checks
  that the slot sequence advances once per real step only.
- **Slot index as data.** The host writes the step's slot index into the step's device inputs, so
  a captured graph selects its slot without recapture. For a step of `P` rows the sampler returns
  views of rows `0..P-1` of that slot; no view includes the scratch row.
- **Pad rows.** No current launch pads its CHUNK rows: the graphs-off transaction and the
  transaction-graph cells each run exactly the step's `K` CHUNK rows, so nothing writes the
  scratch row. Pad rows, their separate input and output positions and their scratch-row stores
  belong to per-S cells, the `transaction-graph` design's Future roadmap item (REG-RING-005,
  deferred).
- **Forward return.** Core indexes the forward's return by token position (`logits_indices`)
  before the sampler runs, so the return is one fixed, dense buffer of shape
  `[max_num_batched_tokens, 1]`, one element per token position (308,000 bytes in `float32` at the
  README serve command's budget of 77,000 tokens, with chunked prefill off), allocated with the ring. Every path returns a slice of it: the
  graphs-off step, a covered step, a fallback, and dummy and profiling steps. No path returns a
  view of a ring slot, whose `P_max + 1` rows a step with a multi-token fault row can exceed, and
  no step allocates a return tensor. The request rows' outputs stay in the ring slot. A `gpu` test
  sends a multi-token fault row in a step of more than `P_max + 1` token positions and checks,
  through core's real sampling gather, that only that row's request fails.
- **Logits buffer.** `compute_sample_logits` returns rows `0..P-1` of one fixed, dense, writable
  buffer of shape `[P_max, vocab_size]`. The step's request count `P` is at most `P_max`:
  core sets `total_num_logits = num_reqs` when no draft token is scheduled and the model samples
  one token per step (`model_runner.py:1612-1618`), speculative decoding is refused, and tensor
  parallelism 1 shards no sampling. Each request row schedules at least one token. The plugin refuses a
  non-empty `masked_token_ids` (Engine settings), so no path needs its values; the buffer is
  dense and writable so that any in-place logits operation by core, such as its masked fill
  (`model_runner.py:1864-1865`), stays well formed.
- **Lifetime and accounting.** The ring, the forward-return buffer and the logits buffer are
  allocated once, in `prepare_execution_memory`, with transaction graphs on or off, so every
  profiled budget counts them and their addresses are fixed before any capture. The model state's
  `shutdown` hook releases them. The `transaction-graph` design's cells write the ring and never
  allocate or release it.

Core's runner masks `num_sampled` in place (`vllm/v1/worker/gpu/model_runner.py:2445-2452`) and
copies the sampler's outputs on a separate copy stream (`vllm/v1/worker/gpu/async_utils.py:153-165`),
so a buffer that the next step's forward writes would race an earlier step's copy; the ring keeps each step's outputs until core has processed
them. The ring is the model's only per-step output path: the host collects no step's status, and
`postprocess_state` waits for no device event.

### Failure

A row failure is final for its stream. There are two marks, one per channel:
- **On the device.** The failure mark is book slot 5 of the page,
  `decode.layers.0.replay.book.pending_echo` (`advance.BOOK_FAILURE_MARK`, `int32`, initializer
  zeros), which holds the failing row's status bits, 0 meaning none. The transaction reads it for each live row
  through `where(is_fresh, 0, gathered)`, so a fresh row on a recycled page never reads an earlier
  owner's mark; a row whose mark is nonzero gets a nonzero status. A row with a nonzero status
  commits no state and emits no token, writes the mark into its page and never into block 0, so
  every later row of the stream, one launched before the host learns of the failure included,
  fails on the device (PSTATE-FAIL-005).
- **On the host.** When the model state fails a row at planning, it sets the request's
  planning-failed flag in the request's record, reports the request once through
  `take_failed_requests`, and fails at planning every later row of that request it plans before
  core ends the stream, reporting none of them again. `remove_request` clears the flag with the
  record. A host-known failure needs no device mark.

Either way core ends the stream with `GenerationError` code `model_failure`.

The fresh-page initializer zeroes the failure mark and the finalized counter
`frontend_counters[:, CTR_FINALIZED]` with the rest of the page (State-slot access, Fresh page).
A page is initialized only for a fresh row, the first row of a new request, so a failed page is
never reinitialized while its stream continues. A row of a stream whose final tail has committed
finds the finalized counter set, gets a nonzero status and fails on the device, and core ends the
stream with `model_failure`; core sends no input after the close, so only a direct engine client
reaches this case, which a `gpu` test sends.

### Sequence rule

The model keeps each stream's position on the device, in the page: the count of applied inputs,
`frontend_counters[:, CTR_EXPECTED_CHUNK_SEQUENCE]` (`int64`, one row per slot;
`nemotron_asr/advance.py:225`). The fresh-page initializer zeroes it (State-slot access, Fresh
page), so a new stream on a reused slot counts from 0. Each row that commits advances the count by
one (`advance.py:1381`). The row's frontend reads it: every row, a stream's first included,
takes the geometry's `P`-frame pre-encode prefix and drops two pre-encode outputs, and its frontend
target is `(count + 1) × C` for cadence `C` (Frontend geometry).

For a stream whose earlier rows all committed, the count equals the number of inputs the stream
applied, so the host's freshness (a row at `num_computed_tokens` 0) and the device's (a count of
0) agree. They can differ only after a failure: when a stream's first row fails, its count stays
0 while a later input already delivered arrives at `num_computed_tokens` 1. The failure mark
decides that row first: the transaction reads the mark before the count authorizes any work, so
the row fails and its count never counts as fresh. A `gpu` test fails a stream's first row with a
second input already delivered and checks that the second row fails on the device and commits
nothing. Because core delivers a stream's inputs in
order, one per step (PSTATE-INPUT-007), no producer stamps a sequence. Producers write 0 in the
header's reserved slot, and the envelope version is 3. For the transition the model state also
accepts version 2, whose header has the same layout, and fails a row of any other version at
planning (`nemotron_asr/plan.py:524-528`; Future roadmap, item 18). An `int64` count at 80 ms per unit lasts
about 2.3 × 10^10 years, so a stream has no length limit.

### Frontend geometry

The frontend and the encoder input follow the stream geometry of public NeMo's cache-aware
streaming inference pipeline (NeMo `981fd4e`, `nemo/collections/asr/inference`, configured by
`examples/asr/conf/asr_streaming_inference/cache_aware_rnnt.yaml`), run unmodified on CPU in fp32.
`tests/registration/test_frontend_inference_pipeline.py` checks this at every geometry against
goldens captured from that pipeline. Under a torch release and machine the goldens hold a capture
for (torch 2.14.0 and 2.15.0 on arm64), the encoder input is bitwise equal. Under any release, the
`torch.stft` input, every valid length, drop and keep-all flag are equal, and the encoder input is
within an elementwise tolerance measured between those two releases, because CPU `torch.stft` and
`torch.hann_window` differ across torch releases in the last bits.

The identity covers the synthesized featurizer buffers (`featurizer.synthesize_card_featurizer_buffers`):
librosa's slaney filterbank, rounded as `librosa.filters.mel` rounds it, and
`torch.hann_window(400, periodic=False)`. They equal bitwise the buffers NeMo builds from the
configuration (`parts/preprocessing/features.py:310-335`), as the pipeline does
(`streaming/buffering/cache_feature_bufferer.py:96`). An artifact that ships its own
`featurizer.fb` and `featurizer.window`, such as one converted from a `.nemo` file, keeps them:
shipped buffers win over synthesis (`nemotron_asr/nemotron_asr.py`, `load_core_from_dump` and
`load_weights`). Its features are outside this identity.

At lookahead `L` a chunk is `C = 8(L + 1)` mel frames of `160C` samples:

- **Commit.** Chunk `k` (0-based) commits mel frames `[kC, (k + 1)C)` (`commit_rule`
  `inference-pipeline-chunk-window-v1`). It is featurized over the samples
  `[160kC − 160, 160(k + 1)C)`, zeros before the stream starts, with pre-emphasis restarted at the
  window start; the centered STFT of the window has `C + 2` columns, and columns `1..C` are the
  chunk's frames (`streaming/buffering/cache_feature_bufferer.py:128-148`, `:199-219`). Frames are
  never recomputed: the first frame of a later chunk and the last frame of every chunk see zeros
  where a whole-signal STFT would see samples. The page keeps the hop of samples before the next
  chunk (`frontend.raw_tail`, 160 samples).
- **Encoder input.** Every chunk, a stream's first included, is a `P`-frame prefix followed by the
  chunk's frames, and its encoder output drops two pre-encode outputs
  (`pipelines/cache_aware_rnnt_pipeline.py:440`). The prefix is the last `P` committed frames; a
  prefix column with no committed frame behind it holds `log(2**-24)`, the value NeMo's feature
  buffer is reset to (`cache_feature_bufferer.py:73-94`, `inference/utils/constants.py:21`). `P` is
  9, and 8 at 80 ms, where the pipeline's float arithmetic truncates its buffer from 17 to 16 frames
  (`cache_aware_rnnt_pipeline.py:144-172`, `cache_feature_bufferer.py:87`;
  `manifests.PRE_ENCODE_PREFIX_FRAMES`). The encoder input is `P + C` frames wide: 16, 25, 41, 65 and
  121 at 80, 160, 320, 560 and 1120 ms. A regular chunk yields `L + 1` encoder frames.
- **Final tail.** A final tail of `v < 160C` valid samples is zero-padded to one chunk; its
  pre-emphasised samples at and past the stream's end are zero
  (`parts/preprocessing/features.py:430-434`). It commits `floor(v / 160)` frames (`final_tail_rule` `zero-padded-chunk-keep-all-v1`), its
  encoder length is `output_lengths(P + floor(v / 160)) − 2`, and every frame it yields is decoded
  (`streaming/framing/mono_stream.py:84-95`, `cache_aware_rnnt_pipeline.py:513-518`, `:589`). A
  stream that ends on a chunk boundary sends an empty final tail, which yields no frame; the
  pipeline marks that last full chunk final instead, which changes nothing because its output
  length is already `L + 1`.

## Model-adapter dependencies

The model adapter integrates with vLLM's model-state runner and depends on these internal symbols
beyond the public client surface. This is the complete permitted set, checked when the model class
is imported:

| Module | Names |
| --- | --- |
| `vllm.config.compilation` | `CUDAGraphMode`, `CompilationMode` |
| `vllm.compilation.breakable_cudagraph` | `is_breakable_cudagraph_enabled` |
| `vllm.v1.attention.backend` | `AttentionCGSupport` |
| `vllm.v1.core.sched.output` | `NewRequestData`, `SchedulerOutput` |
| `vllm.v1.kv_cache_interface` | `KVCacheConfig`, `KVCacheLayerConfig`, `MambaSpec` |
| `vllm.model_executor.layers.mamba.abstract` | `MambaBase` |
| `vllm.v1.core.single_type_kv_cache_manager` | `MambaManager`, with the `recomputable` parameter of its `layer_config` |
| `vllm.v1.attention.backends.registry` | `MambaAttentionBackendEnum`, with its member `PERSISTENT_STATE` |
| `vllm.model_executor.models.interfaces` | `SupportsPersistentState` |
| `vllm.v1.worker.gpu.input_batch` | `InputBatch` |
| `vllm.v1.worker.gpu.model_states.interface` | `ModelState`, with its hooks `prepare_execution_memory`, `needs_cudagraph_capture`, `capture_cudagraphs`, `clear_cudagraphs`, `post_warmup` and `shutdown`, its `get_additional_cg_support`, its `take_failed_requests` and, conditionally, its property `state_group_layouts` |
| `vllm.v1.worker.gpu.states` | `RequestState` |
| `vllm.v1.worker.utils` | `AttentionGroup`; conditionally, the attributes `StateGroupLayout.layers` and `StateComponentLayout.tensor` of the layouts the state-group layout accessor returns, read without importing either class |
| `vllm.multimodal` | `MULTIMODAL_REGISTRY` |
| `vllm.v1.attention.backends.utils` | `NULL_BLOCK_ID` |
| `vllm.v1.worker.gpu.sample.output` | `SamplerOutput` |
| `vllm.distributed.parallel_state` | `graph_capture` |
| `vllm.forward_context` | `BatchDescriptor`, `set_forward_context` |
| `vllm.platforms` | `current_platform` (its static graph wrapper class) |
| `vllm.utils.import_utils` | `resolve_obj_by_qualname` |
| `vllm.compilation.cudagraph_pool` | `capture_pool` |
| `vllm.envs` | `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` |
| `vllm.utils.torch_utils` | `direct_register_custom_op` |
| `vllm.model_executor.determinism.batch_invariant` | the batch-invariant matmul used by the batch-invariant mode |

Three groups of names are conditional. The graph-runtime rows (`graph_capture`, `BatchDescriptor`,
`set_forward_context`, `current_platform`, `resolve_obj_by_qualname`, `capture_pool` and
`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS`) are imported when graphed execution is configured; the
batch-invariant row when that mode is; and the transaction-graph names (`state_group_layouts` and
the two layout attributes) are checked at model construction while transaction graphs are on,
where a missing one raises naming it (REG-018). The import-time check covers the rest, the six
hooks of `ModelState`, its `get_additional_cg_support` and `take_failed_requests`, the
`recomputable` parameter and the `PERSISTENT_STATE` member included. A property such as
`state_group_layouts` counts as defined; the check does not require it to be callable. vLLM's model-registration, config
parser, tokenizer and renderer registries, model configuration hooks (`VerifyAndUpdateConfig`,
`MODELS_CONFIG_MAP`), speech-to-text configuration, multimodal processing, `SupportsTranscription`,
logging and Hub file helpers, which out-of-tree models use, are outside this table, as is the public
client surface that the session and `register()` use (`AsyncLLM`, `StreamingInput`, `SamplingParams`,
`RequestOutputKind`; `StreamAdmissionError`, `EngineDeadError` and `EngineGenerateError` from
`vllm.v1.engine.exceptions`; and `EngineFaultedError`, `GenerationError`, `MaxQueuedTokensError`,
`QueueOverflowError`, `RetryableRequestError` and `VLLMValidationError` from `vllm.exceptions`, by which the session reads
how a stream's `generate()` task ended; and `cached_tokenizer_from_config` from `vllm.tokenizers`, by which
the session factory reads the served tokenizer once, SESS-TOK-001; see the HLD's Engine surface constraint). Adding a dependency means
adding it here and to the import-time check.

## Implementation notes

- **Renderer.** In the target engine a tokenizer mode also selects a renderer; `register()`
  registers the standard Hugging Face renderer for `nemotron_asr_streaming`.
- **One geometry source.** `lookahead.served_lookahead(hf_config)` (Server geometry) is the only
  reader of the server's lookahead: the model's warmed and captured geometry, its geometry check on
  each row, the session factory, `buffer_realtime_audio` and `get_generation_prompt` all call it on
  the served configuration, and convert with `lookahead.geometry_index` or
  `lookahead.cadence_label`. No component keeps a served set.
- **Hook routing.** `engine_flags` holds the one predicate of hook-captured graphs, which both the
  engine check (Engine settings) and the model state's `needs_cudagraph_capture` use, and the one
  rule of runner configurations (Runner configurations), which the configuration hook, the model
  state's construction and model construction call; no other module judges a runner mode.
- **Precision.** The supported deployment runs at float32 (`--dtype float32`); the model's
  precision check at load refuses any other dtype. Within it the encoder computes at FP16 by default,
  and its attention and convolution state is stored at FP16; the frontend, the predictor, the joint
  and all other persistent state stay at FP32. `experimental_encoder_compute_dtype` set to `float32`
  returns both to FP32, and `experimental_encoder_state_dtype` set to `float32` returns the stored
  state alone. The FP16 encoder reads that state at FP16 whatever stores it. FP16 storage therefore
  moves a rounding from the read to the write: the compiled encoder's fusion can write unrounded values
  to FP32 storage, and the eager encoder writes only FP16 results. It takes half the bytes and saves a
  cast of the whole cache in each layer. An FP32 encoder's state would lose precision at FP16, so that pair is refused
  (REG-VAL-013). The configuration hook writes the
  resolved values into the served configuration (REG-VAL-012), as it does for the server's geometry,
  so the precision policy, core's page size and every process read the same values, and code that
  builds a model without the hook keeps the FP32 reference. Batch-invariant mode keeps FP32 by default: this
  plugin's records of that mode are at FP32.

## Decisions & Alternatives

| Decision | Chosen | Alternatives Considered | Rationale |
|----------|--------|------------------------|-----------|
| Where a request carries its endpoint policy | `SamplingParams.extra_args["endpoint_policy"]` | A request field core does not carry to the model state (`additional_information`); a plugin-owned side channel | Core's `NewRequestData` carries the sampling parameters to the model state, and `extra_args` is the sampling parameters' generic channel for model-specific options; a field core does not populate cannot reach the model |
| Registry reference of the model class | The package, `vllm_nemotron_asr_streaming:Nemotron3_5AsrStreamingForRNNT`, resolved by a module `__getattr__` | `vllm_nemotron_asr_streaming.model:…` (core's model-info cache is then keyed on that re-exporting file alone, so a changed class setting is read stale from an earlier version's entry); a revision constant in `model.py` (it invalidates the cache only when someone remembers to change it); deleting core's cache entry in `register()` (depends on core's private cache layout) | For a package `__init__.py` core hashes every module of the package, so any change to the plugin's code invalidates the entry with no step to remember. The cache file's name also changes with the reference, so entries written under the earlier reference are never read |
| How the card becomes a served config | A registered config parser selected by `--config-format nemotron_asr_streaming` | `AutoConfig` registration for `nemotron3_5_asr`; `--hf-overrides` alone | Registering the card's `model_type` would claim the offline plugin's configuration; overrides apply after the configuration is built, too late for translation |
| Where launch options are resolved | Post-override validation of the final configuration; the parser reads only the checkpoint | Reading `hf_overrides` inside the parser; a plugin-specific environment variable | Core gives the parser only flat overrides, applies dictionary overrides after it, and also calls it with none when deriving a generation configuration |
| Control tokens in the tokenizer | A registered tokenizer mode that appends them as special tokens, with `blank + 1`, which no row emits, as the tokenizer's EOS | Publishing a modified tokenizer; leaving them unknown | Core detokenizes every token; unknown IDs break detokenization and unspecial IDs leak into text. Core tests each emitted token against the EOS, so the EOS must be a token the model never emits |
| Context ceiling | Translation sets `max_position_embeddings` to 2^24 | Requiring `VLLM_ALLOW_LONG_MAX_MODEL_LEN` | The model has no positional limit; the value only lifts core's derived ceiling, and the operator's `max_model_len` is the effective bound |
| Where model execution memory is prepared | Long-lived working memory in `prepare_execution_memory`; the profile transaction on core's first profiling dummy step (classified in `prepare_inputs`); segment graphs on that step under `--enforce-eager` and in `capture_cudagraphs` under the hook configuration | `initialize_kv_cache` or first serving step: graphs created after core sized the KV cache, so their memory is unbudgeted. Capturing in `prepare_execution_memory`: the hook's contract forbids capture there. Capturing on the profiling step under the hook configuration too: core's estimate would not see those graphs as graph memory, and the profiling and serving captures would differ | Each stage runs where #67583 budgets it. A failed preparation ends worker startup and the engine is restarted: partial preparation is not safely retryable in the worker, and no serving state outlives the failure |
| Served geometry | One per server, fixed at startup: `num_lookahead_tokens` when given, else the card's `default_num_lookahead_tokens`; any of the five implemented lookaheads; `supported_num_lookahead_tokens` refused | A served set with a default (every geometry warmed and captured, multiplying graph memory and startup time); requiring the override (ignores what the checkpoint declares); ignoring `supported_num_lookahead_tokens` silently (an old serve command would start at a geometry its operator did not choose); only the card's four lookaheads (drops the tested 160 ms geometry) | One geometry keeps graph memory and capture time to one set of segment graphs, and matches how a Hugging Face Transformers model fixes its lookahead |
| Default segment arms | Compiled `dense-graphed` encoder and `dense-graphed` decoder, declared at translation; overrides kept | The eager arms by default; the `eager-graphed` encoder (the default before v0.2.0rc2) | The pair measured fastest with equal transcripts (HLD, Key Design Decisions); the eager arms stay selectable as the reference |
| Arms under the hook configuration | Every graphed arm: the `eager-graphed` and compiled `dense-graphed` encoders and the `dense-graphed` decoder (and transaction graphs), each captured through the hook | Refuse the compiled encoder there; capture it on the profiling step | The compiled encoder compiles in `prepare_execution_memory`, before core profiles or captures, so its hook capture stages and captures already compiled frames by the same procedure as `eager-graphed`, with the same memory accounting; the HLD forbids profiling-step capture in the hook configuration. An A40 round under `--enforce-eager` (Future roadmap 4) gave transcripts equal to `eager-graphed` |
| Compiled encoder frames | One singleton frame per geometry, plus one batch-dynamic frame (population axes dynamic from 2 to `max_num_seqs`) when `max_num_seqs` is at least 2, with batch-invariant mode on or off; a further frame fails warm-up and another inventory fails sealing | One static specialization per encoder capture size outside batch-invariant mode; a dynamic frame without the singleton | Two frames bound the number of compilations at any `max_num_seqs`, where one specialization per size compiles once per listed size (the first compiled server of the 2026-11-30 round started in 811.9 s against 55.8 s for `eager-graphed`; how much of that was compilation is unmeasured); batch-invariant mode already compiled this way. Dynamo specializes a size-1 axis, so the singleton needs its own frame. The startup check compares every captured graph with the frame it captures at its size |
| `chunk_bucket_graph_populations` | Retired: a non-empty value refused, naming transaction graphs; an empty value accepted | Keep the binding under `--enforce-eager`; refuse an empty value too | Transaction graphs capture the whole CHUNK transaction through the hook; the binding covered three exact counts at 160 ms, needed `"exact"` and never ran under the hook configuration. An empty value selects nothing, so accepting it costs nothing and keeps configurations written for the old remedy text valid |
| Segment-graph memory under the hook | Core's estimate through the profiling capture, a flat charged margin per call and an aggregate serving-over-profiling check, the same procedure as the transaction-graph cells, or, under the extensible KV cache, core's reading of free memory after the serving capture, logged as measured | A per-graph comparison; a warning only | Core's charge is aggregate and allocator rounding arises per segment over the call; a warning would serve with uncharged memory where core estimated or measured |
| Graphed arms without static graphs | A stand-in wrapper that runs each entry eagerly, keeping the graphed arms' inventory and serving path | Refusing graphed arms off CUDA; resolving the default arms to the eager arms there | The card's default arms are graphed, so a refusal would fail every non-CUDA run of the default configuration, and silently switching arms would leave the graphed staging and checks untested off CUDA; the stand-in keeps one path whose outputs equal the eager arms' |
| Core's runner graphs over the forward | None: the model state reports `AttentionCGSupport.NEVER`, core reduces every graphed mode it can to NONE, and the plugin refuses FULL and a piecewise mode under breakable graphs | Refuse every graphed mode; register the stateful segment operations as splitting ops; breakable graphs with host planning inside break operations; core full graphs with the model running eagerly during core's capture | Refusing would make every serve command without runner options name `-cc.cudagraph_mode none` while core can already reduce the mode itself, as it does for encoder-only model states. Splitting ops split a compiled graph, and the forward is not traceable; the code between its stateful segments is index uploads and a projection. Inside a breakable graph the whole forward would be one break operation, so core would capture nothing of value until planning and staging move out of the forward (Future roadmap 5). Core's full graphs replay without calling the forward, so its host planning would not run. The model's own graphs, captured through the hook, already key on its step shapes |
| Compilation modes | Accept NONE, `DYNAMO_TRACE_ONCE` and `VLLM_COMPILE`, which compile nothing in an undecorated model, and a requested `STOCK_TORCH_COMPILE` that core sets to NONE; refuse `STOCK_TORCH_COMPILE` that would reach the runner | Require compilation off; accept every mode | The model has no `CustomOp` subclass, whose dispatch the compilation mode's `custom_ops` selects, so a compilation mode changes no operator dispatch in the model; `STOCK_TORCH_COMPILE` compiles the whole model with `fullgraph=True`, which a forward with host reads cannot pass |
| Asynchronous scheduling | Accepted with transaction graphs on or off (TXG-CFG-018), with outputs in the output ring, host-to-device staging in a ring of `B + 1` buffers, and failures read on the device (Input-driven streams; Model-state interface, Steps in flight) | Refuse it; a host wait in `postprocess_state` that serializes steps | Under asynchronous scheduling core issues a step before it processes earlier outputs; the output ring, the staging ring and the failure mark keep each step's buffers apart and stop a failed stream's later rows, so the model never waits for the host |
| Core hooks | Required in every configuration; a core without them is refused | Detect them and fall back to profiling-step capture | One core API to test (HLD, Key Design Decisions, Core API) |
| Load-time checks | The state-layer surface in `register()` (the six model-state hooks, `take_failed_requests`, the `recomputable` parameter, `PERSISTENT_STATE` and `SupportsPersistentState`), none of which needs a model class module; every adapter symbol at model import | All checks in `register()`; only the hooks and `recomputable` in `register()`; a check of client calls in `register()` | `register()` and the session factory do not import the model class modules, so loading the plugin stays cheap, and a core that lacks any part of the state layer fails at plugin load, before model configuration; core's speech-to-text serving imports the model class in the API server when it starts, so importing it initializes no device and loads no weights. The target core admits a stream without a client call to check, and the session factory checks its own calls |
| Whether the forward reads positions | `persistent_state_reads_positions = False`, declared | Core's default, True | The forward discards `positions`. Core compacts this model's history either way, because its only KV-cache group is non-recomputable; with True, compaction adds every dropped token to the request's position offset, which core counts against `max_model_len`, so a long session would end with a length cap for no gain |
| Core's synthetic warmup | Declined: `persistent_state_accepts_synthetic_warmup = False` | Core's default, True; recognizing warmup requests in the model state and serving them | Warmup requests schedule two tokens with non-greedy sampling, which the model state refuses, and they run by default on CUDA, where the extensible KV cache defaults on, even under `--enforce-eager`. No contract names a warmup request, so the model state could recognize one only by guessing. The cost is JIT compilation on the first serving steps |
| Chunked prefill | Off: the model does not declare `persistent_state_chunked_prefill`, and core refuses an explicit `--enable-chunked-prefill` (Pete, 2026-12-12) | Declare it with a one-token clause | Core refuses the declaration for an input-driven model (PSTATE-DECL-020), which applies each input whole in one row; no token count grows with a file, so the token budget needs no chunking |
| Stream mode | `persistent_state_stream_mode = "input_driven"` only, with the row bound 141 | The turn mode beside it; two architecture keys, one per mode | One path: completion reports, one row kind and no host wait. Two keys double every acceptance tier; the rollback is the release pair of the last turn-mode plugin and its core (HLD, Constraints) |
| Sequence of a stream's units | The model's input counter in the page, zeroed at admission; envelope version 3 with slot 5 reserved, version 2 accepted for the transition | Producers stamp a sequence that the model checks; remove the header slot | A chunk prompt rendered one at a time cannot know its index, and a failed row ends its stream, so the count of applied inputs is the sequence; keeping the slot leaves `admission_ms_mod` and every header reader in place for 4 bytes per row |
| Row bound | 141 for every geometry, one definition in the manifest | A per-geometry bound | Core reads one class attribute; the bound sizes the sampler output, and a smaller geometry's rows fit within it |
| Output ring | `max_concurrent_batches` device slots of `P_max` rows plus a scratch row, taken once per real step at `prepare_inputs`, the slot index written as device data, one slot layout for every path (Input-driven streams, Output ring) | One output buffer with a host wait per step; a host status path that reserves, stages and collects each step's status; a slot layout per path | Core copies outputs on its own stream while later steps launch, so a shared buffer races; with one slot per step in flight no step's outputs race another's, and the host never waits. One layout makes graphs on and off report identically |
| Row-bound check | The model reports a count above the bound with its failure flag (PSTATE-DECL-023); core's runner derives the invalid-count flag and ends the stream with `row_bound_exceeded` | A model-side clamp; a model-side invalid-count flag | A clamp hides lost labels; core already derives the flag and zeroes the count before any copy, so a model-side flag duplicates core's check |
| Forward return | One fixed, dense `[max_num_batched_tokens, 1]` buffer allocated with the ring; every path returns a slice of it | A view of the step's ring slot; a tensor allocated per step; a return of width `H`, the hidden width | Core gathers the return by token position before the sampler runs, and a step with a multi-token fault row can have more token positions than a slot's `P_max + 1` rows when the budget exceeds `P_max + 1`; a per-step allocation breaks the covered step's no-allocation rule and adds allocator work to every step; core passes the gathered rows only to `compute_sample_logits`, which reads none of them, so a width of `H` (17,927) would spend about 5.5 GB at the README serve command's 77,000 tokens on values nothing reads |
| Sampled logits | `compute_sample_logits` returns rows of one fixed, dense, writable `[P_max, vocab_size]` buffer and computes nothing | The inherited projection through the model's `compute_logits`; returning the gathered hidden states; a buffer allocated per step | The inherited projection reaches `forced_logits_rows`, whose range check reads device values on the host (`nemotron_asr/rnnt.py:552`) and so waits for the device on every step; the gathered hidden states are not logits-shaped; a dense, writable buffer keeps any in-place logits operation by core well formed, as defence in depth, since the plugin refuses `masked_token_ids`; a per-step allocation adds allocator work and an unprofiled peak. The custom sampler ignores logits, so a fixed buffer is enough |
| `max_model_len` | Floor 3, and the README value derived from its own flags (Pete, 2026-12-12) | A large value for whole files and a small one for streams, on separate servers | No token count limits an input-driven stream, so the length does not depend on file duration, and one server serves both |
| State group type | `MambaSpec` with `mamba_type` `PERSISTENT_STATE` | `SHORT_CONV`, the short-convolution type with the same KV-cache shape handling; another Mamba type | Core refuses a group its tokens cannot rebuild unless its spec is a `MambaSpec` of `mamba_type` `PERSISTENT_STATE`. The model builds no attention metadata, so the backend the type selects changes nothing else for it |
| Per-request failure | The sampler's per-row failure flag and the page's failure mark for faults found on the device; a planning-failed flag and `take_failed_requests` for faults known on the host at planning; core ends each failed stream alone with `model_failure` | Raise from `postprocess_state`; retry or roll back the row in the model; a host wait that collects every row's status | A raise ends every stream; a retried row repeats its fault; the failure mark stops a row launched before the host learns of the failure, so no wait is needed |
| Faults a request's inputs cause | Fail the request alone at planning, through the planning-failed set and `take_failed_requests`; raise only for a violation of core's contract with the model state; a fault no list names takes its class by whether a request's input can cause it | Raise for every fault; fail a contract violation per request too; raise for every unlisted fault | A direct engine client can send a multi-token prompt, a unit at another geometry or a malformed file item, and a raise would end every stream on the server for one client's input. A contract violation means core and the model disagree about a request's state, so no outcome confined to that request is safe. Raising for every unlisted fault would end the server for an input the lists missed; the class test needs no list to be complete |
| Observing the release of the profiling KV cache | A `StorageWeakRef` taken at the profiling binding, expired at the serving binding (REG-STATE-019), in an arm under `--num-gpu-blocks-override` with transaction graphs on and an arm under a profiled budget with them off | Device and allocator memory readings after core's teardown; the override arm with transaction graphs off | The only model-state call between core's teardown and the serving KV-cache allocation is `get_additional_cg_support()`, a capability query that is neither a release point nor a measurement point, so the plugin has no measurement point there without a core change; a reading at the serving binding, which follows the allocation, mixes both caches. With transaction graphs on, the override arm also exercises core's state-group layout and the profiling cells, which read the profiling KV cache; the profiled-budget arm runs with them off, so that it isolates the segment graphs' release |
| Rows that schedule more than one token | Fail the row's request alone at planning (REG-STATE-014; the request-shape rule's one-token clause also refuses every input that could schedule one), through the planning-failed set and `take_failed_requests`; the step's other rows run at their own token positions | Sample the row's last token and drop the others; run the row's tokens in order as several stream units, as vLLM's and SGLang's Mamba prefill scan a multi-token row from the request's state | Each token of this model's stream is one unit of audio, and the design keeps per-step work and per-request state constant: one unit per request per step, so a step's cost does not depend on what one client sends. A multi-token row would let one request's work grow within a step. Sampling the last token and dropping the rest discards audio and returns a wrong transcript with no error. Running the tokens as several units costs `k` dependent encoder and decoder passes for a `k`-unit row, which every co-batched row waits for; it needs the intermediate units' labels to pass through the model's own output queue, since core samples one position per row; and the transaction-graph cells and their per-unit checks (TXG-TXN-010, TXG-EXEC-007) would address units, not rows. Plugin-packed input never schedules a multi-token row. A consumer that needs multi-token input uses a design that re-prefills or scans history, such as Mamba prefill or bounded sessions. Running the tokens as several units is Future roadmap 12 |
| State-layer view lifetime | Views held by reference in a cache keyed on the bound `kv_cache` object, dropped at a binding, at an identity mismatch and in `clear_cudagraphs` (State-slot access, View lifetime) | Derive the views on every read; hold weak references to the bound tensors; keep the views as plain attributes replaced at each binding | Deriving on every read needs no hook but costs about 2.7 µs per read, and weak references about 3.8 µs, against about 0.02 µs for the identity comparison (CPU measurements). Plain attributes hold the profiling KV cache until the serving binding, after core has allocated the serving KV cache |
| Envelope-header faults | Each fault in one of REG-STATE-015's two classes, by whether a request's input can cause it (Model-state interface, Error boundary) | Raise for every envelope fault; fail the request for every one | Core lets a direct engine client bypass the processor, so a malformed item reaches planning, and a raise would end every stream on the server. A fault that no request input can cause means core and the model disagree about the step, which no per-request outcome makes safe |
| Request shape | Accept only the input the processor builds, by one rule (`request_shape_fault`): one stream-carrier token with one feature carrying a stream unit's item, from every producer | Accept a bare control token as a forced-EOU or flush request; a separate file prompt | One row kind serves every producer; a forced end of utterance, if needed, is a unit header flag, and the close needs no row |
| Retirement of a finished request | Within `remove_request` | At the next model-state call | Core sends one `add_request` per stream, so no later `add_request` continues a removed request, and an idle engine keeps no record |
| Settings core refuses before the configuration hook | Core's message, which names one setting (Engine settings, Core's checks first); the plugin keeps its own rules for them | Ask core to defer its check to the hook; drop the plugin's rules for those settings | Core's check runs while it builds the engine configuration, before the hook, and its message names the setting to remove, which is the remedy. The plugin's rules still list every failed check when the hook is called directly, and keep the plugin's refusals independent of core's list |
| Encoder capture sizes | Core's default grid pattern truncated at `max_num_seqs`; `"exact"` selectable | Exact counts only; powers of two (`encoder_population_bucketing`); a capture cap | Summed captured rows fall 12.5 times at 512 rows; at most 7 idle rows up to 256 and 15 above, against 255 for powers of two; operators know vLLM's grid. Exact stays as the bitwise control. A cap adds a serving path and leaves cells without storage (HLD roadmap) |
| Pad-row contents | Masked rows (zeros, `valid` 0, `out_lengths` 0, full `mel_lengths`) | Stale rows left from earlier steps; zero `mel_lengths` | Any finite values are correct, since the graph has no value-dependent control flow and the encoder is row-local; fixed values make pad compute independent of history and keep it finite |
| Top size | `max_num_seqs`, appended when off the grid | The first grid size at or above `max_num_seqs` | Core's list contains `max_num_seqs` itself; appending keeps the bank and the profile shape at `max_num_seqs` |
| Padded replay failure | Raise with the domain intact | Discard the domain | On the target core the raise ends the engine, and the deployment's process manager restarts it (Exceptions), so the choice changes nothing there. Keeping the domain intact is forward compatibility: on a core that survived a step's failure, no state of the failed step would make a later step of the same binding fail, which a discarded domain would |
| `generate` task | Not advertised (model-state override) | Advertise for compatibility | The model emits transcript labels, not text generation |
| Multimodal processor cache | Off: `verify_and_update_model_config` sets `mm_processor_cache_gb` to 0 on every accepted configuration and logs one INFO line, naming any nonzero value it replaced (Pete, 2026-12-05) | `--mm-processor-cache-gb 0` in the README's serve command only; an override of core's default alone, keeping an explicit value; refusing a nonzero value; the override in `verify_and_update_config` | The cache's purpose, avoiding repeated processing of a multimodal item, does not apply to streaming audio, and for this plugin no processor or IPC reuse occurs, while the default 4 GiB cost about 4.1 GiB of engine-core memory and full garbage collections of 233 to 339 ms. A README flag leaves every other serve command paying that cost. Core's `EngineArgs` records no source for the size, so the hook cannot tell an explicit 4 from the default; it would have to guess. A refusal would fail every serve command, since core's default is nonzero. `verify_and_update_config` also runs before every consumer, but leaves a `ModelConfig` built alone with the cache on and is further from core's precedent in `ModelConfig.__post_init__` |

## References

- vLLM config parsers: `vllm/transformers_utils/config.py` (`register_config_parser`, the parser
  call and override application), `vllm/transformers_utils/config_parser_base.py`.
- Model configuration hooks: `vllm/model_executor/models/config.py` (`MODELS_CONFIG_MAP`).
- Supported tasks, model-state hooks and `take_failed_requests`:
  `vllm/v1/worker/gpu/model_states/interface.py` (hooks from vllm#67583); graph-pool routing:
  `vllm/compilation/cudagraph_pool.py`.
- The target core's state layer and input-driven mode (`pdtgct/vllm` at `013bfd77ce`): the
  input-driven admission length in `vllm/v1/core/sched/input_driven.py`; the delivery of later
  inputs in `vllm/v1/worker/gpu/model_runner.py`; the stream-mode declaration and its refusals in
  `vllm/model_executor/models/interfaces.py` and `vllm/model_executor/models/registry.py`; the
  core contract in notes `docs/intent/persistent-state/persistent-state-specs-input-driven.md`;
  the state-group layout accessor
  `ModelState.state_group_layouts` in `vllm/v1/worker/gpu/model_states/interface.py`, with
  `StateGroupLayout` and `StateComponentLayout` in `vllm/v1/worker/utils.py`; the profiling KV
  cache's size in `vllm/v1/worker/gpu/cudagraph_utils.py` and the block-count override in
  `vllm/v1/core/kv_cache_planning.py`; `SupportsPersistentState` in
  `vllm/model_executor/models/interfaces.py`; the state-group check
  `verify_persistent_state_groups` in `vllm/v1/core/kv_cache_utils.py`; `MambaSpec` and its
  `initial_values` in `vllm/v1/kv_cache_interface.py`; `StatePageInitializer` in
  `vllm/v1/worker/utils.py`; the synthetic-warmup decision in `vllm/v1/worker/gpu_worker.py`;
  compaction and the failed-request path in `vllm/v1/core/sched/scheduler.py`; the
  persistent-state configuration check `_verify_persistent_state_config` in
  `vllm/config/vllm.py`; the request add and remove order and `take_failed_requests` call in
  `vllm/v1/worker/gpu/model_runner.py`; fixed block offsets and the one growth of the extensible
  KV cache in `vllm/v1/worker/extensible_kv_cache.py` and `vllm/v1/engine/core.py`.
- Plugin loading: `vllm/plugins/__init__.py`.
- Card translation: `nemotron_asr/configuration_nemotron_asr.py`; geometries:
  `nemotron_asr/manifests.py` and `lookahead.py`.

## Future roadmap

Each item names what is deferred, the trigger that reopens it and the shape of the change.

1. **Version gate.** A version check for clean vLLM releases. Trigger: RFC 1's state layer
   ships in a release. Shape: `register()` checks the release version; until then the core check
   is the gate.
2. **Projected capture failure.** Projecting the segment graphs' total from the first captured
   encoder sizes, now a short list, and failing before capturing the rest, to save startup time
   on a `max_num_seqs` that cannot fit. Trigger: A40 measurements that validate a projection
   rule. Shape: a check after the first size's capture.
3. **Hook-configuration fit.** The README's serve command already runs the hook configuration
   (tier 2's serving checks met at every chunk size), and the evidence records its retained
   segment-graph memory, capture time and available KV cache. The harness records the whole-device startup
   peak (`nvidia-smi`, 41.8 to 44.4 GiB of the A40's 45.0 GiB in the plain-default round), not the
   capture's own transient peak, and no record isolates the larger profiling KV cache (more temporary
   state pages) when a graphed mode reduces to NONE. Trigger: a measurement that records them. Shape: the user manual's
   Serving configurations cites it.
4. **Compiled encoder as the default.** Done in v0.2.0rc2: card translation declares
   `dense-graphed` (REG-CARD-008) after an A40 round under the README's serve command showed
   transcripts equal to `eager-graphed` at every chunk size and no higher p95 or p99 latency beyond
   run-to-run variation (`docs/evidence.md`, Default encoder arm on an A40). The earlier 2026-11-30 comparison under
   `--enforce-eager` (`pdtgct/nemotron-omni-port`
   `experiments/2026-11-30-plugin-compiled-encoder-ab-9503e3b878/`) is superseded.
5. **Runner piecewise graphs through breakable CUDA graphs.** Core capturing the dense work
   between the model's stateful operations, with the model's graphs replayed inside core's eager
   breaks. Trigger: a bounded prototype shows a step-time gain over the model's own graphs at a
   configured chunk size, or a maintainer asks for runner-captured graphs. Shape: host planning
   moves into `prepare_inputs` and writes fixed-address buffers; staging writes into persistent
   buffers; the stateful segment operations become operations that end core's capture, run
   eagerly and write their outputs in place; the model keeps reporting `NEVER`, which declines
   full graphs, and PIECEWISE under breakable graphs is accepted once its transcripts equal
   `--enforce-eager`'s at every configured chunk size. Full decode graphs wait for item 6.
6. **Runner full graphs (core's FULL_DECODE_ONLY).** One launch per step. Trigger: the model's
   four-launch transaction-graph chain qualified at a geometry (the `transaction-graph` design).
   Shape: the model state reports `UNIFORM_SINGLE_TOKEN_DECODE` support with a capture-capable
   `prepare_dummy_inputs` and `prepare_attn`; every row is one unit of one kind, so one predicated
   device body per row count covers every step; accepted once transcripts equal
   `--enforce-eager`'s at every configured chunk size.
7. **`STOCK_TORCH_COMPILE`.** Trigger: item 5 leaves a forward that Dynamo can trace whole.
   Shape: accept the mode once the traced forward's transcripts equal `--enforce-eager`'s at every
   configured chunk size.
8. **Transaction graphs, qualified per geometry.** The plugin accepts transaction graphs with
   every scheduling setting and every runner mode the hook configuration accepts (Engine settings;
   TXG-CFG-018), at the server's one geometry. Trigger: a geometry's tier 5 round (HLD, Success
   Metrics). Shape: `docs/evidence.md` records it; a failed comparison becomes a refusal with its
   measured reason (REG-ENG-030).
9. **Overlap under asynchronous scheduling.** The model waits for no step's result on the host
    (Engine settings), so asynchronous scheduling can overlap a step's host planning with earlier
    steps' device work. Trigger: the A40 round's synchronous arm against its asynchronous arm at
    80, 160 and 320 ms, 32 and 64 sessions. Shape: if asynchronous scheduling does not lower final
    latency or time to first transcript on net effect, the round records where the host or the
    device waits, and the README's scheduling default follows the measurement.
10. **Page initial values in core.** The layer's `initialize_pages` writes each fresh page after
    core's `StatePageInitializer` has zeroed it. Every descriptor's initializer is zero or one
    scalar (the blank label), and the layout has no bytes outside its states, so the spec's
    `initial_values`, one scalar per state, can carry the layout's initializers. Trigger: the next
    change to the state layer, or a measurement that shows the second write on a fresh row's first
    step. Shape: the layer builds `initial_values` from the layout's descriptors; `initialize_pages`
    and its call in the forward go; REG-STATE-010 names core's initialization; a test shows equal
    pages.
11. **Memory contributors in core's failures.** The target core reads no list of the options that
    enlarge the model's memory (Execution memory, Memory diagnostics). Trigger: core accepts such
    a list from a model. Shape: the model passes `max_num_seqs`, the two segment arms and
    `encoder_capture_sizes` when graphed execution is configured and
    `transaction_graph_populations` while transaction graphs are on; core names them in a failure
    of profiling, capture or capacity planning.
12. **Multi-unit rows.** A row that schedules `k > 1` tokens fails its request (REG-STATE-014).
    The alternative, not built: run the row's tokens in order as `k` stream units, as vLLM and
    SGLang scan a multi-token prefill row from the request's state and write its final state once.
    Trigger: a client or frontend needs to submit several units in one input, such as a batch
    upload into a live stream or a catch-up after a stall. Shape and costs: `k` dependent encoder
    and decoder passes per step for that row, which every co-batched row waits for, because the
    cache-aware encoder needs chunk `t`'s cache for chunk `t + 1` and the plugin has no
    variable-length kernel; the labels of all `k` units must fit one row's report, so the row bound
    grows to `k` times the per-unit bound; each unit keeps its own header checks and partial-failure semantics inside the row; and the
    transaction graphs address units (TXG-TXN-010, TXG-EXEC-007 per unit) or keep falling back
    with `multi-token` (the `transaction-graph` design, Future roadmap). A multi-unit input is a
    longer input, so the design relaxes the request-shape rule's one-token clause for it.
13. **Distinct items under one client UUID.** Core's encoder cache keys an item by its multimodal
    identifier, which a direct engine client may supply. When a row fails for a prompt-structure
    fault, the model still runs every encoder input whose own item is valid, so a request that shares
    an identifier with identical content still gets its output; two items with different content
    under one client-supplied identifier can still make core report an encoder-cache miss. Trigger:
    core validates client-supplied identifiers against content, or a client is seen reusing them.
    Shape: the model screens a scheduled encoder input whose identifier another live request uses
    with different content.
14. **Embedding masks core's scheduler mishandles.** A direct engine client can send a feature
    whose `is_embed` mask is empty or not one-dimensional, or whose count (the mask's sum) is not a
    non-negative integer: negative, NaN or fractional. Core's scheduler reads the mask before any
    model-state hook runs: it indexes the mask while it plans encoder inputs, and it feeds the
    mask's running count into the encoder-compute budget and `EncoderCacheManager.allocate`. An
    empty or two-dimensional mask raises there, ending the engine step; a negative count inflates
    every request's encoder-cache capacity, and a large negative count stops eviction, so the
    worker's encoder outputs grow without bound; a NaN count makes `allocate` raise an
    `AssertionError` that ends the scheduler. The model's placement rule (REG-STATE-015) refuses
    every mask, but only after core's scheduler has read it, and it cannot undo core's accounting.
    Trigger: core validates a feature's placeholder range when it decodes or admits a request.
    Shape: none in the model; the request is then refused at admission.
15. **Capture sizes bounded by `P_max`.** The encoder capture list ends at `max_num_seqs`, so a
    size above `P_max` (Input-driven streams, Output ring) is captured and never replayed. Trigger:
    core accepts a `max_num_batched_tokens` below `max_num_seqs`. Shape: the list
    ends at `P_max`.
16. **A per-model cache setting in core.** The plugin overrides the multimodal processor cache's
    size unconditionally because core reads no per-model setting for it and records no source for
    the value (REG-ENG-037). Trigger: core gains a per-model default for the size, or records
    whether the operator set it. Shape: the plugin declares its default there, drops the override,
    and an explicit `--mm-processor-cache-gb` takes effect again.
17. **Carrier embeddings shared across streams.** Every producer gives each unit a unique
    `multi_modal_uuids` entry, so rows identical across streams never share carrier embeddings in
    core's encoder cache. How often such rows occur and what sharing would save are unmeasured.
    Trigger: a measurement showing that identical rows across streams are frequent enough for the
    sharing to matter. Shape: producers give each unit a content identifier instead, so identical
    rows share one entry and different rows never do; it needs a measured gain.
18. **Envelope version 2 refused.** The model state accepts envelope versions 2 and 3 while the
    session packer still writes version 2 (Input-driven streams, Sequence rule). Trigger: the
    session packer writes envelope version 3. Shape: the model state refuses version 2, failing
    such a row at planning like any other unsupported version.
19. **Page layout shrink.** Input-driven streams read no label queue and no book slot but
    `last_label`, `prompt`, `geometry` and the failure mark in slot 5, yet the page keeps the
    queue and the seven-field book (Input-driven streams, Page layout). Trigger: Stage 4 of the
    input-driven port, the page-layout change. Shape: the page drops the label queue and the
    unread book slots, the failure mark moves to its own page component, and the page size and
    the published card's pinned value change with it.
