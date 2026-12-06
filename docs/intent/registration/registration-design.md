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
   `MambaAttentionBackendEnum` has the member `PERSISTENT_STATE`; and
   `vllm.model_executor.models.interfaces` defines `SupportsPersistentState`. None of these checks
   imports a model class module. A missing item raises, naming each and stating that the plugin
   needs a vLLM build with RFC 1's state layer and vllm#67583's model-state hooks. The whole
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
   persistent-state settings, such as `persistent_state_chunked_prefill`) under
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
- mints the control tokens after the blank (see the `transcription` design for the table), sets
  `eos_token_id` to the park token `blank + 1` as the only EOS, `vocab_size = blank + 6` and the
  model's logit width to `vocab_size`;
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
  "eager-graphed"` and `decode_dispatch_arm = "dense-graphed"`.

Every component (the session, the packer, the file prompt and the model) takes control-token IDs
from the served configuration, never from constants. The per-unit emission bound
`realtime_max_tokens` (142 for the implemented geometries) has one definition, in the geometry
manifest module, which the model class attribute, the session's `max_tokens` and post-override
validation all use.

Values the translation computes (control-token IDs, `eos_token_id`, vocabulary, logit width,
architecture) win over any same-named card key. Post-override validation refuses a final
configuration in which a computed token or vocabulary value differs from the computed layout,
which catches an override of one. An override of `architectures` selects a different model, whose
own hook runs instead; this plugin does not govern it.

The parser returns the translated dictionary and a `PretrainedConfig` built from it. A generation
configuration derived from it carries only the park token as EOS and no length limit.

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
IDs `blank … blank + 5` are the blank placeholder, park, stream chunk carrier, EOU, file carrier and
continuation, all special in both senses core's detokenizers use: flagged special in the tokenizer
backend (the fast incremental path) and listed in `all_special_ids` (the slow path). The published
card's `<blank>` is flagged special but not listed, so the mode lists it. It sets the token at `blank + 1` as the tokenizer's EOS (`eos_token_id =
blank + 1`), whatever its name. Core takes a request's primary EOS from the tokenizer, and a
persistent-state stream parks only on that EOS (any other stop ends the stream), so this binding is
what lets a stream resume after each unit. Loading fails if any of these conditions does not hold,
if any token lands at an unexpected ID, or if the tokenizer reports any other EOS.

## Server geometry

The model implements five encoder geometries, `80ms`, `160ms`, `320ms`, `560ms` and `1120ms`
(left context 56 frames, right context 0, 1, 3, 6 and 13). The card declares the lookaheads it was
trained for (0, 3, 6 and 13) and a default among them (3). A server serves exactly one geometry,
fixed at startup, as a model loaded in Hugging Face Transformers is fixed by its
`num_lookahead_tokens`; every stream and every whole file runs at it.

The launch options are flat `--hf-overrides` keys, which core applies to the served configuration:
`num_lookahead_tokens` and `experimental_native_burst`.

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
- **Native burst.** On a core that runs native burst (not the target core, whose state layer it is
  refused on; Engine settings), `experimental_native_burst: true` requires the server's lookahead
  to be 1.
- **Transaction graphs.** The geometry rule of the transaction-graph option (80 or 160 ms) is one of
  that option's configuration checks, which validation calls (Post-override validation); this
  design does not restate it.

## Post-override validation

The configuration hook runs twice during startup:
- `verify_and_update_model_config(model_config)` runs at the end of model configuration, after
  core has applied every override. It resolves the server's geometry (above), sets
  `att_context_right`, and checks: a lookahead is present and is one of the five right contexts;
  no `supported_num_lookahead_tokens` is present; native burst's lookahead, on a core that runs
  native burst; the
  control-token layout, `eos_token_id` and `vocab_size` equal the computed values;
  `language_locales`, when given, maps language codes to locales of that language in the locale
  table (a locale's language is the lowercase letters before the first `-` or uppercase letter,
  when there are two or three of them; `auto` has none); and
  `max_model_len ≥ 2 + realtime_max_tokens` (the smallest context in which one stream unit fits once core has compacted the stream's history: the frontier token core keeps, the unit's input token and its emitted tokens; after its EOS check, core length-caps a request whose next non-EOS token brings its token count to `max_model_len`, so the tokens a unit emits before its park token, the EOS, must leave the count below `max_model_len`). It repeats the parser's schema check, and checks generation defaults in two places, because core
reads them in two places. Request EOS and stop tokens come from
`model_config.try_get_generation_config()`, which loads the checkpoint's `generation_config.json`
under both `--generation-config auto` and `vllm` (a directory selects another file): any `eos_token_id` there must be the park token alone, because
core turns any other EOS into a stop token that ends a stream at its first park; the remedy is
`--generation-config <dir>` naming a directory whose generation configuration has no other EOS.
Default sampling limits come from `model_config.get_diff_sampling_param()`, which also merges
`--override-generation-config`: it must contain no `max_tokens`; the remedy is
`--generation-config vllm` and no token-limit override. It logs each language
  that complete-file transcription cannot map (several distinct rows, no locale named for the
  language itself, and no `language_locales` entry). On a configuration it accepts, it then sets
  the multimodal processor cache's size to 0 (Engine settings, Multimodal processor cache).
- `verify_and_update_config(vllm_config)` runs once while the engine configuration is resolved,
  after `verify_and_update_model_config`, and refuses the engine settings below. It also calls the
  transaction-graph component's configuration checks (`transaction_graph_config_errors`; the
  `transaction-graph` design, Configuration checks and Where the checks run) on the engine
  configuration, whose geometry is the one resolved above, and includes every condition they
  return. Those checks own every rule of the option, among them its geometry and its refusal of
  native burst; this design does not duplicate them. Settings that core resolves only later are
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
with transaction graphs on or off: core's per-request barrier for state models schedules no state
request while the output of its previous step is still in flight, so each stream still advances
one step at a time. The worker also stays one step at a time for the model under either setting:
it runs a step's `postprocess_state` before it executes the next step (core's `sample_tokens`
runs it right after `execute_model`, and the engine loop executes no step before that call), and
there the model waits for the step's commit event, which follows every device read of the step's
staged inputs and state, then reads the step's commit status. The model state enforces that
order: its `prepare_inputs` raises while an earlier real step's commit status awaits collection
(Model-state interface, Call order; REG-MS-007). A request that leaves the engine (finish, abort, error; core never
preempts a request whose state cannot be recomputed) reaches the model state through
`remove_request`, which core calls when it applies the next step's finished request IDs, also on
a step with no forward work. The model state retires a file request in that call and a stream
request at its next model-state call (State-slot access, Retirement and turn continuation). By
then the worker has run the previous step's `postprocess_state`, so retirement never races a step
that still reads the request's buffers. Native burst, whose sampler reads ahead of the scheduler, is refused on the state layer until its port there is
specified (Future roadmap 9), so it meets asynchronous scheduling nowhere yet. The plugin
refuses:
- on this core, native burst (`experimental_native_burst`), at model construction and in the
  configuration hook, naming the state layer and the remedy of removing it;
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

Chunked prefill is accepted in every setting (`enable_chunked_prefill` `True`, `False` or unset;
REG-ENG-033), and core turns it on when the setting is unset, because the model declares
`persistent_state_chunked_prefill` (Supported tasks). With chunked prefill on, an unset
`max_num_batched_tokens` keeps the default of core's entry point, device and performance mode
(`EngineArgs`; 2048 for the API server in the balanced performance mode on an A40 or an A100, larger
for the `LLM` class, on larger devices and in the throughput mode, and capped at
`max_num_seqs × max_model_len`); with it
off, core raises an unset budget to at least `max_model_len` and rejects an explicit budget below
`max_model_len`. Core sizes per-token buffers from the budget, among them `inputs_embeds` (the
budget times the carrier width, 17,927 values), so a server that turns chunked prefill off at a
whole-file `max_model_len` pays for that budget in device memory. Core also requires
`max_num_batched_tokens` to be at least `max_num_seqs`, so with chunked prefill on a
`--max-num-seqs` above the default budget needs an explicit `--max-num-batched-tokens`. The plugin neither sets nor changes `enable_chunked_prefill`, `max_num_batched_tokens` or
`max_num_seqs`, and the README's serve command sets neither of the first two (REG-ENG-007,
REG-ENG-033); core resolves both (REG-ENG-034). The user manual states these rules (REG-DOC-007),
and the README links it for the token budget (REG-DOC-008). With chunked prefill on, the
README's serve command runs a different scheduler configuration than with it off, so REG-ENG-035
compares the transcripts and finish reasons of the two.

The model state's construction re-checks these rules against the final engine configuration, where
an unset `cudagraph_mode` or compilation mode is not accepted.

On a core that runs native burst, its own configuration check, run at model construction, applies
the same rule for a setting the build does not define: a parallel size counts as 1 and expert
parallelism as off.

**Core's checks first.** While core builds the engine configuration (`VllmConfig.__post_init__`),
its persistent-state check (`_verify_persistent_state_config`) runs before the configuration hook
(`try_verify_and_update_config`) and raises `ValueError` with the message `<option> is not
supported for this model` for the first setting it finds of: `enable_prefix_caching`; a KV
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
(`vllm/renderers/base.py`, `_process_mm_uuids`). An explicit identifier, such as the one the
plugin's whole-file prompt supplies, stays unchanged, and processor options can still be hashed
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

The model's forward plans each step on the host. It reads device values back, builds each step's
row plan as CPU tensors and branches on them, stages inputs into device tensors it allocates per
step, records a commit event, and replays its own graphs. A runner graph of core's records a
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
    `--enforce-eager`.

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
and whole-file aborts and steps with only finished requests, also runs under asynchronous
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
(64), and `--max-model-len 77000`. It sets no runner flag and no scheduling flag: on the target
core an unset runner flag resolves to `cudagraph_mode` NONE with the hook configuration's
segment-graph entries (REG-ENG-012), and an unset `--async-scheduling` resolves to asynchronous
scheduling. `--enforce-eager` is a reference configuration, which the README names and the user
manual explains how to select. No latency tier is met with asynchronous scheduling, and the README
says so (REG-ENG-007). The command's `--max-model-len 77000` holds a 600 s
file at 320 ms (core's default decode limit; at most 76,918 tokens: 1,875 whole chunks of 5,120
samples, the tail chunk, at most 41 tokens per chunk, and the first and last tokens). Beside it the README links the user manual's Serving configurations section (`docs/manual.md`), which states how
`num_lookahead_tokens` selects one of the other four geometries and how `--max-model-len` scales
with it: by the same bound, `1 + (floor(N / s) + 1) × Q + 1` tokens for `N` samples with
`s = 1280 × (r + 1)` and `Q = 10 × (r + 1) + 1` at lookahead `r`, a 600 s file needs at most
82,513 tokens at lookahead 0 (80 ms), 78,773 at 1 (160 ms), 76,918 at 3, 76,114 at 6 and 75,578
at 13, so 77,000 covers 3, 6 and 13, and an override to 0 or 1 needs a correspondingly larger
`--max-model-len` (at least 82,513 or 78,773 for 600 s files); that, under `--enforce-eager`, encoder graph memory grows faster than linearly with `--max-num-seqs` (core's split limit in the profiling step), while under the serve command retained memory grows about linearly and startup time faster than linearly; the
`--hf-overrides` that select the eager arms and the `--enforce-eager` they need; the override
that selects the compiled encoder (`encoder_execution_arm` `dense-graphed`) under the serve
command, and that it compiles a singleton frame and one batch-dynamic frame at startup; and that a fixed
`--kv-cache-memory-bytes` must leave room for the segment graphs. The transaction-graph section of
the user manual belongs to that component. The README carries the overview, the build definitions, this serve
command and a performance summary; acceptance claims and their figures are in `docs/evidence.md` (REG-DOC-002, REG-DOC-004).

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

Translation declares the default arms, `eager-graphed` and `dense-graphed`, the fastest pair
measured with equal transcripts (HLD, Approach section 5). Core applies `--hf-overrides` after the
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
same size. Batch-invariant mode adds selective decomposition, which keeps eager pointwise
rounding (PORT-PREC-026); outside it Inductor fuses as it does by default, so the frames'
kernels may round differently from the eager transition's, and transcript equality with
`eager-graphed` is a GPU-tier comparison, not a startup check.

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
applies and the stand-in runs the transition eagerly at `s` rows. A transaction-graph chunk cell at count
`K` nests the entry at `K`'s replay size with the masked rows a served replay stages (the
`transaction-graph` design, TXG-CAP-003), so transaction graphs run with either value.
`encoder_population_bucketing` is retired: a configuration that carries it is refused, naming
`encoder_capture_sizes`. `chunk_bucket_graph_populations`, which captured the whole CHUNK
transition at three exact counts at 160 ms, is retired too: a non-empty value is refused, naming
transaction graphs (`transaction_graph_populations`) as its replacement; an empty value selects
nothing and is accepted. Validation never changes `encoder_capture_sizes`, and any value other
than the two strings is refused. Each refusal is a condition of REG-VAL-009, which the
model-configuration hook raises with the others.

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
  model state's `prepare_inputs` classifies each step by the requests it holds at that moment,
  after deciding any pending removal (State-slot access): a step with a row whose request the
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
- **Dummy output.** Core indexes the profiling step's forward output by its logits indices, computes
  logits and runs the sampler on it. The dummy output matches the input embeddings' token count,
  width, dtype and device, and its carrier column holds a valid decision ID (zeros), so dummy sampling
  needs no state; dummy sampling reads no state page.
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
- **Transaction graphs on or off.** Whether transaction graphs are on is decided only by the
  `transaction-graph` design's `transaction_graphs_on` (TXG-CFG-014), which every check, hook and
  dependency gate here calls, so a malformed value such as `{}` is on, and refused, everywhere.
- **Memory diagnostics.** The target core reads no list of the options that enlarge the model's
  execution memory or graphs, so core's own failures of profiling, capture and capacity planning
  name none of them. The model's capture line and capture-failure message (Segment-graph memory)
  name the arms, the geometry, `max_num_seqs` and the remedies (Future roadmap 12).

### Segment-graph capture on the hook

Under the hook configuration the segment graphs follow #67583's capture lifecycle. The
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
  charge is aggregate.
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
| `add_request(req_index, new_req_data)` | Decides a pending removal, records the request (its prompt, slot, admission generation, `NewRequestData` and whether it is shaped as the processor builds it, Request shape, below) and takes a file request's samples (State-slot access; the `transcription` design). |
| `remove_request(req_id)` | Decides a pending removal, then retires a file request at once or records a stream request as the one pending removal, which the model state's next call decides (State-slot access). |
| `initialize_kv_cache(kv_cache_config, block_tables)` | Checks that the one KV-cache group holds exactly the state layer and that core bound its pages, then the resolved runner mode (REG-ENG-017). |
| `prepare_inputs(input_batch, req_states)` | Refuses the step while an earlier real step's commit status awaits collection (Call order, below), then decides a pending removal, classifies the step (Execution memory), fails at planning a real row that schedules more than one token (Error boundary, below), binds the step's rows to their slots and plans the step once. |
| `prepare_attn(...)` | Decides a pending removal, builds no attention metadata and returns `{}`; refuses a capture, a FULL step and a micro-batch (REG-ENG-029). |
| `postprocess_state(...)` | Waits for the step's commit event, collects the step's commit status, applies file queue counts, and records the step's failed requests (Row failure, below). |
| `take_failed_requests()` | Returns the requests `postprocess_state` recorded as failed and clears the record. |

The six graph hooks, `get_additional_cg_support`, `prepare_dummy_inputs` and
`get_supported_generation_tasks` are described under Execution memory, Engine settings and
Supported tasks.

**Row failure.** A step can fail some of its rows and complete the others. A row fails when its
collected commit status resolves to a nonzero value (the `session` design, Row status in the
model), when the model state failed it at planning (the `transaction-graph` design, TXG-FAIL-008,
with transaction graphs on or off; Error boundary, below), and when it is a file row with no
accepted queue count (the `transcription` design, Queue counts). `postprocess_state` records each
such request and raises no error for it. The runner asks once per step, after `postprocess_state`, through
`take_failed_requests`, which returns the recorded request IDs and clears the record; it returns
`None` when none is recorded, and a dummy step records none. The IDs are the worker's request
IDs, which are the IDs core's scheduler holds. Core's scheduler discards those rows' sampled
tokens and finishes each such request alone with finish reason `error`, publishing a terminal
output for a state stream, and ignores an ID it no longer holds. The failed request's record,
file buffer and progress are retired like those of any finished request, from core's
`remove_request` (State-slot access). The channel adds no host synchronization:
`postprocess_state` already waits for the step's commit event before it reads the commit status
(Engine settings). The plugin's unit tests check the return-and-clear contract; the `gpu` test
tier checks that a returned request ends with finish reason `error` while the step's other
requests continue.

**Error boundary.** The model state fails a request alone for every fault that the request's own
prompt or multimodal items can cause, because a direct engine client can send any of them and a
raise would end every stream on the server: a request not shaped as the model's processor builds it
(its prompt, features and items; Request shape, below), a row that schedules more than one token, a
scheduled window that crosses the end of the recorded prompt (State-slot access, Recorded prompt), a
unit at another geometry (the `session` design, Geometry check in the model), and a malformed or
foreign-geometry file item (the `transcription` design). Each such row fails at planning through the
planning-failed set: it stays in the row plan at its scheduled position as a non-CHUNK row that the
transaction rejects (the `transaction-graph` design, Option and configuration), and its request ends
through `take_failed_requests`. A multi-token row's tokens are not classified; the step's other rows
read and write at their own token positions (the `transaction-graph` design, Option and
configuration), so the multi-token row fails its request alone. The model state raises for a
violation of core's contract with the model state, which means that core and the model disagree
about a request's state, so that no outcome confined to one request is safe: a `NewRequestData` that
does not carry exactly one block, a slot outside the bound pages, and an `add_request` that neither
starts nor continues a request, except core's continuation of a file request (State-slot access). It
also raises for the configuration and lifecycle refusals of Engine settings and Execution memory. A
planning fault that no list here names takes its class by the same test: it fails the request when
the request's own prompt or multimodal items can cause it, and raises otherwise (REG-STATE-015).

**Call order.** Core collects every real step before it prepares the next: `sample_tokens` runs
`postprocess_state` right after `execute_model`, under synchronous and asynchronous scheduling
alike, and the engine loop executes no step before that call. The model's commit status slot,
its step staging and transaction graphs' fixed-address buffers rely on that order, so
`prepare_inputs` checks it first: if an earlier real step's commit status awaits collection (its
forward staged a commit or recorded its commit event, and no `postprocess_state` has collected
it), it raises, before it decides a pending removal or reads the batch, naming the step and its
requests and stating that a fresh engine is required (REG-MS-007). The check changes nothing, so
a later `postprocess_state` still collects the earlier step. Calls that are not real steps are
exempt by construction: a dummy step (core's profiling run, its kernel warm-up and the dummy
forwards around the serving capture) stages no commit and is never collected, the captures run
in `capture_cudagraphs` and prepare no step, and a step whose forward raised before it staged left
nothing to collect. The violation is a break of core's contract that would recur on every step,
not a fault of one request, so the model state raises as it does for the other contract
violations (Error boundary): failing the step's requests and serving on would leave a server that
reports healthy and fails every stream at its next step. Core reports the engine dead, and an
engine restart recovers. Before this check, `prepare_inputs` replaced an uncollected plan
silently, and only the commit sink's refusal of a second reservation failed the next forward.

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
| core's continuation of a file request | fail the request | only a direct engine client opens a file prompt as a stream (State-slot access) |
| a feature of the request not placed as the processor places it | fail the request | the request chooses each placeholder range's offset, length and embedding mask (Request shape, below) |
| a non-CHUNK row that a feature overlaps | fail the request | the request's prompt places a feature at a non-carrier token |
| a CHUNK row that no feature, or more than one, overlaps | fail the request | the request's prompt and items disagree on where the units are |
| an overlapping feature whose modality is not audio | fail the request | the request sent another modality |
| an overlapping feature with no kwargs payload or no envelope payload | fail the request | the request's item carries no envelope |
| a feature whose item is not shaped as the processor builds it | fail the request | the request chooses each field's class and each tensor's dtype (Request shape, below) |
| an envelope smaller than its header | fail the request | the request's item is truncated |
| an envelope wider than the carrier row (`hidden_size`) | fail the request | the request's item is oversized |
| a feature without position metadata | raise | core's msgpack decoder refuses a feature without a placeholder range |
| a non-CHUNK row with a scheduled encoder input | raise | core schedules encoder input only for a token that a feature covers |
| a CHUNK row with more than one scheduled encoder input | raise | a one-token window overlaps at most one scheduled input |
| a scheduled encoder input that names a feature other than the overlapping one | raise | core's scheduler and the request's positions disagree |
| an envelope payload that is not host-resident | raise | where the payload lives when the model state reads it is decided by core's multimodal delivery, not by the request |

A row that matches both a fail-the-request fault and a raise fault fails its request: the client
caused it.

The model state screens a step's rows in `prepare_inputs_embeds`, before it runs core's encoder
(`execute_mm_encoder`) and gather (`gather_mm_embeddings`), so core never meets a request's fault: a
row that fails at planning, a request the shape rule refused at its `add_request` and a file whose
item `add_request` could not take included, is left out of the gather. An encoder input is dropped
only when its own item is one the encoder path refuses (its modality, its shape, or an envelope
smaller than its header or wider than the carrier row); every other input runs, a failed row's
included. `add_request` refuses a file's item by the same rule (`encoder_item_fault` in
`nemotron_asr/plan.py`), so a file row whose input is dropped fails too and file and stream rows
cannot disagree about an item. The shape rule includes one placement rule
(`feature_placement_fault`), which envelope resolution applies again at each row. Core's scheduler
encodes an item once and treats its identifier as cached for every request whose feature shares it,
in the same step or a later one, so a row failed for its prompt or its feature's placement must
still run its valid items; an item the encoder path refuses fails every request that carries it.

**Request shape.** The model serves one shape of request, the one its processor builds, and
`request_shape_fault` defines it in one place. The processor builds a stream unit's request from the
session packer's prompt, the stream-carrier token alone, with the unit's feature on it
(SESS-PACK-001), and a complete file's request from the file prompt, the file-carrier token alone,
with the file's feature on it (FILE-PROMPT-001); core folds a stream's later input into the stream
as its frontier token followed by the input, with `num_computed_tokens` 1 and the input's features
moved past the frontier (State-slot access, Recorded prompt). Core's msgpack decoder, its
encoder-input scheduling and its `NewRequestData` keep the prompt tokens and the features' positions
as a direct engine client sends them, so the client chooses them. A fresh request whose first token
is the file carrier is a file, whose prompt must be that token alone, with one feature, on it,
carrying a file's item. Every other request is a stream: a fresh stream's first token must be the
stream carrier, so its first row is a CHUNK, which registers the stream with the session registry;
from its `num_computed_tokens` on, no position may hold the file carrier, every stream-carrier token
must carry exactly one feature, every feature must sit on one, and each must carry a stream unit's
item. Every request, stream or file, holds exactly one token from the `num_computed_tokens` its
`add_request` delivered (core refuses an empty prompt, so the rule refuses more than one): a
fresh request is one token long, and a continuing turn is its compacted prompt, the frontier token
and one new token, at `num_computed_tokens` 1. With chunked prefill on, core may schedule a prefix
of a longer input as a row of its own; the length clause makes the verdict recorded at
`add_request` fail whichever chunk core schedules first, so every split of a longer input ends as
the unsplit input does (Supported tasks; REG-STATE-015, REG-STATE-023). The rule refuses no other token of a continuing turn:
its one new token may be a control token, which the transaction's protocol checks judge, and a
direct engine client's EOU token there is a forced-EOU candidate (the `transaction-graph` design,
Forced-EOU candidates). The model state checks
the rule at each `add_request`, a continuing turn's compacted prompt included, records the verdict
with the request, and fails its rows at planning: the window checks judge each row first, and a
row of a request with a recorded verdict then fails before envelope resolution, so no envelope
fault of that row raises (REG-STATE-015). Without the rule, a fresh row whose token is not the stream carrier (a label, park,
EOU or continuation token, alone or before a unit) never registered its stream, so the session
registry raised at binding for the whole step; and a stream carrier without its feature, a feature
on another token, the file carrier in a stream or a longer file prompt ran as a request the
processor never builds. A feature's placement and its item complete the rule.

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
transaction as a request the processor never builds. A file's feature must also sit on its carrier
token. A placement is the request's, not its item's, so its request's encoder inputs still run for
any request that shares their identifiers.

The decoder also rebuilds each field of an item from the factory name the sender gives and each
tensor with the dtype it was sent with, so a direct engine client chooses both. Core's encoder path
batches consecutive items with the same fields and field classes and stacks same-shape tensors into
the first one's dtype, and `embed_multimodal` counts a file item's rows by its headers and reads a
stream batch envelope by envelope. The encoder path therefore takes only an item shaped as the
model's processor builds it (FILE-PROMPT-003; a stream unit's row, the `session` design's
SESS-PACK-001): an audio item whose fields are exactly `audio`, or exactly `samples` and
`file_header`; each a batched field holding a dense one-dimensional tensor; `audio` and `samples`
`float32` and `file_header` three `int64` values; a file's fields kept on the host. Any other item
fails its request (REG-STATE-015). Core's audio parser keeps the rank of an array that a request
lists (`{"audio": [array]}`), so the processor refuses audio that is not one-dimensional at input
processing (REG-STATE-021) and builds no item that the rule refuses. Another field class makes
`embed_multimodal` read a header's values or an envelope's samples as items, so it or core's output
check raises. Another dtype makes core's stacking raise (an integer tensor stacked first), round a
neighbour's envelope (a `float16` envelope stacked first, which also fails that neighbour), or
break the header conversion (a complex envelope). A file field not kept on the host lets core's
batching copy every file of its batch to the device. The rule reads only an item's metadata, never
its values, so an envelope payload that is not host-resident remains core's contract fault.

**Exceptions.** Core ends the engine when a model-state method or the forward raises, so every
raise is worker-fatal and no later step of the worker runs. `postprocess_state` records a step's
failed requests only after the step's collection completes; if it raises, it first drops the
step's plan and records no failed request for that step, so `take_failed_requests` never returns
a partial set. Execution preparation and capture discard their partial state before they raise
(Execution memory; Segment-graph memory, Capture failure).

## State-slot access

The model's state is one page per request in one KV-cache group. The state layer
(`NemotronStateLayer`, a `MambaBase` layer registered under its prefix in the static forward
context) declares a `MambaSpec` whose states are the state layout's descriptors in manifest order,
with `state_alignment` 1 (the manifest publishes its padding explicitly), `block_size` equal to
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
  bound below the captured page count (REG-STATE-003, TXG-EXEC-010). For a layout that is not
  block-compact the extensible KV cache's growth rebinds nothing, so the bound views keep the
  reservation's page count, and core's scheduler, which assigns only block IDs below the final
  count, is then the only bound. That reliance is an assumption on core's contract with a narrow
  reach: the persistent-state backend declares no supported layouts, so core takes its default
  layout preference, whose first entry, LBNHC, is block-compact; only `VLLM_KV_CACHE_LAYOUT` set
  to LHBNC or BHLNC selects a layout that the growth leaves at the reservation's page count. The
  model state holds the runner's live `kv_cache_config`, whose `num_blocks` the growth updates in
  place.
  The model state pairs the slot with an admission generation from its own counter, new for every
  `add_request` that does not continue its request (`SlotHandle`). The
  `transcription` design records a file's host buffer with that pair.
- **Fresh page.** A row is fresh when its `num_computed_tokens` is 0; core delivers that count
  exactly on the request's first step, the step on which its page is new. Core initializes a new
  page before the step's forward (`StatePageInitializer`, writing each state's entry of the spec's
  `initial_values`, zeros because the layer sets none). The model's forward then initializes each
  fresh row's page through the layer's `initialize_pages` before its transaction: it zeroes every
  byte and writes each descriptor's non-zero initializer (the label book's blank label). Both
  writes run on the current stream before any read of the page, whether or not the row later
  fails at planning or the transaction rejects it, an all-failed step included: the body finds a
  per-row rejection only on the device, and a fresh page must never expose an earlier request's
  state. A rejected row's pages are then preserved as initialized (the `transaction-graph` design,
  Fresh rows). The layout has no bytes outside
  its states, so core's zeroing and the layer's agree on every byte except the blank labels
  (Future roadmap 11).
- **Retirement and turn continuation.** For each input after a stream's first, core calls
  `remove_request` and then `add_request` for the same request, with the compacted prompt and
  `num_computed_tokens` 1 (Recorded prompt, below). For a finished request it calls `remove_request`
  alone, also on a step with no forward work, and before it adds any request it calls
  `remove_request` for that request's ID. A file request (File requests, below) is one request that
  core never continues as the plugin sends it, so `remove_request` retires it within the call,
  dropping its record, admission generation, file buffer, progress and failed-file mark; an idle
  engine keeps none of them. It keeps only the request's ID and slot, until its next model-state
  call: a direct engine client can open a file prompt as a stream, which parks at the file's end,
  and core then folds the client's next input into it with `remove_request` followed at once by
  `add_request` on the same slot, `num_computed_tokens` 1. That `add_request` records the request
  with a new admission generation and fails it at planning (Request shape). A stream request's
  `remove_request` may precede its next turn, so the model state holds that request as its one
  pending removal and decides the removal at its next model-state call: the next call of
  `add_request`, `remove_request`, `prepare_attn` or `prepare_inputs`. An `add_request` of the same
  request, with `num_computed_tokens` above 0 and the same slot, continues the request: it keeps the
  request's admission generation and replaces its recorded prompt and `NewRequestData`. Every other
  such call retires the pending request first, dropping its record and admission generation. A
  finished stream's record therefore stays until the next model-state call; it holds no host buffer,
  and core has already freed its page. A `remove_request` for an ID the model state does not hold
  only decides an earlier pending removal. An `add_request` for a live request (one held with no
  removal since its latest `add_request`) raises, naming the request, whatever its
  `num_computed_tokens`, 0 included; so does an `add_request` with `num_computed_tokens` above 0
  that continues no request, other than core's continuation of the file request retired by the call
  before it.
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
- **Commit check.** Before committing a step's state, the model checks that the commit's row order
  and slots equal the step's bindings, and writes no state if they differ. The check compares no
  admission generation, because steps are serial for the model: core calls `add_request` and
  `remove_request` only at the start of a step, and the worker runs a step's `postprocess_state`
  before it starts the next (Engine settings), so no request is retired or admitted between a
  step's planning and its commit, and the rows a step commits are the incarnations it planned.
  Admission generations guard the host records that outlive a step: a file's buffer and queue
  count (the `transcription` design) and the model's session registry, which resolves a status
  report whose admission generation is not its request's current one as a failure, accepting no
  queue count and publishing no progress from it.
- **Projection.** The model's projection of the views into named state tensors
  (`project_nemotron_state_pools`) takes the views and the model's `StateLayout` and reads nothing
  else.
- **Recorded prompt.** Core sends no token IDs for scheduled cached requests unless pipeline
  parallelism is on, which the plugin refuses. The model state therefore records each request's
  prompt (`prefill_token_ids`) at its latest `add_request` and reads a row's scheduled token from
  that record at the row's `num_computed_tokens`. A stream's first input arrives with its prompt
  from position zero. Every KV-cache group of this model is non-recomputable, so core compacts a
  stream's history: when it folds a later input into the stream, it drops the earlier tokens and
  the last sampled token (the park), keeps one frontier token followed by the new input as the
  prompt, and sets `num_computed_tokens` to 1. The recorded prompt is then that compacted prompt,
  and the row reads the new input from position 1. A position past the recorded prompt holds a
  token the sampler produced on the device; the host does not read it (that would synchronize
  with the device), and no sampled token is a CHUNK carrier, so the row is planned as a non-CHUNK
  row. A scheduled window that crosses the end of the recorded prompt fails the row at planning
  (Model-state interface, Error boundary). The record is dropped when the request is retired.
  For a file request this classifies only the scheduled token's origin: the file step rule (`transcription`, FILE-ROW-002) decides whether
  the row executes as CHUNK, before transaction classification.
- **File requests.** When `add_request` delivers a request whose scheduled token is the file
  carrier, the request is a *file request*, and the model state takes the file's samples and
  header from the `NewRequestData` and host data only (the `transcription` design, Request-owned
  host buffer). Every other request is a *stream request*.

### Endpoint policy

A request carries an endpoint policy in its sampling parameters: `extra_args["endpoint_policy"]`, a
mapping with `mode` (`"disabled"` or `"greedy_blank"`), `threshold_frames` and `residue_frames`
(non-negative integers at most the `int64` maximum, which the row plan's columns hold). Core passes
a request's sampling parameters to the model state with the request
(`NewRequestData.sampling_params`), so the model reads the policy when core delivers the request
and again at each stream turn core delivers as a new request. A request without the key runs with
endpointing disabled. A malformed policy (an unknown mode, or a count outside that range) is the
request's own fault: it fails that request alone (REG-STATE-015). The plugin's own paths set no
policy (the session factory, `buffer_realtime_audio` and the file prompt; SESS-EP-001), so only a
direct engine client sets one.

## Supported tasks

The model class declares `supports_realtime`, `SupportsTranscription` with
`supports_transcription_only = False`, and `SupportsPersistentState` with four settings that
core reads from the class:
- **`persistent_state_reads_positions = False`.** The forward discards `positions` and reads every
  other value in the token-index space of the request's recorded prompt. Core compacts this
  model's history whatever the setting, because its only KV-cache group is non-recomputable; with
  the setting false, compaction adds no position offset. True would add every dropped token to the
  request's position offset, which core counts against `max_model_len`, so a long session would
  end with a length cap for no gain.
- **`persistent_state_accepts_synthetic_warmup = False`.** The model state cannot serve core's
  warmup requests (Engine settings, Synthetic warmup).
- **`persistent_state_resumable_stops = frozenset({"eos"})`.** The park token is the tokenizer's
  only EOS and ends every unit, so a stream resumes only at a stop-free EOS. A unit that reaches
  its `max_tokens` without parking has broken the model's per-unit emission bound
  (`realtime_max_tokens`), and ends the stream; making that stop resumable would fold the next
  input into a stream whose last unit never parked.
- **`persistent_state_chunked_prefill = True`** (REG-TASK-006). Core's contract for the setting is that the
  forward gives the output and page contents of an unsplit input for any split of it into prefill
  chunks, one-token chunks included. Every input the plugin sends holds one token to prefill: a
  stream unit's prompt, the stream carrier alone (SESS-PACK-001); a file prompt, the file carrier
  alone (the `transcription` design, File prompt); and a continuing turn, which core installs as the
  stream's frontier token followed by the turn's one new token, with `num_computed_tokens` 1 (State-slot
  access, Recorded prompt). Core does not merge queued inputs: the realtime route sends one input
  per packed unit, and the scheduler folds one queued input into a stopped stream at a time. A
  one-token input has one split, the unsplit input, so the contract holds with no change to the
  forward. A direct engine client chooses its prompt tokens, so it can send a longer input. Under
  chunked prefill core may then schedule a prefix of that input as a row of its own, and a valid
  first row would commit state, after which whether the request fails or succeeds depends on the
  split, and so on the step's token budget and load. The request-shape rule therefore refuses every request that holds more
  than one token from its `num_computed_tokens` on (Request shape), and the model state fails the
  request at planning on whichever chunk core schedules first (REG-STATE-015, REG-STATE-023). Without the
  setting, core turns chunked prefill off for this model and raises an unset token budget to at
  least `max_model_len`, which the user manual sets to 77,000 tokens for a whole-file server at the
  checkpoint's default lookahead (the user manual, Serving configurations).

Core would also infer `generate` from the presence of `compute_logits`, so the model's model
state overrides `get_supported_generation_tasks()` to return exactly
`("transcription", "realtime")`. A frontend requiring `realtime` loads; one that needs
complete-file transcription checks for `transcription`.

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
`RequestOutputKind`, and `StreamAdmissionError` and `EngineDeadError` from
`vllm.v1.engine.exceptions`; see the HLD's Engine surface constraint). Adding a dependency means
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
  precision check at load refuses any other dtype.

## Decisions & Alternatives

| Decision | Chosen | Alternatives Considered | Rationale |
|----------|--------|------------------------|-----------|
| Where a request carries its endpoint policy | `SamplingParams.extra_args["endpoint_policy"]` | A request field core does not carry to the model state (`additional_information`); a plugin-owned side channel | Core's `NewRequestData` carries the sampling parameters to the model state, and `extra_args` is the sampling parameters' generic channel for model-specific options; a field core does not populate cannot reach the model |
| Registry reference of the model class | The package, `vllm_nemotron_asr_streaming:Nemotron3_5AsrStreamingForRNNT`, resolved by a module `__getattr__` | `vllm_nemotron_asr_streaming.model:…` (core's model-info cache is then keyed on that re-exporting file alone, so a changed class setting is read stale from an earlier version's entry); a revision constant in `model.py` (it invalidates the cache only when someone remembers to change it); deleting core's cache entry in `register()` (depends on core's private cache layout) | For a package `__init__.py` core hashes every module of the package, so any change to the plugin's code invalidates the entry with no step to remember. The cache file's name also changes with the reference, so entries written under the earlier reference are never read |
| How the card becomes a served config | A registered config parser selected by `--config-format nemotron_asr_streaming` | `AutoConfig` registration for `nemotron3_5_asr`; `--hf-overrides` alone | Registering the card's `model_type` would claim the offline plugin's configuration; overrides apply after the configuration is built, too late for translation |
| Where launch options are resolved | Post-override validation of the final configuration; the parser reads only the checkpoint | Reading `hf_overrides` inside the parser; a plugin-specific environment variable | Core gives the parser only flat overrides, applies dictionary overrides after it, and also calls it with none when deriving a generation configuration |
| Control tokens in the tokenizer | A registered tokenizer mode that appends them as special tokens, with park as the tokenizer's EOS | Publishing a modified tokenizer; leaving them unknown | Core detokenizes every token; unknown IDs break detokenization and unmarked ones appear in text; the card must stay usable unmodified |
| Context ceiling | Translation sets `max_position_embeddings` to 2^24 | Requiring `VLLM_ALLOW_LONG_MAX_MODEL_LEN` | The model has no positional limit; long files need a context far above the card's 32,768 |
| Where model execution memory is prepared | Long-lived working memory in `prepare_execution_memory`; the profile transaction on core's first profiling dummy step (classified in `prepare_inputs`); segment graphs on that step under `--enforce-eager` and in `capture_cudagraphs` under the hook configuration | `initialize_kv_cache` or first serving step: graphs created after core sized the KV cache, so their memory is unbudgeted. Capturing in `prepare_execution_memory`: the hook's contract forbids capture there. Capturing on the profiling step under the hook configuration too: core's estimate would not see those graphs as graph memory, and the profiling and serving captures would differ | Each stage runs where #67583 budgets it. A failed preparation ends worker startup and the engine is restarted: partial preparation is not safely retryable in the worker, and no serving state outlives the failure |
| Served geometry | One per server, fixed at startup: `num_lookahead_tokens` when given, else the card's `default_num_lookahead_tokens`; any of the five implemented lookaheads; `supported_num_lookahead_tokens` refused | A served set with a default (every geometry warmed and captured, multiplying graph memory and startup time); requiring the override (ignores what the checkpoint declares); ignoring `supported_num_lookahead_tokens` silently (an old serve command would start at a geometry its operator did not choose); only the card's four lookaheads (drops the tested 160 ms geometry) | One geometry keeps graph memory and capture time to one set of segment graphs, and matches how a Hugging Face Transformers model fixes its lookahead |
| Default segment arms | `eager-graphed` encoder and `dense-graphed` decoder, declared at translation; overrides kept | The eager arms by default; the compiled `dense-graphed` encoder | The pair measured fastest with equal transcripts (HLD, Key Design Decisions); the eager arms stay selectable as the reference |
| Arms under the hook configuration | Every graphed arm: the `eager-graphed` and compiled `dense-graphed` encoders and the `dense-graphed` decoder (and transaction graphs), each captured through the hook | Refuse the compiled encoder there; capture it on the profiling step | The compiled encoder compiles in `prepare_execution_memory`, before core profiles or captures, so its hook capture stages and captures already compiled frames by the same procedure as `eager-graphed`, with the same memory accounting; the HLD forbids profiling-step capture in the hook configuration. An A40 round under `--enforce-eager` (Future roadmap 4) gave transcripts equal to `eager-graphed` |
| Compiled encoder frames | One singleton frame per geometry, plus one batch-dynamic frame (population axes dynamic from 2 to `max_num_seqs`) when `max_num_seqs` is at least 2, with batch-invariant mode on or off; a further frame fails warm-up and another inventory fails sealing | One static specialization per encoder capture size outside batch-invariant mode; a dynamic frame without the singleton | Two frames bound the number of compilations at any `max_num_seqs`, where one specialization per size compiles once per listed size (the first compiled server of the 2026-11-30 round started in 811.9 s against 55.8 s for `eager-graphed`; how much of that was compilation is unmeasured); batch-invariant mode already compiled this way. Dynamo specializes a size-1 axis, so the singleton needs its own frame. The startup check compares every captured graph with the frame it captures at its size |
| `chunk_bucket_graph_populations` | Retired: a non-empty value refused, naming transaction graphs; an empty value accepted | Keep the binding under `--enforce-eager`; refuse an empty value too | Transaction graphs capture the whole CHUNK transaction through the hook; the binding covered three exact counts at 160 ms, needed `"exact"` and never ran under the hook configuration. An empty value selects nothing, so accepting it costs nothing and keeps configurations written for the old remedy text valid |
| Segment-graph memory under the hook | Core's estimate through the profiling capture, a flat charged margin per call and an aggregate serving-over-profiling check, the same procedure as the transaction-graph cells, or, under the extensible KV cache, core's reading of free memory after the serving capture, logged as measured | A per-graph comparison; a warning only | Core's charge is aggregate and allocator rounding arises per segment over the call; a warning would serve with uncharged memory where core estimated or measured |
| Graphed arms without static graphs | A stand-in wrapper that runs each entry eagerly, keeping the graphed arms' inventory and serving path | Refusing graphed arms off CUDA; resolving the default arms to the eager arms there | The card's default arms are graphed, so a refusal would fail every non-CUDA run of the default configuration, and silently switching arms would leave the graphed staging and checks untested off CUDA; the stand-in keeps one path whose outputs equal the eager arms' |
| Core's runner graphs over the forward | None: the model state reports `AttentionCGSupport.NEVER`, core reduces every graphed mode it can to NONE, and the plugin refuses FULL and a piecewise mode under breakable graphs | Refuse every graphed mode; register the stateful segment operations as splitting ops; breakable graphs with host planning inside break operations; core full graphs with the model running eagerly during core's capture | Refusing would make every serve command without runner options name `-cc.cudagraph_mode none` while core can already reduce the mode itself, as it does for encoder-only model states. Splitting ops split a compiled graph, and the forward is not traceable; the code between its stateful segments is index uploads and a projection. Inside a breakable graph the whole forward would be one break operation, so core would capture nothing of value until planning and staging move out of the forward (Future roadmap 5). Core's full graphs replay without calling the forward, so its host planning would not run. The model's own graphs, captured through the hook, already key on its step shapes |
| Compilation modes | Accept NONE, `DYNAMO_TRACE_ONCE` and `VLLM_COMPILE`, which compile nothing in an undecorated model, and a requested `STOCK_TORCH_COMPILE` that core sets to NONE; refuse `STOCK_TORCH_COMPILE` that would reach the runner | Require compilation off; accept every mode | The model has no `CustomOp` subclass, whose dispatch the compilation mode's `custom_ops` selects, so a compilation mode changes no operator dispatch in the model; `STOCK_TORCH_COMPILE` compiles the whole model with `fullgraph=True`, which a forward with host reads cannot pass |
| Asynchronous scheduling | Accepted with transaction graphs on or off (TXG-CFG-018), with the call order checked in `prepare_inputs` (REG-MS-007) | Refuse it always; refuse it while transaction graphs are on (the earlier restricted startup) | Core's per-request barrier for state models runs each stream one step at a time, which is the property the model needs; the model reads commit status in `postprocess_state`, before the next step executes. Transaction graphs need the same order for their fixed-address buffers, which the worker keeps under asynchronous scheduling and the model state now checks; refusing them there rested on missing evidence, not on a known failure. Under asynchronous scheduling on one A40, their served transcripts equalled `B_hook`'s at 80 and 160 ms with no fallback, and REG-MS-007 never fired (`docs/evidence.md`, The transaction-graph option under the plain serve command); the rest of their qualification there is Future roadmap 8 |
| Core hooks | Required in every configuration; a core without them is refused | Detect them and fall back to profiling-step capture | One core API to test (HLD, Key Design Decisions, Core API) |
| Load-time checks | The state-layer surface in `register()` (the six model-state hooks, `take_failed_requests`, the `recomputable` parameter, `PERSISTENT_STATE` and `SupportsPersistentState`), none of which needs a model class module; every adapter symbol at model import | All checks in `register()`; only the hooks and `recomputable` in `register()`; a check of client calls in `register()` | `register()` and the session factory do not import the model class modules, so loading the plugin stays cheap, and a core that lacks any part of the state layer fails at plugin load, before model configuration; core's speech-to-text serving imports the model class in the API server when it starts, so importing it initializes no device and loads no weights. The target core admits a stream without a client call to check, and the session factory checks its own calls |
| Whether the forward reads positions | `persistent_state_reads_positions = False`, declared | Core's default, True | The forward discards `positions`. Core compacts this model's history either way, because its only KV-cache group is non-recomputable; with True, compaction adds every dropped token to the request's position offset, which core counts against `max_model_len`, so a long session would end with a length cap for no gain |
| Core's synthetic warmup | Declined: `persistent_state_accepts_synthetic_warmup = False` | Core's default, True; recognizing warmup requests in the model state and serving them | Warmup requests schedule two tokens with non-greedy sampling, which the model state refuses, and they run by default on CUDA, where the extensible KV cache defaults on, even under `--enforce-eager`. No contract names a warmup request, so the model state could recognize one only by guessing. The cost is JIT compilation on the first serving steps |
| Chunked prefill | `persistent_state_chunked_prefill = True`, declared, with the request-shape rule's one-token clause; chunked prefill accepted on or off | Core's default, False (chunked prefill off, the token budget raised to at least `max_model_len`); chunked prefill off with a smaller explicit budget; a stream-only server at `--max-model-len 144`; a core rule that exempts one-token inputs from the declaration | Every input the plugin sends holds one token to prefill, and the one-token clause fails a longer input the same way for every split, so the declaration's split contract holds with no change to the forward. Without it a whole-file server's 77,000-token budget sizes core's per-token buffers (`inputs_embeds` alone is 5.14 GiB at FP32, against 0.14 GiB at 2048), and at 320 ms on one A40 at FP32 core `9503e3b878` at a 77,000-token budget reported 13.67 GiB (`--enforce-eager`) and 14.19 GiB (no runner flag) less available KV-cache memory than core `cbf13fed4a` with chunked prefill on and a 2048-token budget (the user manual, Serving configurations). Core refuses an explicit budget below `max_model_len` with chunked prefill off, and a server at `--max-model-len 144`, meant for streams only, stops a file request at 144 tokens, far below the user manual's whole-file bound. A core exemption needs a core change and serves only models whose inputs are one token; the declaration needs none and is the current choice (Future roadmap 18). The one-token clause, checked at `add_request`, fails a direct engine client's multi-token input at planning, which REG-STATE-014 already failed there with chunked prefill off, so no request that succeeded before is refused |
| Resumable stops | `persistent_state_resumable_stops = frozenset({"eos"})`, declared | `{"eos", "max_tokens"}`; `{"max_tokens"}` alone or an empty set | The park token is the only EOS and ends every unit. A resumable `max_tokens` stop would hide a unit that never parked and leave the session waiting for a park; without `"eos"`, every park would end the stream after one unit |
| State group type | `MambaSpec` with `mamba_type` `PERSISTENT_STATE` | `SHORT_CONV`, the short-convolution type with the same KV-cache shape handling; another Mamba type | Core refuses a group its tokens cannot rebuild unless its spec is a `MambaSpec` of `mamba_type` `PERSISTENT_STATE`. The model builds no attention metadata, so the backend the type selects changes nothing else for it |
| Per-request failure | `postprocess_state` records the step's failed rows and `take_failed_requests` returns them, so core finishes each failed request alone with finish reason `error` | Raise from `postprocess_state`; retry or roll back the row in the model | A raise ends the engine, and with it every stream on the server, for one row's failure. A retry or rollback cannot recover a row: a stream row's status is final, and a file row's position has already advanced (the `transcription` design). Core's channel needs no host synchronization beyond the wait `postprocess_state` already makes |
| Faults a request's inputs cause | Fail the request alone at planning, through the planning-failed set and `take_failed_requests`; raise only for a violation of core's contract with the model state; a fault no list names takes its class by whether a request's input can cause it | Raise for every fault; fail a contract violation per request too; raise for every unlisted fault | A direct engine client can send a multi-token prompt, a unit at another geometry or a malformed file item, and a raise would end every stream on the server for one client's input. A contract violation means core and the model disagree about a request's state, so no outcome confined to that request is safe. Raising for every unlisted fault would end the server for an input the lists missed; the class test needs no list to be complete |
| Observing the release of the profiling KV cache | A `StorageWeakRef` taken at the profiling binding, expired at the serving binding (REG-STATE-019), in an arm under `--num-gpu-blocks-override` with transaction graphs on and an arm under a profiled budget with them off | Device and allocator memory readings after core's teardown; the override arm with transaction graphs off | The only model-state call between core's teardown and the serving KV-cache allocation is `get_additional_cg_support()`, a capability query that is neither a release point nor a measurement point, so the plugin has no measurement point there without a core change; a reading at the serving binding, which follows the allocation, mixes both caches. With transaction graphs on, the override arm also exercises core's state-group layout and the profiling cells, which read the profiling KV cache; the profiled-budget arm runs with them off, so that it isolates the segment graphs' release |
| Rows that schedule more than one token | Fail the row's request alone at planning (REG-STATE-014; the request-shape rule's one-token clause also refuses every input that could schedule one), through the planning-failed set and `take_failed_requests`; the step's other rows run at their own token positions | Sample the row's last token and drop the others; run the row's tokens in order as several stream units, as vLLM's and SGLang's Mamba prefill scan a multi-token row from the request's state | Each token of this model's stream is one unit of audio, and the design keeps per-step work and per-request state constant: one unit per request per step, so a step's cost does not depend on what one client sends. A multi-token row would let one request's work grow within a step. Sampling the last token and dropping the rest discards audio and returns a wrong transcript with no error. Running the tokens as several units costs `k` dependent encoder and decoder passes for a `k`-unit row, which every co-batched row waits for; it needs the intermediate units' labels to pass through the model's own output queue, since core samples one position per row; and the transaction-graph cells and their per-unit checks (TXG-TXN-010, TXG-EXEC-007) would address units, not rows. Plugin-packed input never schedules a multi-token row. A consumer that needs multi-token input uses a design that re-prefills or scans history, such as Mamba prefill or bounded sessions. Running the tokens as several units is Future roadmap 14 |
| State-layer view lifetime | Views held by reference in a cache keyed on the bound `kv_cache` object, dropped at a binding, at an identity mismatch and in `clear_cudagraphs` (State-slot access, View lifetime) | Derive the views on every read; hold weak references to the bound tensors; keep the views as plain attributes replaced at each binding | Deriving on every read needs no hook but costs about 2.7 µs per read, and weak references about 3.8 µs, against about 0.02 µs for the identity comparison (CPU measurements). Plain attributes hold the profiling KV cache until the serving binding, after core has allocated the serving KV cache |
| Envelope-header faults | Each fault in one of REG-STATE-015's two classes, by whether a request's input can cause it (Model-state interface, Error boundary) | Raise for every envelope fault; fail the request for every one | Core lets a direct engine client bypass the processor, so a malformed item reaches planning, and a raise would end every stream on the server. A fault that no request input can cause means core and the model disagree about the step, which no per-request outcome makes safe |
| Request shape | Accept only the request the processor builds, by one rule (`request_shape_fault`) checked at each `add_request`: its prompt (one token from `num_computed_tokens` on, a stream's first row a CHUNK, one feature on each stream carrier and none elsewhere, no file carrier in a stream, a file prompt of its carrier alone), its features' placement (one carrier position, no embedding mask, in offset order) and its items (fields, field class, dtype, rank, a file's host placement), the placement and item rules shared by file intake, encoder-input screening and envelope resolution (Model-state interface, Request shape) | Refuse each fault as it is found; check only placements and items; register a stream at a fresh non-CHUNK row and let the transaction judge it; refuse every control token in a stream | Core's decoder lets a client choose the prompt, each placeholder range, each field's class and each tensor's dtype, so a list of found faults leaves every shape not yet found free to end the server; five review rounds each found one more. Core's gather reads the placement as well as the item, and core stacks a batch into its first tensor's dtype before the model's own cast, so a lower-precision envelope rounds or fails its neighbours. A stream registered at a non-CHUNK row would have no admitted geometry or prompt from its first unit. A control token in a continuing turn is a direct client's forced EOU, which the transaction already judges (TXG-COV-012) |
| Retirement of a finished request | A file request within `remove_request`; a stream request at the next model-state call | Every request at the next model-state call; every request within `remove_request` | A file is one request that core never continues, so nothing after its removal reads its buffer, and a deferred retirement would keep the last file's buffer (64,000 bytes per second of audio) on an idle engine. A stream's `remove_request` may precede its next turn's `add_request`, which keeps the admission generation, so retiring it at once would lose the generation a continuing turn needs; the deferred stream record holds no host buffer |
| Settings core refuses before the configuration hook | Core's message, which names one setting (Engine settings, Core's checks first); the plugin keeps its own rules for them | Ask core to defer its check to the hook; drop the plugin's rules for those settings | Core's check runs while it builds the engine configuration, before the hook, and its message names the setting to remove, which is the remedy. The plugin's rules still list every failed check when the hook is called directly, and keep the plugin's refusals independent of core's list |
| Encoder capture sizes | Core's default grid pattern truncated at `max_num_seqs`; `"exact"` selectable | Exact counts only; powers of two (`encoder_population_bucketing`); a capture cap | Summed captured rows fall 12.5 times at 512 rows; at most 7 idle rows up to 256 and 15 above, against 255 for powers of two; operators know vLLM's grid. Exact stays as the bitwise control. A cap adds a serving path and leaves cells without storage (HLD roadmap) |
| Pad-row contents | Masked rows (zeros, `valid` 0, `out_lengths` 0, full `mel_lengths`) | Stale rows left from earlier steps; zero `mel_lengths` | Any finite values are correct, since the graph has no value-dependent control flow and the encoder is row-local; fixed values make pad compute independent of history and keep it finite |
| Top size | `max_num_seqs`, appended when off the grid | The first grid size at or above `max_num_seqs` | Core's list contains `max_num_seqs` itself; appending keeps the bank and the profile shape at `max_num_seqs` |
| Padded replay failure | Raise with the domain intact | Discard the domain, as the bucketed path did | A replay failure is the step's, and a discarded domain fails every later step on the worker (recover, don't latch) |
| `generate` task | Not advertised (model-state override) | Advertise for compatibility | The model emits transcript labels, not text generation |
| Multimodal processor cache | Off: `verify_and_update_model_config` sets `mm_processor_cache_gb` to 0 on every accepted configuration and logs one INFO line, naming any nonzero value it replaced (Pete, 2026-12-05) | `--mm-processor-cache-gb 0` in the README's serve command only; an override of core's default alone, keeping an explicit value; refusing a nonzero value; the override in `verify_and_update_config` | The cache's purpose, avoiding repeated processing of a multimodal item, does not apply to streaming audio, and for this plugin no processor or IPC reuse occurs, while the default 4 GiB cost about 4.1 GiB of engine-core memory and full garbage collections of 233 to 339 ms. A README flag leaves every other serve command paying that cost. Core's `EngineArgs` records no source for the size, so the hook cannot tell an explicit 4 from the default; it would have to guess. A refusal would fail every serve command, since core's default is nonzero. `verify_and_update_config` also runs before every consumer, but leaves a `ModelConfig` built alone with the cache on and is further from core's precedent in `ModelConfig.__post_init__` |

## References

- vLLM config parsers: `vllm/transformers_utils/config.py` (`register_config_parser`, the parser
  call and override application), `vllm/transformers_utils/config_parser_base.py`.
- Model configuration hooks: `vllm/model_executor/models/config.py` (`MODELS_CONFIG_MAP`).
- Supported tasks, model-state hooks and `take_failed_requests`:
  `vllm/v1/worker/gpu/model_states/interface.py` (hooks from vllm#67583); graph-pool routing:
  `vllm/compilation/cudagraph_pool.py`.
- The target core's state layer (`pdtgct/vllm` at `9503e3b878`): the state-group layout accessor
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
4. **Compiled encoder as the default.** The compiled `dense-graphed` encoder is captured through
   core's hook (Segment arms, Compiled encoder frames). It was measured against `eager-graphed`
   on 2026-11-30 (one A40, 320 ms, 64 rows, both under `--enforce-eager --async-scheduling`, two
   servers per arm, with one static specialization per encoder capture size;
   `pdtgct/nemotron-omni-port` `experiments/2026-11-30-plugin-compiled-encoder-ab-9503e3b878/`,
   results `73f05ca`, claim check `bfe7146`): transcripts equal; final latency p50 lower at 32
   sessions, but at 64 sessions within the spread between the two `eager-graphed` servers; final
   p90 lower at both session counts; the first server's startup 811.9 s against 55.8 s, 295 MiB
   more segment-graph memory and 0.43 GiB less KV cache. Pete decided that it becomes the default
   arm after an A40 check. Trigger: an A40 round of the two-frame compile under the README's serve
   command that shows transcripts equal to `eager-graphed`, its startup time and its segment-graph
   memory and KV cache. Shape: card translation declares `dense-graphed` as the default encoder
   arm (REG-CARD-008), and the README, user manual and evidence follow.
5. **Runner piecewise graphs through breakable CUDA graphs.** Core capturing the dense work
   between the model's stateful operations, with the model's graphs replayed inside core's eager
   breaks. Trigger: a bounded prototype shows a step-time gain over the model's own graphs at a
   configured chunk size, or a maintainer asks for runner-captured graphs. Shape: host planning
   moves into `prepare_inputs` and writes fixed-address buffers; staging writes into persistent
   buffers; the stateful segment operations become operations that end core's capture, run
   eagerly and write their outputs in place; the model keeps reporting `NEVER`, which declines
   full graphs, and PIECEWISE under breakable graphs is accepted once its transcripts equal
   `--enforce-eager`'s at every configured chunk size. Full decode graphs wait for item 6.
6. **Runner full graphs (FULL, and FULL_DECODE_ONLY without reduction).** Trigger: core gains a
   model-state hook that extends the full-graph dispatch key or declines a full graph for a step.
   Shape: item 5's host-planning move, plus one predicated device body per row count that holds
   for every chunk/echo split, geometry, file row and endpoint mix, a capture-capable
   `prepare_dummy_inputs`, and the model reporting `UNIFORM_BATCH` support; accepted once
   transcripts equal `--enforce-eager`'s at every configured chunk size.
7. **`STOCK_TORCH_COMPILE`.** Trigger: item 5 leaves a forward that Dynamo can trace whole.
   Shape: accept the mode once the traced forward's transcripts equal `--enforce-eager`'s at every
   configured chunk size.
8. **Transaction graphs under the plain serve command, served.** The plugin accepts transaction
   graphs with every scheduling setting and every runner mode the hook configuration accepts
   (Engine settings; TXG-CFG-018), and the model state enforces the call order they rely on
   (REG-MS-007). On one A40 under the plain serve command, their served transcripts equalled
   `B_hook`'s with no fallback, REG-MS-007 never fired, and the transaction-graph arms of this design's
   REG-ENG-032 and REG-STATE-019 tests passed (their option-off arms keep the explicit NONE modes and
   synchronous scheduling) (`docs/evidence.md`, The transaction-graph option under the plain
   serve command). Trigger: the rest of that qualification, which the `transaction-graph` design's
   Future roadmap names (Served evidence under the plain serve command). Shape:
   `docs/evidence.md` records it; a failed comparison becomes a refusal with its measured reason
   (REG-ENG-030).
9. **Native burst on the state layer, with asynchronous scheduling.** Native burst is refused on
   this core: its history check requires a turn with `num_computed_tokens` 0 whose prompt is its
   whole history, and core delivers each later input compacted, with `num_computed_tokens` 1
   (State-slot access, Recorded prompt). Trigger: a native-burst history rule for compacted
   turns is specified. Shape: the history check reads the compacted prompt; decide whether the
   read-ahead sampler composes with core's per-request barrier; refuse the pair until a GPU tier
   shows equal transcripts.
10. **Overlap under asynchronous scheduling.** The commit sink waits for each step's commit event
    in `postprocess_state`, so asynchronous scheduling overlaps little for this model. Measured
    observation: in same-pod pairs with transaction graphs off on one A40 (2026-11-30, 32
    sessions, one server each), the final latency median under asynchronous scheduling was 16.6
    times (80 ms) and 8.5 times (160 ms) that under synchronous scheduling, and with transaction
    graphs on the asynchronous medians of 2026-12-01, from another pod, were also higher
    (`docs/evidence.md`, The transaction-graph option under the plain serve command; harness
    `experiments/2026-11-30-plugin-capture-sizes-txg-9503e3b878/` and
    `experiments/2026-12-01-plugin-txg-plain-695a7ce/`). The pairs also differed in the explicit
    NONE runner and compilation modes and in a read-only worker extension, so the cause is not
    measured. Hypothesis: core's per-request barrier keeps a state request out of two in-flight
    steps, and the commit wait keeps the worker's steps serialized, so under asynchronous
    scheduling a stream can advance at most every other step. Trigger: a latency A/B that shows the
    wait on the critical path: one pod, interleaved, two servers per arm, synchronous against
    asynchronous scheduling with transaction graphs off and on at 80 and 160 ms and off at 320 ms,
    at 32 and 64 sessions, the runner and compilation modes logged, and per-request engine step
    counts that test the every-other-step hypothesis. Shape: read the commit status one step
    later, from a ring of pinned buffers; the call-order check (REG-MS-007) then admits a step
    while the ring has a free slot.
11. **Page initial values in core.** The layer's `initialize_pages` writes each fresh page after
    core's `StatePageInitializer` has zeroed it. Every descriptor's initializer is zero or one
    scalar (the blank label), and the layout has no bytes outside its states, so the spec's
    `initial_values`, one scalar per state, can carry the layout's initializers. Trigger: the next
    change to the state layer, or a measurement that shows the second write on a fresh row's first
    step. Shape: the layer builds `initial_values` from the layout's descriptors; `initialize_pages`
    and its call in the forward go; REG-STATE-010 names core's initialization; a test shows equal
    pages.
12. **Memory contributors in core's failures.** The target core reads no list of the options that
    enlarge the model's memory (Execution memory, Memory diagnostics). Trigger: core accepts such
    a list from a model. Shape: the model passes `max_num_seqs`, the two segment arms and
    `encoder_capture_sizes` when graphed execution is configured and
    `transaction_graph_populations` while transaction graphs are on; core names them in a failure
    of profiling, capture or capacity planning.
13. **Session factory on the target core.** The session factory is not available on the target
    core (HLD, Approach, section 2). Trigger and shape: the HLD's and the `session` design's Future
    roadmap. Registration's part: `register()` keeps checking no client call, and the
    `StreamAdmissionError` import stays on `vllm.v1.engine.exceptions`.
14. **Multi-unit rows.** A row that schedules `k > 1` tokens fails its request (REG-STATE-014).
    The alternative, not built: run the row's tokens in order as `k` stream units, as vLLM and
    SGLang scan a multi-token prefill row from the request's state and write its final state once.
    Trigger: a client or frontend needs to submit several units in one input, such as a batch
    upload into a live stream or a catch-up after a stall. Shape and costs: `k` dependent encoder
    and decoder passes per step for that row, which every co-batched row waits for, because the
    cache-aware encoder needs chunk `t`'s cache for chunk `t + 1` and the plugin has no
    variable-length kernel; the labels of the intermediate units pass through the model's own
    output queue within its capacity and emission bounds, since core samples one position per row;
    each unit keeps its own header checks and partial-failure semantics inside the row; and the
    transaction graphs address units (TXG-TXN-010, TXG-EXEC-007 per unit) or keep falling back
    with `multi-token` (the `transaction-graph` design, Future roadmap). With
    `persistent_state_chunked_prefill` declared, core may split a `k`-unit input at any token and
    discards the sampled token of every non-final chunk, so the design must give the same labels
    and pages for every split, or the model must withdraw the declaration first. A multi-unit
    input is also a longer input, so the design relaxes the request-shape rule's one-token clause
    for it.
15. **Native-burst configuration checks.** REG-LA-007 (native burst requires lookahead 1),
    REG-ENG-008 (the native-burst check's undefined parallel settings) and the native-burst clauses
    of REG-LA-009 and TXG-QUAL-023 apply only on a core that runs native burst; on the target core
    REG-ENG-019 refuses native burst, so they are deferred and the native-burst code stays in the
    package, unreached. Trigger: native burst is ported to the state layer (item 9). Shape: the
    specs return to the active list with their IDs, REG-ENG-019 narrows to the configurations the
    port does not qualify, and their tests run against the ported path.
16. **Distinct items under one client UUID.** Core's encoder cache keys an item by its multimodal
    identifier, which a direct engine client may supply. When a row fails for a prompt-structure
    fault, the model still runs every encoder input whose own item is valid, so a request that shares
    an identifier with identical content still gets its output; two items with different content
    under one client-supplied identifier can still make core report an encoder-cache miss. Trigger:
    core validates client-supplied identifiers against content, or a client is seen reusing them.
    Shape: the model screens a scheduled encoder input whose identifier another live request uses
    with different content.
17. **Embedding masks core's scheduler mishandles.** A direct engine client can send a feature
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
18. **A core rule for one-token inputs.** The model declares `persistent_state_chunked_prefill`
    because every input it accepts holds one token to prefill, which no split can change. Trigger:
    a second persistent-state model with one-token inputs, or a core maintainer who prefers that
    core derive the property instead of a model declaring it. Shape: core treats a state request
    whose input from `num_computed_tokens` on is one token as split-invariant without the
    declaration; the plugin then drops the declaration and keeps its one-token clause.
19. **Capture sizes bounded by the token budget.** Sizes above `max_num_batched_tokens` are
    captured and never replayed, because no step holds more CHUNK rows than the budget. Trigger: a
    served configuration whose budget is below `max_num_seqs`. Shape: the list ends at the smaller
    of the two, as the `transaction-graph` design's `P_max` does.
20. **A per-model cache setting in core.** The plugin overrides the multimodal processor cache's
    size unconditionally because core reads no per-model setting for it and records no source for
    the value (REG-ENG-037). Trigger: core gains a per-model default for the size, or records
    whether the operator set it. Shape: the plugin declares its default there, drops the override,
    and an explicit `--mm-processor-cache-gb` takes effect again.
21. **Carrier embeddings shared across streams.** With the multimodal processor cache off, core
    names each unit that has no explicit `multi_modal_uuids` entry by a per-request identifier, so
    such rows identical across streams no longer share carrier embeddings in core's encoder cache. How often such rows occur and what sharing saved
    are unmeasured. Trigger: a measurement showing that identical rows across streams are frequent
    enough for the sharing to matter. Shape: the session gives each unit a content identifier
    through `multi_modal_uuids`, or the cache returns for this model; either needs a measured gain.
