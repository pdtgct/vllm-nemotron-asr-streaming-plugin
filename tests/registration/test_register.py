# SPDX-License-Identifier: Apache-2.0
"""``register()``, the entry point and import-time behaviour (REG-001 to REG-013,
REG-019 and REG-020; REG-011 is deferred).

Tests that need an unregistered process or a clean ``sys.modules`` run a fresh
interpreter (``run_fresh``).
"""

from __future__ import annotations

import importlib
import json
import tomllib

import pytest

ARCH = "Nemotron3_5AsrStreamingForRNNT"
OFFLINE = "Nemotron3_5AsrForRNNT"
LAZY = "vllm_nemotron_asr_streaming:Nemotron3_5AsrStreamingForRNNT"
#: The reference earlier versions registered: the re-exporting ``model.py``.
EARLIER = ("vllm_nemotron_asr_streaming.model", ARCH)

#: Registry snapshot used by the fresh-process snippets.
_SNAPSHOT = """
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.transformers_utils import config as tcfg
from vllm.tokenizers.registry import TokenizerRegistry

def snap():
    return dict(
        models={k: repr(v) for k, v in ModelRegistry.models.items()},
        cfg={k: repr(v) for k, v in MODELS_CONFIG_MAP.items()},
        parsers={k: repr(v) for k, v in tcfg._CONFIG_FORMAT_TO_CONFIG_PARSER.items()},
        tokenizers={k: repr(v) for k, v in TokenizerRegistry.tokenizers.items()},
    )
"""


# @spec REG-001
def test_single_general_plugin_entry_point(repo_root):
    project = tomllib.loads((repo_root / "pyproject.toml").read_text())
    assert project["project"]["name"] == "vllm-nemotron-asr-streaming"
    group = project["project"]["entry-points"]["vllm.general_plugins"]
    assert group == {"nemotron_asr_streaming": "vllm_nemotron_asr_streaming:register"}
    module_name, _, attr = group["nemotron_asr_streaming"].partition(":")
    target = getattr(importlib.import_module(module_name), attr)
    assert callable(target)
    assert target.__name__ == "register"


#: The core check of REG-002: each item, the snippet that removes it in a
#: fresh interpreter, and the name the refusal must carry.
_CORE_ITEMS = {
    "prepare_execution_memory": (
        "from vllm.v1.worker.gpu.model_states.interface import ModelState\n"
        "del ModelState.prepare_execution_memory",
        "prepare_execution_memory",
    ),
    "needs_cudagraph_capture": (
        "from vllm.v1.worker.gpu.model_states.interface import ModelState\n"
        "del ModelState.needs_cudagraph_capture",
        "needs_cudagraph_capture",
    ),
    "capture_cudagraphs": (
        "from vllm.v1.worker.gpu.model_states.interface import ModelState\n"
        "del ModelState.capture_cudagraphs",
        "capture_cudagraphs",
    ),
    "clear_cudagraphs": (
        "from vllm.v1.worker.gpu.model_states.interface import ModelState\n"
        "del ModelState.clear_cudagraphs",
        "clear_cudagraphs",
    ),
    "post_warmup": (
        "from vllm.v1.worker.gpu.model_states.interface import ModelState\n"
        "del ModelState.post_warmup",
        "post_warmup",
    ),
    "shutdown": (
        "from vllm.v1.worker.gpu.model_states.interface import ModelState\n"
        "del ModelState.shutdown",
        "shutdown",
    ),
    "take_failed_requests": (
        "from vllm.v1.worker.gpu.model_states.interface import ModelState\n"
        "del ModelState.take_failed_requests",
        "take_failed_requests",
    ),
    "recomputable": (
        "from vllm.v1.core.single_type_kv_cache_manager import MambaManager\n"
        "_lc = MambaManager.layer_config\n"
        "MambaManager.layer_config = classmethod(lambda cls, spec: None)",
        "recomputable",
    ),
    "PERSISTENT_STATE": (
        "import enum\n"
        "import vllm.v1.attention.backends.registry as reg\n"
        "reg.MambaAttentionBackendEnum = enum.Enum(\n"
        "    'MambaAttentionBackendEnum',\n"
        "    {m.name: m.value for m in reg.MambaAttentionBackendEnum\n"
        "     if m.name != 'PERSISTENT_STATE'})",
        "PERSISTENT_STATE",
    ),
    "SupportsPersistentState": (
        "import vllm.model_executor.models.interfaces as itf\n"
        "del itf.SupportsPersistentState",
        "SupportsPersistentState",
    ),
}

_CORE_CHECK = (
    _SNAPSHOT
    + """
import vllm_nemotron_asr_streaming as plugin
__REMOVE__
before = snap()
raised = message = None
try:
    plugin.register()
except Exception as exc:
    raised, message = type(exc).__name__, str(exc)
names = (
    "vllm_nemotron_asr_streaming.model",
    "vllm_nemotron_asr_streaming.nemotron_asr.nemotron_asr",
)
emit(
    raised=raised,
    message=message,
    unchanged=before == snap(),
    after=snap(),
    model_modules=[n for n in names if n in sys.modules],
)
"""
)


def _assert_refused_and_unchanged(out: dict, names: list[str]) -> None:
    assert out["raised"], "register() accepted a build without the state layer"
    message = out["message"]
    for name in names:
        assert name in message, f"{name!r} not named: {message}"
    assert "RFC 1's state layer" in message, message
    assert "vllm#67583's model-state hooks" in message, message
    assert out["model_modules"] == [], "the core check imported a model module"
    assert out["unchanged"]
    after = out["after"]
    assert ARCH not in after["models"]
    assert ARCH not in after["cfg"]
    assert "nemotron_asr_streaming" not in after["parsers"]
    assert "nemotron_asr_streaming" not in after["tokenizers"]


@pytest.mark.engine
@pytest.mark.parametrize("item", list(_CORE_ITEMS))
# @spec REG-002
def test_a_build_without_a_core_item_is_refused_and_changes_no_registry(
    run_fresh, item
):
    """Each item of the core check alone: ``register()`` raises naming it and
    the build it needs, imports neither model class module and changes no
    registry, config parser or tokenizer mode."""
    remove, name = _CORE_ITEMS[item]
    out = run_fresh(_CORE_CHECK.replace("__REMOVE__", remove))
    _assert_refused_and_unchanged(out, [name])


@pytest.mark.engine
# @spec REG-002
def test_every_missing_core_item_is_named_in_one_refusal(run_fresh):
    remove = "\n".join(code for code, _ in _CORE_ITEMS.values())
    out = run_fresh(_CORE_CHECK.replace("__REMOVE__", remove))
    _assert_refused_and_unchanged(out, [name for _, name in _CORE_ITEMS.values()])


@pytest.mark.engine
@pytest.mark.parametrize(
    "missing",
    [["generate"], ["abort"], ["generate", "abort"]],
    ids=["no-generate", "no-abort", "neither"],
)
# @spec REG-002
def test_register_checks_no_client_call(run_fresh, missing):
    """``register()`` checks no ``AsyncLLM`` call: the core check names only
    the model-state hooks, the state layer's members and
    ``SupportsPersistentState``, so an engine client without a call the target
    core has registers all the same (``create_session_factory`` checks the
    client it is given)."""
    code = (
        _SNAPSHOT
        + """
import vllm_nemotron_asr_streaming as plugin
from vllm.v1.engine.async_llm import AsyncLLM
MISSING = json.loads('__MISSING__')
for name in MISSING:
    assert hasattr(AsyncLLM, name), name
    # ``generate`` and ``abort`` are also defined by ``EngineClient``: remove
    # each from every class of the MRO that defines it, or the inherited one
    # stays callable and the check could not be told from a wrong one.
    for klass in AsyncLLM.__mro__:
        if name in vars(klass):
            delattr(klass, name)
    assert not hasattr(AsyncLLM, name), name
raised = None
try:
    plugin.register()
except Exception as exc:
    raised = f"{type(exc).__name__}: {exc}"
emit(raised=raised, after=snap())
""".replace("__MISSING__", json.dumps(missing))
    )
    out = run_fresh(code)
    assert out["raised"] is None, out["raised"]
    assert ARCH in out["after"]["models"]


@pytest.mark.engine
# @spec REG-003
def test_architecture_registered_as_lazy_reference(registered):
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.registry import _LazyRegisteredModel

    entry = ModelRegistry.models[ARCH]
    assert isinstance(entry, _LazyRegisteredModel)
    assert f"{entry.module_name}:{entry.class_name}" == LAZY


@pytest.mark.engine
# @spec REG-003, REG-012
def test_register_and_session_import_leave_model_modules_unimported(run_fresh):
    out = run_fresh(
        """
import vllm_nemotron_asr_streaming as plugin
plugin.register()
import vllm_nemotron_asr_streaming.session
names = (
    "vllm_nemotron_asr_streaming.model",
    "vllm_nemotron_asr_streaming.nemotron_asr.nemotron_asr",
)
emit(imported=[n for n in names if n in sys.modules])
"""
    )
    assert out["imported"] == []


@pytest.mark.engine
# @spec REG-019
def test_the_package_resolves_the_model_class_on_first_access(run_fresh):
    """Importing the package imports neither model class module; reading
    its ``Nemotron3_5AsrStreamingForRNNT`` imports
    ``vllm_nemotron_asr_streaming.model`` and returns that module's class;
    reading any other missing attribute raises ``AttributeError``."""
    out = run_fresh(
        """
import vllm_nemotron_asr_streaming as package
names = (
    "vllm_nemotron_asr_streaming.model",
    "vllm_nemotron_asr_streaming.nemotron_asr.nemotron_asr",
)
on_import = [n for n in names if n in sys.modules]
raised = same = None
try:
    cls = package.Nemotron3_5AsrStreamingForRNNT
except Exception as exc:
    raised = f"{type(exc).__name__}: {exc}"
else:
    model = sys.modules.get("vllm_nemotron_asr_streaming.model")
    same = model is not None and cls is model.Nemotron3_5AsrStreamingForRNNT
try:
    package.NoSuchName
except AttributeError:
    other = "AttributeError"
except Exception as exc:
    other = f"{type(exc).__name__}: {exc}"
else:
    other = None
emit(
    on_import=on_import,
    raised=raised,
    same=same,
    on_access=[n for n in names if n in sys.modules],
    other=other,
)
"""
    )
    assert out["on_import"] == [], "importing the package imported a model module"
    assert out["raised"] is None, out["raised"]
    assert out["same"], "the attribute is not vllm_nemotron_asr_streaming.model's class"
    assert "vllm_nemotron_asr_streaming.model" in out["on_access"]
    assert out["other"] == "AttributeError", (
        f"reading a missing attribute gave {out['other']!r}"
    )


# --------------------------------------------------------------------------
# Core's model-info cache across plugin versions (REG-020)
# --------------------------------------------------------------------------


def _plain(info) -> dict:
    """A ``_ModelInfo`` as its JSON cache entry holds it."""
    import dataclasses

    return json.loads(json.dumps(dataclasses.asdict(info)))


def _installed_info():
    """What core reads of the installed model class when it inspects it."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.registry import _ModelInfo

    return _ModelInfo.from_model_cls(ModelRegistry.models[ARCH].load_model_cls())


def _write_earlier_entry(reference, module_hash: str) -> dict:
    """Write core's model-info cache entry for ``reference`` under
    ``module_hash`` as an earlier version of the plugin left it, and return
    its model information. The entry is the installed class's information
    with two settings an earlier version declared differently: chunked
    prefill undeclared (``False``), and ``max_tokens`` among the resumable
    stops. The second marks the entry, so a configuration built from it is
    told apart from one built from the installed class however the class
    declares chunked prefill."""
    earlier = _plain(_installed_info())
    earlier["persistent_state_chunked_prefill"] = False
    earlier["persistent_state_resumable_stops"] = ["eos", "max_tokens"]
    path = reference._get_cache_dir() / reference._get_cache_filename()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"hash": module_hash, "modelinfo": earlier}))
    # Control: core reads the entry back under that key, so a configuration
    # that does not carry it was not built from it.
    loaded = reference._load_modelinfo_from_cache(module_hash)
    assert loaded is not None and _plain(loaded) == earlier
    return earlier


def _assert_configured_from_the_installed_class(config, earlier: dict) -> None:
    served = _plain(config._model_info)
    assert served != earlier, (
        "core configured the model from an earlier version's model-info cache entry"
    )
    assert served == _plain(_installed_info())
    # REG-TASK-006: the installed class declares chunked prefill, so core
    # supports it for the model.
    assert config.persistent_state_chunked_prefill is True
    assert config.is_chunked_prefill_supported is True


@pytest.mark.engine
# @spec REG-020, REG-003
def test_an_entry_under_the_earlier_reference_does_not_configure_the_model(
    make_model_config, card_dir, fresh_model_info
):
    """Earlier versions registered ``vllm_nemotron_asr_streaming.model``, which
    only re-exports the class, so core keyed its model-info cache entry on
    that file alone: the entry's file name names that reference, and its hash
    is ``model.py``'s, which a later version's change to the class's own
    module leaves equal. Such an entry, written with core's own file name and
    hash for that reference (``_get_cache_filename``, ``_get_module_hash``),
    must not configure the model.

    Fails today for two reasons. The registered reference is still the
    earlier one, so core serves the entry: the configuration carries the
    entry's marked resumable stops (the first assertion; REG-003, REG-020).
    The class also does not yet declare ``persistent_state_chunked_prefill``
    (REG-TASK-006), so once the entry is no longer served, the chunked-prefill
    assertions fail until it does."""
    from vllm.model_executor.models.registry import _LazyRegisteredModel

    reference = _LazyRegisteredModel(*EARLIER)
    module_hash = reference._get_module_hash()
    assert module_hash is not None
    earlier = _write_earlier_entry(reference, module_hash)
    _assert_configured_from_the_installed_class(make_model_config(card_dir), earlier)


@pytest.mark.engine
# @spec REG-020
def test_an_entry_from_an_earlier_package_does_not_configure_the_model(
    make_model_config, card_dir, fresh_model_info, tmp_path
):
    """The upgrade case under the registered reference: an entry whose file
    name is core's for the registered reference and whose hash is core's
    hash (``_get_modelinfo_module_hash``) of the registered module in a copy
    of the package with one submodule, the class's own module, changed: an
    earlier version of the package. It must not configure the model. A copy
    left unchanged hashes as core hashes the installed package, so the copy
    stands for the package.

    Fails today for two reasons. The registered reference is
    ``vllm_nemotron_asr_streaming.model``, whose hash covers ``model.py``
    alone, so the changed submodule leaves the hash equal and core serves the
    entry: the configuration carries the entry's marked resumable stops (the
    first assertion). The class also does not yet declare
    ``persistent_state_chunked_prefill`` (REG-TASK-006), so once the entry is
    no longer served, the chunked-prefill assertions fail until it does."""
    import importlib.util
    import shutil
    from pathlib import Path

    from vllm.model_executor.models import ModelRegistry

    entry = ModelRegistry.models[ARCH]
    root = Path(importlib.util.find_spec("vllm_nemotron_asr_streaming").origin).parent
    registered = Path(importlib.util.find_spec(entry.module_name).origin)
    copy = tmp_path / "earlier" / root.name
    shutil.copytree(root, copy, ignore=shutil.ignore_patterns("__pycache__"))
    in_copy = copy / registered.relative_to(root)
    assert entry._get_modelinfo_module_hash(in_copy) == entry._get_module_hash()
    changed = copy / "nemotron_asr" / "nemotron_asr.py"
    changed.write_text(changed.read_text() + "\n# an earlier version\n")
    earlier = _write_earlier_entry(entry, entry._get_modelinfo_module_hash(in_copy))
    _assert_configured_from_the_installed_class(make_model_config(card_dir), earlier)


@pytest.mark.engine
# @spec REG-004
def test_models_config_map_entry_is_the_plugin_hook(registered):
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        VerifyAndUpdateConfig,
    )

    from vllm_nemotron_asr_streaming.streaming_config import (
        Nemotron3_5AsrStreamingConfig,
    )

    assert MODELS_CONFIG_MAP[ARCH] is Nemotron3_5AsrStreamingConfig
    assert issubclass(Nemotron3_5AsrStreamingConfig, VerifyAndUpdateConfig)


@pytest.mark.engine
# @spec REG-005
def test_card_parser_registered_under_its_format_name(registered):
    from vllm.transformers_utils.config import get_config_parser
    from vllm.transformers_utils.config_parser_base import ConfigParserBase

    from vllm_nemotron_asr_streaming.card_parser import (
        NemotronAsrStreamingConfigParser,
    )

    parser = get_config_parser("nemotron_asr_streaming")
    assert isinstance(parser, NemotronAsrStreamingConfigParser)
    assert isinstance(parser, ConfigParserBase)


@pytest.mark.engine
# @spec REG-006
def test_tokenizer_mode_registered(registered):
    from vllm.tokenizers.registry import TokenizerRegistry

    assert TokenizerRegistry.tokenizers["nemotron_asr_streaming"] == (
        "vllm_nemotron_asr_streaming.tokenizer_mode",
        "NemotronAsrStreamingTokenizer",
    )
    cls = TokenizerRegistry.load_tokenizer_cls("nemotron_asr_streaming")
    assert callable(cls.from_pretrained)


_OFFLINE_CASES = {
    "models-absent": "models_absent",
    "models-changed": "models_changed",
    "config-map-absent": "cfg_absent",
    "config-map-changed": "cfg_changed",
}

_OFFLINE_SNIPPET = (
    _SNAPSHOT
    + """
import vllm_nemotron_asr_streaming as plugin
from vllm.model_executor.models.registry import _LazyRegisteredModel

OFFLINE = "Nemotron3_5AsrForRNNT"
CASE = "__CASE__"

class SentinelA: pass
class SentinelB: pass

if CASE in ("models_changed", "clean"):
    ModelRegistry.models[OFFLINE] = _LazyRegisteredModel("other.module", "A")
if CASE in ("cfg_changed", "clean"):
    MODELS_CONFIG_MAP[OFFLINE] = SentinelA

original = ModelRegistry.register_model
def wrapped(model_arch, model_cls):
    original(model_arch, model_cls)
    if CASE.startswith("models"):
        ModelRegistry.models[OFFLINE] = _LazyRegisteredModel("other.module", "B")
    if CASE.startswith("cfg"):
        MODELS_CONFIG_MAP[OFFLINE] = SentinelB
ModelRegistry.register_model = wrapped if CASE != "clean" else original

before = snap()
raised = None
try:
    plugin.register()
except Exception as exc:
    raised = type(exc).__name__
after = snap()
emit(
    raised=raised,
    offline_models_same=before["models"].get(OFFLINE) == after["models"].get(OFFLINE),
    offline_cfg_same=before["cfg"].get(OFFLINE) == after["cfg"].get(OFFLINE),
    registered="Nemotron3_5AsrStreamingForRNNT" in after["models"],
)
"""
)


@pytest.mark.engine
@pytest.mark.parametrize("case", list(_OFFLINE_CASES), ids=list(_OFFLINE_CASES))
# @spec REG-007
def test_offline_key_change_during_register_raises(run_fresh, case):
    out = run_fresh(_OFFLINE_SNIPPET.replace("__CASE__", _OFFLINE_CASES[case]))
    assert out["raised"], f"register() accepted a changed offline entry ({case})"


@pytest.mark.engine
# @spec REG-007
def test_register_leaves_existing_offline_entries_alone(run_fresh):
    out = run_fresh(_OFFLINE_SNIPPET.replace("__CASE__", "clean"))
    assert out["raised"] is None
    assert out["offline_models_same"] and out["offline_cfg_same"]
    assert out["registered"]


@pytest.mark.engine
# @spec REG-008
def test_register_is_idempotent(registered):
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.transformers_utils.config import _CONFIG_FORMAT_TO_CONFIG_PARSER

    from vllm_nemotron_asr_streaming import register

    def state():
        return (
            ModelRegistry.models[ARCH],
            MODELS_CONFIG_MAP[ARCH],
            _CONFIG_FORMAT_TO_CONFIG_PARSER["nemotron_asr_streaming"],
            TokenizerRegistry.tokenizers["nemotron_asr_streaming"],
        )

    first = state()
    register()
    register()
    assert state() == first
    assert state()[1] is first[1] and state()[2] is first[2]


@pytest.mark.engine
# @spec REG-009
def test_register_touches_no_device_and_loads_no_weights(run_fresh):
    out = run_fresh(
        """
import vllm
import vllm.model_executor.models
import torch, safetensors, safetensors.torch
import vllm_nemotron_asr_streaming as plugin

def boom(*a, **k):
    raise AssertionError("device or weights touched")

torch.cuda._lazy_init = boom
torch.cuda.init = boom
torch.load = boom
safetensors.safe_open = boom
safetensors.torch.load_file = boom
plugin.register()
emit(cuda_initialized=torch.cuda.is_initialized())
"""
    )
    assert out["cuda_initialized"] is False


@pytest.mark.engine
# @spec REG-010
def test_missing_adapter_dependencies_named_on_model_import(run_fresh):
    """Rows of the design's dependency table removed together (a name, a
    whole module, a ``ModelState`` hook, ``take_failed_requests``, the
    ``recomputable`` parameter, the ``PERSISTENT_STATE`` member and
    ``SupportsPersistentState``): importing the model class module raises
    naming every module and name."""
    out = run_fresh(
        """
import enum, importlib
for module in (
    "vllm.v1.worker.utils",
    "vllm.v1.kv_cache_interface",
    "vllm.v1.worker.gpu.states",
    "vllm.v1.worker.gpu.model_states.interface",
    "vllm.v1.core.single_type_kv_cache_manager",
    "vllm.v1.attention.backends.registry",
    "vllm.model_executor.models.interfaces",
):
    importlib.import_module(module)
delattr(sys.modules["vllm.v1.worker.utils"], "AttentionGroup")
delattr(sys.modules["vllm.v1.kv_cache_interface"], "MambaSpec")
sys.modules["vllm.v1.worker.gpu.states"] = None
interface = sys.modules["vllm.v1.worker.gpu.model_states.interface"]
del interface.ModelState.post_warmup
del interface.ModelState.take_failed_requests
managers = sys.modules["vllm.v1.core.single_type_kv_cache_manager"]
managers.MambaManager.layer_config = classmethod(lambda cls, spec: None)
reg = sys.modules["vllm.v1.attention.backends.registry"]
reg.MambaAttentionBackendEnum = enum.Enum(
    "MambaAttentionBackendEnum",
    {m.name: m.value for m in reg.MambaAttentionBackendEnum
     if m.name != "PERSISTENT_STATE"},
)
del sys.modules["vllm.model_executor.models.interfaces"].SupportsPersistentState
raised = message = None
try:
    importlib.import_module("vllm_nemotron_asr_streaming.model")
except Exception as exc:
    raised, message = type(exc).__name__, str(exc)
emit(raised=raised, message=message)
"""
    )
    assert out["raised"], "model import accepted missing adapter dependencies"
    for needle in (
        "AttentionGroup",
        "vllm.v1.worker.utils",
        "MambaSpec",
        "vllm.v1.kv_cache_interface",
        "vllm.v1.worker.gpu.states",
        "post_warmup",
        "take_failed_requests",
        "recomputable",
        "PERSISTENT_STATE",
        "SupportsPersistentState",
    ):
        assert needle in out["message"], f"{needle!r} not named in the error"


@pytest.mark.engine
# @spec REG-013
def test_model_import_initializes_no_device_and_loads_no_weights(run_fresh):
    out = run_fresh(
        """
import vllm
import torch, safetensors, safetensors.torch

def boom(*a, **k):
    raise AssertionError("device or weights touched")

torch.cuda._lazy_init = boom
torch.cuda.init = boom
torch.load = boom
safetensors.safe_open = boom
safetensors.torch.load_file = boom
import vllm_nemotron_asr_streaming.model as model
emit(
    cuda_initialized=torch.cuda.is_initialized(),
    has_class=hasattr(model, "Nemotron3_5AsrStreamingForRNNT"),
)
"""
    )
    assert out["has_class"]
    assert out["cuda_initialized"] is False


@pytest.mark.skip(
    reason="deferred (REG-011 [D]): no vLLM release includes RFC 1's state "
    "layer yet, so there is no minimum version to check"
)
@pytest.mark.engine
# @spec REG-011
def test_register_checks_a_minimum_vllm_version(monkeypatch):
    """Where vLLM releases include the state layer: a version below the
    minimum is refused, naming it, besides the core check of REG-002."""
    import vllm

    from vllm_nemotron_asr_streaming import register

    monkeypatch.setattr(vllm, "__version__", "0.0.1")
    with pytest.raises(Exception, match=r"0\.0\.1"):
        register()
