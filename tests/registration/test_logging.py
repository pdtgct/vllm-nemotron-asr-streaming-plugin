# SPDX-License-Identifier: Apache-2.0
"""The package's loggers sit under vLLM's ``vllm`` logger (REG-021).

The import checks run in a fresh interpreter, so no earlier test's logging
configuration or vLLM import affects them. The reconfiguration check applies
the shape of core's default logging configuration (a handler on ``vllm``
alone, ``propagate`` false) twice, as vLLM does when it reconfigures logging
in a process.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

PACKAGE = "vllm_nemotron_asr_streaming"


def _run(repo_root: Path, code: str) -> str:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root), *filter(None, [env.get("PYTHONPATH")])]
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


# @spec REG-021
def test_importing_the_package_places_its_root_logger_under_vllm(repo_root):
    out = _run(
        repo_root,
        f"""
import logging, sys
import {PACKAGE}
root = logging.getLogger("{PACKAGE}")
print(root.parent is logging.getLogger("vllm"))
print(root.handlers == [])
print(root.propagate)
print(root.level == logging.NOTSET)
print(any(m == "vllm" or m.startswith("vllm.") for m in sys.modules))
""",
    )
    assert out.split() == ["True", "True", "True", "True", "False"], out



# @spec REG-021
def test_a_configuration_applied_before_the_import_stays_in_effect(repo_root):
    """An application's logging configuration may exist before the package
    is imported. The import changes only the parent, so the level, handler
    and ``propagate`` that the configuration gave the package's root logger
    stay, and a module record follows them. (This tests a configuration that
    precedes the import; it does not assert core's own order.)"""
    out = _run(
        repo_root,
        f"""
import logging, logging.config

seen = []

class Collect(logging.Handler):
    def __init__(self, tag):
        super().__init__()
        self.tag = tag

    def emit(self, record):
        seen.append((self.tag, record.getMessage()))

logging.getLogger().addHandler(Collect("python-root"))
logging.config.dictConfig({{
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {{
        "vllm": {{"()": lambda: Collect("vllm")}},
        "plugin": {{"()": lambda: Collect("plugin")}},
    }},
    "loggers": {{
        "vllm": {{"handlers": ["vllm"], "level": "INFO", "propagate": False}},
        "{PACKAGE}": {{"handlers": ["plugin"], "level": "DEBUG", "propagate": False}},
    }},
}})
import {PACKAGE}
root = logging.getLogger("{PACKAGE}")
print(root.parent is logging.getLogger("vllm"))
logging.getLogger("{PACKAGE}.nemotron_asr.advance").debug("kept")
for item in seen:
    print("|".join(item))
""",
    )
    assert out.splitlines() == ["True", "plugin|kept"], out


# @spec REG-021
def test_a_level_check_before_the_import_does_not_outlast_it(repo_root):
    """A module logger that checks INFO before the import caches the answer
    of Python's root level (WARNING). After the import, under core's default
    shape, its INFO record reaches the ``vllm`` handler once."""
    out = _run(
        repo_root,
        f"""
import logging, logging.config

seen = []

class Collect(logging.Handler):
    def emit(self, record):
        seen.append(record.getMessage())

logging.config.dictConfig({{
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {{"vllm": {{"()": Collect}}}},
    "loggers": {{
        "vllm": {{"handlers": ["vllm"], "level": "INFO", "propagate": False}}
    }},
}})
module_logger = logging.getLogger("{PACKAGE}.nemotron_asr.advance")
print(module_logger.isEnabledFor(logging.INFO))
import {PACKAGE}
module_logger.info("after")
print(seen)
""",
    )
    assert out.splitlines() == ["False", "['after']"], out

_HARNESS = f"""
import logging, logging.config
import {PACKAGE}

seen = []

class Collect(logging.Handler):
    def __init__(self, tag):
        super().__init__()
        self.tag = tag

    def emit(self, record):
        seen.append((self.tag, record.name, record.getMessage()))

logging.getLogger().addHandler(Collect("python-root"))
name = "{PACKAGE}.nemotron_asr.advance"
module_logger = logging.getLogger(name)

def configure(tag, level, **extra):
    logging.config.dictConfig({{
        "version": 1,
        "handlers": {{"vllm": {{"()": lambda: Collect(tag)}}}},
        "loggers": {{
            "vllm": {{"handlers": ["vllm"], "level": level, "propagate": False}}
        }},
        **extra,
    }})

def report():
    for item in seen:
        print("|".join(item))
"""


# @spec REG-021
def test_a_module_record_reaches_vllms_handler_once_across_reconfiguration(
    repo_root,
):
    """Core's default shape twice, the second at a higher level: each record
    reaches the current ``vllm`` handler once, never Python's root logger, and
    follows the level of the current configuration."""
    out = _run(
        repo_root,
        _HARNESS
        + """
configure("first", "INFO", disable_existing_loggers=False)
module_logger.info("one")
module_logger.debug("hidden")
configure("second", "WARNING", disable_existing_loggers=False)
module_logger.info("dropped")
module_logger.warning("two")
report()
""",
    )
    name = f"{PACKAGE}.nemotron_asr.advance"
    assert out.splitlines() == [f"first|{name}|one", f"second|{name}|two"], out


# @spec REG-021
def test_a_custom_configuration_that_disables_existing_loggers_drops_them(
    repo_root,
):
    """The manual's caveat: ``dictConfig`` disables existing loggers that it
    does not name unless ``disable_existing_loggers`` is false, and the
    package's loggers are children of ``vllm`` by ``parent`` only. Naming
    the package's root logger keeps them. Loggers created afterward are not
    disabled, so the outcome depends on import order (the two cases at the
    end)."""
    lost = _run(
        repo_root,
        _HARNESS
        + """
configure("disabling", "INFO")
module_logger.info("lost")
report()
""",
    )
    assert lost == "", lost
    kept = _run(
        repo_root,
        _HARNESS
        + f"""
configure("naming", "INFO", loggers={{
    "vllm": {{"handlers": ["vllm"], "level": "INFO", "propagate": False}},
    "{PACKAGE}": {{}},
}})
module_logger.info("kept")
report()
""",
    )
    assert kept.splitlines() == [f"naming|{PACKAGE}.nemotron_asr.advance|kept"], kept
    # A descendant created after the configuration is not disabled, and its
    # records pass through the disabled package logger.
    later = _run(
        repo_root,
        _HARNESS
        + f"""
configure("disabling", "INFO")
logging.getLogger("{PACKAGE}.session.later").info("later")
report()
""",
    )
    assert later.splitlines() == [f"disabling|{PACKAGE}.session.later|later"], later
    # A configuration applied before the package is imported disables none
    # of its loggers.
    before = _run(
        repo_root,
        f"""
import logging, logging.config

seen = []

class Collect(logging.Handler):
    def emit(self, record):
        seen.append(record.getMessage())

logging.config.dictConfig({{
    "version": 1,
    "handlers": {{"vllm": {{"()": Collect}}}},
    "loggers": {{
        "vllm": {{"handlers": ["vllm"], "level": "INFO", "propagate": False}}
    }},
}})
import {PACKAGE}
logging.getLogger("{PACKAGE}.nemotron_asr.advance").info("before")
print(seen)
""",
    )
    assert before.splitlines() == ["['before']"], before


def _logger_calls(path: Path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = (
            func.attr
            if isinstance(func, ast.Attribute)
            else func.id
            if isinstance(func, ast.Name)
            else None
        )
        if name in ("getLogger", "init_logger"):
            yield node


# @spec REG-021
def test_every_module_logger_is_named_by_its_module_path(repo_root):
    """``__init__``'s own call that fetches the ``vllm`` and package root
    loggers is the one exception."""
    faults = []
    for path in sorted((repo_root / PACKAGE).rglob("*.py")):
        if path.name == "__init__.py" and path.parent == repo_root / PACKAGE:
            continue
        for call in _logger_calls(path):
            arg = call.args[0] if call.args else None
            if not (isinstance(arg, ast.Name) and arg.id == "__name__"):
                faults.append(f"{path.relative_to(repo_root)}:{call.lineno}")
    assert not faults, "loggers not named by their module path: " + ", ".join(faults)
