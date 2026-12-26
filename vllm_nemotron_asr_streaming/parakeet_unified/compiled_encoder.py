# SPDX-License-Identifier: Apache-2.0
"""The Parakeet Unified encoder compiled by Inductor, one geometry at a time.

A captured geometry's group cell calls the encoder at a fixed window width
and a row count that varies between capture sizes. Per geometry the encoder
is compiled as one frame for a single row (static shapes) and, when more
than one row can be served, one frame whose row axis is dynamic from 2 to the
largest row count. Inductor's own CUDA graphs are off, because the group cell
records the launches in its own graph. Compilation happens once, before any
cell is captured, and a later recompilation raises: a captured graph must
never meet an uncompiled shape.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn


class RecompilationError(RuntimeError):
    """A compiled frame was requested after the frames were sealed."""


class CompiledEncoder:
    """``encoder(features, lengths, context)`` for one geometry's context.

    ``backend`` is a name or callable ``torch.compile`` accepts; ``None``
    selects Inductor with compiler-owned CUDA graphs off. The frames are
    built on the first call of :meth:`warm`; :meth:`seal` then refuses every
    later compilation, and :meth:`verify` checks that the frames the
    configuration needs are the frames that compiled."""

    def __init__(
        self,
        encoder: nn.Module,
        context: tuple[int, int, int],
        max_rows: int,
        *,
        backend: Any = None,
    ) -> None:
        self._context = tuple(int(v) for v in context)
        self._max_rows = int(max_rows)
        self._sealed = False
        #: The frames compiled so far: ``"singleton"`` and ``"dynamic"``.
        self.frames: list[str] = []
        self._compiling: str | None = None
        self._inner = backend_for(backend)

        def run(features: torch.Tensor, lengths: torch.Tensor):
            return encoder(features, lengths, self._context)

        self._singleton = torch.compile(
            run,
            backend=self._counting("singleton"),
            fullgraph=True,
            dynamic=False,
        )
        self._dynamic: Callable[..., Any] | None = None
        if self._max_rows >= 2:
            self._dynamic = torch.compile(
                run,
                backend=self._counting("dynamic"),
                fullgraph=True,
                dynamic=False,
            )

    def _counting(self, name: str) -> Callable[..., Any]:
        def backend(graph: Any, inputs: Any, **kwargs: Any) -> Any:
            if self._sealed:
                raise RecompilationError(
                    f"the {name} encoder frame of context {self._context} "
                    "would compile again after the frames were sealed"
                )
            if name in self.frames:
                raise RecompilationError(
                    f"a second {name} encoder frame for context {self._context}"
                )
            self.frames.append(name)
            return self._inner(graph, inputs, **kwargs)

        return backend

    def __call__(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        context: tuple[int, int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if context is not None and tuple(int(v) for v in context) != self._context:
            raise ValueError(
                f"the compiled encoder serves context {self._context}, not {context}"
            )
        rows = int(features.shape[0])
        if rows == 1:
            return self._singleton(features, lengths)
        if self._dynamic is None or rows > self._max_rows:
            raise RecompilationError(
                f"{rows} rows exceed the compiled encoder's {self._max_rows}"
            )
        torch._dynamo.mark_dynamic(features, 0, min=2, max=self._max_rows)
        torch._dynamo.mark_dynamic(lengths, 0, min=2, max=self._max_rows)
        return self._dynamic(features, lengths)

    def warm(self, features: Callable[[int], tuple[torch.Tensor, torch.Tensor]]):
        """Compile every frame: ``features(rows)`` gives the features and
        lengths of ``rows`` rows at the geometry's window width."""
        with torch.no_grad():
            self(*features(1))
            if self._max_rows >= 2:
                self(*features(2))

    def seal(self) -> None:
        self._sealed = True

    def verify(self) -> None:
        """Every frame the configuration needs compiled, and no other."""
        expected = ["singleton"] + (["dynamic"] if self._max_rows >= 2 else [])
        if sorted(self.frames) != sorted(expected):
            raise ValueError(
                f"the encoder of context {self._context} compiled the frames "
                f"{self.frames}, expected {expected} (one single-row frame, and "
                "one row-dynamic frame when max_num_seqs is at least 2); "
                "torch.compile may be disabled (TORCHDYNAMO_DISABLE or "
                "TORCH_COMPILE_DISABLE), which the compiled arm does not "
                "support: select parakeet_execution_arm eager-graphed"
            )


def backend_for(backend: Any) -> Callable[..., Any]:
    """The compiler a frame uses: Inductor with CUDA graphs off by default,
    or the named backend."""
    from torch._dynamo.backends.registry import lookup_backend

    if backend is None:
        inductor = lookup_backend("inductor")

        def compile_frame(graph: Any, inputs: Any, **kwargs: Any) -> Any:
            with torch._inductor.config.patch({"triton.cudagraphs": False}):
                return inductor(graph, inputs, **kwargs)

        return compile_frame
    if isinstance(backend, str):
        return lookup_backend(backend)
    return backend


class GeometryCore:
    """The pieces ``batched.stage`` reads from a model, with one geometry's
    encoder substituted."""

    def __init__(self, core: Any, encoder: Callable[..., Any]) -> None:
        self.featurizer = core.featurizer
        self.encoder = encoder
        self.predictor = core.predictor
        self.joint = core.joint
        self.cfg = core.cfg


def disable_tf32() -> None:
    """The compiled and eager arms run in full fp32."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
