# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Binding of the kernels that the rules of ``attention_config.overrides`` select."""

import contextlib
from typing import Any, ContextManager, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.params import VisualGenParams

from .kernel_override_matcher import (
    KernelOverrideMatcher,
    RuleKernel,
    StepTable,
    rule_specs,
    step_row,
)

_SECTION = "attention_config"


def effective_attention_kernel(spec: RuleKernel) -> Any:
    """Return the attention kernel of ``spec`` with overridden layer or step exclusions cleared."""
    kernel = spec.kernel
    quant = getattr(kernel, "quant_attention_config", None)
    sparse = getattr(kernel, "sparse_attention_config", None)
    updates: Dict[str, Any] = {}
    if quant is not None:
        q_updates: Dict[str, Any] = {}
        if spec.override_layers and getattr(quant, "ignore", None):
            q_updates["ignore"] = []
        if spec.override_steps and getattr(quant, "ignore_steps", None):
            q_updates["ignore_steps"] = []
        if q_updates:
            updates["quant_attention_config"] = quant.model_copy(update=q_updates)
    if sparse is not None:
        s_updates: Dict[str, Any] = {}
        if spec.override_layers and getattr(sparse, "dense_layers", None) is not None:
            s_updates["dense_layers"] = None
        if spec.override_steps and getattr(sparse, "disabled_until_timestep", None) is not None:
            s_updates["disabled_until_timestep"] = None
        if s_updates:
            updates["sparse_attention_config"] = sparse.model_copy(update=s_updates)
    return kernel.model_copy(update=updates) if updates else kernel


def rule_kernels(section: Any) -> List[Any]:
    """Return the effective kernel of each rule in the ``overrides`` list of ``section``."""
    return [effective_attention_kernel(spec) for spec in rule_specs(section)]


def request_kernel_facts(
    params: VisualGenParams, defaults: Optional[Mapping[str, Any]] = None
) -> Dict[str, Any]:
    """Return ``inputs`` and ``outputs`` of the step table for a request."""
    frames = params.num_frames
    if frames is None and defaults is not None:
        frames = defaults.get("num_frames")
    output_type = str((params.extra_params or {}).get("output_type")).lower()
    return {
        "inputs": frozenset(
            media
            for media in ("image", "video", "audio")
            if getattr(params, f"{media}_reference", None)
        ),
        "outputs": "image" if output_type == "image" or (frames or 1) == 1 else "video",
    }


def _iter_component_models(pipeline: Any, component: Optional[str] = None) -> Iterator[Any]:
    quant_models = getattr(pipeline, "transformer_quant_models", None)
    if quant_models is not None:
        for _, model in quant_models(component):
            yield model
        return
    for name in pipeline.transformer_components:
        if component is None or component == name:
            yield getattr(pipeline, name)


class KernelOverrideBinder:
    """The attention layers of a pipeline that kernel rules cover, and the kernels they run.

    The object has each layer build the kernels of its rules, and binds the kernels that the
    matcher selects for a request and a denoising step.
    """

    def __init__(self, matcher: KernelOverrideMatcher):
        self.matcher = matcher
        # Each covered layer by name. A name has one entry for each copy of its transformer:
        # the layer and the kernel that it runs without the rules.
        self._bound_layers: List[Tuple[str, Tuple[Tuple[Any, Any], ...]]] = []
        # Each transformer with its covered layers, for its CUDA graph key.
        self._models: List[Tuple[Any, List[Any]]] = []
        # The step table of the current request, and its row that the layers run.
        self._active_table: Optional[StepTable] = None
        self._active_row: Optional[Dict[str, Any]] = None
        # The step and the request of a warmup run. They replace the ones of the calls.
        self._forced: Optional[Dict[str, Any]] = None

    @classmethod
    def from_pipeline(cls, pipeline: Any) -> Optional["KernelOverrideBinder"]:
        """Build and bind attention kernel overrides for ``pipeline``, or return ``None``."""
        attention = pipeline.pipeline_config.attention
        if not attention.overrides:
            return None
        by_name: Dict[str, List[Any]] = {}
        owner: Dict[int, Any] = {}
        for component in pipeline.transformer_components:
            for model in _iter_component_models(pipeline, component):
                for mod_name, module in model.named_modules():
                    if hasattr(module, "build_kernel") and hasattr(module, "bind_kernel"):
                        by_name.setdefault(f"{component}.{mod_name}", []).append(module)
                        owner[id(module)] = model
        if not by_name:
            raise ValueError(
                "attention_config.overrides is set, but the model has no attention layer that "
                "takes kernel rules."
            )
        self = cls(KernelOverrideMatcher({_SECTION: attention}))
        kernels = self.matcher.kernels(
            list(by_name),
            _SECTION,
            without_steps=[
                name
                for name, variants in by_name.items()
                if getattr(variants[0], "runs_once_per_request", False)
            ],
        )
        refused: Dict[Tuple[str, str], List[str]] = {}
        for name, variants in by_name.items():
            for spec, where in kernels[name].items():
                built_variants = []
                for layer in variants:
                    try:
                        built_variants.append(
                            layer.build_kernel(
                                spec.kernel,
                                override_layers=spec.override_layers,
                                override_steps=spec.override_steps,
                            )
                        )
                    except (ValueError, NotImplementedError) as error:
                        refused.setdefault((where, str(error)), []).append(name)
                        break
                else:
                    self.matcher.add(name, spec, tuple(built_variants), _SECTION)
        if refused:
            reasons = "; ".join(
                f"{where}: {reason} ({len(names)} layers: {', '.join(names[:8])}"
                + (", ..." if len(names) > 8 else "")
                + ")"
                for (where, reason), names in refused.items()
            )
            raise ValueError(
                f"The kernel of a rule cannot run on each layer that the rule covers. {reasons}"
            )
        self._bound_layers = [
            (name, tuple((layer, layer.kernel) for layer in variants))
            for name, variants in by_name.items()
            if kernels[name]
        ]
        by_model: Dict[int, Tuple[Any, List[Any]]] = {}
        for _, variants in self._bound_layers:
            for layer, _ in variants:
                model = owner[id(layer)]
                by_model.setdefault(id(model), (model, []))[1].append(layer)
        self._models = list(by_model.values())
        for model, _ in self._models:
            getattr(model, "_orig_mod", model).kernel_override_key = ()
        built_on: Dict[str, int] = {}
        for name in by_name:
            for where in kernels[name].values():
                built_on[where] = built_on.get(where, 0) + 1
        logger.info(
            "Attention kernel rules: "
            + ", ".join(
                f"the kernel of {where} on {count} layers" for where, count in built_on.items()
            )
        )
        self.select(None, inputs=frozenset(), outputs="image")
        return self

    def begin_request(
        self, params: VisualGenParams, defaults: Optional[Mapping[str, Any]] = None
    ) -> None:
        """Select request table and reset step binding at the start of a request."""
        self.select(None, **request_kernel_facts(params, defaults))

    def select(self, step: Optional[int] = None, **request: Any) -> None:
        """Bind the kernels selected at ``step`` onto all covered layers."""
        if request:
            self._active_table = self.matcher.table(_SECTION, **request)
        table, forced = self._active_table, self._forced
        if forced is not None:
            step = forced["step"]
            table = self.matcher.table(_SECTION, inputs=forced["inputs"], outputs=forced["outputs"])
        row = step_row(table, step)
        if row is self._active_row:
            return
        self._active_row = row
        for name, variants in self._bound_layers:
            selected = row.get(name)
            if selected is None:
                for layer, default in variants:
                    layer.bind_kernel(default)
            else:
                for (layer, _), kernel in zip(variants, selected):
                    layer.bind_kernel(kernel)
        for model, layers in self._models:
            getattr(model, "_orig_mod", model).kernel_override_key = tuple(
                id(layer.kernel) for layer in layers
            )

    @contextlib.contextmanager
    def _warmup_scope(self, facts: Dict[str, Any]) -> Iterator[None]:
        self._forced = facts
        self.select(None)
        try:
            yield
        finally:
            self._forced = None
            self.select(None)

    def warmup_scopes(self, num_frames: Optional[int]) -> List[ContextManager[None]]:
        """Return one warmup context per distinct kernel set reachable for ``num_frames``."""
        outputs = "image" if (num_frames or 1) == 1 else "video"
        return [self._warmup_scope(facts) for facts in self.matcher.warmup_facts(outputs)]

    def backends_of(self, layer: Any) -> Iterator[Tuple[str, Any]]:
        """Yield ``(label, backend)`` for ``layer``'s default kernel and any rule kernels."""
        entry = next(
            (
                (name, variants[0][1])
                for name, variants in self._bound_layers
                if variants[0][0] is layer
            ),
            None,
        )
        default_kernel = layer.kernel if entry is None else entry[1]
        kernels = [("the default kernel of attention_config", default_kernel)]
        if entry is not None:
            for added in self.matcher.added(entry[0], _SECTION):
                kernels.append(("the kernel", added[0]))
        seen = set()
        for label, kernel in kernels:
            for backend in (kernel["_attn"], kernel["_bf16_attn"]):
                if backend is not None and id(backend) not in seen:
                    seen.add(id(backend))
                    yield label, backend


def warmup_scopes(
    overrides: Optional["KernelOverrideBinder"], num_frames: Optional[int]
) -> Sequence[ContextManager[None]]:
    """Return warmup contexts for ``overrides`` at ``num_frames``, or a single no-op scope."""
    if overrides is None:
        return (contextlib.nullcontext(),)
    return overrides.warmup_scopes(num_frames)


def register_cuda_graph_key(model: Any, runner: Any) -> None:
    """Give each set of kernels that the layers of ``model`` run its own CUDA graphs."""
    if hasattr(model, "kernel_override_key"):
        runner.register_extra_key_fn(
            "kernel_overrides", lambda *args, **kwargs: model.kernel_override_key
        )
