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
"""Matching and runtime binding of kernel rules in config ``overrides`` lists."""

import contextlib
import itertools
import re
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Collection,
    ContextManager,
    Dict,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import module_name_matches
from tensorrt_llm.visual_gen.args import IntRange, parse_int_range
from tensorrt_llm.visual_gen.params import VisualGenParams

_LAYER_NUMBER = re.compile(r"(?:^|\.)(\d+)(?:\.|$)")
_NOT_ADDED = object()
_ATTENTION_SECTION = "attention_config"


def _in_ranges(value: Optional[int], ranges: Sequence[IntRange]) -> bool:
    return value is not None and any(
        low <= value and (high is None or value <= high) for low, high in ranges
    )


class RuleKernel(NamedTuple):
    """A rule's kernel paired with the axes where the rule overrides pre-existing settings."""

    kernel: Any
    override_layers: bool = False
    override_steps: bool = False

    def effective_kernel(self) -> Any:
        """Return ``kernel`` with overridden layer or step exclusions cleared."""
        kernel = self.kernel
        quant = getattr(kernel, "quant_attention_config", None)
        sparse = getattr(kernel, "sparse_attention_config", None)
        updates: Dict[str, Any] = {}
        if quant is not None:
            q_updates: Dict[str, Any] = {}
            if self.override_layers and getattr(quant, "ignore", None):
                q_updates["ignore"] = []
            if self.override_steps and getattr(quant, "ignore_steps", None):
                q_updates["ignore_steps"] = []
            if q_updates:
                updates["quant_attention_config"] = quant.model_copy(update=q_updates)
        if sparse is not None:
            s_updates: Dict[str, Any] = {}
            if self.override_layers and getattr(sparse, "dense_layers", None) is not None:
                s_updates["dense_layers"] = None
            if self.override_steps and getattr(sparse, "disabled_until_timestep", None) is not None:
                s_updates["disabled_until_timestep"] = None
            if s_updates:
                updates["sparse_attention_config"] = sparse.model_copy(update=s_updates)
        return kernel.model_copy(update=updates) if updates else kernel


class _StepTable(NamedTuple):
    changes: Tuple[int, ...]
    rows: Tuple[Dict[str, Any], ...]
    outside: Dict[str, Any]


@dataclass
class _Rule:
    """A rule with the conditions of the rules above it."""

    where: str
    kernel: Any
    modules: Optional[Tuple[str, ...]] = None
    layers: Optional[Tuple[IntRange, ...]] = None
    steps: Optional[Tuple[IntRange, ...]] = None
    inputs: frozenset = frozenset()
    outputs: Optional[str] = None
    added: Dict[str, Any] = field(default_factory=dict)

    @property
    def spec(self) -> RuleKernel:
        return RuleKernel(
            self.kernel,
            override_layers=self.modules is not None or self.layers is not None,
            override_steps=self.steps is not None,
        )

    def nested(self, rule: Any, where: str) -> "_Rule":
        changes: Dict[str, Any] = {"where": where, "kernel": rule.kernel, "added": {}}
        if rule.modules is not None:
            changes["modules"] = tuple(rule.modules)
        for name in ("layers", "steps"):
            if getattr(rule, name) is not None:
                changes[name] = tuple(parse_int_range(item) for item in getattr(rule, name))
        if rule.inputs is not None:
            changes["inputs"] = frozenset(rule.inputs)
        if rule.outputs is not None:
            changes["outputs"] = rule.outputs
        return replace(self, **changes)

    def applies(self, step: Optional[int], inputs: frozenset, outputs: Optional[str]) -> bool:
        return (
            (self.steps is None or _in_ranges(step, self.steps))
            and self.inputs <= inputs
            and self.outputs in (None, outputs)
        )


def _flatten_rules(rules: Sequence[Any], above: _Rule, where: str) -> List[_Rule]:
    flat = []
    for index, rule in enumerate(rules):
        here = above.nested(rule, f"{where}[{index}]")
        if rule.kernel is not None:
            flat.append(here)
        flat.extend(_flatten_rules(rule.overrides, here, f"{here.where}.overrides"))
    return flat


class _Module(NamedTuple):
    name: str
    short: str
    number: Optional[int]
    block_list: str


def request_kernel_facts(
    params: VisualGenParams, defaults: Optional[Mapping[str, Any]] = None
) -> Dict[str, Any]:
    """Return ``inputs`` and ``outputs`` of ``KernelOverrides`` for a request."""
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


class KernelOverrides:
    """Matching and binding of kernel rules in config ``overrides`` lists."""

    def __init__(self, sections: Mapping[str, Any]):
        self._rules = {
            name: _flatten_rules(section.overrides, _Rule("", None), "overrides")
            for name, section in sections.items()
        }
        steps = [
            bounds
            for rules in self._rules.values()
            for rule in rules
            for bounds in rule.steps or ()
        ]
        ends = (high + 1 for _, high in steps if high is not None)
        self._changes = tuple(sorted({0, *(low for low, _ in steps), *ends}))
        self._rows: Dict[frozenset, Dict[str, Any]] = {}
        self._tables: Dict[tuple, _StepTable] = {}
        self._bound_layers: List[Tuple[str, Tuple[Tuple[Any, Any], ...]]] = []
        self._models: List[Tuple[Any, List[Any]]] = []
        self._graph_keys: Dict[Tuple[int, int], tuple] = {}
        self._active_table: Optional[_StepTable] = None
        self._active_row: Optional[Dict[str, Any]] = None
        self._forced: Optional[Dict[str, Any]] = None

    @classmethod
    def from_pipeline(cls, pipeline: Any) -> Optional["KernelOverrides"]:
        """Build and bind attention kernel overrides for ``pipeline``, or return ``None``."""
        attention = pipeline.pipeline_config.attention
        if not attention.overrides:
            return None
        by_name: Dict[str, List[Any]] = {}
        for component in pipeline.transformer_components:
            for model in _iter_component_models(pipeline, component):
                for mod_name, module in model.named_modules():
                    if hasattr(module, "build_kernel") and hasattr(module, "bind_kernel"):
                        by_name.setdefault(f"{component}.{mod_name}", []).append(module)
        if not by_name:
            raise ValueError(
                "attention_config.overrides is set, but the model has no attention layer that "
                "takes kernel rules."
            )
        self = cls({_ATTENTION_SECTION: attention})
        kernels = self.kernels(
            list(by_name),
            _ATTENTION_SECTION,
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
                    self.add(name, spec, tuple(built_variants), _ATTENTION_SECTION)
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
        for component in pipeline.transformer_components:
            covered_short = sorted(
                {
                    name[len(component) + 1 :]
                    for name, _ in self._bound_layers
                    if name.startswith(f"{component}.")
                }
            )
            if not covered_short:
                continue
            for model in _iter_component_models(pipeline, component):
                modules = dict(model.named_modules())
                self._models.append((model, [modules[short] for short in covered_short]))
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
            self._active_table = self.table(_ATTENTION_SECTION, **request)
        table, forced = self._active_table, self._forced
        if forced is not None:
            step = forced["step"]
            table = self.table(
                _ATTENTION_SECTION, inputs=forced["inputs"], outputs=forced["outputs"]
            )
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
        row_id = id(row)
        for model, layers in self._models:
            raw = getattr(model, "_orig_mod", model)
            cache_key = (row_id, id(raw))
            key = self._graph_keys.get(cache_key)
            if key is None:
                key = tuple(id(layer.kernel) for layer in layers)
                self._graph_keys[cache_key] = key
            raw.kernel_override_key = key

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
        return [self._warmup_scope(facts) for facts in self.warmup_facts(outputs)]

    def backends_of(self, layer: Any) -> Iterator[Tuple[str, Any]]:
        """Yield ``(label, backend)`` for ``layer``'s default kernel and any rule kernels."""
        by_layer = {variants[0][0]: (name, variants[0][1]) for name, variants in self._bound_layers}
        entry = by_layer.get(layer)
        default_kernel = layer.kernel if entry is None else entry[1]
        kernels = [("the default kernel of attention_config", default_kernel)]
        if entry is not None:
            for rule in self._rules[_ATTENTION_SECTION]:
                added = rule.added.get(entry[0], _NOT_ADDED)
                if added is not _NOT_ADDED:
                    kernels.append(("the kernel", added[0]))
        seen = set()
        for label, kernel in kernels:
            for backend in (kernel["_attn"], kernel["_bf16_attn"]):
                if backend is not None and id(backend) not in seen:
                    seen.add(id(backend))
                    yield label, backend

    def _row(
        self, section: str, step: Optional[int], inputs: frozenset, outputs: Optional[str]
    ) -> Dict[str, Any]:
        row: Dict[str, Any] = {}
        for rule in self._rules[section]:
            if rule.applies(step, inputs, outputs):
                row.update(rule.added)
        return self._rows.setdefault(
            frozenset((name, id(added)) for name, added in row.items()), row
        )

    def _raw_table(self, section: str, inputs: frozenset, outputs: Optional[str]) -> _StepTable:
        kind = (section, inputs, outputs)
        table = self._tables.get(kind)
        if table is None:
            table = _StepTable(
                changes=self._changes,
                rows=tuple(self._row(section, step, inputs, outputs) for step in self._changes),
                outside=self._row(section, None, inputs, outputs),
            )
            self._tables[kind] = table
        return table

    @staticmethod
    def _module(name: str) -> _Module:
        short = name.partition(".")[2]
        match = _LAYER_NUMBER.search(short)
        if match is None:
            return _Module(name, short, None, name)
        component = name[: len(name) - len(short)]
        return _Module(name, short, int(match.group(1)), component + short[: match.start()])

    @staticmethod
    def _matches(module: _Module, patterns: Sequence[str]) -> bool:
        return module_name_matches(module.short, patterns) or module_name_matches(
            module.name, patterns
        )

    def kernels(
        self,
        modules: Sequence[str],
        section: str = _ATTENTION_SECTION,
        without_steps: Collection[str] = (),
    ) -> Dict[str, Dict[RuleKernel, str]]:
        """Return the ``RuleKernel`` entries that ``section`` can select on each module."""
        named = [self._module(name) for name in modules]
        block_lists = sorted({module.block_list for module in named})
        kernels: Dict[str, Dict[RuleKernel, str]] = {module.name: {} for module in named}
        for rule in self._rules[section]:
            where = f"{section}.{rule.where}"
            if rule.modules is None and len(block_lists) > 1:
                raise ValueError(
                    f"{where} has no modules, and the model has more than one list of blocks: "
                    f"{', '.join(block_lists)}. Give modules, or modules: '*' for all of them."
                )
            for entry in rule.modules or ():
                if not any(self._matches(module, [entry]) for module in named):
                    raise ValueError(f"{where}: modules entry {entry!r} matches no module.")
            covered = [
                module
                for module in named
                if (rule.modules is None or self._matches(module, rule.modules))
                and (rule.layers is None or _in_ranges(module.number, rule.layers))
            ]
            for bounds in rule.layers or ():
                if not any(_in_ranges(module.number, [bounds]) for module in covered):
                    raise ValueError(
                        f"{where}: no module that the rule covers has a layer number in "
                        f"{bounds[0]}-{'' if bounds[1] is None else bounds[1]}."
                    )
            once = sorted({module.block_list for module in covered if module.name in without_steps})
            if rule.steps is not None and once:
                logger.warning(
                    f"{where} has steps, and the modules of {', '.join(once)} run outside the "
                    "denoising steps. The rule does not apply to them."
                )
                covered = [module for module in covered if module.name not in without_steps]
            rule.added = {module.name: _NOT_ADDED for module in covered}
            spec = rule.spec
            for module in covered:
                kernels[module.name].setdefault(spec, where)
        self._rows.clear()
        self._tables.clear()
        return kernels

    def add(self, module: str, kernel: Any, added: Any, section: str = _ATTENTION_SECTION) -> None:
        """Keep ``added`` as the object that ``get`` returns for ``kernel`` on ``module``."""
        covering = [
            rule
            for rule in self._rules[section]
            if module in rule.added
            and (rule.spec == kernel if isinstance(kernel, RuleKernel) else rule.kernel == kernel)
        ]
        if not covering:
            raise ValueError(f"No rule of {section}.overrides selects this kernel on {module}.")
        for rule in covering:
            rule.added[module] = added
        self._rows.clear()
        self._tables.clear()

    def get(
        self,
        module: str,
        section: str = _ATTENTION_SECTION,
        default: Any = None,
        *,
        step: Optional[int] = None,
        inputs: frozenset = frozenset(),
        outputs: Optional[str] = None,
    ) -> Any:
        """Return the object that the caller added for the kernel that the rules select."""
        row = step_row(self._raw_table(section, inputs, outputs), step)
        selected = row.get(module, default)
        if selected is _NOT_ADDED:
            raise RuntimeError(
                f"A rule of {section}.overrides selects a kernel on {module} that was not added."
            )
        return selected

    def table(
        self,
        section: str = _ATTENTION_SECTION,
        *,
        inputs: frozenset = frozenset(),
        outputs: Optional[str] = None,
    ) -> _StepTable:
        """Return the step table of ``section`` for the requests with ``inputs`` and ``outputs``."""
        table = self._raw_table(section, inputs, outputs)
        for row in (*table.rows, table.outside):
            for name, added in row.items():
                if added is _NOT_ADDED:
                    raise RuntimeError(
                        f"A rule of {section}.overrides selects a kernel on {name} that was not "
                        "added."
                    )
        return table

    def warmup_facts(self, outputs: str) -> List[Dict[str, Any]]:
        """Return the arguments of ``get`` for each set of kernels that the rules can select."""
        media = sorted(
            {medium for rules in self._rules.values() for rule in rules for medium in rule.inputs}
        )
        subsets = itertools.chain.from_iterable(
            itertools.combinations(media, count) for count in range(len(media) + 1)
        )
        facts: Dict[tuple, Dict[str, Any]] = {}
        for inputs, step in itertools.product(map(frozenset, subsets), (None, *self._changes)):
            rows = tuple(id(self._row(section, step, inputs, outputs)) for section in self._rules)
            facts.setdefault(rows, {"step": step, "inputs": inputs, "outputs": outputs})
        return list(facts.values())


def step_row(table: _StepTable, step: Optional[int]) -> Dict[str, Any]:
    """Return the row of ``KernelOverrides.table`` for a denoising step, or for None."""
    if step is None:
        return table.outside
    if step < 0:
        raise ValueError(f"The denoising step {step} is negative.")
    return table.rows[bisect_right(table.changes, step) - 1]


def rule_specs(section: Any) -> List[RuleKernel]:
    """Return the ``RuleKernel`` of each rule in the ``overrides`` list of ``section``."""
    overrides = getattr(section, "overrides", None)
    if not overrides:
        return []
    return [rule.spec for rule in _flatten_rules(overrides, _Rule("", None), "overrides")]


def rule_kernels(section: Any) -> List[Any]:
    """Return the effective kernel of each rule in the ``overrides`` list of ``section``."""
    return [spec.effective_kernel() for spec in rule_specs(section)]


def warmup_scopes(
    overrides: Optional["KernelOverrides"], num_frames: Optional[int]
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
