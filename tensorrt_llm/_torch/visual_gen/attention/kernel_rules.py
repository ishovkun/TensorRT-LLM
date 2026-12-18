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
"""Selection of attention kernels by the rules of ``attention_config.overrides``."""

import dataclasses
import re
from functools import partial
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import module_name_matches
from tensorrt_llm.visual_gen.args import AttentionKernelRule, IntRange, parse_int_range

_LAYER_NUMBER = re.compile(r"(?:^|\.)(\d+)(?:\.|$)")
# The pipelines that have tests with attention_config.overrides.
_TESTED_PIPELINES = frozenset(
    {"Cosmos3OmniMoTPipeline", "WanPipeline", "WanImageToVideoPipeline", "WanDMDPipeline"}
)


def _in_ranges(value: Optional[int], ranges: Sequence[IntRange]) -> bool:
    return value is not None and any(
        low <= value and (high is None or value <= high) for low, high in ranges
    )


def _shapes(value: Any, depth: int = 3) -> Any:
    """Return the shapes of the tensors in ``value``, and its integers and strings."""
    if isinstance(value, torch.Tensor):
        return tuple(value.shape)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if depth == 0:
        return None
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return tuple(
            (str(name), _shapes(value[name], depth - 1)) for name in sorted(value, key=str)
        )
    if isinstance(value, (tuple, list)):
        return tuple(_shapes(item, depth - 1) for item in value)
    return None


class _Rule(NamedTuple):
    """A rule with the conditions of the rules above it."""

    where: str
    kernel: str
    modules: Optional[Tuple[str, ...]] = None
    layers: Optional[Tuple[IntRange, ...]] = None
    steps: Optional[Tuple[IntRange, ...]] = None
    tokens: Optional[Tuple[IntRange, ...]] = None
    inputs: Optional[Tuple[str, ...]] = None
    outputs: Optional[Tuple[str, ...]] = None

    def nested(self, rule: AttentionKernelRule, where: str) -> "_Rule":
        conditions = {name: getattr(rule, name) for name in rule.conditions()}
        for name in ("layers", "steps"):
            if name in conditions:
                conditions[name] = [parse_int_range(item) for item in conditions[name]]
        if "tokens" in conditions:
            conditions["tokens"] = [parse_int_range(conditions["tokens"])]
        if "outputs" in conditions:
            conditions["outputs"] = [conditions["outputs"]]
        conditions = {name: tuple(value) for name, value in conditions.items()}
        return self._replace(where=where, kernel=rule.kernel, **conditions)


class _Layer(NamedTuple):
    """An attention layer of the pipeline."""

    component: str
    name: str
    module: nn.Module
    number: Optional[int]
    block_list: str
    # The name of the block of the layer up to its number, or None without a number.
    block_prefix: Optional[str]

    @property
    def long_name(self) -> str:
        return f"{self.component}.{self.name}"


class _TokenProbe:
    """Measures the tokens of one transformer call at the first block of each block list."""

    def __init__(self, key: tuple):
        self.key = key
        self.tokens: Optional[int] = None
        self.hooks: List[Any] = []

    def __call__(self, _block: nn.Module, args: tuple, kwargs: dict) -> None:
        # A block takes its tokens as its first tensor of [batch, tokens, width].
        for value in (*args, *kwargs.values()):
            if isinstance(value, torch.Tensor) and value.dim() == 3:
                self.tokens = max(self.tokens or 0, value.shape[1])
                return


class AttentionKernelRules:
    """The kernels of the attention layers of a pipeline for each request and denoising step.

    An attention layer is a module with two methods. ``build_kernel(attention_config)`` returns
    the kernel of the layer for an alias, or raises ``ValueError`` if the layer cannot run it.
    ``bind_kernel(kernel)`` makes a kernel the kernel of the layer and returns the kernel that
    it replaces. The rules object builds each kernel that a rule can select, before the weights
    load, and rebinds the layers when the request, the step or the token count selects other
    kernels.

    The pipeline gives each request and each denoising step to the rules object. The rules
    object measures the token count of a transformer call for the rules with ``tokens``. The
    count is the sequence length that the first block of a block list receives. The first
    call with new input shapes measures it, and these rules apply from the next call.
    """

    @classmethod
    def create(cls, pipeline: nn.Module) -> Optional["AttentionKernelRules"]:
        """Return the rules object of ``pipeline``, or None without ``overrides``."""
        if not pipeline.pipeline_config.attention.overrides:
            return None
        if type(pipeline).__name__ not in _TESTED_PIPELINES:
            logger.warning(
                f"attention_config.overrides is not tested on {type(pipeline).__name__}. Code of "
                "this model that reads the default kernel does not know the kernels of the rules."
            )
        return cls({name: getattr(pipeline, name) for name in pipeline.transformer_components})

    def __init__(self, transformers: Dict[str, nn.Module]):
        attention = next(iter(transformers.values())).model_config.attention
        self._default = attention.kernel
        self._rules = self._flatten(attention.overrides, _Rule("", ""), "overrides")
        self._layers = [
            _Layer(component, name, module, *self._number_and_blocks(component, name))
            for component, model in transformers.items()
            for name, module in model.named_modules()
            if hasattr(module, "build_kernel") and hasattr(module, "bind_kernel")
        ]
        if not self._layers:
            raise ValueError(
                "attention_config.overrides is set, but the model has no attention layer that "
                "takes kernel rules."
            )
        self._layer_rules = [self._rules_of(layer) for layer in self._layers]
        self._check_rules()
        self._kernels = self._build_kernels(transformers)

        # The alias of each layer now, and the number of each kernel table of a component.
        self._bound: List[Optional[str]] = [self._default] * len(self._layers)
        self._bound_table: Optional[tuple] = None
        self._cases: Dict[str, Dict[tuple, int]] = {name: {} for name in transformers}
        self._case: Dict[str, int] = dict.fromkeys(transformers, 0)
        self._components = {id(model): name for name, model in transformers.items()}
        for model in transformers.values():
            model.attention_kernel_rules = self
        self._tables: Dict[tuple, Dict[Optional[int], tuple]] = {}
        self._request_tables: Dict[tuple, List[tuple]] = {}
        self._warned_steps: set = set()
        self._forced: Optional[int] = None
        self._forced_count = 1

        # The request, the step, and the tokens of the last call of each component.
        self._inputs: frozenset = frozenset()
        self._outputs: frozenset = frozenset()
        self._step: Optional[int] = None
        self._tokens: Dict[str, Optional[int]] = dict.fromkeys(transformers)
        self._requests = 0
        self._saw_step = False
        self._token_counts: Dict[tuple, Optional[int]] = {}
        self._probes: Dict[str, _TokenProbe] = {}
        # The first block of each block list that runs at each step, by component.
        first: Dict[Tuple[str, str], int] = {}
        for layer in self._layers:
            if layer.block_prefix is not None and not self._runs_once_per_request(layer):
                block_list = (layer.component, layer.block_prefix)
                first[block_list] = min(first.get(block_list, layer.number), layer.number)
        self._first_blocks = {
            name: [
                f"{prefix}{number}"
                for (component, prefix), number in first.items()
                if component == name
            ]
            for name in transformers
        }
        if any(rule.tokens for rule in self._rules):
            for component, model in transformers.items():
                model.register_forward_pre_hook(
                    partial(self._before_call, component), with_kwargs=True
                )
                model.register_forward_hook(partial(self._after_call, component), always_call=True)
        self._select()
        logger.info("Attention kernel rules:\n" + "\n".join(self.describe()))

    # ---- Reading the rules -------------------------------------------------------------

    def _flatten(self, rules, above: _Rule, where: str) -> List[_Rule]:
        flat = []
        for index, rule in enumerate(rules):
            here = above.nested(rule, f"{where}[{index}]")
            if rule.kernel is not None:
                flat.append(here)
            flat.extend(self._flatten(rule.overrides, here, f"{here.where}.overrides"))
        return flat

    @staticmethod
    def _number_and_blocks(component: str, name: str) -> Tuple[Optional[int], str, Optional[str]]:
        match = _LAYER_NUMBER.search(name)
        if match is None:
            return None, f"{component}.{name}", None
        return int(match.group(1)), f"{component}.{name[: match.start()]}", name[: match.start(1)]

    def _rules_of(self, layer: _Layer) -> List[int]:
        """Return the rules that cover ``layer``, in the order of the file."""
        return [
            index
            for index, rule in enumerate(self._rules)
            if (rule.modules is None or self._matches(layer, rule.modules))
            and (rule.layers is None or _in_ranges(layer.number, rule.layers))
        ]

    @staticmethod
    def _matches(layer: _Layer, modules: Sequence[str]) -> bool:
        return module_name_matches(layer.name, modules) or module_name_matches(
            layer.long_name, modules
        )

    def _check_rules(self) -> None:
        block_lists = sorted({layer.block_list for layer in self._layers})
        for index, rule in enumerate(self._rules):
            where = f"attention_config.{rule.where}"
            if rule.modules is None and len(block_lists) > 1:
                raise ValueError(
                    f"{where} has no modules, and the model has more than one list of blocks: "
                    f"{', '.join(block_lists)}. Give modules, or modules: '*' for all of them."
                )
            for entry in rule.modules or ():
                if not any(self._matches(layer, [entry]) for layer in self._layers):
                    raise ValueError(
                        f"{where}: modules entry {entry!r} matches no attention layer."
                    )
            covered = [
                layer for layer, rules in zip(self._layers, self._layer_rules) if index in rules
            ]
            for bounds in rule.layers or ():
                if not any(_in_ranges(layer.number, [bounds]) for layer in covered):
                    raise ValueError(
                        f"{where}: no attention layer that the rule covers has a layer number "
                        f"in {bounds[0]}-{'' if bounds[1] is None else bounds[1]}."
                    )
            once = sorted(
                {layer.block_list for layer in covered if self._runs_once_per_request(layer)}
            )
            if rule.steps is not None and once:
                logger.warning(
                    f"{where} has steps, and the layers of {', '.join(once)} run one time for "
                    "a request. The rule does not apply to them."
                )

    @staticmethod
    def _runs_once_per_request(layer: _Layer) -> bool:
        return getattr(layer.module, "runs_once_per_request", False)

    def _build_kernels(self, transformers: Dict[str, nn.Module]) -> List[Dict[str, Any]]:
        """Build the kernel of each alias that a rule can select on each layer."""
        kernels: List[Dict[str, Any]] = [{} for _ in self._layers]
        for index, rule in enumerate(self._rules):
            refused: Dict[str, List[str]] = {}
            for layer, layer_kernels, rules in zip(self._layers, kernels, self._layer_rules):
                if index not in rules or rule.kernel in layer_kernels:
                    continue
                if rule.steps is not None and self._runs_once_per_request(layer):
                    continue
                aliases = transformers[layer.component].model_config.attention.aliases
                try:
                    kernel = layer.module.build_kernel(aliases[rule.kernel])
                except (ValueError, NotImplementedError) as error:
                    refused.setdefault(str(error), []).append(layer.long_name)
                    continue
                # The layer has the kernel of the default alias from its construction.
                layer_kernels[rule.kernel] = None if rule.kernel == self._default else kernel
            if refused:
                reasons = "; ".join(
                    f"{reason} ({len(names)} layers: {', '.join(names[:8])}"
                    + (", ..." if len(names) > 8 else "")
                    + ")"
                    for reason, names in refused.items()
                )
                raise ValueError(
                    f"attention_config.{rule.where}: the kernel {rule.kernel!r} cannot run on "
                    f"each layer that the rule covers. {reasons}"
                )
        return kernels

    def describe(self) -> List[str]:
        """Return one line for each rule: its conditions, its kernel and its layers."""
        lines = [f"  default kernel: {self._default or 'backend of attention_config'}"]
        for index, rule in enumerate(self._rules):
            covered = [
                layer for layer, rules in zip(self._layers, self._layer_rules) if index in rules
            ]
            block_lists = sorted({layer.block_list for layer in covered})
            conditions = ", ".join(
                f"{name}={getattr(rule, name)}"
                for name in ("steps", "tokens", "inputs", "outputs")
                if getattr(rule, name) is not None
            )
            lines.append(
                f"  {rule.where}: kernel {rule.kernel} on {len(covered)} layers of "
                f"{', '.join(block_lists)}" + (f" when {conditions}" if conditions else "")
            )
        return lines

    # ---- Selecting kernels -------------------------------------------------------------

    def begin_request(self, params: Any = None) -> None:
        """Select the rules of a request, and bind its kernels outside the denoising steps.

        The inputs of the request are the media types of its references. Its output is an
        image for one frame, and a video for more frames.

        Args:
            params: The ``VisualGenParams`` of the request. None is an image without references.
        """
        if self._requests and not self._saw_step and any(rule.steps for rule in self._rules):
            logger.warning_once(
                "The pipeline gave no denoising step to the attention kernel rules. The rules "
                "with steps do not apply.",
                key="attention_kernel_rules_without_steps",
            )
        if self._requests and not self._token_counts and any(rule.tokens for rule in self._rules):
            logger.warning_once(
                "The attention kernel rules saw no transformer call. The rules with tokens do "
                "not apply.",
                key="attention_kernel_rules_without_calls",
            )
        self._requests += 1
        self._inputs = frozenset(
            media
            for media in ("image", "video", "audio")
            if getattr(params, f"{media}_reference", None)
        )
        frames = getattr(params, "num_frames", None) or 1
        self._outputs = frozenset(["image" if frames == 1 else "video"])
        self._step = None
        self._select()

    def set_step(self, denoise_step: Optional[Tuple[int, int]]) -> None:
        """Bind the kernels of a denoising step, or the kernels outside the steps for None.

        Args:
            denoise_step: The step number and the number of steps of the loop.
        """
        self._step = None if denoise_step is None else denoise_step[0]
        if self._step is not None:
            self._saw_step = True
        if self._step == 0:
            self._warn_steps_past_the_end(denoise_step[1])
        self._select()

    @torch.compiler.disable
    def _before_call(self, component: str, model: nn.Module, args: tuple, kwargs: dict) -> None:
        """Bind the kernels of a transformer call with the token count of its input shapes."""
        key = (component, _shapes((args, kwargs)))
        if key not in self._token_counts:
            probe = self._probes[component] = _TokenProbe(key)
            for name in self._first_blocks[component]:
                block = model.get_submodule(name)
                probe.hooks.append(block.register_forward_pre_hook(probe, with_kwargs=True))
        self._tokens[component] = self._token_counts.get(key)
        self._select()

    @torch.compiler.disable
    def _after_call(self, component: str, _model: nn.Module, _args: tuple, _output: Any) -> None:
        probe = self._probes.pop(component, None)
        if probe is None:
            return
        for hook in probe.hooks:
            hook.remove()
        self._token_counts[probe.key] = probe.tokens
        if probe.tokens is None:
            logger.warning(
                f"The attention kernel rules cannot measure the tokens of a call of {component}: "
                "no block of it takes a tensor of [batch, tokens, width]. The rules with tokens "
                "do not apply to this call."
            )
        elif self._forced is None:
            logger.warning(
                f"A call of {component} with new input shapes has {probe.tokens} tokens. The "
                "rules with tokens apply from its next call. Warm up these shapes to avoid it."
            )

    def _select(self) -> None:
        """Bind the kernels of the current request, token counts and step."""
        active = tuple(
            tuple(
                (rule.tokens is None or _in_ranges(tokens, rule.tokens))
                and set(rule.inputs or ()) <= self._inputs
                and set(rule.outputs or ()) <= self._outputs
                for rule in self._rules
            )
            for tokens in self._tokens.values()
        )
        if self._forced is not None:
            # A warmup run has one of the tables of its request at all of its steps.
            tables = self._request_tables.get(active)
            if tables is None:
                # Each step range starts a new table at its first step and after its last step.
                starts = {0}
                for index, rule in enumerate(self._rules):
                    for low, high in rule.steps or ():
                        if any(component[index] for component in active):
                            starts.update({low} if high is None else {low, high + 1})
                steps = (None, *sorted(starts))
                tables = list(dict.fromkeys(self._table(active, step) for step in steps))
                self._request_tables[active] = tables
            self._forced_count = max(self._forced_count, len(tables))
            table = tables[min(self._forced, len(tables) - 1)]
        else:
            tables = self._tables.setdefault(active, {})
            table = tables.get(self._step)
            if table is None:
                table = tables[self._step] = self._table(active, self._step)
        if table != self._bound_table:
            self._bind(table)

    def _table(self, active: tuple, step: Optional[int]) -> tuple:
        """Return the alias of each layer at ``step`` for the rules that are ``active``."""
        components = dict(zip(self._tokens, active))
        table = []
        for layer, rules in zip(self._layers, self._layer_rules):
            alias = self._default
            for index in rules:
                rule = self._rules[index]
                if not components[layer.component][index]:
                    continue
                if rule.steps is None or (
                    _in_ranges(step, rule.steps) and not self._runs_once_per_request(layer)
                ):
                    alias = rule.kernel
            table.append(alias)
        return tuple(table)

    def _bind(self, table: tuple) -> None:
        for index, (layer, alias) in enumerate(zip(self._layers, table)):
            bound = self._bound[index]
            if alias != bound:
                kernels = self._kernels[index]
                kernels[bound] = layer.module.bind_kernel(kernels[alias])
                self._bound[index] = alias
        self._bound_table = table
        start = 0
        for component, cases in self._cases.items():
            count = sum(layer.component == component for layer in self._layers)
            self._case[component] = cases.setdefault(table[start : start + count], len(cases))
            start += count

    def _warn_steps_past_the_end(self, num_steps: int) -> None:
        for rule in self._rules:
            late = [low for low, _ in rule.steps or () if low >= num_steps]
            if late and (rule.where, num_steps) not in self._warned_steps:
                self._warned_steps.add((rule.where, num_steps))
                logger.warning(
                    f"attention_config.{rule.where} starts at step {min(late)}, and the "
                    f"request has {num_steps} steps."
                )

    def case(self, model: nn.Module) -> int:
        """Return the number of the kernel table that ``model`` runs now."""
        return self._case[self._components[id(model)]]

    @staticmethod
    def register_cuda_graph_key(model: Any, runner: Any) -> None:
        """Give each kernel table of ``model`` its own CUDA graphs on ``runner``.

        ``model`` is the owner of the function that ``runner`` wraps. The call does nothing
        for an owner without ``attention_config.overrides``.
        """
        attention = getattr(getattr(model, "model_config", None), "attention", None)
        if getattr(attention, "overrides", None):
            runner.register_extra_key_fn(
                "attention_kernel_case",
                lambda *args, **kwargs: model.attention_kernel_rules.case(model),
            )

    def warmup_cases(self, num_frames: Optional[int] = None) -> Iterator[None]:
        """Yield one time for each kernel table that a warmup request can use.

        The run after each yield has that table at all of its steps.

        Args:
            num_frames: The number of frames of the warmup request.
        """
        index, self._forced_count = 0, 1
        self._tokens = dict.fromkeys(self._tokens)
        try:
            while index < self._forced_count:
                self._forced = index
                self.begin_request(SimpleNamespace(num_frames=num_frames))
                yield
                index += 1
        finally:
            self._forced = None
            self._select()
