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
"""Matching of the kernel rules in the ``overrides`` list of a config section."""

import itertools
import re
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from typing import Any, Collection, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import module_name_matches
from tensorrt_llm.visual_gen.args import IntRange, parse_int_range

_LAYER_NUMBER = re.compile(r"(?:^|\.)(\d+)(?:\.|$)")
_NOT_ADDED = object()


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
    # The object that the caller added for the kernel, on each module that the rule covers.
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
    # The name without the name of its component.
    short: str
    number: Optional[int]
    block_list: str


class KernelOverrides:
    """The rules in the ``overrides`` lists of config sections.

    A rule selects a kernel for the modules, the denoising steps and the requests that its
    conditions name. The last rule that applies selects the kernel. The caller builds each
    kernel that ``kernels`` lists, adds it with ``add``, and asks ``get`` for the kernel of a
    module. The object only matches rules: it does not build or run a kernel, and it keeps no
    state of a request.
    """

    def __init__(self, sections: Mapping[str, Any]):
        """Read the rules of each section.

        Args:
            sections: Config sections by name, for example ``{"attention_config": config}``.
                A section has an ``overrides`` list of rules.
        """
        self._rules = {
            name: _flatten_rules(section.overrides, _Rule("", None), "overrides")
            for name, section in sections.items()
        }
        # Step 0, and each step at which a step range of a rule starts or has ended. The rules
        # select the same kernels from one of these steps up to the next.
        steps = [
            bounds
            for rules in self._rules.values()
            for rule in rules
            for bounds in rule.steps or ()
        ]
        ends = (high + 1 for _, high in steps if high is not None)
        self._changes = tuple(sorted({0, *(low for low, _ in steps), *ends}))
        # Rows by the objects in them, so that rows with the same objects are one row.
        self._rows: Dict[frozenset, Dict[str, Any]] = {}
        self._tables: Dict[tuple, _StepTable] = {}

    def _row(
        self, section: str, step: Optional[int], inputs: frozenset, outputs: Optional[str]
    ) -> Dict[str, Any]:
        """Return the added object of each module on which a rule of ``section`` applies."""
        row: Dict[str, Any] = {}
        # The rules are in the order of the config, so the last rule that applies wins.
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
        self, modules: Sequence[str], section: str, without_steps: Collection[str] = ()
    ) -> Dict[str, Dict[RuleKernel, str]]:
        """Return the kernels that the rules of ``section`` can select on each module.

        The call checks the rules against the modules and indexes them for ``get``.

        Args:
            modules: Names of all modules that take a kernel of this section. A name starts
                with the name of its component, for example ``transformer.blocks.3.attn1``.
            section: Name of the config section.
            without_steps: Names of the modules that run outside the denoising steps. A rule
                with ``steps`` does not cover them.

        Returns:
            For each module, its ``RuleKernel`` entries in the order of the rules. The value of
            an entry is the place of the first rule that names it.

        Raises:
            ValueError: A rule covers no module, or it has no ``modules`` and the modules are
                in more than one list of blocks.
        """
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

    def add(self, module: str, kernel: Any, added: Any, section: str) -> None:
        """Keep ``added`` as the object that ``get`` returns for ``kernel`` on ``module``.

        Args:
            module: A module name of the ``kernels`` call.
            kernel: A ``RuleKernel`` (or raw kernel config) that ``kernels`` lists for the module.
            added: The object of the caller for this kernel. The caller defines its meaning.
            section: Name of the config section.

        Raises:
            ValueError: No rule selects ``kernel`` on ``module``.
        """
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
        # The tables hold the added objects.
        self._rows.clear()
        self._tables.clear()

    def added_for(self, module: str, section: str) -> List[Any]:
        """Return all added objects registered on ``module`` in ``section``."""
        seen: Dict[int, Any] = {}
        for rule in self._rules[section]:
            added = rule.added.get(module, _NOT_ADDED)
            if added is not _NOT_ADDED:
                seen.setdefault(id(added), added)
        return list(seen.values())

    def get(
        self,
        module: str,
        section: str,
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
        self, section: str, *, inputs: frozenset = frozenset(), outputs: Optional[str] = None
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


def register_cuda_graph_key(model: Any, runner: Any) -> None:
    """Give each set of kernels that the layers of ``model`` run its own CUDA graphs."""
    if getattr(model, "kernel_override_layers", None):
        runner.register_extra_key_fn(
            "kernel_overrides", lambda *args, **kwargs: model.kernel_override_key
        )
