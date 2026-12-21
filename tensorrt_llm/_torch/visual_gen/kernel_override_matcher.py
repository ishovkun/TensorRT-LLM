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


class StepTable(NamedTuple):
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


class KernelOverrideMatcher:
    """The rules in the ``overrides`` lists of config sections.

    A rule selects a kernel for the modules, the denoising steps and the requests that its
    conditions name. The last rule that applies selects the kernel. The caller adds an object
    for each kernel that ``kernels`` lists, and reads the selected objects from ``get`` or from
    the step table of a kind of request. The object only matches rules: it does not build,
    bind or run a kernel, and it keeps no state of a request.
    """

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
        # Step 0, and each step at which a step range of a rule starts or has ended.
        self._changes = tuple(sorted({0, *(low for low, _ in steps), *ends}))
        # Rows by the objects in them, so that rows with the same objects are one row.
        self._rows: Dict[frozenset, Dict[str, Any]] = {}
        # One step table for each section and kind of request.
        self._tables: Dict[tuple, StepTable] = {}
        # The kinds of request whose table has an added object for each kernel.
        self._checked: set = set()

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
        section: str,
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
        self._checked.clear()
        return kernels

    def add(self, module: str, kernel: Any, added: Any, section: str) -> None:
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
        self._checked.clear()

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
        selected = step_row(self._table(section, inputs, outputs), step).get(module, default)
        if selected is _NOT_ADDED:
            raise RuntimeError(
                f"A rule of {section}.overrides selects a kernel on {module} that was not added."
            )
        return selected

    def table(
        self,
        section: str,
        *,
        inputs: frozenset = frozenset(),
        outputs: Optional[str] = None,
    ) -> StepTable:
        """Return the step table of ``section`` for the requests with ``inputs`` and ``outputs``."""
        table = self._table(section, inputs, outputs)
        if (section, inputs, outputs) not in self._checked:
            for row in (*table.rows, table.outside):
                for name, added in row.items():
                    if added is _NOT_ADDED:
                        raise RuntimeError(
                            f"A rule of {section}.overrides selects a kernel on {name} that "
                            "was not added."
                        )
            self._checked.add((section, inputs, outputs))
        return table

    def _table(self, section: str, inputs: frozenset, outputs: Optional[str]) -> StepTable:
        kind = (section, inputs, outputs)
        table = self._tables.get(kind)
        if table is None:
            table = self._tables[kind] = StepTable(
                changes=self._changes,
                rows=tuple(self._row(section, step, inputs, outputs) for step in self._changes),
                outside=self._row(section, None, inputs, outputs),
            )
        return table

    def added(self, module: str, section: str) -> List[Any]:
        """Return the objects that the caller added for the rules that cover ``module``."""
        return [
            rule.added[module]
            for rule in self._rules[section]
            if rule.added.get(module, _NOT_ADDED) is not _NOT_ADDED
        ]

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


def step_row(table: StepTable, step: Optional[int]) -> Dict[str, Any]:
    """Return the row of ``KernelOverrideMatcher.table`` for a denoising step, or for None."""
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
