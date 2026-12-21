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
            name: self._flatten(section.overrides, _Rule("", None), "overrides")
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
        self._changes = sorted({0, *(low for low, _ in steps), *ends})
        # Rows by the objects in them, so that rows with the same objects are one row.
        self._rows: Dict[frozenset, Dict[str, Any]] = {}
        # For each section and kind of request, the row of each step up to the last change, then
        # the row of a call outside the steps. A later step uses the row of the last change.
        self._tables: Dict[tuple, List[Dict[str, Any]]] = {}

    def _flatten(self, rules: Sequence[Any], above: _Rule, where: str) -> List[_Rule]:
        flat = []
        for index, rule in enumerate(rules):
            here = above.nested(rule, f"{where}[{index}]")
            if rule.kernel is not None:
                flat.append(here)
            flat.extend(self._flatten(rule.overrides, here, f"{here.where}.overrides"))
        return flat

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

    def _table(
        self, section: str, inputs: frozenset, outputs: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Build the table of ``section`` for the requests with ``inputs`` and ``outputs``."""
        table: List[Dict[str, Any]] = []
        for start, end in itertools.pairwise((*self._changes, self._changes[-1] + 1)):
            table += [self._row(section, start, inputs, outputs)] * (end - start)
        table.append(self._row(section, None, inputs, outputs))
        self._tables[section, inputs, outputs] = table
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
    ) -> Dict[str, Dict[Any, str]]:
        """Return the kernels that the rules of ``section`` can select on each module.

        The call checks the rules against the modules and indexes them for ``get``.

        Args:
            modules: Names of all modules that take a kernel of this section. A name starts
                with the name of its component, for example ``transformer.blocks.3.attn1``.
            section: Name of the config section.
            without_steps: Names of the modules that run outside the denoising steps. A rule
                with ``steps`` does not cover them.

        Returns:
            For each module, its kernels in the order of the rules. The value of a kernel is
            the place of the first rule that names it.

        Raises:
            ValueError: A rule covers no module, or it has no ``modules`` and the modules are
                in more than one list of blocks.
        """
        named = [self._module(name) for name in modules]
        block_lists = sorted({module.block_list for module in named})
        kernels: Dict[str, Dict[Any, str]] = {module.name: {} for module in named}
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
            for module in covered:
                kernels[module.name].setdefault(rule.kernel, where)
        self._rows.clear()
        self._tables.clear()
        return kernels

    def add(self, module: str, kernel: Any, added: Any, section: str) -> None:
        """Keep ``added`` as the object that ``get`` returns for ``kernel`` on ``module``.

        Args:
            module: A module name of the ``kernels`` call.
            kernel: A kernel that ``kernels`` lists for the module.
            added: The object of the caller for this kernel. The caller defines its meaning.
            section: Name of the config section.

        Raises:
            ValueError: No rule selects ``kernel`` on ``module``.
        """
        covering = [
            rule for rule in self._rules[section] if module in rule.added and rule.kernel == kernel
        ]
        if not covering:
            raise ValueError(f"No rule of {section}.overrides selects this kernel on {module}.")
        for rule in covering:
            rule.added[module] = added
        # The tables hold the added objects.
        self._rows.clear()
        self._tables.clear()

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
        """Return the object that the caller added for the kernel that the rules select.

        Args:
            module: A module name of the ``kernels`` call.
            section: Name of the config section.
            default: The return value when no rule applies.
            step: Number of the denoising step, from 0, or None outside the steps.
            inputs: Media types that the request has as references.
            outputs: Output of the request: ``image`` or ``video``.
        """
        row = step_row(self.table(section, inputs=inputs, outputs=outputs), step)
        selected = row.get(module, default)
        if selected is _NOT_ADDED:
            raise RuntimeError(
                f"A rule of {section}.overrides selects a kernel on {module} that was not added."
            )
        return selected

    def table(
        self, section: str, *, inputs: frozenset = frozenset(), outputs: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Return the step table of ``section`` for the requests with ``inputs`` and ``outputs``.

        ``step_row`` gives the row of a step. A row has the added object of each module on
        which a rule applies. Steps with the same objects have the same row object. The
        object keeps one table for each kind of request.
        """
        kind = (section, inputs, outputs)
        return self._tables.get(kind) or self._table(*kind)

    def warmup_facts(self, outputs: str) -> List[Dict[str, Any]]:
        """Return the arguments of ``get`` for each set of kernels that the rules can select.

        A warmup run for each entry runs each kernel that a request with ``outputs`` can use.
        The run gives the entry to each ``get`` call, in place of its own step and inputs.

        Args:
            outputs: Output of the warmup request: ``image`` or ``video``.
        """
        media = sorted(
            {medium for rules in self._rules.values() for rule in rules for medium in rule.inputs}
        )
        subsets = itertools.chain.from_iterable(
            itertools.combinations(media, count) for count in range(len(media) + 1)
        )
        facts: Dict[tuple, Dict[str, Any]] = {}
        for inputs, step in itertools.product(map(frozenset, subsets), (None, *self._changes)):
            # Rows with the same objects are one row, so the rows identify the set of kernels.
            rows = tuple(id(self._row(section, step, inputs, outputs)) for section in self._rules)
            facts.setdefault(rows, {"step": step, "inputs": inputs, "outputs": outputs})
        return list(facts.values())


def step_row(table: List[Dict[str, Any]], step: Optional[int]) -> Dict[str, Any]:
    """Return the row of ``KernelOverrides.table`` for a denoising step, or for None."""
    if step is None:
        return table[-1]
    if step < 0:
        raise ValueError(f"The denoising step {step} is negative.")
    # The last row is for no step. A step after the last change has the row of that change.
    return table[min(step, len(table) - 2)]


def rule_kernels(section: Any) -> List[Any]:
    """Return the kernel of each rule in the ``overrides`` list of ``section``.

    The list has the kernels of the nested rules. It does not have the default kernel.
    """
    rules = list(getattr(section, "overrides", None) or ())
    for rule in rules:
        rules.extend(rule.overrides)
    return [rule.kernel for rule in rules if rule.kernel is not None]


def register_cuda_graph_key(model: Any, runner: Any) -> None:
    """Give each set of kernels that the layers of ``model`` run its own CUDA graphs.

    ``model`` is the owner of the function that ``runner`` wraps. The call does nothing for an
    owner without layers that a kernel rule covers. The pipeline keeps the key part in
    ``model.kernel_override_key``.
    """
    if getattr(model, "kernel_override_layers", None):
        runner.register_extra_key_fn(
            "kernel_overrides", lambda *args, **kwargs: model.kernel_override_key
        )
