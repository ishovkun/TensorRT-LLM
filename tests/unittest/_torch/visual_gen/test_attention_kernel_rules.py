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
"""The rules of ``attention_config.overrides``: the config and the matching of the rules."""

import pytest

from tensorrt_llm._torch.visual_gen.kernel_override_binder import effective_attention_kernel
from tensorrt_llm._torch.visual_gen.kernel_override_matcher import KernelOverrideMatcher, RuleKernel
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    AttentionKernelConfig,
    AttentionKernelRule,
    VisualGenArgs,
    parse_int_range,
)

pytestmark = pytest.mark.cpu_only

SECTION = "attention_config"
PLAIN = {"backend": "FA4"}
CUDNN = {"backend": "CUDNN"}
SPARSE_CONFIG = {"algorithm": "skip_softmax", "target_sparsity": 0.5}
SPARSE = {"backend": "CUTEDSL", "sparse_attention_config": SPARSE_CONFIG}
ALIASES = {"plain": PLAIN, "cudnn": CUDNN, "sparse": SPARSE}


def _config(overrides, **fields):
    fields.setdefault("kernel", "plain")
    return AttentionConfig(aliases=ALIASES, overrides=overrides, **fields)


def _kernel(alias):
    return AttentionKernelConfig(**ALIASES[alias])


def _wan(layers=4, component="transformer"):
    return [
        f"{component}.blocks.{index}.{attn}"
        for index in range(layers)
        for attn in ("attn1", "attn2")
    ]


def _overrides(rules, modules=None, **more):
    """Return the rules object. The object that it has for a kernel is the alias of the kernel."""
    overrides = KernelOverrideMatcher({SECTION: _config(rules)})
    names = {_kernel(alias): alias for alias in ALIASES}
    for module, kernels in overrides.kernels(modules or _wan(), SECTION, **more).items():
        for spec in kernels:
            overrides.add(module, spec, names[spec.kernel], SECTION)
    return overrides


def _get(overrides, modules=None, **facts):
    return [overrides.get(module, SECTION, "default", **facts) for module in modules or _wan()]


# ---- The config ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, bounds", [(7, (7, 7)), ("7", (7, 7)), ("31-33", (31, 33)), ("10-", (10, None))]
)
def test_parse_int_range(value, bounds):
    assert parse_int_range(value) == bounds


@pytest.mark.parametrize("value", [-1, "a", "3-1", "-5", 1.5, True, "1-2-3", " 1"])
def test_rule_refuses_a_bad_range(value):
    with pytest.raises(ValueError):
        AttentionKernelRule(steps=[value], kernel="plain")


def test_config_without_new_fields_is_unchanged():
    config = AttentionConfig(backend="TRTLLM")
    assert (config.kernel, config.aliases, config.overrides) == (None, {}, [])
    assert AttentionConfig.model_validate(config.model_dump()).model_dump() == config.model_dump()


def test_config_replaces_each_alias_by_its_kernel():
    config = _config(
        [{"steps": ["10-"], "kernel": "sparse", "overrides": [{"layers": [1], "kernel": "plain"}]}]
    )
    assert config.kernel is None
    assert (config.backend, config.sparse_attention_config) == ("FA4", None)
    rule = config.overrides[0]
    assert rule.kernel == _kernel("sparse")
    assert rule.overrides[0].kernel == _kernel("plain")
    # The config loads again from its dump.
    assert AttentionConfig.model_validate(config.model_dump()).model_dump() == config.model_dump()


def test_rule_takes_a_kernel_in_place_of_an_alias():
    for rule in ({"layers": [1], "kernel": CUDNN}, AttentionKernelRule(layers=[1], kernel="cudnn")):
        config = AttentionConfig(backend="FA4", aliases=ALIASES, overrides=[rule])
        assert config.overrides[0].kernel == _kernel("cudnn")


def test_kernels_with_the_same_content_are_one_key():
    first, second = _kernel("sparse"), _kernel("sparse")
    assert first is not second and first == second and len({first, second}) == 1
    assert first != _kernel("plain")
    # The attention config can change after its construction, so it is not a key.
    with pytest.raises(TypeError):
        hash(_config([]))


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"kernel": "plain", "backend": "FA4"}, "backend cannot be set beside it"),
        ({"kernel": "none"}, "attention_config.kernel names the alias 'none'"),
        ({"overrides": [{"kernel": "none"}]}, r"overrides\[0\].kernel names the alias 'none'"),
        ({"overrides": [{"layers": [1]}]}, "has no kernel and no nested rules"),
        (
            {"overrides": [{"layers": [1], "overrides": [{"layers": [2], "kernel": "plain"}]}]},
            "repeats layers of a rule above it",
        ),
        ({"overrides": [{"tokens": "10-", "kernel": "plain"}]}, "tokens"),
        ({"overrides": [{"inputs": "action", "kernel": "plain"}]}, "inputs"),
        ({"overrides": [{"outputs": ["image"], "kernel": "plain"}]}, "outputs"),
        (
            {
                "backend": "TRTLLM",
                "quant_attention_config": {"ignore_steps": [0]},
                "aliases": {
                    **ALIASES,
                    "steps": {
                        "backend": "TRTLLM",
                        "quant_attention_config": {"ignore_steps": [1]},
                    },
                },
                "overrides": [{"layers": [0], "kernel": "steps"}],
            },
            "Multiple distinct ignore_steps",
        ),
        (
            {
                "backend": "CUTEDSL",
                "sparse_attention_config": {**SPARSE_CONFIG, "disabled_until_timestep": 0.9},
                "aliases": {
                    **ALIASES,
                    "dense": {
                        "backend": "CUTEDSL",
                        "sparse_attention_config": {
                            **SPARSE_CONFIG,
                            "disabled_until_timestep": 0.7,
                        },
                    },
                },
                "overrides": [{"layers": [0], "kernel": "dense"}],
            },
            "Multiple distinct disabled_until_timestep",
        ),
        (
            {
                "aliases": {
                    **ALIASES,
                    "vsa": {
                        "backend": "TRTLLM",
                        "sparse_attention_config": {"algorithm": "vsa", "vsa_sparsity": 0.5},
                    },
                },
                "overrides": [{"kernel": "vsa"}],
            },
            "selects Video Sparse Attention",
        ),
        # A value of the wrong type is an error of its field.
        ({"kernel": {"backend": "CUDNN"}}, "kernel"),
        ({"aliases": {"bad": "CUDNN"}, "kernel": "bad"}, "aliases.bad"),
        ({"aliases": ["plain"], "overrides": [{"kernel": "plain"}]}, "aliases"),
    ],
)
def test_config_refuses(fields, message):
    fields.setdefault("aliases", ALIASES)
    with pytest.raises(ValueError, match=message):
        AttentionConfig(**fields)


def test_overrides_compose_with_preexisting_exclusions_and_linear_ignore_steps():
    VisualGenArgs(
        quant_config={"quant_algo": "FP8", "dynamic": True, "ignore_steps": [0]},
        attention_config={
            "backend": "CUTEDSL",
            "sparse_attention_config": {
                "algorithm": "sol_attn",
                "disabled_until_timestep": 0.95,
                "dense_layers": [0],
            },
            "aliases": {
                **ALIASES,
                "quant_sched": {
                    "backend": "TRTLLM",
                    "quant_attention_config": {"ignore_steps": [0, 2], "ignore": ["blocks.0.*"]},
                },
            },
            # Because steps and layers are both set on the rule, ignore and ignore_steps on
            # quant_sched are overridden rather than conflicting.
            "overrides": [{"layers": [1], "steps": ["2-"], "kernel": "quant_sched"}],
        },
    )


def test_rule_kernel_clears_only_axes_that_rule_specifies():
    kernel = AttentionKernelConfig(
        backend="TRTLLM",
        quant_attention_config={
            "qk_dtype": "fp8",
            "v_dtype": "fp8",
            "ignore": ["a"],
            "ignore_steps": [0],
        },
        sparse_attention_config={
            "algorithm": "sol_attn",
            "disabled_until_timestep": 0.8,
            "dense_layers": [0],
        },
    )
    none_overridden = effective_attention_kernel(
        RuleKernel(kernel, override_layers=False, override_steps=False)
    )
    assert none_overridden == kernel

    layers_only = effective_attention_kernel(
        RuleKernel(kernel, override_layers=True, override_steps=False)
    )
    assert layers_only.quant_attention_config.ignore == []
    assert layers_only.quant_attention_config.ignore_steps == [0]
    assert layers_only.sparse_attention_config.dense_layers is None
    assert layers_only.sparse_attention_config.disabled_until_timestep == 0.8

    steps_only = effective_attention_kernel(
        RuleKernel(kernel, override_layers=False, override_steps=True)
    )
    assert steps_only.quant_attention_config.ignore == ["a"]
    assert steps_only.quant_attention_config.ignore_steps == []
    assert steps_only.sparse_attention_config.dense_layers == [0]
    assert steps_only.sparse_attention_config.disabled_until_timestep is None


# ---- The matching ----------------------------------------------------------------------


def test_no_rule_gives_the_default():
    overrides = _overrides([{"steps": ["10-"], "kernel": "sparse"}])
    assert set(_get(overrides, step=9)) == {"default"}
    assert set(_get(overrides)) == {"default"}
    # A module that the object does not know has no rule.
    assert overrides.get("transformer.other", SECTION, "default", step=12) == "default"


def test_step_ranges_select_each_step_and_the_steps_after_the_last_range():
    overrides = _overrides(
        [{"steps": ["2-3"], "kernel": "cudnn"}, {"steps": ["6-"], "kernel": "sparse"}]
    )
    selected = {step: set(_get(overrides, step=step)) for step in (0, 2, 3, 4, 5, 6, 7, 1000)}
    assert selected == {
        0: {"default"},
        2: {"cudnn"},
        3: {"cudnn"},
        4: {"default"},
        5: {"default"},
        6: {"sparse"},
        7: {"sparse"},
        1000: {"sparse"},
    }
    closed = _overrides([{"steps": ["2-3"], "kernel": "cudnn"}])
    assert set(_get(closed, step=1000)) == {"default"}
    with pytest.raises(ValueError, match="step -1 is negative"):
        _get(closed, step=-1)


def test_last_rule_wins_and_nested_rule_inherits():
    overrides = _overrides(
        [
            {
                "modules": "blocks.*.attn1",
                "steps": ["10-"],
                "kernel": "sparse",
                # The kernel of the nested rule has the content of the default kernel.
                "overrides": [{"layers": [1, "3-"], "kernel": "plain"}],
            },
            {"layers": [0], "steps": [12], "kernel": "cudnn"},
        ]
    )
    attn1 = [name for name in _wan() if name.endswith("attn1")]
    assert _get(overrides, attn1, step=9) == ["default"] * 4
    assert _get(overrides, attn1, step=10) == ["sparse", "plain", "sparse", "plain"]
    assert _get(overrides, attn1, step=12) == ["cudnn", "plain", "sparse", "plain"]
    attn2 = [name for name in _wan() if name.endswith("attn2")]
    assert _get(overrides, attn2, step=12) == ["cudnn", "default", "default", "default"]


def test_kernels_lists_the_kernels_of_each_module():
    rules = [{"layers": [1], "kernel": "sparse"}, {"layers": ["1-2"], "kernel": "sparse"}]
    kernels = KernelOverrideMatcher({SECTION: _config(rules)}).kernels(_wan(), SECTION)
    expected = RuleKernel(_kernel("sparse"), override_layers=True, override_steps=False)
    assert kernels["transformer.blocks.0.attn1"] == {}
    assert kernels["transformer.blocks.1.attn1"] == {expected: f"{SECTION}.overrides[0]"}
    assert kernels["transformer.blocks.2.attn1"] == {expected: f"{SECTION}.overrides[1]"}


def test_step_table_is_compact_for_large_step_bounds_and_rejects_unadded_kernel():
    overrides = _overrides([{"steps": ["1000000-"], "kernel": "sparse"}])
    table = overrides.table(SECTION)
    assert len(table.rows) == 2
    assert set(_get(overrides, step=999999)) == {"default"}
    assert set(_get(overrides, step=1000000)) == {"sparse"}

    unadded = KernelOverrideMatcher({SECTION: _config([{"layers": [1], "kernel": "sparse"}])})
    unadded.kernels(_wan(), SECTION)
    with pytest.raises(RuntimeError, match="was not added"):
        unadded.table(SECTION)


def test_modules_match_the_name_with_and_without_its_component():
    modules = _wan(2) + _wan(2, "transformer_2")
    overrides = _overrides(
        [
            {"modules": "blocks.*.attn1", "kernel": "cudnn"},
            {"modules": "transformer_2.blocks.1", "kernel": "sparse"},
        ],
        modules,
    )
    assert _get(overrides, modules) == [*["cudnn", "default"] * 3, "sparse", "sparse"]


def test_rule_without_modules_needs_one_list_of_blocks():
    rules = [{"layers": [1], "kernel": "cudnn"}]
    assert _get(_overrides(rules))[2:4] == ["cudnn", "cudnn"]
    with pytest.raises(ValueError, match="more than one list of blocks: transformer.blocks, "):
        _overrides(rules, _wan() + _wan(component="transformer_2"))


def test_steps_do_not_apply_to_a_module_without_steps():
    modules = ["transformer.und_layers.0.attn", "transformer.gen_layers.0.attn"]
    rules = [{"modules": "*", "steps": ["2-"], "kernel": "cudnn"}]
    overrides = _overrides(rules, modules, without_steps=modules[:1])
    assert _get(overrides, modules, step=3) == ["default", "cudnn"]
    assert not overrides.kernels(modules, SECTION, without_steps=modules[:1])[modules[0]]


@pytest.mark.parametrize(
    "rule, message",
    [
        ({"modules": "missing", "kernel": "cudnn"}, "modules entry 'missing' matches no module"),
        ({"layers": [7], "kernel": "cudnn"}, "has a layer number in 7-7"),
    ],
)
def test_kernels_refuses_a_rule_that_covers_no_module(rule, message):
    with pytest.raises(ValueError, match=message):
        _overrides([rule])


def test_add_and_get_refuse_a_kernel_without_a_rule_or_an_object():
    overrides = KernelOverrideMatcher({SECTION: _config([{"layers": [1], "kernel": "sparse"}])})
    overrides.kernels(_wan(), SECTION)
    with pytest.raises(ValueError, match="No rule of attention_config.overrides selects"):
        overrides.add("transformer.blocks.1.attn1", _kernel("cudnn"), "cudnn", SECTION)
    with pytest.raises(RuntimeError, match="was not added"):
        overrides.get("transformer.blocks.1.attn1", SECTION, "default")
    # An object that the caller adds after a get call is the result of the next get call.
    overrides.add("transformer.blocks.1.attn1", _kernel("sparse"), "sparse", SECTION)
    assert overrides.get("transformer.blocks.1.attn1", SECTION, "default") == "sparse"


def test_request_selects_rules_by_its_references_and_its_output():
    overrides = _overrides(
        [
            {"outputs": "image", "kernel": "cudnn"},
            {"inputs": ["image", "video"], "kernel": "sparse"},
        ]
    )
    image = frozenset(["image"])
    assert set(_get(overrides, outputs="video")) == {"default"}
    assert set(_get(overrides, outputs="image", inputs=image)) == {"cudnn"}
    assert set(_get(overrides, outputs="video", inputs=image | {"video", "audio"})) == {"sparse"}


def test_warmup_facts_give_each_set_of_kernels_of_a_request():
    overrides = _overrides(
        [
            {"steps": ["2-3"], "kernel": "sparse"},
            {"inputs": "image", "steps": [3], "kernel": "cudnn"},
            {"outputs": "image", "kernel": "cudnn"},
        ]
    )
    facts = overrides.warmup_facts("video")
    assert [(fact["step"], sorted(fact["inputs"])) for fact in facts] == [
        (None, []),
        (2, []),
        (3, ["image"]),
    ]
    assert {fact["outputs"] for fact in facts} == {"video"}
    assert [set(_get(overrides, **fact)) for fact in facts] == [{"default"}, {"sparse"}, {"cudnn"}]
    # The rule for images selects one kernel at each step of an image.
    assert len(overrides.warmup_facts("image")) == 1


def test_warmup_facts_join_the_steps_with_the_same_kernels():
    overrides = _overrides(
        [{"steps": ["0-1"], "kernel": "sparse"}, {"steps": ["4-5"], "kernel": "sparse"}]
    )
    assert [fact["step"] for fact in overrides.warmup_facts("video")] == [None, 0]
