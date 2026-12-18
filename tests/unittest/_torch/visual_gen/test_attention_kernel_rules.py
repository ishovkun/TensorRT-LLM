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
"""The rules of ``attention_config.overrides``: the config and the selection of kernels."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tensorrt_llm._torch.visual_gen.attention.kernel_rules import AttentionKernelRules
from tensorrt_llm.visual_gen.args import AttentionConfig, VisualGenArgs, parse_int_range
from tensorrt_llm.visual_gen.params import VisualGenParams

pytestmark = pytest.mark.cpu_only

ALIASES = {
    "plain": {"backend": "FA4"},
    "cudnn": {"backend": "CUDNN"},
    "sparse": {
        "backend": "CUTEDSL",
        "sparse_attention_config": {"algorithm": "skip_softmax", "target_sparsity": 0.5},
    },
}


def _config(overrides, **fields):
    fields.setdefault("kernel", "plain")
    return AttentionConfig(aliases=ALIASES, overrides=overrides, **fields)


class _Layer(nn.Module):
    """An attention layer whose kernel is the backend name of its config."""

    def __init__(self, runs=("FA4", "CUDNN", "CUTEDSL"), once=False):
        super().__init__()
        self.kernel = "default"
        self.runs = runs
        self.runs_once_per_request = once

    def build_kernel(self, attention_config):
        if attention_config.backend not in self.runs:
            raise ValueError(f"no {attention_config.backend} here")
        return attention_config.backend

    def bind_kernel(self, kernel):
        bound, self.kernel = self.kernel, kernel
        return bound


class _Block(nn.Module):
    def __init__(self, **layers):
        super().__init__()
        for name, layer in layers.items():
            setattr(self, name, layer)

    def forward(self, hidden_states):
        return hidden_states


class _Model(nn.Module):
    def __init__(self, attention, **block_lists):
        super().__init__()
        self.model_config = SimpleNamespace(attention=attention)
        for name, blocks in block_lists.items():
            setattr(self, name, nn.ModuleList(blocks))

    def forward(self, **tokens):
        """Give each block list a sequence of its number of tokens."""
        for name, count in tokens.items():
            for block in getattr(self, name):
                block(torch.zeros(1, count, 4))

    def kernels(self):
        return {
            name: module.kernel
            for name, module in self.named_modules()
            if isinstance(module, _Layer)
        }


def _wan(attention, layers=4, attn2_runs=("FA4", "CUDNN", "CUTEDSL")):
    return _Model(
        attention,
        blocks=[_Block(attn1=_Layer(), attn2=_Layer(runs=attn2_runs)) for _ in range(layers)],
    )


def _rules(model, **more):
    return AttentionKernelRules({"transformer": model, **more})


# ---- The config ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, bounds",
    [(7, (7, 7)), ("31-33", (31, 33)), ("10-", (10, None)), ("0", (0, 0))],
)
def test_parse_int_range(value, bounds):
    assert parse_int_range(value) == bounds


@pytest.mark.parametrize("value", [-1, "a", "3-1", "-5", 1.5, True, "1-2-3", " 1"])
def test_rule_refuses_a_bad_range(value):
    with pytest.raises(ValueError):
        AttentionConfig(aliases=ALIASES, overrides=[{"steps": [value], "kernel": "plain"}])


def test_kernel_at_the_top_names_the_default_kernel():
    config = AttentionConfig(aliases=ALIASES, kernel="sparse")
    assert config.backend == "CUTEDSL"
    assert config.sparse_attention_config.target_sparsity == 0.5
    reloaded = AttentionConfig(**config.model_dump())
    assert reloaded.backend == "CUTEDSL" and reloaded.kernel == "sparse"


def test_config_without_new_fields_is_unchanged():
    config = AttentionConfig(backend="FA4")
    assert config.model_dump() == {
        "backend": "FA4",
        "quant_attention_config": None,
        "sparse_attention_config": None,
        "aliases": {},
        "kernel": None,
        "overrides": [],
    }


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"kernel": "plain", "backend": "FA4"}, "cannot be set beside it"),
        ({"kernel": "missing"}, "not in attention_config.aliases"),
        ({"overrides": [{"kernel": "missing"}]}, "not in attention_config.aliases"),
        ({"overrides": [{"steps": [1]}]}, "no kernel and no nested rules"),
        (
            {"overrides": [{"steps": [1], "overrides": [{"steps": [2], "kernel": "plain"}]}]},
            "repeats steps",
        ),
        ({"overrides": [{"tokens": "20000+", "kernel": "plain"}]}, "tokens"),
        ({"overrides": [{"inputs": "smell", "kernel": "plain"}]}, "inputs"),
        ({"overrides": [{"inputs": "action", "kernel": "plain"}]}, "inputs"),
        ({"overrides": [{"outputs": "audio", "kernel": "plain"}]}, "outputs"),
        ({"overrides": [{"step": [1], "kernel": "plain"}]}, "step"),
        (
            {
                "backend": "CUTEDSL",
                "sparse_attention_config": {
                    "algorithm": "skip_softmax",
                    "target_sparsity": 0.5,
                    "disabled_until_timestep": 0.5,
                },
                "overrides": [{"kernel": "plain"}],
            },
            "disabled_until_timestep",
        ),
        (
            {
                "aliases": {
                    "quant": {
                        "backend": "CUDNN",
                        "quant_attention_config": {"ignore_steps": [0]},
                    }
                },
                "overrides": [{"kernel": "quant"}],
            },
            "ignore_steps",
        ),
    ],
)
def test_config_refuses(fields, message):
    fields = {"aliases": ALIASES, **fields}
    with pytest.raises(ValueError, match=message):
        AttentionConfig(**fields)


def test_overrides_refuse_linear_ignore_steps():
    with pytest.raises(ValueError, match="attention_config.overrides"):
        VisualGenArgs(
            quant_config={"quant_algo": "FP8", "ignore_steps": [0]},
            attention_config=_config([{"kernel": "cudnn"}]),
        )


# ---- The selection of kernels --------------------------------------------------------------


def test_last_rule_wins_and_nested_rule_inherits():
    attention = _config(
        [
            {
                "steps": ["2-"],
                "kernel": "sparse",
                "overrides": [{"layers": [0, 3], "kernel": "plain"}],
            }
        ]
    )
    model = _wan(attention)
    rules = _rules(model)
    assert set(model.kernels().values()) == {"default"}
    rules.set_step((1, 4))
    assert set(model.kernels().values()) == {"default"}
    rules.set_step((2, 4))
    kernels = model.kernels()
    assert kernels["blocks.0.attn1"] == kernels["blocks.3.attn2"] == "default"
    assert kernels["blocks.1.attn1"] == kernels["blocks.2.attn2"] == "CUTEDSL"
    rules.set_step(None)
    assert set(model.kernels().values()) == {"default"}


def test_modules_select_by_pytorch_name():
    attention = _config([{"modules": "blocks.*.attn1", "kernel": "cudnn"}])
    model = _wan(attention)
    _rules(model)
    kernels = model.kernels()
    assert all(kernel == "CUDNN" for name, kernel in kernels.items() if name.endswith("attn1"))
    assert all(kernel == "default" for name, kernel in kernels.items() if name.endswith("attn2"))


def test_rule_without_modules_needs_one_block_list():
    def two_towers(overrides):
        attention = _config(overrides)
        return _Model(
            attention,
            gen_layers=[_Block(cross_attention=_Layer()) for _ in range(2)],
            und_layers=[_Block(self_attn=_Layer(once=True)) for _ in range(2)],
        )

    for rule in ({"steps": [1], "kernel": "cudnn"}, {"layers": [0], "kernel": "cudnn"}):
        with pytest.raises(ValueError, match="more than one list of blocks.*gen_layers"):
            _rules(two_towers([rule]))
    model = two_towers([{"modules": "*", "layers": [1], "kernel": "cudnn"}])
    _rules(model)
    assert model.kernels() == {
        "gen_layers.0.cross_attention": "default",
        "gen_layers.1.cross_attention": "CUDNN",
        "und_layers.0.self_attn": "default",
        "und_layers.1.self_attn": "CUDNN",
    }


def test_steps_do_not_apply_to_a_layer_that_runs_once_per_request():
    attention = _config(
        [
            {"modules": "und_layers", "kernel": "cudnn"},
            {"modules": ["gen_layers", "und_layers"], "steps": [0], "kernel": "sparse"},
        ]
    )
    model = _Model(
        attention,
        gen_layers=[_Block(cross_attention=_Layer())],
        und_layers=[_Block(self_attn=_Layer(once=True))],
    )
    rules = _rules(model)
    rules.set_step((0, 4))
    assert model.kernels() == {
        "gen_layers.0.cross_attention": "CUTEDSL",
        "und_layers.0.self_attn": "CUDNN",
    }


@pytest.mark.parametrize(
    "rule, message",
    [
        ({"modules": "block", "kernel": "cudnn"}, "matches no attention layer"),
        ({"layers": [9], "kernel": "cudnn"}, "layer number in 9-9"),
        ({"kernel": "cudnn"}, "blocks.0.attn2.*blocks.1.attn2"),
    ],
)
def test_rules_refuse_at_construction(rule, message):
    model = _wan(_config([rule]), layers=2, attn2_runs=("FA4",))
    with pytest.raises(ValueError, match=message):
        _rules(model)


def test_rule_with_the_default_alias_is_checked_and_shares_the_default_kernel():
    model = _wan(_config([{"kernel": "plain"}]), layers=1, attn2_runs=("CUDNN",))
    with pytest.raises(ValueError, match="'plain' cannot run"):
        _rules(model)
    model = _wan(_config([{"kernel": "plain"}]), layers=1)
    _rules(model)
    assert set(model.kernels().values()) == {"default"}


def test_request_selects_rules_by_its_references_and_frames():
    attention = _config(
        [
            {"outputs": "image", "kernel": "cudnn"},
            {"inputs": "video", "outputs": "video", "kernel": "sparse"},
        ]
    )
    model = _wan(attention, layers=1)
    rules = _rules(model)
    reference = [object()]
    expected = [
        (VisualGenParams(num_frames=81), "default"),
        (VisualGenParams(num_frames=1), "CUDNN"),
        (VisualGenParams(), "CUDNN"),
        (SimpleNamespace(num_frames=81, video_reference=reference), "CUTEDSL"),
        (SimpleNamespace(num_frames=81, image_reference=reference), "default"),
        (SimpleNamespace(num_frames=1, video_reference=reference), "CUDNN"),
        (None, "CUDNN"),
    ]
    for request, kernel in expected:
        rules.begin_request(request)
        assert set(model.kernels().values()) == {kernel}, request
    fields = {"image_reference", "video_reference", "audio_reference", "num_frames"}
    assert fields <= set(VisualGenParams.model_fields)


def test_tokens_of_a_transformer_call_select_rules_from_the_next_call():
    attention = _config([{"modules": "gen_layers", "tokens": "100-", "kernel": "sparse"}])
    model = _Model(
        attention,
        gen_layers=[_Block(cross_attention=_Layer()) for _ in range(2)],
        und_layers=[_Block(self_attn=_Layer(once=True))],
    )
    _rules(model)
    seen = []
    model.gen_layers[1].register_forward_pre_hook(
        lambda *_: seen.append(model.kernels()["gen_layers.1.cross_attention"])
    )
    # The tokens are those of the blocks that run at each step. The first call with a
    # number of tokens measures it.
    for tokens in (100, 100, 99, 99, 100):
        model(und_layers=500, gen_layers=tokens)
    assert seen == ["default", "CUTEDSL", "default", "default", "CUTEDSL"]
    assert not model.gen_layers[0]._forward_pre_hooks


def test_rules_without_tokens_put_no_hook_on_the_transformer():
    model = _wan(_config([{"steps": [1], "kernel": "cudnn"}]), layers=1)
    _rules(model)
    assert not model._forward_pre_hooks and not model._forward_hooks


def test_cases_number_the_kernel_tables_of_each_transformer():
    attention = _config(
        [
            {"modules": "transformer.blocks", "steps": ["2-"], "kernel": "sparse"},
            {"modules": "*", "steps": [3], "kernel": "cudnn"},
        ]
    )
    first, second = _wan(attention, layers=1), _wan(attention, layers=1)
    rules = _rules(first, transformer_2=second)
    seen = []
    for step in (0, 1, 2, 3, 0):
        rules.set_step((step, 4))
        seen.append((rules.case(first), rules.case(second)))
    assert seen == [(0, 0), (0, 0), (1, 0), (2, 1), (0, 0)]
    assert second.kernels()["blocks.0.attn1"] == "default"


def test_short_name_matches_in_each_transformer_and_long_name_in_one():
    attention = _config(
        [
            {"modules": "blocks.*.attn2", "kernel": "cudnn"},
            {"modules": "transformer_2.blocks.*.attn1", "kernel": "sparse"},
        ]
    )
    first, second = _wan(attention, layers=1), _wan(attention, layers=1)
    _rules(first, transformer_2=second)
    assert first.kernels() == {"blocks.0.attn1": "default", "blocks.0.attn2": "CUDNN"}
    assert second.kernels() == {"blocks.0.attn1": "CUTEDSL", "blocks.0.attn2": "CUDNN"}


def test_warmup_runs_each_kernel_table_of_the_request():
    attention = _config(
        [
            {"steps": ["2-5"], "tokens": "100-", "kernel": "sparse"},
            {"steps": ["4-"], "kernel": "cudnn"},
        ]
    )
    model = _wan(attention, layers=1)
    rules = _rules(model)

    def warmup(tokens):
        tables = []
        for _ in rules.warmup_cases(num_frames=81):
            for step in range(2):
                rules.set_step((step, 2))
                model(blocks=tokens)
                tables.append(model.kernels()["blocks.0.attn1"])
        return tables

    assert warmup(200) == ["default", "default", "CUTEDSL", "CUTEDSL", "CUDNN", "CUDNN"]
    assert warmup(50) == ["default", "default", "CUDNN", "CUDNN"]
    rules.set_step((2, 8))
    assert model.kernels()["blocks.0.attn1"] == "default"


def test_request_without_steps_or_calls_warns(monkeypatch):
    from tensorrt_llm.logger import logger

    attention = _config([{"steps": [1], "tokens": "100-", "kernel": "cudnn"}])
    rules = _rules(_wan(attention, layers=1))
    messages = []
    monkeypatch.setattr(
        logger, "warning_once", lambda message, *args, **kwargs: messages.append(message)
    )
    rules.begin_request()
    assert not messages
    rules.begin_request()
    assert ["no denoising step" in messages[0], "no transformer call" in messages[1]] == [True] * 2


def test_step_past_the_end_warns_once(caplog):
    model = _wan(_config([{"steps": ["10-"], "kernel": "cudnn"}]), layers=1)
    rules = _rules(model)
    from tensorrt_llm.logger import logger

    messages = []
    original = logger.warning
    logger.warning = lambda message, *args, **kwargs: messages.append(message)
    try:
        for _ in range(2):
            rules.set_step((0, 4))
        rules.set_step((0, 20))
    finally:
        logger.warning = original
    assert len(messages) == 1 and "starts at step 10" in messages[0]
