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
"""The rules of ``attention_config.overrides`` on the production attention layer and kernels."""

import functools
import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tensorrt_llm._torch.visual_gen.attention.attention import Attention, QKVMode
from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import fmha
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
    CUDAGraphRunner,
    CUDAGraphRunnerConfig,
    wrap_blocks_with_cuda_graphs,
)
from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm.visual_gen.args import AttentionConfig
from tensorrt_llm.visual_gen.params import VisualGenParams

HIDDEN, HEADS, TOKENS, STEPS = 128, 2, 64, 4

QUANT = {"backend": "CUDNN", "quant_attention_config": {"qk_dtype": "fp8", "v_dtype": "fp8"}}
ALIASES = {"quant": QUANT, "plain": {"backend": "CUDNN"}, "trtllm": {"backend": "TRTLLM"}}


class _Block(nn.Module):
    def __init__(self, config: DiffusionModelConfig, cross: bool, index: int = 0):
        super().__init__()
        self.attention = Attention(
            HIDDEN,
            HEADS,
            qkv_mode=QKVMode.FUSE_QKV,
            config=config,
            layer_idx=index,
            module_name=f"blocks.{index}.attention",
        )
        if cross:
            self.cross = Attention(
                HIDDEN,
                HEADS,
                qkv_mode=QKVMode.SEPARATE_QKV,
                config=config,
                layer_idx=index,
                module_name=f"blocks.{index}.cross",
            )

    def forward(self, hidden_states: torch.Tensor, timestep=None) -> torch.Tensor:
        return hidden_states + self.attention(hidden_states, timestep=timestep)


class _Transformer(BaseDiffusionModel):
    def __init__(self, config: DiffusionModelConfig, blocks: int, cross: bool, by_hand: dict):
        super().__init__(config)
        self.blocks = nn.ModuleList(
            _Block(
                config.model_copy(update={"attention": by_hand.get(index, config.attention)}),
                cross,
                index,
            )
            for index in range(blocks)
        )
        generator = torch.Generator().manual_seed(0)
        for tensor in (*self.parameters(), *self.buffers()):
            if tensor.is_floating_point():
                tensor.data.copy_(torch.randn(tensor.shape, generator=generator) * 0.05)

    def forward(self, hidden_states: torch.Tensor, timestep=None) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states, timestep=timestep)
        return hidden_states


def _pipeline(
    attention: dict,
    blocks: int = 3,
    cross: bool = False,
    by_hand: dict | None = None,
    pretrained_config: object | None = None,
    quant_config: object | None = None,
):
    """A pipeline with one toy transformer. ``by_hand`` gives a kernel to single blocks."""
    attention = dict(attention)
    aliases = {**ALIASES, **attention.pop("aliases", {})}
    attention = AttentionConfig(aliases=aliases, **attention)
    by_hand = {index: AttentionConfig(**kernel) for index, kernel in (by_hand or {}).items()}
    model_kwargs = {
        "component_name": "transformer",
        "attention": attention,
        "attention_metadata_state": {},
    }
    if pretrained_config is not None:
        model_kwargs["pretrained_config"] = pretrained_config
    if quant_config is not None:
        model_kwargs["quant_config"] = quant_config
        model_kwargs["dynamic_weight_quant"] = True
    config = DiffusionModelConfig(**model_kwargs)

    class Pipeline(BasePipeline):
        def _init_transformer(self):
            self.transformer = _Transformer(
                self.pipeline_config.model_configs["transformer"], blocks, cross, by_hand
            ).cuda()

        def infer(self, req):
            return _kernels(self)

        def _run_warmup(self, height, width, num_frames, steps):
            self.kernels_in_warmup.append([])
            for _ in self._profile_denoise_steps(range(steps)):
                self.kernels_in_warmup[-1].append(_kernels(self))

    pipe_kwargs = {
        "cuda_graph": {"enable": False},
        "attention": attention,
        "model_configs": {"transformer": config},
    }
    if quant_config is not None:
        pipe_kwargs["quant_config"] = quant_config
        pipe_kwargs["dynamic_weight_quant"] = True
    return Pipeline(DiffusionPipelineConfig(**pipe_kwargs))


def _kernels(pipeline) -> list:
    """The backend and the recipe of each self-attention layer."""
    return [
        (block.attention.attn_backend, block.attention._attn.quant_attention_config is not None)
        for block in pipeline.transformer.blocks
    ]


def _run(pipeline, call=None) -> list:
    """Return the output of each denoising step."""
    call = pipeline.transformer if call is None else call
    inputs = torch.randn(
        1, TOKENS, HIDDEN, generator=torch.Generator().manual_seed(1), dtype=torch.bfloat16
    ).cuda()
    outputs = []
    with torch.inference_mode():
        for step in range(STEPS):
            pipeline._publish_denoise_step((step, STEPS))
            outputs.append(call(inputs).clone())
    pipeline._publish_denoise_step(None)
    return outputs


# Blocks 1 and 2 run the quantized kernel from step 2 on; block 2 goes back at step 3.
RULES = {
    "backend": "CUDNN",
    "overrides": [
        {"layers": ["1-"], "steps": ["2-"], "kernel": "quant"},
        {"layers": [2], "steps": [3], "kernel": "plain"},
    ],
}
BY_HAND = [{}, {}, {1: QUANT, 2: QUANT}, {1: QUANT}]


MODES = [
    "eager",
    "compiled_blocks",
    "compiled_model",
    "cuda_graph",
    "compiled_blocks+cuda_graph",
    "block_cuda_graphs",
]


def _prepare(pipeline, mode: str):
    """Put the transformer in ``mode``. Return the forward call and the CUDA graph runners."""
    transformer = pipeline.transformer
    if "compiled_blocks" in mode:
        for index, block in enumerate(transformer.blocks):
            transformer.blocks[index] = torch.compile(block)
    if mode == "compiled_model":
        return torch.compile(transformer), []
    if mode == "block_cuda_graphs":
        return transformer, list(wrap_blocks_with_cuda_graphs(transformer, ["blocks"]).values())
    if "cuda_graph" in mode:
        # The whole forward under one runner, as the pipeline does.
        runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        transformer.forward = runner.wrap(transformer.forward)
        return transformer, [runner]
    return transformer, []


@functools.cache
def _references(compiled: bool) -> list:
    """The output of each step from a model that has the kernels of that step by construction."""
    outputs = []
    for step, by_hand in enumerate(BY_HAND):
        pipeline = _pipeline({"backend": "CUDNN"}, by_hand=by_hand)
        call, _ = _prepare(pipeline, "compiled_blocks" if compiled else "eager")
        outputs.append(_run(pipeline, call)[step])
    return outputs


class _Recompiles(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.count = 0

    def emit(self, record):
        self.count += record.getMessage().lower().startswith("recompiling function")


@pytest.mark.parametrize("mode", MODES)
def test_each_step_and_layer_runs_the_kernel_of_its_rule(mode):
    references = _references("compiled" in mode)
    assert not torch.equal(references[2], references[0])
    pipeline = _pipeline(RULES)
    call, runners = _prepare(pipeline, mode)
    recompiles = _Recompiles()
    try:
        for run in range(3):
            if run == 1:
                # Each set of kernels has run one time. A later rebind must not compile again.
                torch._logging.set_logs(recompiles=True)
                logging.getLogger("torch._dynamo.guards").addHandler(recompiles)
            outputs = _run(pipeline, call)
            for step in range(STEPS):
                assert torch.equal(outputs[step], references[step]), f"run {run}, step {step}"
        assert recompiles.count == 0
        # One graph for each set of kernels, and no capture after the first run.
        sets = len({str(by_hand) for by_hand in BY_HAND})
        assert all(len(runner.graphs) == sets for runner in runners)
    finally:
        logging.getLogger("torch._dynamo.guards").removeHandler(recompiles)
        torch._logging.set_logs()
        for runner in runners:
            runner.clear()


def test_pipeline_gives_each_request_to_the_rules():
    rule = {"inputs": "image", "outputs": "video", "kernel": "quant"}
    pipeline = _pipeline({"backend": "CUDNN", "overrides": [rule]})
    plain, quant = ("CUDNN", False), ("CUDNN", True)

    def kernels(**params):
        return pipeline.run_inference(SimpleNamespace(params=VisualGenParams(**params)))

    image = {"content": "frame.png", "format": "path"}
    assert kernels(num_frames=81) == [plain] * 3
    assert kernels(num_frames=81, image_reference=image) == [quant] * 3
    assert kernels(num_frames=1, image_reference=image) == [plain] * 3


def test_rule_is_refused_on_a_layer_that_replaces_its_backend():
    rule = {"kernel": "trtllm"}
    message = (
        r"attention_config.overrides\[0\]: Attention runs the TRTLLM backend on VANILLA "
        r"\(2 layers: transformer.blocks.0.cross, transformer.blocks.1.cross\)"
    )
    with pytest.raises(ValueError, match=message):
        _pipeline({"backend": "CUDNN", "overrides": [rule]}, blocks=2, cross=True)
    pipeline = _pipeline(
        {"backend": "CUDNN", "overrides": [{"modules": "blocks.*.attention", **rule}]},
        blocks=2,
        cross=True,
    )
    assert {block.attention.attn_backend for block in pipeline.transformer.blocks} == {"TRTLLM"}
    assert {block.cross.attn_backend for block in pipeline.transformer.blocks} == {"CUDNN"}
    # The default kernel keeps the replacement of the layer.
    pipeline = _pipeline({"backend": "TRTLLM"}, blocks=1, cross=True)
    assert pipeline.transformer.blocks[0].cross.attn_backend == "VANILLA"


def test_rules_give_the_output_of_the_ignore_steps_switch():
    quant = {**QUANT["quant_attention_config"], "ignore_steps": [0, 2]}
    old = _run(_pipeline({"backend": "CUDNN", "quant_attention_config": quant}))
    new = _run(_pipeline({"kernel": "quant", "overrides": [{"steps": [0, 2], "kernel": "plain"}]}))
    assert not torch.equal(old[0], old[1])
    for step in range(STEPS):
        assert torch.equal(old[step], new[step]), f"step {step}"


def test_rule_kernel_with_the_settings_of_the_default_kernel_shares_its_compiled_kernel():
    rule = {"layers": [1], "steps": ["1-"], "kernel": {"backend": "CUTEDSL"}}
    pipeline = _pipeline({"backend": "CUTEDSL", "overrides": [rule]}, blocks=2)
    layer = pipeline.transformer.blocks[1].attention
    default = layer.kernel
    outputs, compiled = [], 0
    with torch.inference_mode():
        inputs = torch.randn(1, TOKENS, HIDDEN, dtype=torch.bfloat16).cuda()
        for step in range(2):
            pipeline.kernel_overrides.select(step=step)
            outputs.append(pipeline.transformer(inputs).clone())
            if step == 0:
                assert layer.kernel is default
                compiled = len(fmha._COMPILE_CACHE)
    assert layer.kernel is not default and layer.attn_backend == "CUTEDSL"
    assert compiled and len(fmha._COMPILE_CACHE) == compiled
    assert torch.equal(outputs[0], outputs[1])
    pipeline.kernel_overrides.select(step=None)
    assert layer.kernel is default


def test_warmup_runs_each_set_of_kernels():
    pipeline = _pipeline(RULES)
    pipeline.kernels_in_warmup = []
    pipeline._run_warmup_pass([(64, 64, 1)], 2)
    plain, quant = ("CUDNN", False), ("CUDNN", True)
    assert pipeline.kernels_in_warmup == [
        [[plain, plain, plain]] * 2,
        [[plain, quant, quant]] * 2,
        [[plain, quant, plain]] * 2,
    ]
    assert _kernels(pipeline) == [plain, plain, plain]


def test_checkpoint_sparse_schedule_fallback_and_precedence():
    ckpt = SimpleNamespace(
        sparse_attention_config={
            "ignore": ["blocks.0.*"],
            "config_groups": {
                "group_0": {
                    "algorithm": "skip_softmax",
                    "disabled_until_timestep": 0.8,
                    "target_sparsity": 0.5,
                    "threshold_scale_factor": {
                        "formula": "exp(log_a + b * target_sparsity)",
                        "coefficients": {"log_a": -10.0, "b": 2.0},
                    },
                }
            },
        }
    )
    skip_alias = {
        "backend": "CUTEDSL",
        "sparse_attention_config": {"algorithm": "skip_softmax", "target_sparsity": 0.5},
    }

    # Rule omits steps -> falls back on checkpoint disabled_until_timestep, overrides ignore on
    # explicitly targeted layer 0, and registers sparse_attn_phase on CUDA graphs.
    by_layer = _pipeline(
        {
            "backend": "CUDNN",
            "aliases": {"skip": skip_alias},
            "overrides": [{"layers": [0], "kernel": "skip"}],
        },
        blocks=2,
        pretrained_config=ckpt,
    )
    layer0 = by_layer.transformer.blocks[0].attention
    assert layer0.sparse_params is not None
    assert layer0.sparse_params.scheduler.disabled_until_timestep == 0.8
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    by_layer.transformer.register_cuda_graph_extra_key_fns(runner)
    assert "sparse_attn_phase" in runner._extra_key_fns

    # Rule specifies steps and omits layers -> overrides disabled_until_timestep, falls back on
    # checkpoint ignore list for layer 0.
    by_step = _pipeline(
        {
            "backend": "CUDNN",
            "aliases": {"skip": skip_alias},
            "overrides": [{"steps": ["1-"], "kernel": "skip"}],
        },
        blocks=2,
        pretrained_config=ckpt,
    )
    by_step.kernel_overrides.select(step=1)
    assert by_step.transformer.blocks[0].attention.sparse_params is None
    assert by_step.transformer.blocks[1].attention.sparse_params is not None
    assert (
        by_step.transformer.blocks[1].attention.sparse_params.scheduler.disabled_until_timestep
        is None
    )
    runner_step = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    by_step.transformer.register_cuda_graph_extra_key_fns(runner_step)
    assert "sparse_attn_phase" not in runner_step._extra_key_fns


def test_quant_ignore_steps_fallback_and_precedence():
    quant_with_ignore_steps = {
        "backend": "CUDNN",
        "quant_attention_config": {"qk_dtype": "fp8", "v_dtype": "fp8", "ignore_steps": [0, 2]},
    }
    # Default kernel uses ignore_steps=[0, 2]; rule on layer 1 specifies steps=["2-"] so step 2
    # runs quantized on layer 1 while layer 0 falls back on ignore_steps=[0, 2].
    pipeline = _pipeline(
        {
            **quant_with_ignore_steps,
            "aliases": {"quant_sched": quant_with_ignore_steps},
            "overrides": [{"layers": [1], "steps": ["2-"], "kernel": "quant_sched"}],
        },
        blocks=2,
    )
    enabled_by_step = []
    for step in range(STEPS):
        pipeline._publish_denoise_step((step, STEPS))
        enabled_by_step.append(
            [
                block.attention.attention_quantization_enabled
                for block in pipeline.transformer.blocks
            ]
        )
    pipeline._publish_denoise_step(None)
    assert enabled_by_step == [
        [False, False],  # step 0: default kernel ignores quant on both
        [True, True],  # step 1: default kernel quantizes both
        [False, True],  # step 2: layer 0 falls back on ignore_steps; layer 1 rule overrides steps
        [True, True],  # step 3: both quantized
    ]


def test_linear_ignore_steps_composes_with_overrides():
    from tensorrt_llm.quantization.mode import QuantAlgo
    from tensorrt_llm.visual_gen.args import LinearQuantConfig

    pipeline = _pipeline(
        RULES,
        quant_config=LinearQuantConfig(quant_algo=QuantAlgo.FP8, ignore_steps=[0]),
    )
    assert "transformer" in pipeline._transformer_quant_dispatchers
    seen = []
    for step in range(STEPS):
        pipeline._publish_denoise_step((step, STEPS))
        seen.append((pipeline.transformer.model_config.dynamic_weight_quant, _kernels(pipeline)))
    pipeline._publish_denoise_step(None)
    plain, quant = ("CUDNN", False), ("CUDNN", True)
    assert seen == [
        (False, [plain, plain, plain]),
        (True, [plain, plain, plain]),
        (True, [plain, quant, quant]),
        (True, [plain, quant, plain]),
    ]
