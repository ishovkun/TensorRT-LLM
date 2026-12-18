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
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunner, CUDAGraphRunnerConfig
from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm.visual_gen.args import AttentionConfig
from tensorrt_llm.visual_gen.params import VisualGenParams

HIDDEN, HEADS, TOKENS, STEPS = 128, 2, 64, 4

QUANT = {"backend": "CUDNN", "quant_attention_config": {"qk_dtype": "fp8", "v_dtype": "fp8"}}
ALIASES = {"quant": QUANT, "plain": {"backend": "CUDNN"}, "trtllm": {"backend": "TRTLLM"}}


class _Block(nn.Module):
    def __init__(self, config: DiffusionModelConfig, cross: bool):
        super().__init__()
        self.attention = Attention(HIDDEN, HEADS, qkv_mode=QKVMode.FUSE_QKV, config=config)
        if cross:
            self.cross = Attention(HIDDEN, HEADS, qkv_mode=QKVMode.SEPARATE_QKV, config=config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.attention(hidden_states)


class _Transformer(BaseDiffusionModel):
    def __init__(self, config: DiffusionModelConfig, blocks: int, cross: bool, by_hand: dict):
        super().__init__(config)
        self.blocks = nn.ModuleList(
            _Block(
                config.model_copy(update={"attention": by_hand.get(index, config.attention)}), cross
            )
            for index in range(blocks)
        )
        generator = torch.Generator().manual_seed(0)
        for tensor in (*self.parameters(), *self.buffers()):
            if tensor.is_floating_point():
                tensor.data.copy_(torch.randn(tensor.shape, generator=generator) * 0.05)

    def forward(self, hidden_states: torch.Tensor, timestep=None) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return hidden_states


def _pipeline(attention: dict, blocks: int = 3, cross: bool = False, by_hand: dict | None = None):
    """A pipeline with one toy transformer. ``by_hand`` gives a kernel to single blocks."""
    attention = AttentionConfig(aliases=ALIASES, **attention)
    by_hand = {index: AttentionConfig(**kernel) for index, kernel in (by_hand or {}).items()}
    config = DiffusionModelConfig(
        component_name="transformer", attention=attention, attention_metadata_state={}
    )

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

    return Pipeline(
        DiffusionPipelineConfig(
            cuda_graph={"enable": False},
            attention=attention,
            model_configs={"transformer": config},
        )
    )


def _kernels(pipeline) -> list:
    """The backend and the recipe of each self-attention layer."""
    return [
        (block.attention.attn_backend, block.attention._attn.quant_attention_config is not None)
        for block in pipeline.transformer.blocks
    ]


def _run(pipeline, call=None) -> list:
    """Return the output of each denoising step."""
    call = call or pipeline.transformer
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


def _compile_blocks(pipeline) -> None:
    for index, block in enumerate(pipeline.transformer.blocks):
        pipeline.transformer.blocks[index] = torch.compile(block)


@functools.cache
def _references(compiled: bool) -> list:
    """The output of each step from a model that has the kernels of that step by construction."""
    outputs = []
    for step, by_hand in enumerate(BY_HAND):
        pipeline = _pipeline({"backend": "CUDNN"}, by_hand=by_hand)
        if compiled:
            _compile_blocks(pipeline)
        outputs.append(_run(pipeline)[step])
    return outputs


def _graph_forward(pipeline) -> CUDAGraphRunner:
    """Run the transformer under CUDA graphs, as the pipeline does."""
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    pipeline.transformer.forward = runner.wrap(pipeline.transformer.forward)
    return runner


class _Recompiles(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.count = 0

    def emit(self, record):
        self.count += record.getMessage().lower().startswith("recompiling function")


@pytest.mark.parametrize("mode", ["eager", "compiled", "cuda_graph"])
def test_each_step_and_layer_runs_the_kernel_of_its_rule(mode):
    references = _references(mode == "compiled")
    assert not torch.equal(references[2], references[0])
    pipeline = _pipeline(RULES)
    call, runner, recompiles = pipeline.transformer, None, _Recompiles()
    if mode == "compiled":
        _compile_blocks(pipeline)
    if mode == "cuda_graph":
        runner = _graph_forward(pipeline)
    try:
        for run in range(3):
            if run == 1:
                # Each kernel table has run one time. A later rebind must not compile again.
                torch._logging.set_logs(recompiles=True)
                logging.getLogger("torch._dynamo.guards").addHandler(recompiles)
            outputs = _run(pipeline, call)
            for step in range(STEPS):
                assert torch.equal(outputs[step], references[step]), f"run {run}, step {step}"
        assert recompiles.count == 0
        if mode == "cuda_graph":
            assert len(runner.graphs) == len({str(by_hand) for by_hand in BY_HAND})
    finally:
        logging.getLogger("torch._dynamo.guards").removeHandler(recompiles)
        torch._logging.set_logs()
        if runner is not None:
            runner.clear()


@pytest.mark.parametrize("mode", ["eager", "compiled", "cuda_graph"])
def test_tokens_of_a_call_select_its_kernel_after_the_first_call_with_its_shapes(mode):
    rule = {"tokens": f"{TOKENS}-", "kernel": "quant"}
    pipeline = _pipeline({"backend": "CUDNN", "overrides": [rule]})
    plain, quant = _pipeline({"backend": "CUDNN"}), _pipeline({"kernel": "quant"})
    if mode == "compiled":
        for each in (pipeline, plain, quant):
            _compile_blocks(each)
    runner = _graph_forward(pipeline) if mode == "cuda_graph" else None
    generator = torch.Generator().manual_seed(1)
    large, small = (
        torch.randn(1, tokens, HIDDEN, generator=generator, dtype=torch.bfloat16).cuda()
        for tokens in (TOKENS, TOKENS // 2)
    )
    try:
        with torch.inference_mode():
            for run in range(3):
                for hidden_states, reference in ((large, quant), (small, plain)):
                    # The first call with new input shapes measures its tokens.
                    expected = (plain if run == 0 else reference).transformer(hidden_states)
                    output = pipeline.transformer(hidden_states)
                    assert torch.equal(output, expected), f"run {run}, {hidden_states.shape}"
            assert not torch.equal(quant.transformer(large), plain.transformer(large))
        if runner is not None:
            # The plain kernels for each shape, and the quantized kernels for the large one.
            assert len(runner.graphs) == 3
    finally:
        if runner is not None:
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
    with pytest.raises(
        ValueError, match=r"'trtllm' cannot run.*2 layers: transformer.blocks.0.cross"
    ):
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


def test_warmup_runs_each_kernel_table():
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
