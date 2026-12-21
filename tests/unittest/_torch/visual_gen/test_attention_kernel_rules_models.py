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
"""The rules of ``attention_config.overrides`` on small random transformers of each family."""

from types import SimpleNamespace

import pytest
import test_cosmos3_sim_transformer as sim_tests
import test_cosmos3_transformer as cosmos3_tests
import test_flux_transformer as flux_tests
import test_hunyuan_video1_5_transformer as hunyuan_tests
import test_ltx2_transformer as ltx2_tests
import test_wan_transformer as wan_tests
import torch

from tensorrt_llm._torch.visual_gen.attention.backends.sparse.vsa import (
    VSAMetadataBuilder,
    set_vsa_forward_context,
)
from tensorrt_llm._torch.visual_gen.config import (
    DiffusionModelConfig,
    create_attention_metadata_state,
)
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunner, CUDAGraphRunnerConfig
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer
from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux import FluxTransformer2DModel
from tensorrt_llm._torch.visual_gen.models.hunyuan_video1_5.transformer_hunyuan_video1_5 import (
    HunyuanVideo15Transformer3DModel,
)
from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.modality import Modality
from tensorrt_llm._torch.visual_gen.models.ltx2.transformer_ltx2 import LTXModel, LTXModelType
from tensorrt_llm._torch.visual_gen.models.qwen_image.transformer_qwen_image import (
    QwenImageTransformer2DModel,
)
from tensorrt_llm._torch.visual_gen.models.wan.transformer_wan import WanTransformer3DModel
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm.visual_gen.args import AttentionConfig, AttentionKernelConfig

DEVICE = "cuda"
QUANT = {"backend": "CUDNN", "quant_attention_config": {"qk_dtype": "fp8", "v_dtype": "fp8"}}
VSA = {"backend": "TRTLLM", "sparse_attention_config": {"algorithm": "vsa", "vsa_sparsity": 0.5}}
VC = {"backend": "TRTLLM", "quant_attention_config": {"algorithm": "vc_attention"}}
ALIASES = {
    "quant": QUANT,
    "cudnn": {"backend": "CUDNN"},
    "fa4": {"backend": "FA4"},
    "vanilla": {"backend": "VANILLA"},
    "trtllm": {"backend": "TRTLLM"},
}


@pytest.fixture(autouse=True)
def _release_gpu_memory():
    yield
    torch.cuda.empty_cache()


def _attention(**fields) -> AttentionConfig:
    return AttentionConfig(aliases=ALIASES, **fields)


class _Parent:
    """The kernel rules of the parent pipeline, on transformers without a pipeline."""

    kernel_overrides = None
    _kernel_table = None
    _kernel_row = None
    _warmup_kernel_facts = None
    _init_kernel_overrides = BasePipeline._init_kernel_overrides
    _select_kernels = BasePipeline._select_kernels
    _run_fixed_warmup_pass = BasePipeline._run_fixed_warmup_pass

    def _nccl_window_tensor_scope_anchor(self):
        return None

    def _run_warmup(self, *shape) -> None:
        """The warmup run of a pipeline. A test replaces it."""

    def __init__(self, **transformers):
        self.transformer_components = list(transformers)
        attention = next(iter(transformers.values())).model_config.attention
        self.pipeline_config = SimpleNamespace(attention=attention)
        vars(self).update(transformers)
        self._init_kernel_overrides()


def _layers(model) -> dict:
    """The attention layers that take kernel rules, by their PyTorch name."""
    return {name: m for name, m in model.named_modules() if hasattr(m, "bind_kernel")}


def _backends(model, suffix: str) -> list:
    return [layer.attn_backend for name, layer in _layers(model).items() if name.endswith(suffix)]


def _seed_weights(model) -> None:
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name and name.endswith(".weight"):
                parameter.fill_(1.0)
            elif parameter.numel() > 0:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.02)


def _with_attention(model_config, attention: AttentionConfig):
    model_config.attention = attention
    model_config.attention_metadata_state = create_attention_metadata_state()
    return model_config


def _kernels(model) -> dict:
    """The backend of each attention layer, and whether it runs quantized attention."""
    return {
        name: (
            layer.attn_backend,
            getattr(layer._attn, "quant_attention_config", None) is not None,
        )
        for name, layer in _layers(model).items()
    }


def _check_rule_against_kernels_bound_by_hand(
    build, forward, rule: dict, selected: set, default: str = "CUDNN"
) -> None:
    """A model with ``rule`` is the model whose ``selected`` layers got the kernel by hand."""
    model = build(_attention(backend=default, overrides=[rule]))
    _Parent(transformer=model)
    by_hand = build(_attention(backend=default))
    plain = _kernels(by_hand)
    for name in selected:
        layer = _layers(by_hand)[name]
        layer.bind_kernel(layer.build_kernel(AttentionKernelConfig(**ALIASES[rule["kernel"]])))
    assert _kernels(model) == _kernels(by_hand)
    assert {name for name, kernel in _kernels(model).items() if kernel != plain[name]} == selected
    output = forward(model)
    assert torch.isfinite(output.float()).all()
    assert torch.equal(output, forward(by_hand))
    assert not torch.equal(output, forward(build(_attention(backend=default))))


# ---- Wan ----------------------------------------------------------------------------------


def _wan(attention: AttentionConfig, layers: int = 3) -> WanTransformer3DModel:
    config = wan_tests.WAN_1_3B_CONFIG
    model_config = wan_tests._make_model_config(
        {
            **config,
            "num_layers": layers,
            "hidden_size": config["num_attention_heads"] * config["attention_head_dim"],
        }
    )
    model_config.attention = attention
    model_config.attention_metadata_state = create_attention_metadata_state()
    model = WanTransformer3DModel(model_config=model_config).to(DEVICE, dtype=torch.bfloat16).eval()
    _seed_weights(model)
    return model


def _wan_forward(model) -> torch.Tensor:
    hidden_states, timestep, text = wan_tests._transformer_inputs(DEVICE)
    with torch.inference_mode():
        return model(
            hidden_states=hidden_states,
            timestep=wan_tests._normalize_wan_timestep(timestep),
            encoder_hidden_states=text,
        )


def test_wan_rule_selects_layers_by_name_number_and_step():
    rule = {"modules": "blocks.*.attn1", "layers": ["1-"], "steps": ["1-"], "kernel": "quant"}
    model = _wan(_attention(backend="CUDNN", overrides=[rule]))
    assert sorted(_layers(model)) == [f"blocks.{n}.attn{k}" for n in range(3) for k in (1, 2)]
    rules = _Parent(transformer=model)

    plain = _wan(_attention(backend="CUDNN"))
    by_hand = _wan(_attention(backend="CUDNN"))
    for block in by_hand.blocks[1:]:
        block.attn1.bind_kernel(block.attn1.build_kernel(AttentionKernelConfig(**QUANT)))

    rules._select_kernels(step=0)
    assert torch.equal(_wan_forward(model), _wan_forward(plain))
    rules._select_kernels(step=1)
    quantized = [block.attn1._attn.quant_attention_config is not None for block in model.blocks]
    assert quantized == [False, True, True]
    assert all(block.attn2._attn.quant_attention_config is None for block in model.blocks)
    assert torch.equal(_wan_forward(model), _wan_forward(by_hand))
    assert not torch.equal(_wan_forward(by_hand), _wan_forward(plain))


def test_warmup_run_binds_its_kernels_before_its_first_call():
    rule = {"modules": "blocks.*.attn1", "steps": ["1-"], "kernel": "quant"}
    model = _wan(_attention(backend="CUDNN", overrides=[rule]), layers=1)
    rules = _Parent(transformer=model)
    attention = model.blocks[0].attn1
    quantized = []
    rules._run_warmup = lambda *shape: quantized.append(
        attention._attn.quant_attention_config is not None
    )
    rules._run_fixed_warmup_pass([(32, 32, 5)], 2)
    # One run for the steps before the rule, and one run for the steps of the rule.
    assert quantized == [False, True]
    # After the runs, the layer has the kernel of the last request again.
    assert attention._attn.quant_attention_config is None


def test_step_with_the_kernels_of_the_last_call_does_no_work_on_the_layers(monkeypatch):
    rule = {"modules": "blocks.*.attn1", "steps": ["2-"], "kernel": "quant"}
    model = _wan(_attention(backend="CUDNN", overrides=[rule]), layers=1)
    rules = _Parent(transformer=model)
    attention = model.blocks[0].attn1
    binds = []
    bind = attention.bind_kernel
    monkeypatch.setattr(attention, "bind_kernel", lambda kernel: (binds.append(1), bind(kernel)))

    def quantized(step):
        rules._select_kernels(step=step)
        return attention._attn.quant_attention_config is not None

    # Two denoising loops of one request. The second loop continues the step numbers.
    steps = [0, 1, 2, 3, None, 4, 5, None]
    assert [quantized(step) for step in steps] == [
        False,
        False,
        True,
        True,
        False,
        True,
        True,
        False,
    ]
    # The layers get a kernel only when the kernels change.
    assert len(binds) == 4
    with pytest.raises(ValueError, match="negative"):
        rules._select_kernels(step=-1)


def test_rule_with_vc_attention_adds_its_phase_to_the_graph_key():
    def key_parts(overrides):
        model = _wan(_attention(backend="CUDNN", overrides=overrides), layers=1)
        runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        model.register_cuda_graph_extra_key_fns(runner)
        return set(runner._extra_key_fns)

    nested = [{"steps": ["1-"], "overrides": [{"layers": [0], "kernel": VC}]}]
    assert "vc_smooth_phase" in key_parts(nested)
    assert "vc_smooth_phase" not in key_parts([{"kernel": "trtllm"}])


def test_request_facts_give_the_output_and_the_references_of_a_request():
    def facts(defaults, **fields):
        params = SimpleNamespace(
            num_frames=None,
            extra_params=None,
            image_reference=None,
            video_reference=None,
            audio_reference=None,
        )
        vars(params).update(fields)
        pipeline = SimpleNamespace(default_generation_params=defaults)
        return BasePipeline._request_kernel_facts(pipeline, params)

    video = {"num_frames": 93}
    assert facts(video)["outputs"] == "video"
    assert facts(video, num_frames=1)["outputs"] == "image"
    # A request for an image can have the default number of frames of a video.
    image = facts(video, num_frames=93, extra_params={"output_type": "image"})
    assert image["outputs"] == "image"
    assert facts(video, extra_params={"output_type": "pt"})["outputs"] == "video"
    assert facts({})["outputs"] == "image"
    assert facts(video, image_reference=["reference"])["inputs"] == frozenset({"image"})


def test_wan_cross_attention_refuses_a_kernel_that_it_replaces():
    message = r"runs the TRTLLM backend on \w+ \(1 layers: transformer.blocks.0.attn2\)"
    with pytest.raises(ValueError, match=message):
        _Parent(transformer=_wan(_attention(backend="CUDNN", overrides=[{"kernel": "trtllm"}]), 1))
    rule = {"modules": "blocks.*.attn1", "kernel": "trtllm"}
    model = _wan(_attention(backend="CUDNN", overrides=[rule]), 1)
    _Parent(transformer=model)
    assert (_backends(model, "attn1"), _backends(model, "attn2")) == (["TRTLLM"], ["CUDNN"])


def test_wan_rule_takes_layers_from_video_sparse_attention():
    rule = {"modules": "blocks.*.attn1", "layers": ["1-"], "kernel": "cudnn"}
    model = _wan(_attention(**VSA, overrides=[rule]))
    _Parent(transformer=model)
    assert _backends(model, "attn1") == ["TRTLLM", "CUDNN", "CUDNN"]
    gated = []
    for number, block in enumerate(model.blocks):
        block.to_gate_compress.register_forward_hook(lambda *_, number=number: gated.append(number))
    metadata = VSAMetadataBuilder().build(
        current_timestep=0,
        raw_latent_shape=tuple(wan_tests._transformer_inputs(DEVICE)[0].shape[2:]),
        patch_size=tuple(wan_tests.WAN_1_3B_CONFIG["patch_size"]),
        vsa_sparsity=VSA["sparse_attention_config"]["vsa_sparsity"],
        device=torch.device(DEVICE),
    )
    with set_vsa_forward_context(metadata):
        assert torch.isfinite(_wan_forward(model).float()).all()
    assert gated == [0]

    # With each layer on the rule, the model is the model without Video Sparse Attention.
    dense = _wan(_attention(**VSA, overrides=[{"kernel": "cudnn"}]))
    _Parent(transformer=dense)
    plain = _wan(_attention(backend="CUDNN"))
    plain.load_state_dict(dense.state_dict(), strict=False)
    assert torch.equal(_wan_forward(dense), _wan_forward(plain))


def test_wan_refuses_video_sparse_attention_in_a_rule():
    rule = {"modules": "blocks.*.attn1", "kernel": "vsa"}
    attention = AttentionConfig(backend="CUDNN", aliases={"vsa": VSA}, overrides=[rule])
    with pytest.raises(ValueError, match="only as the default kernel"):
        _wan(attention, 1)


def test_wan_with_two_transformers_needs_modules():
    def models(rule):
        attention = _attention(backend="CUDNN", overrides=[rule])
        return {"transformer": _wan(attention, 1), "transformer_2": _wan(attention, 1)}

    with pytest.raises(ValueError, match="transformer.blocks, transformer_2.blocks"):
        _Parent(**models({"steps": [1], "kernel": "quant"}))
    both = models({"modules": "blocks.*.attn1", "kernel": "quant"})
    _Parent(**both)
    one = models({"modules": "transformer_2.blocks.*.attn1", "kernel": "quant"})
    _Parent(**one)
    for transformers, expected in ((both, [True, True]), (one, [False, True])):
        quantized = [
            model.blocks[0].attn1._attn.quant_attention_config is not None
            for model in transformers.values()
        ]
        assert quantized == expected


# ---- Cosmos3 ------------------------------------------------------------------------------


def _cosmos3(attention: AttentionConfig) -> Cosmos3VFMTransformer:
    model_config = cosmos3_tests._load_model_config(cosmos3_tests._require_checkpoint())
    model_config.pretrained_config.num_hidden_layers = 2
    model_config.attention = attention
    model_config.attention_metadata_state = create_attention_metadata_state()
    model = Cosmos3VFMTransformer(model_config=model_config).to(DEVICE).eval()
    _seed_weights(model)
    model.post_load_weights()
    return model


def _cosmos3_forward(model) -> torch.Tensor:
    hidden_states, timestep, text_ids, text_mask, video_shape = cosmos3_tests._cosmos3_inputs(
        DEVICE, channels=model.model_config.pretrained_config.latent_channel
    )
    with torch.inference_mode():
        return model(
            hidden_states=hidden_states,
            timestep=timestep / 1000.0,
            raw_timestep=timestep,
            text_ids=text_ids,
            text_mask=text_mask,
            video_shape=video_shape,
        ).video


def test_cosmos3_rule_selects_one_tower():
    rules_on_both = [
        {"modules": "gen_layers", "steps": ["1-"], "layers": [1], "kernel": "fa4"},
        {"modules": "language_model", "steps": [0], "kernel": "fa4"},
    ]
    model = _cosmos3(_attention(backend="VANILLA", overrides=rules_on_both))
    assert sorted(_layers(model)) == [
        "gen_layers.0.cross_attention",
        "gen_layers.1.cross_attention",
        "language_model.layers.0.self_attn",
        "language_model.layers.1.self_attn",
    ]
    rules = _Parent(transformer=model)
    by_hand = _cosmos3(_attention(backend="VANILLA"))
    outputs, references = [], []
    for step in range(2):
        rules._select_kernels(step=step)
        outputs.append(_cosmos3_forward(model))
        if step == 1:
            layer = by_hand.gen_layers[1].cross_attention
            layer.bind_kernel(layer.build_kernel(AttentionKernelConfig(backend="FA4")))
        references.append(_cosmos3_forward(by_hand))
        # A rule on steps does not reach the tower that runs one time for a request.
        assert _backends(model, "self_attn") == ["VANILLA", "VANILLA"]
    assert _backends(model, "cross_attention") == ["VANILLA", "FA4"]
    for step in range(2):
        assert torch.equal(outputs[step], references[step]), f"step {step}"


@pytest.mark.parametrize(
    "rule, message",
    [
        ({"steps": [1], "kernel": "fa4"}, "more than one list of blocks.*gen_layers"),
        ({"modules": "gen_layers", "kernel": "trtllm"}, "runs the TRTLLM backend on VANILLA"),
    ],
)
def test_cosmos3_refuses(rule, message):
    with pytest.raises(ValueError, match=message):
        _Parent(transformer=_cosmos3(_attention(backend="VANILLA", overrides=[rule])))


# ---- Cosmos3 Sim --------------------------------------------------------------------------


def _sim(monkeypatch, attention: AttentionConfig, cuda_graphs: bool = False):
    """The tiny Sim transformer of the Sim tests with ``attention``, and its pipeline."""
    model_config = sim_tests._model_config("CUDNN")
    model_config.attention = attention
    model_config.attention_metadata_state = create_attention_metadata_state()
    monkeypatch.setattr(sim_tests, "_model_config", lambda backend: model_config)
    model = sim_tests.build_model("CUDNN")
    pipeline = sim_tests.make_sim_pipeline(model, cuda_graphs=cuda_graphs)
    pipeline.pipeline_config.attention = attention
    pipeline._init_kernel_overrides()
    return model, pipeline


def test_sim_rule_selects_the_kernel_of_each_step(monkeypatch):
    rule = {"modules": "gen_layers", "steps": ["2-"], "kernel": "cudnn"}
    model, pipeline = _sim(monkeypatch, _attention(backend="TRTLLM", overrides=[rule]))
    calls = []

    def record(raw_timestep, clean_pass=False, **kwargs):
        calls.append((clean_pass, _backends(model, "cross_attention")[0]))

    with sim_tests.hooked_forward_causal(model, record):
        out, _, _ = sim_tests.rollout(model, 9, seed=11, pipe=pipeline)
    assert torch.isfinite(out).all()
    steps = len(sim_tests.SIM_BLOCK["fixed_step_sampler_config"]["t_list"])
    denoise = [backend for clean_pass, backend in calls if not clean_pass]
    chunks = len(denoise) // steps
    assert chunks > 1
    assert denoise == (["TRTLLM"] * 2 + ["CUDNN"] * (steps - 2)) * chunks
    # The pass that writes the clean frames into the K/V cache runs outside the steps.
    assert {backend for clean_pass, backend in calls if clean_pass} == {"TRTLLM"}
    # The graphs of the chunk forward have the kernels of the layers in their key.
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    runner.wrap(model._forward_causal_core)
    assert "kernel_overrides" in runner._extra_key_fns


def test_sim_rule_under_cuda_graphs_gives_the_output_of_eager_mode(monkeypatch):
    rule = {"modules": "gen_layers", "steps": ["2-"], "kernel": "cudnn"}
    attention = _attention(backend="TRTLLM", overrides=[rule])
    model, pipeline = _sim(monkeypatch, attention)
    eager, _, _ = sim_tests.rollout(model, 9, seed=11, pipe=pipeline)
    model, pipeline = _sim(monkeypatch, attention, cuda_graphs=True)
    # The first request captures the graphs of each set of kernels. The second replays them.
    for request in range(2):
        graphed, _, _ = sim_tests.rollout(model, 9, seed=11, pipe=pipeline)
        torch.cuda.synchronize()
        sim_tests.assert_same_model_output(graphed, eager, label=f"request {request}")
    assert pipeline._cuda_graph_runners


def test_sim_refuses_a_kernel_without_the_kv_cache(monkeypatch):
    rule = {"modules": "gen_layers", "kernel": "vanilla"}
    with pytest.raises(ValueError, match="does not attend over the K/V cache"):
        _sim(monkeypatch, _attention(backend="TRTLLM", overrides=[rule]))


def test_sim_with_a_rule_checks_the_default_kernel_of_each_layer(monkeypatch):
    # The check of the Sim pipeline reads the kernel of layer 0, which the rule selects.
    rule = {"modules": "gen_layers", "layers": [0], "kernel": "cudnn"}
    message = "the default kernel of attention_config does not attend over the K/V cache"
    with pytest.raises(ValueError, match=message):
        _sim(monkeypatch, _attention(backend="VANILLA", overrides=[rule]))


# ---- HunyuanVideo 1.5, FLUX.1, LTX-2 and Qwen-Image: the transformer only ------------------


def _hunyuan(attention: AttentionConfig) -> HunyuanVideo15Transformer3DModel:
    model_config = hunyuan_tests._create_model_config({**hunyuan_tests.CONFIG, "num_layers": 2})
    model = HunyuanVideo15Transformer3DModel(_with_attention(model_config, attention))
    model = model.to(DEVICE, dtype=torch.bfloat16).eval()
    _seed_weights(model)
    return model


def _hunyuan_forward(model) -> torch.Tensor:
    names = (
        "hidden_states",
        "encoder_hidden_states",
        "image_embeds",
        "encoder_attention_mask",
        "encoder_hidden_states_2",
        "encoder_attention_mask_2",
        "timestep",
    )
    inputs = hunyuan_tests._make_inputs(hunyuan_tests.CONFIG, torch.bfloat16, DEVICE)
    with torch.inference_mode():
        output = model(**dict(zip(names, inputs)))
    return output["sample"] if isinstance(output, dict) else output


def test_hunyuan_video_rule_selects_a_layer_of_one_block_list():
    # The joint attention of this model gives a padding mask to its kernel.
    rule = {"modules": "transformer_blocks", "layers": [1], "kernel": "fa4"}
    _check_rule_against_kernels_bound_by_hand(
        _hunyuan, _hunyuan_forward, rule, {"transformer_blocks.1.attn"}, default="VANILLA"
    )


def _flux(attention: AttentionConfig) -> FluxTransformer2DModel:
    config = {**flux_tests.FLUX1_CONFIG, "num_layers": 1, "num_single_layers": 2}
    model_config = hunyuan_tests._create_model_config(config)
    model = FluxTransformer2DModel(_with_attention(model_config, attention))
    model = model.to(DEVICE, dtype=torch.bfloat16).eval()
    _seed_weights(model)
    return model


def _flux_forward(model) -> torch.Tensor:
    config = flux_tests.FLUX1_CONFIG
    generator = torch.Generator(device=DEVICE).manual_seed(0)

    def random(*shape):
        return torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16, generator=generator)

    with torch.inference_mode():
        output = model(
            hidden_states=random(1, 256, config["in_channels"]),
            encoder_hidden_states=random(1, 32, config["joint_attention_dim"]),
            pooled_projections=random(1, config["pooled_projection_dim"]),
            timestep=torch.tensor([500], device=DEVICE, dtype=torch.bfloat16),
            guidance=torch.tensor([3.5], device=DEVICE, dtype=torch.bfloat16),
            img_ids=torch.zeros(1, 256, 3, device=DEVICE),
            txt_ids=torch.zeros(1, 32, 3, device=DEVICE),
        )
    return output["sample"] if isinstance(output, dict) else output


def test_flux_rule_selects_a_layer_of_one_block_list():
    rule = {"modules": "single_transformer_blocks", "layers": [1], "kernel": "quant"}
    _check_rule_against_kernels_bound_by_hand(
        _flux, _flux_forward, rule, {"single_transformer_blocks.1.attn"}
    )


def test_flux_refuses_static_e4m3_attention_by_a_rule():
    static = {
        "backend": "CUTEDSL",
        "quant_attention_config": {
            "qk_dtype": "fp8",
            "v_dtype": "fp8",
            "v_scale_granularity": "per_tensor",
        },
    }
    rule = {"modules": "single_transformer_blocks", "kernel": "static"}
    attention = AttentionConfig(backend="CUDNN", aliases={"static": static}, overrides=[rule])
    with pytest.raises(ValueError, match="static CUTEDSL E4M3 attention"):
        _Parent(transformer=_flux(attention))


def _ltx2(attention: AttentionConfig) -> LTXModel:
    model_config = _with_attention(ltx2_tests._create_model_config(), attention)
    config = {**ltx2_tests.VIDEO_ONLY_CONFIG, "num_layers": 2}
    model = LTXModel(model_type=LTXModelType.VideoOnly, model_config=model_config, **config)
    model = model.to(DEVICE, dtype=torch.bfloat16).eval()
    _seed_weights(model)
    return model


def _ltx2_forward(model) -> torch.Tensor:
    config = ltx2_tests.VIDEO_ONLY_CONFIG
    generator = torch.Generator(device=DEVICE).manual_seed(0)

    def random(*shape):
        return torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16, generator=generator)

    context = random(1, 8, config["caption_channels"])
    positions = ltx2_tests._make_video_positions(1, 16, 1, 4, 4, torch.device(DEVICE))
    video = Modality(
        latent=random(1, 16, config["in_channels"]),
        timesteps=torch.tensor([0.5], device=DEVICE),
        positions=positions,
        context=context,
    )
    text_cache = model.prepare_text_cache(
        video_context=context, video_positions=positions, dtype=torch.bfloat16
    )
    with torch.inference_mode():
        return model(video=video, audio=None, text_cache=text_cache)[0]


def test_ltx2_rule_selects_the_self_attention_of_a_block():
    rule = {"modules": "transformer_blocks.*.attn1", "layers": [1], "kernel": "quant"}
    _check_rule_against_kernels_bound_by_hand(
        _ltx2, _ltx2_forward, rule, {"transformer_blocks.1.attn1"}
    )


def test_ltx2_stage_switch_keeps_the_kernel_of_a_rule():
    rule = {"modules": "transformer_blocks.*.attn1", "layers": [1], "kernel": "quant"}
    model = _ltx2(_attention(backend="CUDNN", overrides=[rule]))
    _Parent(transformer=model)
    layer = _layers(model)["transformer_blocks.1.attn1"]
    bound = layer._attn
    assert bound.quant_attention_config is not None
    layer.set_active_attn(is_stage2=False)
    assert layer._attn is bound


def test_qwen_image_mask_flags_follow_the_kernel_of_a_layer():
    rule = {"modules": "transformer_blocks", "steps": ["1-"], "kernel": "cudnn"}
    model_config = DiffusionModelConfig(
        device=DEVICE, attention=_attention(backend="VANILLA", overrides=[rule])
    )
    model_config.attention_metadata_state = create_attention_metadata_state()
    model = QwenImageTransformer2DModel(
        model_config=model_config,
        patch_size=2,
        in_channels=16,
        out_channels=4,
        num_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=16,
        axes_dims_rope=(4, 6, 6),
    )
    rules = _Parent(transformer=model)
    (layer,) = _layers(model).values()
    assert layer._supports_key_padding_mask
    rules._select_kernels(step=1)
    assert layer.attn_backend == "CUDNN"
    assert not layer._supports_key_padding_mask
    rules._select_kernels(step=0)
    assert layer._supports_key_padding_mask
