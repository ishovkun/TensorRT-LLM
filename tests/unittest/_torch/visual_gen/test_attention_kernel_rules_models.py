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
from tensorrt_llm._torch.visual_gen.attention.kernel_rules import AttentionKernelRules
from tensorrt_llm._torch.visual_gen.config import create_attention_metadata_state
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunner, CUDAGraphRunnerConfig
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer
from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux import FluxTransformer2DModel
from tensorrt_llm._torch.visual_gen.models.hunyuan_video1_5.transformer_hunyuan_video1_5 import (
    HunyuanVideo15Transformer3DModel,
)
from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.modality import Modality
from tensorrt_llm._torch.visual_gen.models.ltx2.transformer_ltx2 import LTXModel, LTXModelType
from tensorrt_llm._torch.visual_gen.models.wan.transformer_wan import WanTransformer3DModel
from tensorrt_llm.visual_gen.args import AttentionConfig

DEVICE = "cuda"
QUANT = {"backend": "CUDNN", "quant_attention_config": {"qk_dtype": "fp8", "v_dtype": "fp8"}}
VSA = {"backend": "TRTLLM", "sparse_attention_config": {"algorithm": "vsa", "vsa_sparsity": 0.5}}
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
    AttentionKernelRules({"transformer": model})
    by_hand = build(_attention(backend=default))
    plain = _kernels(by_hand)
    for name in selected:
        layer = _layers(by_hand)[name]
        layer.bind_kernel(layer.build_kernel(AttentionConfig(**ALIASES[rule["kernel"]])))
    assert _kernels(model) == _kernels(by_hand)
    assert {name for name, kernel in _kernels(model).items() if kernel != plain[name]} == selected
    output = forward(model)
    assert torch.isfinite(output.float()).all()
    assert torch.equal(output, forward(by_hand))
    assert not torch.equal(output, forward(build(_attention(backend=default))))


def _check_token_count_is_the_sequence_of(
    build, forward, layer: str, modules: str, default: str = "CUDNN", kernel: str = "quant"
) -> None:
    """A rule on tokens reads the sequence length that ``layer`` receives."""
    seen = []
    model = build(_attention(backend=default))
    _layers(model)[layer].register_forward_pre_hook(
        lambda module, args, kwargs: seen.append((args or [kwargs["hidden_states"]])[0].shape[1]),
        with_kwargs=True,
    )
    forward(model)
    for bound, applies in ((seen[0], True), (seen[0] + 1, False)):
        rule = {"modules": modules, "tokens": f"{bound}-", "kernel": kernel}
        model = build(_attention(backend=default, overrides=[rule]))
        AttentionKernelRules({"transformer": model})
        plain = _kernels(model)[layer]
        changed = []
        for _ in range(2):
            forward(model)
            changed.append(_kernels(model)[layer] != plain)
        # The first call measures the tokens. The rule applies from the second call.
        assert changed == [False, applies], f"tokens {seen[0]}, rule from {bound}"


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
    rules = AttentionKernelRules({"transformer": model})

    plain = _wan(_attention(backend="CUDNN"))
    by_hand = _wan(_attention(backend="CUDNN"))
    for block in by_hand.blocks[1:]:
        block.attn1.bind_kernel(block.attn1.build_kernel(AttentionConfig(**QUANT)))

    rules.set_step((0, 2))
    assert torch.equal(_wan_forward(model), _wan_forward(plain))
    rules.set_step((1, 2))
    quantized = [block.attn1._attn.quant_attention_config is not None for block in model.blocks]
    assert quantized == [False, True, True]
    assert all(block.attn2._attn.quant_attention_config is None for block in model.blocks)
    assert torch.equal(_wan_forward(model), _wan_forward(by_hand))
    assert not torch.equal(_wan_forward(by_hand), _wan_forward(plain))


def test_wan_cross_attention_refuses_a_kernel_that_it_replaces():
    with pytest.raises(ValueError, match=r"'trtllm' cannot run.*transformer.blocks.0.attn2"):
        AttentionKernelRules(
            {"transformer": _wan(_attention(backend="CUDNN", overrides=[{"kernel": "trtllm"}]), 1)}
        )
    rule = {"modules": "blocks.*.attn1", "kernel": "trtllm"}
    model = _wan(_attention(backend="CUDNN", overrides=[rule]), 1)
    AttentionKernelRules({"transformer": model})
    assert (_backends(model, "attn1"), _backends(model, "attn2")) == (["TRTLLM"], ["CUDNN"])


def test_wan_rule_takes_layers_from_video_sparse_attention():
    rule = {"modules": "blocks.*.attn1", "layers": ["1-"], "kernel": "cudnn"}
    model = _wan(_attention(**VSA, overrides=[rule]))
    AttentionKernelRules({"transformer": model})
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
    AttentionKernelRules({"transformer": dense})
    plain = _wan(_attention(backend="CUDNN"))
    plain.load_state_dict(dense.state_dict(), strict=False)
    assert torch.equal(_wan_forward(dense), _wan_forward(plain))


def test_wan_refuses_video_sparse_attention_in_an_alias():
    rule = {"modules": "blocks.*.attn1", "kernel": "vsa"}
    attention = AttentionConfig(backend="CUDNN", aliases={"vsa": VSA}, overrides=[rule])
    with pytest.raises(ValueError, match="only as the default kernel"):
        _wan(attention, 1)


def test_wan_with_two_transformers_needs_modules():
    def models(rule):
        attention = _attention(backend="CUDNN", overrides=[rule])
        return {"transformer": _wan(attention, 1), "transformer_2": _wan(attention, 1)}

    with pytest.raises(ValueError, match="transformer.blocks, transformer_2.blocks"):
        AttentionKernelRules(models({"steps": [1], "kernel": "quant"}))
    both = models({"modules": "blocks.*.attn1", "kernel": "quant"})
    AttentionKernelRules(both)
    one = models({"modules": "transformer_2.blocks.*.attn1", "kernel": "quant"})
    AttentionKernelRules(one)
    for transformers, expected in ((both, [True, True]), (one, [False, True])):
        quantized = [
            model.blocks[0].attn1._attn.quant_attention_config is not None
            for model in transformers.values()
        ]
        assert quantized == expected


def test_wan_token_count_is_the_sequence_of_the_self_attention():
    _check_token_count_is_the_sequence_of(
        lambda attention: _wan(attention, 1), _wan_forward, "blocks.0.attn1", "blocks.*.attn1"
    )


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
    rules = AttentionKernelRules({"transformer": model})
    by_hand = _cosmos3(_attention(backend="VANILLA"))
    outputs, references = [], []
    for step in range(2):
        rules.set_step((step, 2))
        outputs.append(_cosmos3_forward(model))
        if step == 1:
            layer = by_hand.gen_layers[1].cross_attention
            layer.bind_kernel(layer.build_kernel(AttentionConfig(backend="FA4")))
        references.append(_cosmos3_forward(by_hand))
        # A rule on steps does not reach the tower that runs one time for a request.
        assert _backends(model, "self_attn") == ["VANILLA", "VANILLA"]
    assert _backends(model, "cross_attention") == ["VANILLA", "FA4"]
    for step in range(2):
        assert torch.equal(outputs[step], references[step]), f"step {step}"


def test_cosmos3_token_count_is_the_sequence_of_the_generator():
    _check_token_count_is_the_sequence_of(
        _cosmos3,
        _cosmos3_forward,
        "gen_layers.0.cross_attention",
        "gen_layers",
        default="VANILLA",
        kernel="fa4",
    )


@pytest.mark.parametrize(
    "rule, message",
    [
        ({"steps": [1], "kernel": "fa4"}, "more than one list of blocks.*gen_layers"),
        ({"modules": "gen_layers", "kernel": "trtllm"}, "runs the TRTLLM backend on VANILLA"),
    ],
)
def test_cosmos3_refuses(rule, message):
    with pytest.raises(ValueError, match=message):
        AttentionKernelRules(
            {"transformer": _cosmos3(_attention(backend="VANILLA", overrides=[rule]))}
        )


# ---- Cosmos3 Sim --------------------------------------------------------------------------


def _sim(monkeypatch, attention: AttentionConfig):
    """The tiny Sim transformer of the Sim tests with ``attention``, and its pipeline."""
    model_config = sim_tests._model_config("CUDNN")
    model_config.attention = attention
    model_config.attention_metadata_state = create_attention_metadata_state()
    monkeypatch.setattr(sim_tests, "_model_config", lambda backend: model_config)
    model = sim_tests.build_model("CUDNN")
    pipeline = sim_tests.make_sim_pipeline(model)
    pipeline.attention_kernel_rules = AttentionKernelRules({"transformer": model})
    return model, pipeline


def test_sim_rule_selects_the_kernel_of_each_pass(monkeypatch):
    rule = {"modules": "gen_layers", "kernel": "cudnn"}
    model, pipeline = _sim(monkeypatch, _attention(backend="TRTLLM", overrides=[rule]))
    calls = []

    def record(raw_timestep, clean_pass=False, **kwargs):
        calls.append(_backends(model, "cross_attention")[0])

    with sim_tests.hooked_forward_causal(model, record):
        out, _, _ = sim_tests.rollout(model, 9, seed=11, pipe=pipeline)
    assert torch.isfinite(out).all()
    assert calls and set(calls) == {"CUDNN"}
    # The graphs of the chunk forward have the kernel table in their key.
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    runner.wrap(model._forward_causal_core)
    assert "attention_kernel_case" in runner._extra_key_fns


def test_sim_refuses_a_kernel_without_the_kv_cache(monkeypatch):
    rule = {"modules": "gen_layers", "kernel": "vanilla"}
    with pytest.raises(ValueError, match="does not attend over the K/V cache"):
        _sim(monkeypatch, _attention(backend="TRTLLM", overrides=[rule]))


# ---- HunyuanVideo 1.5, FLUX.1 and LTX-2: the transformer only ------------------------------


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
        AttentionKernelRules({"transformer": _flux(attention)})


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
