from __future__ import annotations

from types import SimpleNamespace

import pytest

from solar.backends.minimax_h3.assistant_weights import _map_block, convert_ostris_v3
from solar.errors import BackendContractError


def _source():
    torch = pytest.importorskip("torch")
    shapes = {
        "attn.qkv_proj": ((32, 5376), (21504, 32)),
        "attn.out_proj": ((32, 7168), (5376, 32)),
        "mlp.fc1": ((32, 5376), (28672, 32)),
        "mlp.fc2": ((32, 14336), (5376, 32)),
    }
    # Expanded views exercise full production shapes without 310 MB of input
    # allocation. Unique constants expose dropped/refiner-crossed mappings.
    result = {}
    for family, count in (("blocks", 50), ("token_refiner.blocks", 2)):
        for index in range(count):
            for suffix, dimensions in shapes.items():
                for side, shape in zip("AB", dimensions, strict=True):
                    value = (len(result) % 127 + 1) / 128
                    result[f"diffusion_model.{family}.{index}.{suffix}.lora_{side}.weight"] = (
                        torch.tensor(value, dtype=torch.bfloat16).expand(shape)
                    )
    return result


def _model():
    dimensions = {
        "attn.to_q": (5376, 7168),
        "attn.to_k": (5376, 7168),
        "attn.to_v": (5376, 7168),
        "attn.to_out.0": (7168, 5376),
        "ff.net.0.proj": (5376, 28672),
        "ff.net.2": (14336, 5376),
    }

    class Leaf:
        def __init__(self, inputs, outputs):
            self.in_features = inputs
            self.out_features = outputs

        @property
        def weight(self):
            raise AssertionError("conversion must not read or materialize model weights")

    modules = {}
    for family, count in (("transformer_blocks", 50), ("token_refiner.refiner_blocks", 2)):
        for index in range(count):
            prefix = f"{family}.{index}"
            modules[prefix] = SimpleNamespace()
            modules[f"{prefix}.attn"] = SimpleNamespace(fused_projections=False)
            for suffix, (inputs, outputs) in dimensions.items():
                modules[f"{prefix}.{suffix}"] = Leaf(inputs, outputs)
    return SimpleNamespace(named_modules=lambda: iter(modules.items()), modules=modules)


def test_complete_conversion_owned_unscaled_and_nonmutating():
    torch = pytest.importorskip("torch")
    source, model = _source(), _model()
    before = {name: (id(tensor), tensor._version) for name, tensor in source.items()}
    modules_before = {name: vars(module).copy() for name, module in model.modules.items()}
    result = convert_ostris_v3(state=source, model=model)
    assert len(source) == 416 and len(result) == 312
    assert sum(name.startswith("token_refiner.") for name in result) == 12
    for family, target_family, count in (
        ("blocks", "transformer_blocks", 50),
        ("token_refiner.blocks", "token_refiner.refiner_blocks", 2),
    ):
        for index in range(count):
            src = f"diffusion_model.{family}.{index}"
            dst = f"{target_family}.{index}"
            for original, target in (
                ("attn.qkv_proj", "attn.to_q"),
                ("attn.qkv_proj", "attn.to_k"),
                ("attn.qkv_proj", "attn.to_v"),
                ("attn.out_proj", "attn.to_out.0"),
                ("mlp.fc1", "ff.net.0.proj"),
                ("mlp.fc2", "ff.net.2"),
            ):
                pair = result[f"{dst}.{target}"]
                leaf = model.modules[f"{dst}.{target}"]
                assert pair["A"].shape == (32, leaf.in_features)
                assert pair["B"].shape == (leaf.out_features, 32)
                for side in "AB":
                    tensor = pair[side]
                    assert tensor.dtype == torch.bfloat16
                    assert not tensor.requires_grad
                    assert (
                        tensor.flatten()[0] == source[f"{src}.{original}.lora_{side}.weight"][0, 0]
                    )
    assert before == {name: (id(tensor), tensor._version) for name, tensor in source.items()}
    assert modules_before == {name: vars(module) for name, module in model.modules.items()}
    q, k = result["transformer_blocks.0.attn.to_q"], result["transformer_blocks.0.attn.to_k"]
    old = k["A"][0, 0].clone()
    q["A"].zero_()
    assert k["A"][0, 0] == old
    assert source["diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"][0, 0] == old


@pytest.mark.parametrize("kind", ["missing", "extra", "prefix", "refiner", "alpha", "nonstring"])
def test_reject_source_inventory(kind):
    source = _source()
    key = next(iter(source))
    if kind == "missing":
        del source[key]
    elif kind == "extra":
        source[key.replace("blocks.0", "blocks.50")] = source[key]
    elif kind == "prefix":
        source[key.removeprefix("diffusion_model.")] = source.pop(key)
    elif kind == "refiner":
        source = {k: v for k, v in source.items() if "token_refiner" not in k}
    elif kind == "alpha":
        source["diffusion_model.blocks.0.attn.qkv_proj.alpha"] = 32
    else:
        source[1] = source.pop(key)
    with pytest.raises(BackendContractError, match="416"):
        convert_ostris_v3(state=source, model=_model())


@pytest.mark.parametrize("kind", ["dtype", "rank", "shape", "nan", "inf", "meta", "not_tensor"])
def test_reject_source_factors(kind):
    torch = pytest.importorskip("torch")
    source = _source()
    key = next(iter(source))
    tensor = source[key]
    if kind == "dtype":
        tensor = tensor.float()
    elif kind == "rank":
        tensor = torch.zeros(16, 5376, dtype=torch.bfloat16)
    elif kind == "shape":
        tensor = torch.zeros(32, 5375, dtype=torch.bfloat16)
    elif kind in {"nan", "inf"}:
        tensor = tensor.clone()
        tensor[-1, -1] = float(kind)
    elif kind == "meta":
        tensor = torch.empty(tensor.shape, dtype=torch.bfloat16, device="meta")
    else:
        tensor = None
    source[key] = tensor
    with pytest.raises(BackendContractError, match="source"):
        convert_ostris_v3(state=source, model=_model())


@pytest.mark.parametrize(
    "kind",
    [
        "missing_block",
        "extra_block",
        "missing_refiner",
        "missing_leaf",
        "extra_leaf",
        "fused",
        "dimensions",
        "wrapped",
    ],
)
def test_reject_target_topology_and_dimensions(kind):
    model = _model()
    if kind == "missing_block":
        del model.modules["transformer_blocks.49"]
    elif kind == "extra_block":
        model.modules["transformer_blocks.50"] = SimpleNamespace()
    elif kind == "missing_refiner":
        del model.modules["token_refiner.refiner_blocks.1"]
    elif kind == "missing_leaf":
        del model.modules["token_refiner.refiner_blocks.1.ff.net.2"]
    elif kind == "extra_leaf":
        model.modules["other.attn.to_q"] = SimpleNamespace(in_features=5376, out_features=7168)
    elif kind == "fused":
        model.modules["transformer_blocks.0.attn"].fused_projections = True
    elif kind == "dimensions":
        model.modules["token_refiner.refiner_blocks.1.ff.net.2"].in_features = 1
    else:
        model.modules = {f"base_model.model.{k}": v for k, v in model.modules.items()}
        model.named_modules = lambda: iter(model.modules.items())
    with pytest.raises(BackendContractError, match=r"target|unfused"):
        convert_ostris_v3(state=_source(), model=model)


def test_small_attention_and_swiglu_outputs_and_input_gradients():
    torch = pytest.importorskip("torch")
    functional = torch.nn.functional
    generator = torch.Generator().manual_seed(47)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=generator) / 5

    hidden, inner, ffn, rank = 5, 8, 7, 3
    sizes = {
        "attn.qkv_proj": (hidden, 3 * inner),
        "attn.out_proj": (inner, hidden),
        "mlp.fc1": (hidden, 2 * ffn),
        "mlp.fc2": (ffn, hidden),
    }
    base = {name: rand(out, inp) for name, (inp, out) in sizes.items()}
    pairs = {
        name: {"A": rand(rank, inp), "B": rand(out, rank)} for name, (inp, out) in sizes.items()
    }
    mapped = _map_block(pairs=pairs)
    inputs = rand(2, 4, hidden).requires_grad_()
    other_inputs = inputs.detach().clone().requires_grad_()

    def apply(x, weight, pair):
        return functional.linear(x, weight) + functional.linear(
            functional.linear(x, pair["A"]), pair["B"]
        )

    def attend(q, k, v):
        q, k, v = (x.reshape(2, 4, 2, 4).transpose(1, 2) for x in (q, k, v))
        q = functional.rms_norm(q, (4,))
        k = functional.rms_norm(k, (4,))
        return functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)

    q, k, v = apply(inputs, base["attn.qkv_proj"], pairs["attn.qkv_proj"]).chunk(3, -1)
    original_attn = apply(attend(q, k, v), base["attn.out_proj"], pairs["attn.out_proj"])
    # Each third preserves head order; a raw-shard per-head reorder would fail.
    split = [
        apply(other_inputs, weight, mapped[f"attn.to_{name}"])
        for name, weight in zip("qkv", base["attn.qkv_proj"].chunk(3, 0), strict=True)
    ]
    converted_attn = apply(attend(*split), base["attn.out_proj"], mapped["attn.to_out.0"])
    gate, up = apply(inputs, base["mlp.fc1"], pairs["mlp.fc1"]).chunk(2, -1)
    original_ff = apply(functional.silu(gate) * up, base["mlp.fc2"], pairs["mlp.fc2"])
    gate_weight, up_weight = base["mlp.fc1"].chunk(2, 0)
    value, converted_gate = apply(
        other_inputs, torch.cat((up_weight, gate_weight), 0), mapped["ff.net.0.proj"]
    ).chunk(2, -1)
    converted_ff = apply(
        value * functional.silu(converted_gate), base["mlp.fc2"], mapped["ff.net.2"]
    )
    torch.testing.assert_close(original_attn, converted_attn)
    torch.testing.assert_close(original_ff, converted_ff)
    (original_attn.square().sum() + original_ff.square().sum()).backward()
    (converted_attn.square().sum() + converted_ff.square().sum()).backward()
    torch.testing.assert_close(inputs.grad, other_inputs.grad)
    assert inputs.grad.abs().sum() > 0


def test_peft_projection_dimensions_are_supported():
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model

    from solar.backends.minimax_h3.assistant_weights import _validate_targets

    model = _model()
    base = torch.nn.Sequential(torch.nn.Linear(5376, 7168, device="meta"))
    wrapped = get_peft_model(base, LoraConfig(r=2, lora_alpha=2, target_modules=["0"]))
    leaf = wrapped.get_base_model()[0]
    model.modules["transformer_blocks.0.attn.to_q"] = leaf
    _validate_targets(model=model)
