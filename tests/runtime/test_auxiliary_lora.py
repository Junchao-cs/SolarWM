"""CPU contracts for registered, frozen auxiliary low-rank branches."""

from __future__ import annotations

import copy
import inspect
import subprocess
import sys

import pytest

from solar.runtime.auxiliary_lora import AuxiliaryLoRAController, attach_auxiliary_lora


def _pairs(torch):
    return {
        "A": torch.tensor([[1.0, 2.0, -1.0], [0.5, -2.0, 3.0]]),
        "B": torch.tensor([[1.0, -1.0], [2.0, 0.5]]),
    }


def test_import_does_not_load_torch_or_peft():
    code = """
import sys
class BlockHeavyImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'peft'}:
            raise AssertionError(f'heavy import: {fullname}')
sys.meta_path.insert(0, BlockHeavyImports())
from solar.runtime.auxiliary_lora import AuxiliaryLoRAController, attach_auxiliary_lora
assert AuxiliaryLoRAController().enabled
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


def test_public_api_is_keyword_only():
    assert all(
        p.kind == inspect.Parameter.KEYWORD_ONLY
        for p in inspect.signature(attach_auxiliary_lora).parameters.values()
    )
    assert inspect.signature(AuxiliaryLoRAController.set_enabled).parameters["enabled"].kind == (
        inspect.Parameter.KEYWORD_ONLY
    )


@pytest.mark.parametrize("scale", [0.0, 0.75, -1.5])
def test_output_gradients_frozen_registration_and_unchanged_base_state(scale):
    torch = pytest.importorskip("torch")
    torch.manual_seed(10)
    model = torch.nn.Sequential(torch.nn.Linear(3, 2))
    old_parameters = dict(model.named_parameters())
    old_state = copy.deepcopy(model.state_dict())
    pair = _pairs(torch)
    pair["A"].requires_grad_()
    pair["B"].requires_grad_()
    controller = attach_auxiliary_lora(model=model, pairs={"0": pair}, scale=scale)
    assert controller.enabled
    branch = model[0]._auxiliary_lora
    assert isinstance(branch, torch.nn.Module)
    assert dict(model.named_modules())["0._auxiliary_lora"] is branch
    assert dict(model.named_parameters())["0._auxiliary_lora.A"] is branch.A
    assert dict(model.named_parameters())["0._auxiliary_lora.B"] is branch.B
    for name, parameter in old_parameters.items():
        assert dict(model.named_parameters())[name] is parameter
        torch.testing.assert_close(model.state_dict()[name], old_state[name])
    assert set(model.state_dict()) == set(old_state) | {
        "0._auxiliary_lora.A",
        "0._auxiliary_lora.B",
    }
    assert all(not p.requires_grad for p in branch.parameters())

    x = torch.randn(2, 4, 3, requires_grad=True)
    actual = model(x)
    reference_x = x.detach().clone().requires_grad_()
    reference_weight = model[0].weight.detach().clone().requires_grad_()
    reference_bias = model[0].bias.detach().clone().requires_grad_()
    expected = torch.nn.functional.linear(reference_x, reference_weight, reference_bias)
    expected = expected + scale * ((reference_x @ pair["A"].detach().T) @ pair["B"].detach().T)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(model[0].weight.grad, reference_weight.grad)
    torch.testing.assert_close(model[0].bias.grad, reference_bias.grad)
    assert branch.A.grad is None and branch.B.grad is None
    assert pair["A"].grad is None and pair["B"].grad is None


def test_input_gradient_survives_fully_frozen_model():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(3, 2, bias=False).requires_grad_(False)
    pair = _pairs(torch)
    attach_auxiliary_lora(model=model, pairs={"": pair}, scale=2.0)
    x = torch.ones(4, 3, requires_grad=True)
    model(x).sum().backward()
    expected = (model.weight + 2 * pair["B"] @ pair["A"]).sum(dim=0).expand_as(x)
    torch.testing.assert_close(x.grad, expected)
    assert all(p.grad is None for p in model.parameters())


def test_disabled_nested_exception_restores_and_preserves_other_adapters():
    torch = pytest.importorskip("torch")

    class AdapterLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = torch.nn.Linear(3, 2)
            self.lora_A = torch.nn.Linear(3, 1, bias=False)
            self.lora_B = torch.nn.Linear(1, 2, bias=False)
            self.in_features, self.out_features = 3, 2
            self.disable_adapters = False

        @property
        def weight(self):
            return self.base_layer.weight

        def forward(self, x):
            output = self.base_layer(x)
            if not self.disable_adapters:
                output = output + self.lora_B(self.lora_A(x))
            return output

    model = AdapterLinear()
    x = torch.ones(2, 3, requires_grad=True)
    baseline = model(x)
    controller = attach_auxiliary_lora(model=model, pairs={"": _pairs(torch)}, scale=1.0)
    assert not torch.equal(model(x), baseline)
    with pytest.raises(RuntimeError, match="inside"), controller.disabled():
        torch.testing.assert_close(model(x=x), baseline)
        assert not model.disable_adapters
        with controller.disabled():
            assert not controller.enabled
        assert not controller.enabled
        raise RuntimeError("inside")
    assert controller.enabled
    controller.set_enabled(enabled=False)
    with controller.disabled():
        pass
    assert not controller.enabled
    with pytest.raises(ValueError, match="bool"):
        controller.set_enabled(enabled=1)
    model(x).sum().backward()
    assert model.lora_A.weight.grad is not None
    assert model.lora_B.weight.grad is not None


@pytest.mark.parametrize("autocast", [False, True])
def test_bfloat16_output_and_input_gradients(autocast):
    torch = pytest.importorskip("torch")
    dtype = torch.float32 if autocast else torch.bfloat16
    model = torch.nn.Linear(3, 2, bias=False).to(dtype=dtype)
    pair = _pairs(torch)
    attach_auxiliary_lora(model=model, pairs={"": pair}, scale=0.5)
    x = torch.tensor([[1.0, 0.5, -2.0]], dtype=dtype, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        baseline = torch.nn.functional.linear(x, model.weight)
        residual = (
            torch.nn.functional.linear(torch.nn.functional.linear(x.float(), pair["A"]), pair["B"])
            * 0.5
        )
        expected = baseline + residual.to(baseline.dtype)
        actual = model(input=x)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected)
    actual.float().square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert model._auxiliary_lora.A.grad is None


def test_parameters_follow_module_moves_and_hook_reads_current_parameters():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(3, 2)
    pair = _pairs(torch)
    saved = {key: value.clone() for key, value in pair.items()}
    attach_auxiliary_lora(model=model, pairs={"": pair}, scale=1.0)
    pair["A"].zero_()
    pair["B"].zero_()
    model.to(dtype=torch.float64)
    branch = model._auxiliary_lora
    assert branch.A.dtype == branch.B.dtype == torch.float64
    torch.testing.assert_close(branch.A, saved["A"].double())
    # FSDP can replace parameter views: the hook must read current module state.
    branch.A = torch.nn.Parameter(torch.ones_like(branch.A), requires_grad=False)
    branch.B = torch.nn.Parameter(torch.ones_like(branch.B), requires_grad=False)
    x = torch.ones(1, 3, dtype=torch.float64, requires_grad=True)
    baseline = torch.nn.functional.linear(x, model.weight, model.bias)
    torch.testing.assert_close(model(x), baseline + 6)
    hook = next(iter(model._forward_hooks.values()))
    assert hook.__closure__ is None
    assert not any(isinstance(value, torch.Tensor) for value in vars(branch.controller).values())


def test_multiple_targets_and_controllers_are_independent():
    torch = pytest.importorskip("torch")
    model = torch.nn.ModuleDict({"a": torch.nn.Linear(3, 2), "b": torch.nn.Linear(3, 2)})
    x = torch.ones(1, 3)
    baseline = {name: target(x) for name, target in model.items()}
    controller = attach_auxiliary_lora(
        model=model, pairs={name: _pairs(torch) for name in model}, scale=0.25
    )
    other = torch.nn.Linear(3, 2)
    other_controller = attach_auxiliary_lora(model=other, pairs={"": _pairs(torch)}, scale=1.0)
    with controller.disabled():
        for name, target in model.items():
            torch.testing.assert_close(target(x), baseline[name])
        assert other_controller.enabled
    for name, target in model.items():
        assert not torch.equal(target(x), baseline[name])


@pytest.mark.parametrize(
    "invalid",
    [
        "missing",
        "nonlinear",
        "bad_pair",
        "extra_key",
        "not_tensor",
        "int_tensor",
        "sparse",
        "meta",
        "nan_a",
        "inf_b",
        "zero_rank",
        "wrong_input",
        "wrong_output",
        "wrong_rank",
        "ndim",
        "already_attached",
        "aliases",
    ],
)
def test_invalid_later_pair_leaves_every_target_unmodified(invalid):
    torch = pytest.importorskip("torch")
    model = torch.nn.ModuleDict({"first": torch.nn.Linear(3, 2), "last": torch.nn.Linear(3, 2)})
    pair = _pairs(torch)
    name = "last"
    if invalid == "missing":
        name = "unknown"
    elif invalid == "nonlinear":
        model["last"] = torch.nn.ReLU()
    elif invalid == "bad_pair":
        pair = {"A": pair["A"]}
    elif invalid == "extra_key":
        pair["C"] = pair["A"]
    elif invalid == "not_tensor":
        pair["A"] = [[1.0]]
    elif invalid == "int_tensor":
        pair["A"] = pair["A"].long()
    elif invalid == "sparse":
        pair["A"] = pair["A"].to_sparse()
    elif invalid == "meta":
        pair["A"] = pair["A"].to("meta")
    elif invalid == "nan_a":
        pair["A"][0, 0] = float("nan")
    elif invalid == "inf_b":
        pair["B"][0, 0] = float("inf")
    elif invalid == "zero_rank":
        pair = {"A": torch.zeros(0, 3), "B": torch.zeros(2, 0)}
    elif invalid == "wrong_input":
        pair["A"] = torch.zeros(2, 4)
    elif invalid == "wrong_output":
        pair["B"] = torch.zeros(4, 2)
    elif invalid == "wrong_rank":
        pair["B"] = torch.zeros(2, 3)
    elif invalid == "ndim":
        pair["A"] = torch.zeros(2, 1, 3)
    elif invalid == "already_attached":
        attach_auxiliary_lora(model=model, pairs={"last": pair}, scale=1.0)
    elif invalid == "aliases":
        model["last"] = model["first"]
    state = copy.deepcopy(model.state_dict())
    modules = dict(model.named_modules())
    hooks = {key: dict(value._forward_hooks) for key, value in modules.items()}
    with pytest.raises(ValueError):
        attach_auxiliary_lora(model=model, pairs={"first": _pairs(torch), name: pair}, scale=1.0)
    assert dict(model.named_modules()) == modules
    assert model.state_dict().keys() == state.keys()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key])
    for key, module in model.named_modules():
        assert module._forward_hooks == hooks[key]


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), -float("inf"), True, "1", None])
def test_invalid_scale_does_not_mutate(scale):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(3, 2)
    with pytest.raises(ValueError, match="finite real"):
        attach_auxiliary_lora(model=model, pairs={"": _pairs(torch)}, scale=scale)
    assert not model._forward_hooks
    assert not hasattr(model, "_auxiliary_lora")


def test_empty_pairs_and_wrapped_model_fail():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(3, 2)
    with pytest.raises(ValueError, match="nonempty"):
        attach_auxiliary_lora(model=model, pairs={}, scale=1.0)
    model._fsdp_wrapped_module = torch.nn.Linear(3, 2)
    with pytest.raises(ValueError, match="before FSDP"):
        attach_auxiliary_lora(model=model, pairs={"": _pairs(torch)}, scale=1.0)


def test_registration_failure_rolls_back_prior_targets():
    torch = pytest.importorskip("torch")

    class CannotHook(torch.nn.Linear):
        def register_forward_hook(self, *args, **kwargs):
            raise RuntimeError("cannot install hook")

    model = torch.nn.ModuleList([torch.nn.Linear(3, 2), CannotHook(3, 2)])
    before = dict(model.named_modules())
    with pytest.raises(RuntimeError, match="cannot install"):
        attach_auxiliary_lora(
            model=model, pairs={"0": _pairs(torch), "1": _pairs(torch)}, scale=1.0
        )
    assert dict(model.named_modules()) == before
    assert all(not target._forward_hooks for target in model)


def test_deepcopy_and_state_dict_roundtrip():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(3, 2)
    controller = attach_auxiliary_lora(model=model, pairs={"": _pairs(torch)}, scale=0.5)
    cloned = copy.deepcopy(model)
    restored = torch.nn.Linear(3, 2)
    attach_auxiliary_lora(model=restored, pairs={"": _pairs(torch)}, scale=0.5)
    restored.load_state_dict(model.state_dict(), strict=True)
    x = torch.ones(1, 3)
    torch.testing.assert_close(cloned(x), model(x))
    torch.testing.assert_close(restored(x), model(x))
    with controller.disabled():
        assert cloned._auxiliary_lora.controller.enabled
        assert not torch.equal(cloned(x), model(x))


def test_checkpoint_recomputation_keeps_input_gradients():
    torch = pytest.importorskip("torch")
    from torch.utils.checkpoint import checkpoint

    model = torch.nn.Linear(3, 2, bias=False).requires_grad_(False)
    controller = attach_auxiliary_lora(model=model, pairs={"": _pairs(torch)}, scale=0.5)
    for enabled in (True, False):
        controller.set_enabled(enabled=enabled)
        reference = torch.ones(2, 3, requires_grad=True)
        checkpointed = reference.detach().clone().requires_grad_()
        model(reference).square().sum().backward()
        checkpoint(model, checkpointed, use_reentrant=False).square().sum().backward()
        torch.testing.assert_close(checkpointed.grad, reference.grad)


def test_peft_user_adapter_and_export_remain_independent():
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(3, 2)

        def forward(self, x):
            return self.projection(x)

    model = peft.get_peft_model(
        TinyModel(),
        peft.LoraConfig(r=2, lora_alpha=2, target_modules=["projection"], lora_dropout=0.0),
    )
    target = model.base_model.model.projection
    with torch.no_grad():
        target.lora_A["default"].weight.fill_(0.25)
        target.lora_B["default"].weight.fill_(0.5)
    # Capture the user's adapter export before attaching any auxiliary state.
    exported_before = copy.deepcopy(peft.get_peft_model_state_dict(model))
    original_parameters = dict(model.named_parameters())
    trainable_names = {name for name, p in original_parameters.items() if p.requires_grad}
    assert trainable_names
    x = torch.ones(2, 3, requires_grad=True)
    baseline = model(x)
    pair = _pairs(torch)
    controller = attach_auxiliary_lora(
        model=model, pairs={"base_model.model.projection": pair}, scale=0.75
    )
    assert model.base_model.model.projection is target
    assert len(target._forward_hooks) == 1
    assert not target.base_layer._forward_hooks
    current_parameters = dict(model.named_parameters())
    for name, parameter in original_parameters.items():
        assert current_parameters[name] is parameter
    assert {name for name, p in current_parameters.items() if p.requires_grad} == trainable_names
    exported_after = peft.get_peft_model_state_dict(model)
    assert exported_after.keys() == exported_before.keys()
    assert not any("_auxiliary_lora" in name for name in exported_after)
    assert any("_auxiliary_lora" in name for name in model.state_dict())
    for name, value in exported_before.items():
        torch.testing.assert_close(exported_after[name], value)

    actual = model(x)
    expected = baseline + 0.75 * ((x @ pair["A"].T) @ pair["B"].T)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name in trainable_names:
        assert current_parameters[name].grad is not None
        assert torch.count_nonzero(current_parameters[name].grad) > 0
    assert all(p.grad is None for p in target._auxiliary_lora.parameters())
    with controller.disabled():
        torch.testing.assert_close(model(x), baseline)
        assert not target.disable_adapters
        assert {name for name, p in model.named_parameters() if p.requires_grad} == trainable_names
    torch.testing.assert_close(model(x), expected)
