import cdtools
import pytest
import torch
from cdtools.datasets import Ptycho2DDataset
from conftest import PADDING
from torch import nn

from ptychoml.cdtools_ext import MLAugmentedPtycho
from ptychoml.cdtools_ext.tools import ComplexUNet

FIT_KWARGS = {"batch_size": 10, "lr": 0.01, "thread": False}


class AddConstant(nn.Module):
    """Adds ``c`` and counts its calls."""

    def __init__(self, c=1.0):
        super().__init__()
        self.c = c
        self.calls = 0
        self.weight = nn.Parameter(torch.zeros(1))  # a parameter that the optimizer must never see

    def forward(self, x):
        self.calls += 1
        return x + self.c


def make_model(cxi, cls=MLAugmentedPtycho, **kwargs):
    dataset = Ptycho2DDataset.from_cxi(str(cxi))
    return cls.from_dataset(dataset, **{"obj_padding": PADDING, **kwargs}), dataset


def mode0(model):
    return model.obj.detach()[0] if model.obj.dim() > 2 else model.obj.detach()


def test_without_network_matches_fancy_ptycho(cxi):
    objs = []
    for cls in (cdtools.models.FancyPtycho, MLAugmentedPtycho):
        torch.manual_seed(0)
        model, dataset = make_model(cxi, cls)
        for _ in model.Adam_optimize(3, dataset, **FIT_KWARGS):
            pass
        objs.append(model.obj.detach().clone())
    assert torch.equal(*objs)


def test_apply_ml_adds_after_unscaling(cxi):
    model, _ = make_model(cxi)
    before = mode0(model).clone()
    model.set_ml(AddConstant(1.0), epochs=1, scale=3.0)
    model.apply_ml()
    # (obj / 3 + 1) * 3: a wrong scale handling would add 1 or 1/3 instead
    assert torch.allclose(mode0(model), before + 3.0)


def test_apply_ml_changes_only_first_mode(cxi):
    model, _ = make_model(cxi, n_obj_modes=2)
    before = model.obj.detach().clone()
    model.set_ml(AddConstant(1.0), epochs=1)
    model.apply_ml()
    assert torch.allclose(model.obj.detach()[0], before[0] + 1.0)
    assert torch.equal(model.obj.detach()[1], before[1])


def test_apply_ml_with_a_real_unet(cxi):
    model, _ = make_model(cxi)
    shape = tuple(model.obj.shape[-2:])
    assert all(side % 4 == 0 for side in shape)
    model.set_ml(ComplexUNet(shape, depth=3, base_channels=4), epochs=1)
    model.apply_ml()
    assert model.obj.shape[-2:] == shape
    assert torch.isfinite(model.obj.detach()).all()


def test_apply_ml_raises_and_keeps_the_object_when_the_network_rejects_the_shape(cxi):
    model, _ = make_model(cxi, obj_padding=PADDING + 1)
    shape = tuple(model.obj.shape[-2:])
    assert any(side % 4 for side in shape)  # a depth 3 TUNet built for another shape needs multiples of 4
    before = model.obj.detach().clone()
    model.set_ml(ComplexUNet((32, 32), depth=3, base_channels=4), epochs=1)
    with pytest.raises(RuntimeError):
        model.apply_ml()
    assert torch.equal(model.obj.detach(), before)


def test_network_is_applied_only_after_the_chosen_epochs(cxi):
    model, dataset = make_model(cxi)
    net = AddConstant()
    model.set_ml(net, epochs=(4, 2, 2))
    assert model.ml_epochs == (2, 4)
    fit = model.Adam_optimize(5, dataset, **FIT_KWARGS)
    calls = []
    for _ in range(5):
        next(fit)
        calls.append(net.calls)
    # already applied when epoch 2 and 4 are yielded
    assert calls == [0, 1, 1, 2, 2]
    assert model.ml_applied == [2, 4]


def test_a_single_epoch_can_be_given_as_an_int(cxi):
    model, _ = make_model(cxi)
    model.set_ml(AddConstant(), epochs=5)
    assert model.ml_epochs == (5,)


def test_network_is_not_optimized(cxi):
    model, _ = make_model(cxi)
    names = [n for n, _ in model.named_parameters()]
    state_keys = list(model.state_dict())
    net = AddConstant()
    model.set_ml(net, epochs=1)
    assert [n for n, _ in model.named_parameters()] == names
    assert list(model.state_dict()) == state_keys
    assert not any(p is net.weight for p in model.parameters())


@pytest.mark.parametrize(("epochs", "scale"), [((), 1.0), ((0,), 1.0), ((-1, 3), 1.0), (2, 0.0), (2, -1.0)])
def test_set_ml_rejects_bad_arguments(cxi, epochs, scale):
    model, _ = make_model(cxi)
    with pytest.raises(ValueError):
        model.set_ml(AddConstant(), epochs=epochs, scale=scale)


def test_apply_ml_without_a_network_is_an_error(cxi):
    model, _ = make_model(cxi)
    with pytest.raises(RuntimeError):
        model.apply_ml()
