"""Subclasses of cdtools models with modified behavior."""

import torch
from cdtools.models import FancyPtycho
from torch import nn

from ptychoml.cdtools_ext.tools import process_obj

__all__ = ["MLAugmentedPtycho"]


class MLAugmentedPtycho(FancyPtycho):
    """FancyPtycho that runs a neural network on the object at chosen epochs of ``Adam_optimize``.

    Call ``set_ml`` to choose the network and the epochs. Without it this behaves exactly like ``FancyPtycho``.
    """

    ml_epochs: tuple[int, ...] = ()
    ml_scale: float = 1.0
    # The network, kept out of the module registry (see ``set_ml``).
    _ml_model: nn.Module | None = None

    def set_ml(self, ml_model: nn.Module, epochs: int | list[int] | tuple[int, ...], scale: float = 1.0) -> None:
        """Choose the network to apply and the epochs after which to apply it.

        Args:
            ml_model: Maps a complex (1, H, W) object to one of the same shape, like ``ComplexUNet``.
            epochs: Epoch or epochs, counted from 1, after which to apply the network, e.g. ``5`` or ``(5, 10, 20)``.
            scale: The network sees the object divided by ``scale``, and its output is multiplied by ``scale``.
        """
        epochs = (epochs,) if isinstance(epochs, int) else tuple(sorted(set(epochs)))
        if not epochs or min(epochs) < 1:
            raise ValueError(f"epochs must be positive integers, got {epochs}")
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        # Assigning an nn.Module to an attribute would register it as a submodule, so its weights would appear in
        # self.parameters() and Adam would train them along with the object.
        object.__setattr__(self, "_ml_model", ml_model.eval())
        self.ml_epochs = epochs
        self.ml_scale = float(scale)
        self.ml_applied: list[int] = []

    @torch.no_grad()
    def apply_ml(self) -> None:
        """Replace the first object mode with the network's output for it. Other modes are left alone.

        The object keeps its shape, which the network must accept. A ``TUNet`` takes the ``image_shape`` it was built
        for, and any other shape only if the sides are divisible by ``2**(depth - 1)``. Otherwise it raises an error,
        and the object is not modified.
        """
        if self._ml_model is None:
            raise RuntimeError("no network set, call set_ml first")
        net = self._ml_model.to(self.obj.device)
        mode = self.obj.data if self.obj.dim() == 2 else self.obj.data[0]
        mode.copy_(process_obj(mode / self.ml_scale, net) * self.ml_scale)

    def Adam_optimize(self, *args, **kwargs):
        """``FancyPtycho.Adam_optimize``, with the network applied after each epoch in ``ml_epochs``.

        The network is applied before the epoch's loss is yielded, so the model that the caller sees after epoch k
        already includes it, and the loss shows its effect from epoch k + 1. The solver's state is unchanged by it.
        """
        for loss in super().Adam_optimize(*args, **kwargs):
            epoch = len(self.loss_history)
            if self._ml_model is not None and epoch in self.ml_epochs and epoch not in self.ml_applied:
                self.apply_ml()
                self.ml_applied.append(epoch)
            yield loss
