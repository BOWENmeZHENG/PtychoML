"""The evaluation metric: the Poisson negative log-likelihood of the measured diffraction intensities.

It is the metric of the paper's code. For each minibatch the NLL is summed over all patterns and pixels, and the value
of an iteration is the mean over its minibatches. Each minibatch is evaluated with the object and probe as they are
before the solver's step on it. The values therefore depend on the batch size, so only compare runs that share it.

The ``log(measured!)`` term of the likelihood is left out, as it does not depend on the reconstruction. So the values
can be negative, their zero has no meaning, and only differences between reconstructions of the same scan do.
"""

import torch

__all__ = ["PoissonNLLTracker", "poisson_nll"]


def poisson_nll(measured: torch.Tensor, predicted: torch.Tensor) -> torch.Tensor:
    """``sum(predicted - measured * log(predicted))``, with 1e-12 added inside the log."""
    return torch.sum(predicted - measured * torch.log(predicted + 1e-12))


class PoissonNLLTracker:
    """Stands in for a cdtools model's loss function and adds up the NLL of the patterns it is called with.

    The loss and its gradients are those of the wrapped function.
    """

    def __init__(self, loss):
        self.loss = loss
        # cdtools writes the loss function's name into the saved .h5
        self.__name__ = getattr(loss, "__name__", None) or loss.func.__name__
        self._total = 0.0

    def __call__(self, measured, predicted, **kwargs):
        self._total += poisson_nll(measured, predicted.detach()).item()
        return self.loss(measured, predicted, **kwargs)

    def pop(self, n_batches: int) -> float:
        """Mean NLL per minibatch since the last call, for an iteration of ``n_batches`` minibatches."""
        value, self._total = self._total / n_batches, 0.0
        return value
