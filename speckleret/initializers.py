"""Starting fields for the reconstructions.

`flat_phases` and `random_phases` give the measured amplitude a zero or uniformly
random phase. The other functions are experimental heuristics building a
far-field-consistent start; none of them guarantees a better reconstruction.
"""
import torch

from . import metrics, transforms
from .tracking import BestPerImage


def flat_phases(amplitude):
    """Complex field with the given amplitude and zero phase."""
    amplitude = amplitude.abs()
    return torch.polar(amplitude, torch.zeros_like(amplitude))


def random_phases(amplitude, generator=None):
    """Complex field with the given amplitude and uniform random phases in [-pi, pi)."""
    amplitude = amplitude.abs()
    phase = torch.rand(amplitude.shape, dtype=amplitude.dtype, device=amplitude.device,
                       generator=generator)
    return torch.polar(amplitude, 2 * torch.pi * phase - torch.pi)


def thresholded_random_phase(far, support=None, drop_fraction=0.25, generator=None):
    """Inverse FFT of the far amplitude with random phases, after dropping its weakest pixels."""
    threshold = torch.quantile(far.flatten(-2), drop_fraction, dim=-1)[..., None, None]
    kept = torch.where(far >= threshold, far, 0)
    field = transforms.inverse_fourier_transform(random_phases(kept, generator))
    return _match_energy(_restrict(field, support), far)


def autocorrelation_svd(far, support=None, generator=None):
    """Random-phase field whose amplitude is the leading singular vector of the autocorrelation."""
    autocorrelation = transforms.inverse_fourier_transform(far.square()).real
    u, _, _ = torch.linalg.svd(autocorrelation, full_matrices=False)
    field = random_phases(u[..., :, :1].expand_as(far), generator)
    return _match_energy(_restrict(field, support), far)


def random_phase_multistart(far, support=None, n_trials=5, generator=None):
    """Best of ``n_trials`` random-phase back-propagations, by far amplitude MSE per image.

    Without a support every candidate matches the far amplitude, so the choice is arbitrary.
    """
    best = BestPerImage()
    for trial in range(n_trials):
        field = _restrict(transforms.inverse_fourier_transform(random_phases(far, generator)), support)
        best.update(field, metrics.mse(transforms.fourier_transform(field), far), trial)
    return _match_energy(best.field, far)


def _restrict(field, support):
    return field if support is None else transforms.apply_support(field, support)


def _match_energy(field, reference):
    """Rescale each image to the energy of ``reference``."""
    energy = field.abs().square().sum((-2, -1), keepdim=True).sqrt()
    target = reference.abs().square().sum((-2, -1), keepdim=True).sqrt()
    return field * target / torch.where(energy > 0, energy, 1)
