"""Projection algorithms for two-plane phase retrieval.

`Constraints` holds what is known: the measured near (object-plane) and far
(detector-plane) amplitudes and the object support. It provides the two
projections every algorithm is built from:

- ``project_far`` (P_M): impose the measured far amplitude;
- ``project_near`` (P_S): impose the support and the measured near amplitude.

Each algorithm is a small object called as ``algorithm(x, constraints)`` to get
the next iterate; `retrieval.run` drives the iterations. To add an algorithm,
subclass `Algorithm` and write its update with these projections.

Review of the classical algorithms: https://doi.org/10.1063/1.2403783
"""
from bisect import bisect_right
from dataclasses import dataclass
from typing import Callable

import torch

from . import metrics, transforms
from .tracking import BestPerImage


@dataclass
class Constraints:
    """Measured amplitudes and object support, all broadcastable to [N, C, H, W].

    near, far: measured field amplitudes in the object and detector planes.
    support: boolean object-plane mask.
    near_mask, far_mask: optional boolean maps of observed pixels; the
        projections leave unobserved pixels unconstrained.
    forward, inverse: propagation between the planes (centered FFT by default).
    """
    near: torch.Tensor
    far: torch.Tensor
    support: torch.Tensor
    near_mask: torch.Tensor | None = None
    far_mask: torch.Tensor | None = None
    forward: Callable = transforms.fourier_transform
    inverse: Callable = transforms.inverse_fourier_transform

    def project_far(self, x):
        """P_M: replace the far amplitude by the measured one, keeping its phase."""
        spectrum = self.forward(x)
        return self.inverse(_with_amplitude(spectrum, self.far, self.far_mask))

    def project_near(self, x):
        """P_S: zero outside the support, measured near amplitude inside it."""
        return self.project_support(_with_amplitude(x, self.near, self.near_mask))

    def project_support(self, x):
        """Zero outside the support only."""
        return transforms.apply_support(x, self.support)

    def far_error(self, x):
        """Normalized far amplitude MSE of a field, per image (observed pixels only)."""
        return metrics.normalized_mse(self.forward(x), self.far, self.far_mask)


class Algorithm:
    """Base class: ``algorithm(x, constraints)`` returns the next iterate.

    `retrieval.run` calls ``start(iterations)`` first; override it when the
    update depends on the length of the run (see `OSS`).
    """

    def start(self, iterations):
        pass

    def __call__(self, x, constraints):
        raise NotImplementedError


@dataclass
class ER(Algorithm):
    """Error reduction: x <- P_S P_M x."""

    def __call__(self, x, c):
        return c.project_near(c.project_far(x))


@dataclass
class SF(Algorithm):
    """Solvent flipping: x <- R_S P_M x."""

    def __call__(self, x, c):
        return _reflect(c.project_near, c.project_far(x))


@dataclass
class HIO(Algorithm):
    """Hybrid input-output: P_M x inside the support, x - beta P_M x outside.

    enforce_magnitude: use P_S P_M x inside the support, i.e. also impose the
    measured near amplitude (two-plane variant). By default only the support is used.
    """
    beta: float = 0.7
    enforce_magnitude: bool = False

    def __call__(self, x, c):
        projected = c.project_far(x)
        inside = c.project_near(projected) if self.enforce_magnitude else projected
        return torch.where(c.support, inside, x - self.beta * projected)


@dataclass
class DM(Algorithm):
    """Difference map (Elser, J. Opt. Soc. Am. A 2003) with the standard gamma = +-1/beta."""
    beta: float = 0.7

    def __call__(self, x, c):
        near_first = c.project_far(_reflect(c.project_near, x, 1 / self.beta))
        far_first = c.project_near(_reflect(c.project_far, x, -1 / self.beta))
        return x + self.beta * (near_first - far_first)


@dataclass
class ASR(Algorithm):
    """Averaged successive reflections: x <- (R_S R_M x + x) / 2."""

    def __call__(self, x, c):
        return 0.5 * (_reflect(c.project_near, _reflect(c.project_far, x)) + x)


@dataclass
class HPR(Algorithm):
    """Hybrid projection reflection."""
    beta: float = 0.7

    def __call__(self, x, c):
        projected = c.project_far(x)
        reflected = _reflect(c.project_near, 2 * projected - x + (self.beta - 1) * projected)
        return 0.5 * (reflected + x + (1 - self.beta) * projected)


@dataclass
class RAAR(Algorithm):
    """Relaxed averaged alternating reflections: beta ASR(x) + (1 - beta) P_M x."""
    beta: float = 0.7

    def __call__(self, x, c):
        projected = c.project_far(x)
        averaged = 0.5 * (_reflect(c.project_near, 2 * projected - x) + x)
        return self.beta * averaged + (1 - self.beta) * projected


@dataclass
class AP(Algorithm):
    """Averaged projections: x <- P_support(w P_S x + (1 - w) P_M x), with w = near_weight.

    Projected gradient descent on w d_S^2 + (1 - w) d_M^2, the weighted squared
    distances to the two constraint sets. With inconsistent (noisy) data it
    converges to a least-squares compromise between both planes, inside the
    support, instead of satisfying one plane exactly like ER.
    """
    near_weight: float = 0.5

    def __call__(self, x, c):
        averaged = self.near_weight * c.project_near(x) + (1 - self.near_weight) * c.project_far(x)
        return c.project_support(averaged)


@dataclass
class OSS(Algorithm):
    """Oversampling smoothness (Rodriguez et al., J. Appl. Cryst. 46, 312, 2013).

    Each update is HIO followed by a Fourier Gaussian low-pass of the whole field,
    kept only outside the support. The run is split into ``n_stages`` near-equal
    stages whose filter width (in Fourier bins) decreases linearly from (H, W) to
    (1/H, 1/W). Each stage restarts from the previous stage's best iterate,
    ranked per image by the far R-factor; the last stage's best is returned.

    positivity: the paper's real, nonnegative density mode (imaginary parts dropped).
    enforce_magnitude: also impose the measured near amplitude inside the support.
    By default the object is complex and only the support is imposed (speckles).
    """
    beta: float = 0.9
    n_stages: int = 10
    positivity: bool = False
    enforce_magnitude: bool = False

    def start(self, iterations):
        # Stage k covers iterations [stage_stops[k-1], stage_stops[k]); the first
        # stages get one extra iteration when the split is uneven.
        count = min(self.n_stages, iterations) or 1
        length, remainder = divmod(iterations, count)
        self.stage_stops = [(k + 1) * length + min(k + 1, remainder) for k in range(count)]
        self._iteration = 0
        self._best = BestPerImage()

    def __call__(self, x, c):
        stage = bisect_right(self.stage_stops, self._iteration)
        x = self.update(x, c, self.bandwidth(x.shape[-2:], stage))
        self._iteration += 1
        self._best.update(x, metrics.fourier_r_factor(c.forward(x), c.far), self._iteration)
        if self._iteration == self.stage_stops[stage]:
            x, self._best = self._best.field, BestPerImage()
        return x

    def bandwidth(self, shape, stage):
        """Filter width (alpha_y, alpha_x) in Fourier bins for a stage (after `start`)."""
        h, w = shape
        count = len(self.stage_stops)
        progress = stage / (count - 1) if count > 1 else 0.
        return ((1 - progress) * h + progress / h, (1 - progress) * w + progress / w)

    def update(self, x, c, alpha):
        """One OSS update with a fixed filter width ``alpha``."""
        if self.positivity:
            projected = c.project_far(x).real
            accepted = c.support & (projected >= 0)
            density = torch.where(accepted, projected, x.real - self.beta * projected)
            hio = torch.complex(density, torch.zeros_like(density))
        else:
            hio = HIO(self.beta, self.enforce_magnitude)(x, c)
        smoothed = torch.where(c.support, hio, transforms.fourier_gaussian_filter(hio, alpha))
        return torch.complex(smoothed.real, torch.zeros_like(smoothed.real)) if self.positivity else smoothed


def _with_amplitude(x, amplitude, mask=None):
    """Replace the amplitude of x, keeping its phase; unobserved pixels keep x."""
    constrained = amplitude * torch.exp(1j * x.angle())
    return constrained if mask is None else torch.where(mask, constrained, x)


def _reflect(project, x, gamma=1.):
    """Relaxed reflection (1 + gamma) P x - gamma x; gamma = 1 is the plain reflection 2Px - x."""
    return (1 + gamma) * project(x) - gamma * x
