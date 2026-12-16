"""Detector measurements and their detector model.

A plain tensor of field amplitudes is enough for most uses; wrap the data in a
`Measurement` to describe camera intensities, photon counts, missing pixels,
confidence weights, or a detector gain and background.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from . import metrics


@dataclass
class Measurement:
    """One detector image [N, C, H, W] and how it relates to the optical field.

    The detector is modeled as ``expected = gain * |field|**2 + background``.

    data: the measured image, nonnegative where observed.
    kind: 'amplitude' (square root of a calibrated intensity), 'intensity'
        (sensor intensity) or 'counts' (raw photon counts, for the Poisson loss).
    mask: boolean map of observed pixels; unobserved pixels may hold anything (e.g. NaN).
    weight: nonnegative confidence per pixel; zero is the same as unobserved.
    gain, background: detector calibration, scalars or tensors broadcastable to data.
    """
    data: torch.Tensor
    kind: str = 'amplitude'
    mask: torch.Tensor | None = None
    weight: torch.Tensor | None = None
    gain: float | torch.Tensor = 1.
    background: float | torch.Tensor = 0.

    def __post_init__(self):
        if not self.data.is_floating_point():  # e.g. integer photon counts
            self.data = self.data.to(torch.get_default_dtype())

    @property
    def intensity(self):
        """Measured intensity (or counts), zero at unobserved pixels."""
        intensity = self.data.square() if self.kind == 'amplitude' else self.data
        return intensity if self.mask is None else torch.where(self.mask, intensity, 0)

    @property
    def pixel_weight(self):
        """Weight of each pixel in the losses (mask and weight combined), or None for uniform."""
        if self.mask is None:
            return self.weight
        weight = 1. if self.weight is None else self.weight
        return torch.where(self.mask, weight, 0.)

    def amplitude(self):
        """Calibrated field amplitude sqrt((intensity - background) / gain), zero where unobserved."""
        return ((self.intensity - self.background) / self.gain).clamp_min(0).sqrt()

    def expected_intensity(self, field):
        """What the detector should record for an incident complex field."""
        return self.gain * field.abs().square() + self.background


def as_measurement(data):
    """Return ``data`` if it is a `Measurement`, else treat it as field amplitudes."""
    return data if isinstance(data, Measurement) else Measurement(data)


class FittedDetector(nn.Module):
    """A `Measurement` whose detector model has learnable corrections, one value per image.

    The model becomes
    ``expected = m.gain * gain * blur(rotate(|field|**2)) + m.background + background * scale``
    with ``m`` the measurement and ``scale`` the mean measured intensity of each image.

    fit: corrections to learn, any of
        'gain': factor on the measurement's gain (starts at 1);
        'background': offset, in units of ``scale`` (starts at 0);
        'blur': variance, in pixels², of a Gaussian point-spread function of the
            intensity (starts at 0; negative values act as 0);
        'rotation': angle in radians about the grid center (H // 2, W // 2),
            counterclockwise as displayed (starts at 0).
    Corrections left out keep their starting value.

    It can replace the measurement in the losses and in `optimization.objective`.
    """

    CORRECTIONS = {'gain': 1., 'background': 0., 'blur': 0., 'rotation': 0.}

    def __init__(self, measurement, fit):
        super().__init__()
        unknown = set(fit) - set(self.CORRECTIONS)
        if unknown:
            raise ValueError(f'Unknown detector corrections {sorted(unknown)}; '
                             f'choose from {list(self.CORRECTIONS)}.')
        self.measurement = measurement
        self.fit = tuple(fit)
        data = measurement.data
        self.register_buffer('scale', metrics.spatial_mean(measurement.intensity, measurement.pixel_weight)[..., None, None])
        for name, start in self.CORRECTIONS.items():
            value = torch.full((*data.shape[:2], 1, 1), start, dtype=data.dtype, device=data.device)
            if name in self.fit:
                self.register_parameter(name, nn.Parameter(value))
            else:
                self.register_buffer(name, value)

    @property
    def intensity(self):
        return self.measurement.intensity

    @property
    def pixel_weight(self):
        return self.measurement.pixel_weight

    @property
    def mask(self):
        return self.measurement.mask

    def total_gain(self):
        return self.measurement.gain * self.gain

    def total_background(self):
        return self.measurement.background + self.background * self.scale

    def amplitude(self):
        """Measured amplitude corrected for the fitted gain and background (blur and rotation not undone)."""
        return ((self.intensity - self.total_background()) / self.total_gain()).clamp_min(0).sqrt()

    def expected_intensity(self, field):
        intensity = field.abs().square()
        if 'rotation' in self.fit:
            intensity = _rotate(intensity, self.rotation)
        if 'blur' in self.fit:
            # Negative variances act as 0 but keep their gradient, so the blur can start
            # from 0 and leave it (the gradient of clamp at its bound depends on the torch version).
            variance = self.blur + (self.blur.clamp_min(0) - self.blur).detach()
            intensity = _gaussian_blur(intensity, variance)
        return self.total_gain() * intensity + self.total_background()

    def values(self):
        """The fitted corrections, each [N, C]."""
        # Copies: the parameters change in place as they are fitted.
        return {name: getattr(self, name).detach()[..., 0, 0].clone() for name in self.fit}


def _rotate(image, angle):
    """Rotate real images [N, C, H, W] by per-image angles [N, C, 1, 1] about (H // 2, W // 2), bilinearly."""
    n, c, h, w = image.shape
    options = dict(device=image.device, dtype=image.dtype)
    y = (torch.arange(h, **options) - h // 2)[:, None]
    x = torch.arange(w, **options) - w // 2
    angle = angle.expand(n, c, 1, 1).reshape(n * c, 1, 1)
    cos, sin = angle.cos(), angle.sin()
    source_x = cos * x - sin * y + w // 2   # inverse rotation of each output pixel
    source_y = sin * x + cos * y + h // 2
    grid = torch.stack((2 * source_x / (w - 1) - 1, 2 * source_y / (h - 1) - 1), dim=-1)
    rotated = F.grid_sample(image.reshape(n * c, 1, h, w), grid, mode='bilinear',
                            padding_mode='zeros', align_corners=True)
    return rotated.reshape(n, c, h, w)


def _gaussian_blur(image, variance):
    """Periodic Gaussian blur of real images [N, C, H, W]; ``variance`` [N, C, 1, 1] in pixels²."""
    h, w = image.shape[-2:]
    options = dict(device=image.device, dtype=image.dtype)
    fy = torch.fft.fftfreq(h, **options)[:, None]
    fx = torch.fft.fftfreq(w, **options)
    window = torch.exp(-2 * torch.pi ** 2 * variance * (fy.square() + fx.square()))
    return torch.fft.ifft2(torch.fft.fft2(image) * window).real
