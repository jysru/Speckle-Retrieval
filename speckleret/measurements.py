"""Detector measurements and their detector model.

A plain tensor of field amplitudes is enough for most uses; wrap the data in a
`Measurement` to describe camera intensities, photon counts, missing pixels,
confidence weights, or a detector gain and background.
"""
from dataclasses import dataclass

import torch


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
