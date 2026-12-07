"""Synthetic noise for simulated complex fields."""
import math

import torch


def add_intensity_noise(field, noise_std=0., generator=None):
    """Add Gaussian intensity noise of ``noise_std`` times the peak intensity, keeping the phase.

    Negative noisy intensities are folded back with abs().
    """
    intensity = field.abs().square()
    peak = intensity.amax()
    noise = torch.randn(intensity.shape, dtype=intensity.dtype, device=field.device, generator=generator)
    noisy = peak * (intensity / peak + noise_std * noise).abs()
    return torch.polar(noisy.sqrt(), field.angle())


def add_phase_noise(field, noise_std=0., wavelength=1064e-9, generator=None):
    """Add Gaussian optical-path noise of ``noise_std`` meters (phase 2 pi path / wavelength)."""
    phase = field.angle()
    noise = torch.randn(phase.shape, dtype=phase.dtype, device=field.device, generator=generator)
    return torch.polar(field.abs(), phase + 2 * math.pi / wavelength * noise_std * noise)
