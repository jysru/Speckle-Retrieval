"""Scalar free-space propagation between parallel planes.

Distances, wavelength and pixel size are in meters; ``pixel_size`` is a scalar
or (dy, dx). Propagation keeps the sampling grid (no padding or resampling):
choose the window, spacing and distance so that the field neither wraps around
nor aliases.

For differentiable reconstruction with a fixed geometry, build the transfer
function once and use ``forward=lambda field: propagate(field, transfer)``.
Formulation: https://interactivetextbooks.tudelft.nl/tn2421/content/Chap6_Diffraction/DiffractiveOptics_2022_01Clean.html
"""
import math

import torch

from .transforms import fourier_transform, inverse_fourier_transform


def transfer_function(shape, dz, wavelength, pixel_size, *, method='angular_spectrum',
                      evanescent='discard', device=None, dtype=torch.float32):
    """Complex transfer function [H, W], in the centered layout of `fourier_transform`.

    method: 'angular_spectrum' (exact scalar diffraction) or 'fresnel' (paraxial).
    evanescent: angular spectrum only. 'discard' removes evanescent waves;
        'decay' attenuates them, which is only stable for forward propagation (dz > 0).
    """
    h, w = shape
    dy, dx = (pixel_size, pixel_size) if isinstance(pixel_size, (int, float)) else pixel_size
    ky = 2 * math.pi * torch.fft.fftshift(torch.fft.fftfreq(h, dy, device=device, dtype=dtype))
    kx = 2 * math.pi * torch.fft.fftshift(torch.fft.fftfreq(w, dx, device=device, dtype=dtype))
    transverse = ky[:, None].square() + kx.square()
    k = 2 * math.pi / wavelength
    if method == 'fresnel':
        return torch.exp(1j * dz * (k - transverse / (2 * k)))
    kz_squared = k * k - transverse
    if evanescent == 'decay':
        kz = torch.complex(kz_squared, torch.zeros_like(kz_squared)).sqrt()
        return torch.exp(1j * dz * kz)
    return torch.where(kz_squared >= 0, torch.exp(1j * dz * kz_squared.clamp_min(0).sqrt()), 0)


def propagate(field, transfer):
    """Apply a transfer function from `transfer_function` to NCHW fields."""
    return inverse_fourier_transform(fourier_transform(field) * transfer)


def angular_spectrum(field, dz, wavelength, pixel_size, evanescent='discard'):
    """Propagate by ``dz`` with the angular-spectrum method."""
    transfer = transfer_function(field.shape[-2:], dz, wavelength, pixel_size, evanescent=evanescent,
                                 device=field.device, dtype=field.real.dtype)
    return propagate(field, transfer)


def fresnel(field, dz, wavelength, pixel_size):
    """Propagate by ``dz`` with the paraxial Fresnel transfer function."""
    transfer = transfer_function(field.shape[-2:], dz, wavelength, pixel_size, method='fresnel',
                                 device=field.device, dtype=field.real.dtype)
    return propagate(field, transfer)
