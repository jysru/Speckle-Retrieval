"""Basic operations on fields: centered Fourier transforms, filtering, cropping.

Every function acts on the last two dimensions (H, W) of [N, C, H, W] tensors.
"""
import torch
import torch.nn.functional as F


def fourier_transform(field):
    """Centered, unitary 2D FFT: ``fftshift(fft2(ifftshift(field)))`` with norm='ortho'."""
    spectrum = torch.fft.fft2(torch.fft.ifftshift(field, dim=(-2, -1)), norm='ortho')
    return torch.fft.fftshift(spectrum, dim=(-2, -1))


def inverse_fourier_transform(spectrum):
    """Inverse of `fourier_transform`."""
    field = torch.fft.ifft2(torch.fft.ifftshift(spectrum, dim=(-2, -1)), norm='ortho')
    return torch.fft.fftshift(field, dim=(-2, -1))


def fourier_gaussian_filter(field, alpha):
    """Gaussian low-pass filter applied in Fourier space (periodic, DC preserved).

    ``alpha`` is the Gaussian width in Fourier bins, a scalar or (alpha_y, alpha_x).
    Unlike a spatial sigma, a smaller alpha means stronger smoothing.
    """
    alpha_y, alpha_x = (alpha, alpha) if isinstance(alpha, (int, float)) else alpha
    h, w = field.shape[-2:]
    options = dict(device=field.device, dtype=field.real.dtype)
    ky = torch.arange(h, **options) - h // 2
    kx = torch.arange(w, **options) - w // 2
    window = torch.exp(-0.5 * ((ky[:, None] / alpha_y).square() + (kx / alpha_x).square()))
    return inverse_fourier_transform(fourier_transform(field) * window)


def apply_support(field, support):
    """Zero the field outside a boolean support (broadcastable to the field)."""
    return torch.where(support, field, 0)


def crop_to_size(field, size):
    """Center crop to size=(H, W)."""
    h, w = field.shape[-2:]
    top, left = (h - size[0]) // 2, (w - size[1]) // 2
    return field[..., top:top + size[0], left:left + size[1]]


def pad_to_size(field, size):
    """Center zero-pad to size=(H, W)."""
    h, w = field.shape[-2:]
    dh, dw = size[0] - h, size[1] - w
    return F.pad(field, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2))


def normalize_field(field, norm_type='energy'):
    """Scale each image to unit energy (norm_type='energy') or unit peak amplitude ('max')."""
    if norm_type == 'energy':
        scale = field.abs().square().sum(dim=(-2, -1), keepdim=True).sqrt()
    elif norm_type == 'max':
        scale = field.abs().amax(dim=(-2, -1), keepdim=True)
    else:
        raise ValueError("norm_type must be 'energy' or 'max'")
    return field / torch.where(scale > 0, scale, 1)
