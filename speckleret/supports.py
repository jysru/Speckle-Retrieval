"""Object-plane supports: boolean masks of where the object may be nonzero."""
import math

import torch
import torch.nn.functional as F

from . import transforms


def autocorrelation_radius(far, level=1e-3):
    """Radius at which the object autocorrelation falls below ``level`` times its peak.

    The inverse FFT of the far intensity is the autocorrelation of the object;
    for a disk of radius R it extends to 2R, so a disk support radius is half
    the result. Uses the radial mean of the autocorrelation amplitude.
    Returns [N, C] integer radii in pixels.
    """
    autocorrelation = transforms.inverse_fourier_transform(far.abs().square()).abs()
    profile = transforms.radial_mean(autocorrelation)
    below = profile < level * profile[..., :1]
    if not below.any(dim=-1).all():
        raise ValueError('The autocorrelation never falls below `level`.')
    return below.long().argmax(dim=-1)


def disk_support(field, radius, offset=(0, 0)):
    """Disk of ``radius`` pixels around the array center shifted by offset=(dy, dx)."""
    y, x = _centered_grid(field)
    mask = (y - offset[0]).square() + (x - offset[1]).square() <= radius ** 2
    return mask.expand(field.shape)


def square_support(field, size, offset=(0, 0)):
    """Square of side ``size`` pixels around the array center shifted by offset=(dy, dx)."""
    y, x = _centered_grid(field)
    mask = ((y - offset[0]).abs() <= size / 2) & ((x - offset[1]).abs() <= size / 2)
    return mask.expand(field.shape)


def threshold_support(field, threshold=0.01):
    """Pixels whose intensity is at least ``threshold`` times the image's peak intensity."""
    intensity = field.abs().square()
    peak = intensity.amax(dim=(-2, -1), keepdim=True)
    return (peak > 0) & (intensity >= threshold * peak)


def shrinkwrap(field, sigma=1., threshold=0.03):
    """Like `threshold_support`, after a Gaussian blur of ``sigma`` pixels.

    The blur gives a smoother, less speckled mask than a plain threshold.
    """
    intensity = field.abs().square()
    peak = intensity.amax(dim=(-2, -1), keepdim=True)
    blurred = _gaussian_blur(intensity / torch.where(peak > 0, peak, 1), sigma)
    return (peak > 0) & (blurred >= threshold)


def _centered_grid(field):
    h, w = field.shape[-2:]
    options = dict(device=field.device, dtype=field.real.dtype)
    y = torch.arange(h, **options) - (h - 1) / 2
    x = torch.arange(w, **options) - (w - 1) / 2
    return torch.meshgrid(y, x, indexing='ij')


def _gaussian_blur(image, sigma):
    """Zero-padded spatial Gaussian blur of real NCHW images."""
    if sigma <= 0:
        return image
    size = int(math.ceil(6 * sigma)) | 1
    axis = torch.arange(size, device=image.device, dtype=image.dtype) - size // 2
    profile = torch.exp(-axis.square() / (2 * sigma ** 2))
    kernel = profile[:, None] * profile
    kernel = (kernel / kernel.sum())[None, None]
    h, w = image.shape[-2:]
    blurred = F.conv2d(image.reshape(-1, 1, h, w), kernel, padding=size // 2)
    return blurred.reshape(image.shape)
