"""Preparation of experimental camera frames: background, binning, alignment, padding.

Frames are real intensity tensors whose last two dimensions are (H, W).
`prepare` chains the steps and returns an [1, 1, H, W] amplitude ready for retrieval.
"""
import math

import torch
import torch.nn.functional as F

from . import transforms


def window_size(wavelength, focal_length, near_pixel, far_pixel):
    """Grid size N for which one far-field DFT bin is one far camera pixel: lambda f / (dx_near dx_far).

    Pixel sizes are effective: camera pixel times binning, divided by any
    magnification between the object plane (or Fourier plane) and the camera.
    """
    return round(wavelength * focal_length / (near_pixel * far_pixel))


def crop(frame, size, center):
    """Window of size=(H, W) pixels of a frame (array or tensor), centered on center=(row, column)."""
    top, left = center[0] - size[0] // 2, center[1] - size[1] // 2
    if top < 0 or left < 0 or top + size[0] > frame.shape[-2] or left + size[1] > frame.shape[-1]:
        raise ValueError('The window extends beyond the frame.')
    return frame[..., top:top + size[0], left:left + size[1]]


def feature_center(frame, threshold=0.05):
    """(row, column) of the centroid of the bright features of a frame [H, W] (array or tensor), for `crop`.

    The median is taken as the background (most of the frame is dark). Pixels
    below ``threshold`` times the peak of the remaining intensity are ignored,
    so the dark area does not pull the centroid toward the frame center.
    """
    frame = torch.as_tensor(frame, dtype=torch.float64)
    intensity = (frame - frame.median()).clamp_min(0)
    intensity = torch.where(intensity >= threshold * intensity.max(), intensity, 0)
    rows = torch.arange(frame.shape[-2], dtype=frame.dtype)
    columns = torch.arange(frame.shape[-1], dtype=frame.dtype)
    total = intensity.sum()
    row = (intensity.sum(dim=-1) * rows).sum() / total
    column = (intensity.sum(dim=-2) * columns).sum() / total
    return round(row.item()), round(column.item())


def estimate_background(frames, threshold):
    """Mean intensity of the dark pixels, those below ``threshold`` times the peak of the mean frame."""
    mean_image = frames.reshape(-1, *frames.shape[-2:]).mean(dim=0)
    dark = mean_image < threshold * mean_image.max()
    return frames[..., dark].mean().item()


def to_amplitude(frame, background, mode='abs'):
    """Amplitude sqrt(I - background); negative values are folded with 'abs' or zeroed with 'clip'."""
    corrected = frame - background
    if mode == 'abs':
        corrected = corrected.abs()
    elif mode == 'clip':
        corrected = corrected.clamp_min(0)
    else:
        raise ValueError("mode must be 'abs' or 'clip'")
    return corrected.sqrt()


def bin_image(image, factor):
    """Average ``factor`` x ``factor`` blocks of a [N, C, H, W] image."""
    h, w = image.shape[-2:]
    if h % factor or w % factor:
        raise ValueError('Image dimensions must be divisible by the bin factor.')
    return F.avg_pool2d(image, factor)


def align(image, flip_ud=False, flip_lr=False, rotation=0., shift=(0., 0.)):
    """Flip (upside down, left-right), rotate about the center, then translate a [N, C, H, W] image.

    rotation: angle in radians, counterclockwise as displayed (row 0 at the top).
    shift: (dy, dx) in pixels, possibly fractional. Rotation and shift use one
    bilinear resampling with zeros outside the image.
    """
    if flip_ud:
        image = image.flip(-2)
    if flip_lr:
        image = image.flip(-1)
    if not rotation and not any(shift):
        return image

    h, w = image.shape[-2:]
    options = dict(device=image.device, dtype=image.dtype)
    y = torch.arange(h, **options) - (h - 1) / 2 - shift[0]
    x = torch.arange(w, **options) - (w - 1) / 2 - shift[1]
    y, x = torch.meshgrid(y, x, indexing='ij')
    cos, sin = math.cos(rotation), math.sin(rotation)
    source_x = cos * x - sin * y   # inverse rotation of each output pixel
    source_y = sin * x + cos * y
    grid = torch.stack((2 * source_x / (w - 1), 2 * source_y / (h - 1)), dim=-1)
    grid = grid.expand(image.shape[0], h, w, 2)
    return F.grid_sample(image, grid, mode='bilinear', padding_mode='zeros', align_corners=True)


def prepare(frame, background, size, *, bin_factor=1, flip_ud=False, flip_lr=False, rotation=0., shift=(0., 0.), mode='abs'):
    """Camera intensity [H, W] -> centered, zero-padded, unit-energy amplitude [1, 1, *size].

    Steps: background subtraction (see `to_amplitude`), amplitude binning, `align`,
    padding to ``size``, normalization.
    """
    amplitude = to_amplitude(frame.to(torch.float32), background, mode)[None, None]
    amplitude = align(bin_image(amplitude, bin_factor), flip_ud, flip_lr, rotation, shift)
    if not torch.any(amplitude > 0):
        raise ValueError('The prepared frame has no signal.')
    return transforms.normalize_field(transforms.pad_to_size(amplitude, size), norm_type='energy')
