"""Losses comparing a field at a detector with a `Measurement`, one value per image.

A loss is any callable ``loss(field, measurement) -> Tensor[N, C]`` where
``field`` is the complex field arriving at the detector. Pass one directly to
`optimization.reconstruct`, or register it in `LOSSES` to select it by name.
Options are set with ``functools.partial``, e.g. ``partial(huber, delta=0.5)``.

``domain`` selects whether amplitudes or intensities are compared.
"""
from functools import partial

import torch
import torch.nn.functional as F

from . import metrics


def normalized_mse(field, measurement, domain='amplitude'):
    """Weighted MSE normalized by the weighted mean squared target."""
    predicted, target = _compared(field, measurement, domain)
    return metrics.normalized_mse(predicted, target, measurement.pixel_weight)


def huber(field, measurement, domain='amplitude', delta=1.):
    """Huber loss of residuals normalized by the target RMS (robust to outliers)."""
    predicted, target = _compared(field, measurement, domain)
    weight = measurement.pixel_weight
    scale = metrics.spatial_mean(target.square(), weight).sqrt()
    residual = (predicted - target) / torch.where(scale > 0, scale, 1)[..., None, None]
    errors = F.huber_loss(residual, torch.zeros_like(residual), delta=delta, reduction='none')
    return metrics.spatial_mean(errors, weight)


def pearson(field, measurement, domain='amplitude'):
    """1 - Pearson correlation; insensitive to the overall scale and offset."""
    predicted, target = _compared(field, measurement, domain)
    return 1 - metrics.pearson(predicted, target, measurement.pixel_weight)


def poisson(field, measurement):
    """Poisson negative log-likelihood of photon counts, minus its data-only minimum.

    Use with ``Measurement(counts, kind='counts', gain=..., background=...)``.
    """
    rate = measurement.expected_intensity(field)
    counts = measurement.intensity
    safe_rate = rate.clamp_min(torch.finfo(rate.dtype).eps)
    divergence = rate - counts + torch.xlogy(counts, counts) - torch.xlogy(counts, safe_rate)
    return metrics.spatial_mean(divergence, measurement.pixel_weight)


LOSSES = {
    'amplitude_mse': normalized_mse,
    'intensity_mse': partial(normalized_mse, domain='intensity'),
    'huber_amplitude': huber,
    'huber_intensity': partial(huber, domain='intensity'),
    'pearson_amplitude': pearson,
    'pearson_intensity': partial(pearson, domain='intensity'),
    'poisson': poisson,
}


def get(loss):
    """Resolve a loss name from `LOSSES`; callables are returned unchanged."""
    return LOSSES[loss] if isinstance(loss, str) else loss


def _compared(field, measurement, domain):
    """Predicted and measured images in the requested domain."""
    predicted, target = measurement.expected_intensity(field), measurement.intensity
    if domain == 'intensity':
        return predicted, target
    # sqrt has an infinite derivative at zero; dark pixels get a zero gradient instead.
    tiny = torch.finfo(predicted.dtype).tiny
    return torch.where(predicted == 0, 0, predicted.clamp_min(tiny).sqrt()), target.sqrt()
