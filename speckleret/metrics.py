"""Per-image metrics: each function reduces H, W and returns a tensor [N, C].

``mask`` is an optional boolean mask or nonnegative weight map broadcastable to
the inputs; only pixels with a positive weight contribute. Amplitude metrics
take ``abs()`` of complex inputs. Undefined correlations and overlaps (constant
or empty images) are reported as zero.
"""
import torch


def spatial_mean(x, mask=None):
    """(Weighted) mean over H, W."""
    if mask is None:
        return x.mean(dim=(-2, -1))
    weight = torch.broadcast_to(mask, x.shape).to(x.real.dtype)
    total = weight.sum(dim=(-2, -1))
    return _weighted(x, weight).sum(dim=(-2, -1)) / torch.where(total > 0, total, 1)


def mse(x, y, mask=None):
    """Mean squared amplitude error."""
    return spatial_mean((_amplitude(x) - _amplitude(y)).square(), mask)


def normalized_mse(x, y, mask=None):
    """Amplitude MSE divided by the mean squared amplitude of the target ``y``."""
    energy = spatial_mean(_amplitude(y).square(), mask)
    return mse(x, y, mask) / torch.where(energy > 0, energy, 1)


def pearson(x, y, mask=None):
    """Pearson correlation of the two amplitude images, in [-1, 1]."""
    x, y = _amplitude(x), _amplitude(y)
    dx = x - spatial_mean(x, mask)[..., None, None]
    dy = y - spatial_mean(y, mask)[..., None, None]
    vx, vy = spatial_mean(dx.square(), mask), spatial_mean(dy.square(), mask)
    # Clamping keeps gradients finite for constant images.
    tiny = torch.finfo(vx.dtype).tiny
    norm = (vx.clamp_min(tiny).sqrt() * vy.clamp_min(tiny).sqrt()).clamp_min(tiny)
    correlation = spatial_mean(dx * dy, mask) / norm
    return torch.where((vx > 0) & (vy > 0), correlation, 0).clamp(-1, 1)


def quality(x, y, mask=None):
    """Squared normalized overlap |<x, y>|^2 / (|x|^2 |y|^2), in [0, 1].

    Invariant to a global phase and scale: 1 means identical fields up to those.
    """
    overlap = _weighted(x * y.conj(), mask).sum(dim=(-2, -1)).abs()
    energy_x = _weighted(x.abs().square(), mask).sum(dim=(-2, -1))
    energy_y = _weighted(y.abs().square(), mask).sum(dim=(-2, -1))
    norm = (energy_x * energy_y).sqrt()
    return (overlap / torch.where(norm > 0, norm, 1)).clamp(max=1).square()


def fourier_r_factor(x, y):
    """R = sum|y - gamma x| / sum|y| of amplitudes, with the least-squares scale gamma.

    Used to rank OSS candidates. For an all-zero target, returns sum|x|.
    """
    x, y = x.abs(), y.abs()
    energy = x.square().sum(dim=(-2, -1))
    gamma = (x * y).sum(dim=(-2, -1)) / torch.where(energy > 0, energy, 1)
    residual = (y - gamma[..., None, None] * x).abs().sum(dim=(-2, -1))
    total = y.sum(dim=(-2, -1))
    return torch.where(total > 0, residual / torch.where(total > 0, total, 1), x.sum(dim=(-2, -1)))


def far_field_agreement(predicted, measured, mask=None):
    """Standard history diagnostics: far amplitude NMSE and far intensity correlation."""
    return {'far_nmse': normalized_mse(predicted, measured, mask),
            'far_pcc': pearson(predicted.abs().square(), measured.square(), mask)}


def _amplitude(x):
    return x.abs() if torch.is_complex(x) else x


def _weighted(x, mask):
    """x times its weight; pixels without weight are exactly zero, even if x is NaN."""
    if mask is None:
        return x
    weight = torch.broadcast_to(mask, x.shape).to(x.real.dtype)
    return torch.where(weight > 0, x * weight, 0)
