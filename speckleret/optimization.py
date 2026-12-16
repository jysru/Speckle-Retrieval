"""Reconstruction by automatic differentiation (AD): fit a field to two measurements.

The object field is a small `torch.nn.Module` (`PhaseField` or `ComplexField`),
the data fidelity is a loss from `losses` applied in each plane, and any
`torch.optim` optimizer minimizes their weighted sum. Losses are summed over the
batch, so every image is optimized independently by first-order optimizers.
"""
from functools import partial

import torch
from torch import nn

from . import initializers, losses, metrics, transforms
from .measurements import FittedDetector, as_measurement
from .projections import RAAR, Constraints
from .retrieval import run_restarts
from .tracking import BestPerImage, History


class PhaseField(nn.Module):
    """Fixed amplitude, learnable phase; zero outside the support."""

    def __init__(self, amplitude, phase, support):
        super().__init__()
        self.register_buffer('amplitude', amplitude)
        self.register_buffer('support', support)
        self.phase = nn.Parameter(phase.detach().to(amplitude.dtype).clone())

    def forward(self):
        return transforms.apply_support(torch.polar(self.amplitude, self.phase), self.support)


class ComplexField(nn.Module):
    """Learnable real and imaginary parts; zero outside the support."""

    def __init__(self, field, support):
        super().__init__()
        self.register_buffer('support', support)
        self.real = nn.Parameter(field.real.detach().clone())
        self.imag = nn.Parameter(field.imag.detach().clone())

    def forward(self):
        return transforms.apply_support(torch.complex(self.real, self.imag), self.support)


def objective(near, far, *, loss='amplitude_mse', plane_weights=(0., 1.),
              forward=transforms.fourier_transform):
    """Return ``evaluate(field) -> [N, C]``: weighted mean of the near and far losses.

    near, far: `Measurement` objects. A zero plane weight skips that plane.
    """
    loss = losses.get(loss)
    near_weight, far_weight = plane_weights
    total = near_weight + far_weight

    def evaluate(field):
        value = 0
        if near_weight:
            value = value + near_weight * loss(field, near)
        if far_weight:
            value = value + far_weight * loss(forward(field), far)
        return value / total

    return evaluate


def reconstruct(measurements, support=None, *, init=None, loss='amplitude_mse',
                optimize_amplitude=False, plane_weights=None, fit_far_detector=(),
                forward=transforms.fourier_transform, optimizer=None, iterations=100,
                record_every=10, keep_best=True, callback=None):
    """Fit a field to near- and far-plane measurements by gradient descent.

    measurements: (near, far), each a tensor of field amplitudes or a `Measurement`.
    support: boolean object-plane mask (default: everywhere).
    init: complex starting field (default: near amplitude with a flat phase).
    loss: name in `losses.LOSSES` or a callable ``loss(field, measurement)``.
    optimize_amplitude: False keeps the measured near amplitude and fits only the
        phase; True fits the full complex field.
    plane_weights: (near, far) weights of the two losses. Default: (0, 1) when
        fitting the phase only, (1, 1) when fitting the amplitude too.
    fit_far_detector: far detector corrections to fit with the field, any of
        'gain', 'background', 'blur', 'rotation' (see `measurements.FittedDetector`).
        Empty (default): the far detector model is fixed.
    forward: propagation from the object to the far detector (centered FFT by
        default); see `propagation` for free-space models.
    optimizer: ``optimizer(parameters) -> torch.optim.Optimizer``. Default:
        ``partial(torch.optim.Adam, lr=0.1)``. For L-BFGS, e.g.
        ``partial(torch.optim.LBFGS, max_iter=5, line_search_fn='strong_wolfe')``.
    iterations: number of optimizer steps.
    record_every: history sampling interval (0 and the last step are always recorded).
    keep_best: return, per image, the evaluated field with the lowest objective
        (initial field included) instead of the last one.
    callback: optional ``callback(step, field)`` after every step; return True to stop.

    Returns ``(field, history)``. The history holds ``iteration`` [T] and, per
    image [T, N, C], ``loss``, ``far_nmse`` and ``far_pcc`` of the iterates, plus
    ``best_loss`` and ``best_iteration`` [N, C]. With ``fit_far_detector``, it
    also holds each fitted correction [T, N, C] and ``far_detector``, the
    `FittedDetector` set to the corrections of the returned field; the far
    metrics then use the measurement corrected for gain and background.
    """
    near, far = (as_measurement(m) for m in measurements)
    if fit_far_detector:
        far = FittedDetector(far, fit_far_detector)
    detector_parameters = list(far.parameters()) if fit_far_detector else []
    plane_weights = plane_weights or _default_plane_weights(optimize_amplitude)
    evaluate = objective(near, far, loss=loss, plane_weights=plane_weights, forward=forward)
    model = _field_model(near, support, init, optimize_amplitude)
    optimizer = (optimizer or partial(torch.optim.Adam, lr=0.1))(
        [*model.parameters(), *detector_parameters])
    history, best, best_detector = History(record_every), BestPerImage(), BestPerImage()
    steps = 0

    def detector_state():
        # Fitted corrections stacked as [N, C, 1, P], so BestPerImage can keep them with the field.
        return torch.cat([p.detach() for p in detector_parameters], dim=-1)

    def keep_if_best(field, value):
        best.update(field, value, steps)
        if detector_parameters:
            best_detector.update(detector_state(), value, steps)

    def closure():
        # Evaluates the current parameters; L-BFGS may call it several times per step.
        optimizer.zero_grad()
        field = model()
        value = evaluate(field)
        keep_if_best(field.detach(), value.detach())
        value.sum().backward()
        return value.sum()

    @torch.no_grad()
    def observe(last):
        if history.due(steps, last):
            field = model()
            detector_values = far.values() if fit_far_detector else {}
            history.add(steps, {'loss': evaluate(field), **metrics.far_field_agreement(
                forward(field), far.amplitude(), far.mask), **detector_values})

    observe(last=iterations == 0)
    while steps < iterations:
        optimizer.step(closure)
        steps += 1
        stop = callback is not None and callback(steps, model().detach()) is True
        observe(last=stop or steps == iterations)
        if stop:
            break
    with torch.no_grad():
        final = model()
        keep_if_best(final, evaluate(final))
        if detector_parameters and keep_best:
            for parameter, value in zip(detector_parameters, best_detector.field.unbind(-1)):
                parameter.copy_(value[..., None])
    field = best.field if keep_best else final
    result = {**history.as_dict(), 'best_loss': best.score, 'best_iteration': best.iteration}
    if fit_far_detector:
        result['far_detector'] = far
    return field, result


def hybrid_reconstruct(measurements, support=None, *, restarts=4, projection_iterations=100,
                       beta=0.9, generator=None, loss='amplitude_mse', optimize_amplitude=False,
                       plane_weights=None, **options):
    """RAAR from several random starts, then `reconstruct` from the best start per image.

    Starts are ranked with the same objective as the refinement (same loss,
    weights, masks and detector model), over every iterate of every RAAR run.
    Uses FFT propagation. ``options`` are passed to `reconstruct`.

    Returns ``(field, history)``: the refinement history plus ``restart`` and
    ``projection_loss`` [N, C] of the selected starts.
    """
    near, far = (as_measurement(m) for m in measurements)
    support = torch.ones_like(near.data, dtype=torch.bool) if support is None else support
    plane_weights = plane_weights or _default_plane_weights(optimize_amplitude)
    evaluate = objective(near, far, loss=loss, plane_weights=plane_weights)

    def as_model_field(x):
        return _field_model(near, support, x, optimize_amplitude)()

    def score(x):
        return evaluate(as_model_field(x))

    constraints = Constraints(near.amplitude(), far.amplitude(), support,
                              near_mask=near.mask, far_mask=far.mask)
    start, selection = run_restarts(constraints, RAAR(beta), projection_iterations, restarts,
                                    generator, score=score)
    field, history = reconstruct((near, far), support, init=as_model_field(start).detach(), loss=loss,
                                 optimize_amplitude=optimize_amplitude, plane_weights=plane_weights,
                                 **options)
    return field, {**history, 'restart': selection['restart'], 'projection_loss': selection['score']}


def _default_plane_weights(optimize_amplitude):
    # A fixed near amplitude already satisfies the near plane, so only the far plane is fitted.
    return (1., 1.) if optimize_amplitude else (0., 1.)


def _field_model(near, support, init, optimize_amplitude):
    amplitude = near.amplitude()
    support = torch.ones_like(amplitude, dtype=torch.bool) if support is None else support
    init = initializers.flat_phases(amplitude) if init is None else init
    if optimize_amplitude:
        return ComplexField(init, support)
    return PhaseField(amplitude, init.angle(), support)
