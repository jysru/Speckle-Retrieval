"""Running projection algorithms: single runs and random restarts."""
import torch

from . import initializers, metrics
from .tracking import BestPerImage, History


@torch.no_grad()
def run(constraints, algorithm, iterations, init=None, *, record_every=10,
        best_by=None, callback=None):
    """Iterate a projection algorithm from `projections` (e.g. ``RAAR(beta=0.9)``).

    init: starting field, restricted to the support. Default: the measured near
        amplitude with a flat phase.
    record_every: history sampling interval; iteration 0 and the last one are
        always recorded.
    best_by: optional ``score(field) -> [N, C]`` (lower is better). If given,
        return for each image the iterate with the lowest score, initial field
        included, instead of the last iterate.
    callback: optional ``callback(iteration, field)``, called after every
        update; return True to stop early.

    Returns ``(field, history)``. The history holds ``iteration`` [T] and, per
    image [T, N, C], ``far_nmse`` (far amplitude NMSE) and ``far_pcc`` (far
    intensity Pearson correlation) of the iterates; with ``best_by`` also
    ``best_score`` and ``best_iteration`` [N, C].
    """
    x = constraints.project_support(initializers.flat_phases(constraints.near) if init is None else init)
    algorithm.start(iterations)
    history = History(record_every)
    best = BestPerImage() if best_by is not None else None

    def observe(iteration, last):
        if best is not None:
            best.update(x, best_by(x), iteration)
        if history.due(iteration, last):
            history.add(iteration, metrics.far_field_agreement(
                constraints.forward(x), constraints.far, constraints.far_mask))

    observe(0, last=iterations == 0)
    for iteration in range(1, iterations + 1):
        x = algorithm(x, constraints)
        stop = callback is not None and callback(iteration, x) is True
        observe(iteration, last=stop or iteration == iterations)
        if stop:
            break
    if best is None:
        return x, history.as_dict()
    return best.field, {**history.as_dict(), 'best_score': best.score, 'best_iteration': best.iteration}


@torch.no_grad()
def run_restarts(constraints, algorithm, iterations, restarts=4, generator=None,
                 score=None, **run_options):
    """`run` from several random starting phases; keep, per image, the best iterate.

    The returned field of each image is the iterate with the lowest ``score``
    over all iterations of all restarts.

    score: ``score(field) -> [N, C]``, lower is better; default: far amplitude
        NMSE (`Constraints.far_error`).
    run_options: passed to `run` (e.g. ``record_every``, ``callback``).

    Returns ``(field, info)`` with ``restart`` and ``score`` [N, C] of the
    selected fields and the list of every restart's ``histories``.
    """
    score = constraints.far_error if score is None else score
    best, histories = BestPerImage(), []
    for restart in range(restarts):
        init = initializers.random_phases(constraints.near, generator)
        field, history = run(constraints, algorithm, iterations, init, best_by=score, **run_options)
        best.update(field, history['best_score'], restart)
        histories.append(history)
    return best.field, {'restart': best.iteration, 'score': best.score, 'histories': histories}
