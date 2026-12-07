"""Measurements, losses and automatic-differentiation reconstruction."""
from functools import partial

import pytest
import torch

from conftest import cuda, random_field
from speckleret import initializers, losses, metrics, optimization, supports, transforms
from speckleret.measurements import Measurement

LBFGS = partial(torch.optim.LBFGS, max_iter=10, line_search_fn='strong_wolfe')


def identity(field):
    return field


def test_weighted_masked_loss_matches_hand_computation_and_ignores_nan():
    data = torch.tensor([1., 2., float('nan'), 4.], dtype=torch.float64).reshape(1, 1, 2, 2)
    mask = torch.tensor([True, True, False, True]).reshape_as(data)
    weight = torch.tensor([1., 2., 5., 3.], dtype=data.dtype).reshape_as(data)
    field = torch.tensor([2., 1., 9., 3.], dtype=data.dtype).reshape_as(data).requires_grad_()
    measurement = Measurement(data, mask=mask, weight=weight)
    expected = (1 * (2 - 1) ** 2 + 2 * (1 - 2) ** 2 + 3 * (3 - 4) ** 2) / (1 * 1 + 2 * 4 + 3 * 16)
    value = losses.normalized_mse(field, measurement)
    assert value.item() == pytest.approx(expected)
    value.sum().backward()
    assert field.grad.flatten()[2] == 0 and torch.isfinite(field.grad).all()


@pytest.mark.parametrize('name', losses.LOSSES)
def test_losses_have_finite_gradients_and_are_independent_per_image(name):
    x = random_field((2, 2, 5, 8), seed=18)
    kind = 'counts' if name == 'poisson' else 'amplitude'
    data = x.abs().square() + .3 if kind == 'counts' else x.abs() + .3
    mask = torch.ones_like(data, dtype=torch.bool)
    mask[..., 0, 0] = False
    loss = losses.get(name)
    actual = loss(x, Measurement(data, kind, mask))
    assert actual.shape == (2, 2)
    for n in range(2):
        torch.testing.assert_close(actual[n:n + 1], loss(x[n:n + 1], Measurement(data[n:n + 1], kind, mask[n:n + 1])))
    variable = x.clone().requires_grad_()
    loss(variable, Measurement(data, kind, mask)).sum().backward()
    assert torch.isfinite(variable.grad).all()


def test_poisson_loss_matches_the_likelihood_and_gradcheck():
    x = random_field((1, 1, 2, 3), seed=18)
    counts = torch.tensor([0., 3., 5., 1., 0., 2.], dtype=torch.float64).reshape(1, 1, 2, 3)
    measurement = Measurement(counts, 'counts', gain=2.5, background=.4)
    rate = 2.5 * x.abs().square() + .4
    expected = (rate - counts + torch.xlogy(counts, counts) - counts * rate.log()).mean((-2, -1))
    torch.testing.assert_close(losses.poisson(x, measurement), expected)
    assert torch.autograd.gradcheck(lambda f: losses.poisson(f, measurement), (x.clone().requires_grad_(),))


def test_measurement_calibration_and_integer_counts():
    amplitude = random_field().abs()
    measurement = Measurement(3 * amplitude.square() + 2, 'intensity', gain=3., background=2.)
    torch.testing.assert_close(measurement.amplitude(), amplitude)
    assert losses.normalized_mse(amplitude, measurement).max() < 1e-25
    assert Measurement(torch.ones(1, 1, 2, 2, dtype=torch.int64), 'counts').data.is_floating_point()


def test_amplitude_fitting_finds_the_compromise_between_planes():
    near = torch.ones(1, 1, 3, 4, dtype=torch.float64)
    far = 3 * near
    fixed, fixed_history = optimization.reconstruct((near, far), forward=identity, iterations=2)
    fitted, history = optimization.reconstruct((near, far), forward=identity, optimize_amplitude=True,
                                               optimizer=LBFGS, iterations=4)
    # Minimum of ((a - 1)^2 + (a - 3)^2 / 9) / 2 is a = 1.2: both planes are soft constraints.
    torch.testing.assert_close(fitted.abs(), torch.full_like(near, 1.2), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(fixed.abs(), near)
    assert history['best_loss'].item() < fixed_history['best_loss'].item()


def test_first_order_updates_are_independent_per_image():
    x = random_field((2, 2, 5, 8), seed=18)
    near, far = x.abs(), transforms.fourier_transform(x).abs()
    init = torch.polar(near, .2 * x.angle())
    options = dict(optimizer=partial(torch.optim.SGD, lr=.03), iterations=4, keep_best=False)
    batched, _ = optimization.reconstruct((near, far), init=init, **options)
    for n in range(2):
        for c in range(2):
            sl = (slice(n, n + 1), slice(c, c + 1))
            single, _ = optimization.reconstruct((near[sl], far[sl]), init=init[sl], **options)
            torch.testing.assert_close(batched[sl], single)


def test_custom_forward_model_with_a_different_detector_shape():
    x = random_field((1, 1, 5, 8), seed=18)
    ramp = torch.exp(1j * torch.linspace(0., .4, 8, dtype=torch.float64))

    def forward(field):
        return transforms.fourier_transform(field * ramp)[..., 1:4, 1:7]

    near, far = x.abs(), forward(x).abs()
    out, history = optimization.reconstruct((near, far), forward=forward, iterations=6)
    assert out.shape == x.shape
    assert history['best_loss'].item() < history['loss'][0].item()
    torch.testing.assert_close(history['best_loss'], losses.normalized_mse(forward(out), Measurement(far)))


def test_history_sampling_and_per_image_best_iterations():
    near = torch.ones(2, 1, 1, 1, dtype=torch.float64)
    far = torch.tensor([1.1, 3.], dtype=torch.float64).reshape_as(near)
    out, history = optimization.reconstruct((near, far), forward=identity, optimize_amplitude=True,
                                            plane_weights=(0., 1.), optimizer=partial(torch.optim.SGD, lr=2.),
                                            iterations=5, record_every=2)
    assert history['iteration'].tolist() == [0, 2, 4, 5]
    assert history['loss'].shape == (4, 2, 1)
    # The first image overshoots and keeps its start; the second improves until the end.
    assert history['best_iteration'].tolist() == [[0], [5]]
    assert out[0].abs().item() == 1
    torch.testing.assert_close(history['best_loss'], losses.normalized_mse(out, Measurement(far)))


def test_callback_can_stop_early():
    x = random_field().abs()
    _, history = optimization.reconstruct((x, x), iterations=30, record_every=10,
                                          callback=lambda step, field: step == 4)
    assert history['iteration'].tolist() == [0, 4]


def test_hybrid_ranks_starts_with_the_masked_weighted_refinement_objective():
    x = random_field((2, 1, 8, 10), seed=18)
    support = supports.disk_support(x, 2)
    x = transforms.apply_support(x, support)
    near, far = x.abs(), transforms.fourier_transform(x).abs()
    mask = torch.ones_like(far, dtype=torch.bool)
    mask[..., 0, 0] = False
    corrupted = far.clone()
    corrupted[..., 0, 0] = float('nan')
    measured_far = Measurement(corrupted, mask=mask, weight=far + .2)
    out, history = optimization.hybrid_reconstruct((near, measured_far), support, restarts=3,
                                                   projection_iterations=15, iterations=4,
                                                   generator=torch.Generator().manual_seed(7))
    assert not out[~support].any()
    torch.testing.assert_close(history['projection_loss'], history['loss'][0])
    assert (history['best_loss'] <= history['projection_loss'] + 1e-12).all()
    torch.testing.assert_close(history['best_loss'],
                               losses.normalized_mse(transforms.fourier_transform(out), measured_far))


def test_hybrid_with_counts_amplitude_fitting_and_lbfgs():
    x = random_field((1, 1, 6, 8), seed=18)
    support = supports.disk_support(x, 2)
    x = transforms.apply_support(x, support)
    counts = (Measurement(2 * x.abs().square() + .1, 'counts', gain=2., background=.1),
              Measurement(3 * transforms.fourier_transform(x).abs().square() + .2, 'counts', gain=3., background=.2))
    out, history = optimization.hybrid_reconstruct(counts, support, loss='poisson', optimize_amplitude=True,
                                                   restarts=2, projection_iterations=10, iterations=2,
                                                   optimizer=LBFGS, generator=torch.Generator().manual_seed(3))
    assert torch.isfinite(out).all()
    assert (history['best_loss'] <= history['projection_loss']).all()


def test_phase_retrieval_by_gradient_descent_reduces_the_far_error():
    x = random_field((2, 1, 8, 10))
    support = supports.disk_support(x, 3)
    x = transforms.apply_support(x, support)
    near, far = x.abs(), transforms.fourier_transform(x).abs()
    start = initializers.random_phases(near, torch.Generator().manual_seed(4))
    out, history = optimization.reconstruct((near, far), support, init=start, iterations=120)
    # Nonconvex: require a large residual reduction, not exact recovery.
    assert (history['best_loss'] < 0.2 * history['loss'][0]).all()
    assert torch.count_nonzero(out[~support]) == 0
    assert metrics.normalized_mse(transforms.fourier_transform(out), far).max() < 0.1


@cuda
def test_cuda_reconstruction_keeps_data_on_device():
    x = random_field((1, 1, 5, 8), torch.complex64).cuda()
    for optimizer in (None, LBFGS):
        out, history = optimization.reconstruct((x.abs(), transforms.fourier_transform(x).abs()),
                                                optimizer=optimizer, iterations=2)
        assert out.is_cuda and history['loss'].is_cuda
