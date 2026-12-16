"""Projection algorithms, OSS staging and the projection runners."""
import numpy as np
import pytest
import torch

from conftest import cuda, random_field
from speckleret import metrics, projections, retrieval, supports, transforms
from speckleret.projections import AP, ASR, DM, ER, HIO, HPR, OSS, RAAR, SF, Constraints


def problem(shape=(2, 2, 7, 10), dtype=torch.complex128, radius=2):
    """Supported random field and Constraints built from its exact amplitudes."""
    x = random_field(shape, dtype)
    support = supports.disk_support(x, radius)
    x = transforms.apply_support(x, support)
    return x, Constraints(x.abs(), transforms.fourier_transform(x).abs(), support)


def numpy_fft(x, inverse=False):
    operation = np.fft.ifft2 if inverse else np.fft.fft2
    return np.fft.fftshift(operation(np.fft.ifftshift(x, axes=(-2, -1)), norm='ortho'), axes=(-2, -1))


def test_projections_are_idempotent_and_respect_detector_masks():
    x = random_field()
    far_mask = torch.rand(x.shape, generator=torch.Generator().manual_seed(1)) > .3
    c = Constraints(x.abs() + .2, x.abs() + .2, supports.disk_support(x, 2), far_mask=far_mask)
    for project in (c.project_near, c.project_far):
        once = project(x)
        torch.testing.assert_close(project(once), once)
    # Unobserved far pixels keep the propagated value.
    spectrum = transforms.fourier_transform(x)
    torch.testing.assert_close(transforms.fourier_transform(c.project_far(x))[~far_mask], spectrum[~far_mask])


def test_hio_feedback_and_magnitude_variant():
    x = random_field()
    support = supports.disk_support(x, 2)
    c = Constraints(x.abs(), transforms.fourier_transform(x).abs() * 1.3, support)
    projected = c.project_far(x)
    actual = HIO(beta=.7)(x, c)
    torch.testing.assert_close(actual[~support], (x - .7 * projected)[~support])
    torch.testing.assert_close(actual[support], projected[support])
    constrained = HIO(enforce_magnitude=True)(x, c)
    torch.testing.assert_close(constrained[support].abs(), c.near[support])


def test_raar_matches_its_definition():
    x, c = problem()
    beta = .6
    projected = c.project_far(x)
    reflected = 2 * projected - x
    expected = beta * .5 * (2 * c.project_near(reflected) - reflected + x) + (1 - beta) * projected
    torch.testing.assert_close(RAAR(beta)(x, c), expected)


def test_averaged_projections_match_definition_and_fix_exact_solutions():
    x, c = problem()
    y = random_field()
    expected = transforms.apply_support(.3 * c.project_near(y) + .7 * c.project_far(y), c.support)
    torch.testing.assert_close(AP(near_weight=.3)(y, c), expected)
    torch.testing.assert_close(AP()(x, c), x)


@pytest.mark.parametrize('algorithm', [ER(), SF(), HIO(), DM(), ASR(), HPR(), RAAR(), AP()])
def test_algorithms_process_images_independently(algorithm):
    x = random_field()
    c = Constraints(x.abs(), transforms.fourier_transform(x).abs(), supports.disk_support(x, 2))
    separate = [algorithm(x[i:i + 1], Constraints(c.near[i:i + 1], c.far[i:i + 1], c.support[i:i + 1]))
                for i in range(2)]
    torch.testing.assert_close(algorithm(x, c), torch.cat(separate))


def test_run_records_iterations_and_final_diagnostics():
    x, c = problem()
    out, history = retrieval.run(c, ER(), 5, record_every=2)
    assert history['iteration'].tolist() == [0, 2, 4, 5]
    assert history['far_nmse'].shape == (4, 2, 2)
    torch.testing.assert_close(history['far_nmse'][-1], c.far_error(out))
    out, history = retrieval.run(c, ER(), 0)
    torch.testing.assert_close(out.abs(), c.near)
    assert history['iteration'].tolist() == [0]


def test_best_by_selects_iterates_independently_per_image():
    near = torch.zeros(2, 1, 4, 4, dtype=torch.float64)
    far = torch.ones_like(near)
    amplitudes = iter([[1., 3.], [2., 1.]])

    class Scripted(projections.Algorithm):
        def __call__(self, x, c):
            scale = torch.tensor(next(amplitudes), dtype=torch.float64)[:, None, None, None]
            return transforms.inverse_fourier_transform(scale * torch.ones_like(far))

    c = Constraints(near, far, torch.ones_like(near, dtype=torch.bool))
    out, history = retrieval.run(c, Scripted(), 2, best_by=c.far_error)
    assert history['best_iteration'].tolist() == [[1], [2]]
    torch.testing.assert_close(transforms.fourier_transform(out).abs(), far)


def test_callback_stops_the_run_and_the_stop_is_recorded():
    _, c = problem()
    _, history = retrieval.run(c, ER(), 50, record_every=10, callback=lambda i, x: i == 7)
    assert history['iteration'].tolist() == [0, 7]


def test_restarts_select_the_best_iterate_per_image():
    x, c = problem()
    out, info = retrieval.run_restarts(c, ER(), 5, restarts=3, generator=torch.Generator().manual_seed(8),
                                       record_every=1)
    every_iterate = torch.cat([h['far_nmse'] for h in info['histories']])
    torch.testing.assert_close(info['score'], every_iterate.min(dim=0).values)
    torch.testing.assert_close(c.far_error(out), info['score'])


def test_average_runs_aligns_global_phases_and_leaves_out_disagreeing_runs():
    x = random_field((1, 1, 6, 6))
    phases = torch.tensor([0.3, -1., 0., 2.])[:, None, None, None]
    runs = x * torch.exp(1j * phases)
    runs[2] = random_field((1, 1, 6, 6), seed=5)[0]
    mean, overlap, kept = retrieval.average_runs(runs, reference=1)
    assert kept[:, 0].tolist() == [True, True, False, True]
    torch.testing.assert_close(mean, runs[1:2])
    assert overlap.shape == (1, 4, 4)
    with pytest.raises(ValueError):
        retrieval.average_runs(random_field((3, 1, 6, 6)), min_overlap=0.99)


def test_seeded_raar_restarts_recover_the_reference_up_to_global_phase():
    x, c = problem((2, 1, 16, 16), torch.complex64, radius=4)
    out, _ = retrieval.run_restarts(c, RAAR(), 120, restarts=4, generator=torch.Generator().manual_seed(1000))
    assert c.far_error(out).max() < 1e-5
    assert metrics.quality(out, x, c.support).min() > 0.99


@pytest.mark.parametrize('positivity,enforce_magnitude', [(False, False), (False, True), (True, False)])
def test_oss_update_matches_independent_numpy_equations(positivity, enforce_magnitude):
    x = random_field((2, 2, 5, 8), seed=23)
    support = supports.disk_support(x, 1.5)
    c = Constraints(x.abs() + .2, transforms.fourier_transform(x).abs() * 1.2, support)
    beta, alpha = .8, (1.3, 2.1)
    obj, near, far, mask = (v.numpy() for v in (x, c.near, c.far, support))
    projection = numpy_fft(far * np.exp(1j * np.angle(numpy_fft(obj))), inverse=True)
    if positivity:
        accepted = mask & (projection.real >= 0)
        hio = np.where(accepted, projection.real, obj.real - beta * projection.real)
    else:
        inside = near * np.exp(1j * np.angle(projection)) if enforce_magnitude else projection
        hio = np.where(mask, inside, obj - beta * projection)
    window = np.exp(-.5 * (((np.arange(5) - 2)[:, None] / alpha[0]) ** 2 + ((np.arange(8) - 4) / alpha[1]) ** 2))
    expected = np.where(mask, hio, numpy_fft(numpy_fft(hio) * window, inverse=True))
    if positivity:
        expected = expected.real.astype(np.complex128)
    oss = OSS(beta=beta, positivity=positivity, enforce_magnitude=enforce_magnitude)
    torch.testing.assert_close(oss.update(x, c, alpha), torch.from_numpy(expected))


def test_oss_narrow_filter_keeps_hio_inside_and_the_mean_outside():
    x = random_field((2, 2, 5, 8), seed=23)
    support = supports.disk_support(x, 1.5)
    c = Constraints(x.abs(), transforms.fourier_transform(x).abs() * 1.2, support)
    hio = HIO(beta=.8)(x, c)
    out = OSS(beta=.8).update(x, c, alpha=1e-6)
    torch.testing.assert_close(out[support], hio[support])
    mean = hio.mean((-2, -1), keepdim=True).expand_as(hio)
    torch.testing.assert_close(out[~support], mean[~support])


def test_oss_stage_schedule_covers_uneven_and_short_runs():
    oss = OSS(n_stages=3)
    oss.start(7)  # three broad, two intermediate, then two narrow updates
    assert oss.stage_stops == [3, 5, 7]
    assert [oss.bandwidth((5, 8), stage) for stage in range(3)] == [(5., 8.), (2.6, 4.0625), (1 / 5, 1 / 8)]
    oss = OSS(n_stages=10)
    oss.start(2)
    assert oss.stage_stops == [1, 2]
    assert oss.bandwidth((5, 8), 1) == (1 / 5, 1 / 8)


def test_oss_hands_the_per_image_best_of_each_stage_to_the_next():
    far = torch.ones(2, 1, 2, 2, dtype=torch.float64)
    # Successive candidates (Fourier amplitudes); their rankings differ per image.
    patterns = [[[1, 1, 1, 1], [1, 1, 1, 2]], [[1, 1, 1, 2], [1, 1, 1, 1]],
                [[1, 1, 2, 2], [1, 1, 3, 3]], [[1, 1, 4, 4], [1, 1, 2, 2]]]
    candidates = [transforms.inverse_fourier_transform(torch.tensor(p, dtype=torch.float64).reshape_as(far))
                  for p in patterns]
    inputs = []

    class ScriptedOSS(OSS):
        def update(self, x, c, alpha):
            inputs.append(x)
            return candidates[len(inputs) - 1]

    c = Constraints(far, far, torch.ones_like(far, dtype=torch.bool))
    out, _ = retrieval.run(c, ScriptedOSS(n_stages=2), 4)
    torch.testing.assert_close(inputs[2], torch.cat([candidates[0][:1], candidates[1][1:]]))
    torch.testing.assert_close(out, torch.cat([candidates[2][:1], candidates[3][1:]]))


def test_oss_runs_are_independent_per_image():
    x, c = problem((2, 2, 5, 8), radius=1.5)
    oss = OSS(enforce_magnitude=True, n_stages=3)
    out, _ = retrieval.run(c, oss, 13, init=x)
    for n in range(2):
        for k in range(2):
            sl = (slice(n, n + 1), slice(k, k + 1))
            single = Constraints(c.near[sl], c.far[sl], c.support[sl])
            torch.testing.assert_close(out[sl], retrieval.run(single, oss, 13, init=x[sl])[0])


def test_positive_density_oss_with_poisson_noise():
    generator = torch.Generator().manual_seed(3)
    truth = torch.rand((2, 1, 16, 16), dtype=torch.float64, generator=generator)
    support = supports.disk_support(truth, 4)
    truth = transforms.apply_support(truth, supports.disk_support(truth, 3))
    intensity = transforms.fourier_transform(truth).abs().square()
    peak = intensity.amax((-2, -1), keepdim=True)
    far = (torch.poisson(intensity / peak * 1000, generator=generator) * peak / 1000).sqrt()
    # The density mode only needs the far amplitude; the near amplitude is a placeholder start.
    c = Constraints(torch.ones_like(far), far, support)
    out, _ = retrieval.run_restarts(c, OSS(positivity=True), 200, restarts=3, generator=generator,
                                    score=lambda f: metrics.fourier_r_factor(transforms.fourier_transform(f), far))
    assert torch.count_nonzero(out.imag) == 0
    assert metrics.fourier_r_factor(transforms.fourier_transform(out), far).max() < .3


@cuda
def test_cuda_projection_run_matches_cpu():
    x, c = problem(dtype=torch.complex64)
    gpu = Constraints(c.near.cuda(), c.far.cuda(), c.support.cuda())
    cpu_step = OSS().update(x, c, (1.5, 2.))
    gpu_step = OSS().update(x.cuda(), gpu, (1.5, 2.))
    torch.testing.assert_close(gpu_step.cpu(), cpu_step, rtol=3e-4, atol=3e-5)
    out, history = retrieval.run(gpu, OSS(n_stages=2), 20, init=x.cuda())
    assert out.is_cuda and history['far_nmse'].is_cuda
