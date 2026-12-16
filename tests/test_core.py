"""Transforms, propagation, supports, metrics and initializers."""
import math

import numpy as np
import pytest
import torch

from conftest import cuda, random_field
from speckleret import initializers, metrics, propagation, supports, transforms


@pytest.mark.parametrize('shape', [(2, 2, 7, 10), (1, 1, 8, 8), (1, 2, 9, 11)])
def test_centered_fft_matches_numpy_and_is_unitary(shape):
    x = random_field(shape)
    expected = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x.numpy(), axes=(-2, -1)), norm='ortho'),
                               axes=(-2, -1))
    actual = transforms.fourier_transform(x)
    torch.testing.assert_close(actual, torch.from_numpy(expected))
    torch.testing.assert_close(transforms.inverse_fourier_transform(actual), x)
    torch.testing.assert_close(actual.abs().square().sum((-2, -1)), x.abs().square().sum((-2, -1)))


@pytest.mark.parametrize('size', [(7, 10), (11, 14), (12, 13)])
def test_pad_then_crop_restores_the_centered_image(size):
    x = random_field((1, 1, 7, 10))
    padded = transforms.pad_to_size(x, size)
    assert padded.shape[-2:] == size
    torch.testing.assert_close(transforms.crop_to_size(padded, (7, 10)), x)


@pytest.mark.parametrize('dtype', [torch.complex64, torch.complex128])
def test_fourier_gaussian_filter_attenuates_a_known_bin_and_preserves_dc(dtype):
    spectrum = torch.zeros((2, 1, 7, 10), dtype=dtype)
    spectrum[..., 3, 5] = 2
    spectrum[..., 4, 7] = 1
    out = transforms.fourier_gaussian_filter(transforms.inverse_fourier_transform(spectrum), (2., 3.))
    filtered = transforms.fourier_transform(out)
    torch.testing.assert_close(filtered[..., 3, 5], spectrum[..., 3, 5])
    factor = np.exp(-.5 * ((1 / 2) ** 2 + (2 / 3) ** 2))
    torch.testing.assert_close(filtered[..., 4, 7], spectrum[..., 4, 7] * factor)
    assert out.dtype == dtype


@pytest.mark.parametrize('propagate', [propagation.angular_spectrum, propagation.fresnel])
def test_propagation_of_a_tilted_plane_wave(propagate):
    spectrum = torch.zeros((1, 1, 9, 12), dtype=torch.complex128)
    spectrum[..., 4, 7] = 1
    wave = transforms.inverse_fourier_transform(spectrum)
    wavelength, dx, dz = 1e-6, 5e-6, 7e-6
    k, kx = 2 * math.pi / wavelength, 2 * math.pi / (12 * dx)
    kz = math.sqrt(k * k - kx * kx) if propagate is propagation.angular_spectrum else k - kx * kx / (2 * k)
    expected = wave * complex(math.cos(dz * kz), math.sin(dz * kz))
    torch.testing.assert_close(propagate(wave, dz, wavelength, dx), expected)


def test_backward_propagation_inverts_forward_on_rectangular_pixels():
    x = random_field()
    options = dict(wavelength=1064e-9, pixel_size=(4e-6, 7e-6))
    forward = propagation.angular_spectrum(x, 1e-4, **options)
    torch.testing.assert_close(propagation.angular_spectrum(forward, -1e-4, **options), x)


def test_evanescent_waves_are_discarded_or_decay():
    options = dict(shape=(8, 8), dz=1e-7, wavelength=1e-6, pixel_size=1e-7)
    discard = propagation.transfer_function(**options)
    decay = propagation.transfer_function(**options, evanescent='decay')
    assert discard[0, 0] == 0
    assert 0 < decay[0, 0].abs() < 1


def test_supports_have_the_field_shape_and_are_independent_per_image():
    x = random_field().abs()
    for make_support in (supports.disk_support, supports.square_support):
        assert make_support(x, 2).shape == x.shape
    batched = supports.shrinkwrap(x)
    assert torch.equal(batched, torch.cat([supports.shrinkwrap(x[i:i + 1]) for i in range(2)]))
    assert not supports.threshold_support(torch.zeros_like(x)).any()
    assert not supports.shrinkwrap(torch.zeros_like(x)).any()


def test_pearson_extremes_and_constant_images():
    x = torch.arange(4, dtype=torch.float64).reshape(1, 1, 2, 2)
    torch.testing.assert_close(metrics.pearson(x, x), torch.ones(1, 1, dtype=x.dtype))
    torch.testing.assert_close(metrics.pearson(x, -x), -torch.ones(1, 1, dtype=x.dtype))
    constant = torch.ones_like(x, requires_grad=True)
    correlation = metrics.pearson(constant, x)
    assert correlation.item() == 0
    correlation.sum().backward()
    assert torch.isfinite(constant.grad).all()


def test_quality_detects_amplitude_errors_and_ignores_global_phase_and_scale():
    x = torch.tensor([1., 100.], dtype=torch.float64).reshape(1, 1, 1, 2)
    assert metrics.quality(x, x.flip(-1)).item() < 0.001
    phase = torch.exp(torch.tensor(1.3j, dtype=torch.complex128))
    torch.testing.assert_close(metrics.quality(x, 3 * x * phase), torch.ones(1, 1, dtype=x.dtype))
    assert metrics.quality(x, torch.zeros_like(x)).item() == 0


def test_normalized_mse_is_scale_invariant():
    x = random_field().abs()
    expected = metrics.normalized_mse(x, 1.5 * x)
    torch.testing.assert_close(metrics.normalized_mse(x * 1e-12, 1.5e-12 * x), expected)


def test_masks_and_weights_restrict_metrics_per_image():
    x = random_field()
    mask = torch.zeros(7, 10, dtype=torch.bool)
    mask[1:5, 2:8] = True
    y = torch.where(mask, x, 100 * x)
    q = metrics.quality(x, y, mask)
    assert q.shape == (2, 2)
    torch.testing.assert_close(q, torch.ones_like(q))
    torch.testing.assert_close(metrics.mse(x, y, mask), torch.zeros_like(q))
    for n in range(2):
        for c in range(2):
            torch.testing.assert_close(metrics.pearson(x, y, mask)[n, c],
                                       metrics.pearson(x[n, c][mask][None, :], y[n, c][mask][None, :]))
    # Weights act as pixel multiplicities; NaNs at zero weight are ignored.
    values = torch.tensor([1., 2., float('nan')], dtype=torch.float64).reshape(1, 1, 1, 3)
    weight = torch.tensor([1., 3., 0.], dtype=torch.float64)
    assert metrics.spatial_mean(values, weight).item() == pytest.approx(7 / 4)


def test_r_factor_scaling_and_zero_cases():
    y = torch.tensor([1., 2., 3., 4.], dtype=torch.float64).reshape(1, 1, 2, 2)
    torch.testing.assert_close(metrics.fourier_r_factor(torch.cat([2 * y, 3 * y]), y),
                               torch.zeros(2, 1, dtype=y.dtype))
    assert metrics.fourier_r_factor(torch.zeros_like(y), y).item() == 1
    assert metrics.fourier_r_factor(y, torch.zeros_like(y)).item() == 10
    perturbed = y.clone()
    perturbed[..., 0, 0] += 2
    gamma = (perturbed * y).sum() / perturbed.square().sum()
    expected = (y - gamma * perturbed).abs().sum() / y.sum()
    torch.testing.assert_close(metrics.fourier_r_factor(perturbed, y).squeeze(), expected)


def test_seeded_initializers_keep_amplitude_shape_and_precision():
    amplitude = random_field().abs()
    a = initializers.random_phases(amplitude, torch.Generator().manual_seed(5))
    b = initializers.random_phases(amplitude, torch.Generator().manual_seed(5))
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a.abs(), amplitude)
    assert initializers.flat_phases(amplitude).dtype == torch.complex128
    for initialize in (initializers.thresholded_random_phase, initializers.autocorrelation_svd,
                       initializers.random_phase_multistart):
        out = initialize(amplitude, generator=torch.Generator().manual_seed(5))
        assert out.shape == amplitude.shape and out.dtype == torch.complex128


def test_thresholded_initializer_drops_the_weakest_fraction():
    far = torch.arange(1, 17, dtype=torch.float64).reshape(1, 1, 4, 4)
    out = initializers.thresholded_random_phase(far, drop_fraction=0.25,
                                                generator=torch.Generator().manual_seed(1))
    assert (transforms.fourier_transform(out).abs() < 1e-10).sum() == 4


@cuda
def test_cuda_matches_cpu():
    x = random_field(dtype=torch.complex64)
    for operation in (transforms.fourier_transform, supports.shrinkwrap,
                      lambda f: propagation.angular_spectrum(f, 1e-4, 1064e-9, 5e-6)):
        torch.testing.assert_close(operation(x.cuda()).cpu(), operation(x), rtol=3e-4, atol=3e-5)


def test_remove_tilt_recenters_the_far_field_and_keeps_the_amplitude():
    # A Gaussian beam negligible at the grid edge has a compact spectrum: no truncation
    # or wraparound biases its centroid. Double precision throughout, like the comparison.
    coordinates = torch.arange(33., dtype=torch.float64) - 16
    y, x = torch.meshgrid(coordinates, coordinates, indexing='ij')
    beam = torch.exp(-(y.square() + x.square()) / 20).to(torch.complex128)[None, None]
    tilted = beam * torch.exp(2j * math.pi * (3 * y - 2 * x) / 33)
    untilted = transforms.remove_tilt(tilted)
    torch.testing.assert_close(untilted.abs(), tilted.abs())
    torch.testing.assert_close(transforms.fourier_transform(untilted).abs(),
                               transforms.fourier_transform(beam).abs())


def test_radial_mean_of_a_ring_pattern():
    image = torch.zeros(1, 1, 9, 9, dtype=torch.float64)
    image[..., 4, 4] = 2
    image[..., 4, 6] = 4
    profile = transforms.radial_mean(image)[0, 0]
    assert profile[0] == 2 and profile[2] == 4 / 12  # 12 pixels round to radius 2
    assert profile[1] == 0 and profile[3:].abs().sum() == 0


def test_autocorrelation_radius_of_a_disk_is_its_diameter():
    disk = supports.disk_support(torch.zeros(2, 1, 64, 64), 6).to(torch.complex128)
    radius = supports.autocorrelation_radius(transforms.fourier_transform(disk).abs())
    assert radius.shape == (2, 1)
    assert (radius - 12).abs().max() <= 1
