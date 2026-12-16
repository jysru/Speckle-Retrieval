"""Preparation of experimental frames."""
import math

import pytest
import torch

from speckleret import preprocessing, transforms


def test_crop_takes_a_centered_window_and_rejects_overflow():
    frame = torch.arange(60.).reshape(6, 10)
    torch.testing.assert_close(preprocessing.crop(frame, (2, 4), (3, 5)), frame[2:4, 3:7])
    with pytest.raises(ValueError):
        preprocessing.crop(frame, (4, 4), (1, 5))


def test_feature_center_finds_a_bright_disk_on_a_noisy_background():
    generator = torch.Generator().manual_seed(0)
    y, x = torch.meshgrid(torch.arange(120.), torch.arange(200.), indexing='ij')
    disk = ((y - 40).square() + (x - 150).square() <= 15 ** 2).float()
    frame = 10 + torch.rand(120, 200, generator=generator) + 50 * disk
    assert preprocessing.feature_center(frame.numpy()) == (40, 150)


def test_window_size_makes_one_dft_bin_one_far_pixel():
    near_pixel, far_pixel = 6.9e-6, 6.9e-6
    n = preprocessing.window_size(561.4e-9, 100e-3, near_pixel, far_pixel)
    assert n == 1179
    far_bin = 561.4e-9 * 100e-3 / (n * near_pixel)
    assert far_bin == pytest.approx(far_pixel, rel=1e-3)


def test_background_is_the_mean_of_dark_pixels():
    frames = torch.full((3, 8, 8), 2.)
    frames[:, 2:5, 2:5] = 100.
    assert preprocessing.estimate_background(frames, threshold=0.1) == pytest.approx(2.)


@pytest.mark.parametrize('mode, expected', [('abs', [2., 1., 0.]), ('clip', [2., 0., 0.])])
def test_to_amplitude_folds_or_clips_negative_intensities(mode, expected):
    amplitude = preprocessing.to_amplitude(torch.tensor([5., 0., 1.]), 1., mode)
    torch.testing.assert_close(amplitude, torch.tensor(expected))


def test_bin_image_averages_blocks_and_rejects_remainders():
    image = torch.arange(16.).reshape(1, 1, 4, 4)
    torch.testing.assert_close(preprocessing.bin_image(image, 2),
                               torch.tensor([[[[2.5, 4.5], [10.5, 12.5]]]]))
    with pytest.raises(ValueError):
        preprocessing.bin_image(image, 3)


def test_align_flips_shifts_and_rotates():
    image = torch.rand((1, 1, 7, 7), dtype=torch.float64)
    torch.testing.assert_close(preprocessing.align(image, flip_ud=True), image.flip(-2))
    torch.testing.assert_close(preprocessing.align(image, flip_lr=True), image.flip(-1))

    shifted = preprocessing.align(image, shift=(1., -2.))
    expected = torch.zeros_like(image)
    expected[..., 1:, :-2] = image[..., :-1, 2:]
    torch.testing.assert_close(shifted, expected)

    rotated = preprocessing.align(image, rotation=math.pi / 2)
    torch.testing.assert_close(rotated, torch.rot90(image, 1, dims=(-2, -1)))


def test_prepare_gives_a_centered_unit_energy_amplitude():
    frame = torch.arange(24.).reshape(4, 6) + 2
    prepared = preprocessing.prepare(frame, 1., (9, 9), bin_factor=2)
    assert prepared.shape == (1, 1, 9, 9)
    torch.testing.assert_close(prepared.square().sum(), torch.tensor(1.))
    binned = transforms.crop_to_size(prepared, (2, 3))
    assert torch.all(binned > 0) and torch.count_nonzero(prepared) == 6
