"""The GRAFIC pipeline, end to end on a synthetic camera pair."""
import dataclasses

import pytest
import torch

from speckleret import supports, transforms
from speckleret.pipelines import graphic
from conftest import random_field


def synthetic_frames(size=64, radius=8):
    """NF and FF camera intensities of a random field in a disk, on a background of 1 count."""
    field = random_field((1, 1, size, size), dtype=torch.complex64)
    field = transforms.apply_support(field, supports.disk_support(field, radius=radius))
    frames = [x.abs().square()[0, 0] for x in (field, transforms.fourier_transform(field))]
    return [(1000 * frame / frame.max() + 1).numpy() for frame in frames]


@pytest.fixture(scope='module')
def result():
    settings = graphic.Settings(
        # One FF DFT bin per FF pixel on a 64 x 64 grid.
        wavelength=1e-6, focal_length=6.4e-3, camera_pixel_size=1e-5,
        window_nf=(64, 64), center_nf=(32, 32), window_ff=(64, 64), center_ff=(32, 32),
        background_threshold_ff=0.01, far_flip_ud=False, disk_radius=10,
        raar_steps=100, er_steps=30, n_runs=3, refine_steps=10, ad_steps=5,
        ad_fit_far_detector=('gain',),
    )
    return graphic.run(*synthetic_frames(), settings)


def test_run_keeps_every_stage(result):
    assert result.window_size == 64
    assert result.batch_fields.shape == (3, 1, 64, 64)
    assert result.overlap.shape == (3, 3) and result.kept.shape == (3,)
    assert result.ad_field.shape == result.field.shape == (1, 1, 64, 64)
    assert set(result.far_detector.values()) == {'gain'}
    scores = result.scores()
    assert scores['ad_far_pcc'] > 0.9
    assert scores['ad_far_nmse'] <= scores['raar_er_far_nmse'] * 1.01


def test_settings_change_with_replace():
    settings = graphic.Settings(wavelength=1e-6, focal_length=1e-3, camera_pixel_size=1e-5)
    assert dataclasses.replace(settings, raar_beta=0.9).raar_beta == 0.9


def test_save_mat_round_trips(result, tmp_path):
    io = pytest.importorskip('scipy.io')
    path = tmp_path / 'run.mat'
    original = {'__header__': b'camera file', 'img2': torch.ones(4, 6).numpy().astype('uint16'), 'exposure': 2.5}
    result.save_mat(path, original=original, data_file='synthetic')
    saved = io.loadmat(path, simplify_cells=True)
    assert set(saved['original']) == {'img2', 'exposure'}
    assert saved['original']['img2'].dtype.name == 'uint16' and saved['original']['img2'].shape == (4, 6)
    torch.testing.assert_close(torch.as_tensor(saved['ad_field']), result.ad_field[0, 0].cpu())
    assert saved['batch_fields'].shape == (64, 64, 3)
    assert saved['best_run'] == result.best_run + 1
    assert saved['settings']['raar_steps'] == 100
    assert saved['settings']['ad_fit_far_detector'] == 'gain'
    assert saved['ad_history']['far_detector']['gain'] == pytest.approx(
        result.far_detector.values()['gain'].item())
    assert saved['metadata']['data_file'] == 'synthetic'
