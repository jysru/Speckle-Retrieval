"""GRAFIC setup: experimental NF/FF camera pair -> NF field, in one call.

1. crop and prepare both frames, align the FF, and set a disk support (its
   radius from the FF autocorrelation unless given);
2. RAAR + ER from ``n_runs`` random phases at once, average the runs that agree
   (`retrieval.average_runs`), and refine the mean with ER;
3. refine that field by automatic differentiation against both planes.

``result = run(near_frame, far_frame, Settings(...))`` keeps every intermediate;
``result.save_mat(path)`` writes them, with the settings, for MATLAB.
"""
import dataclasses
import datetime
from dataclasses import dataclass
from functools import partial

import torch

from .. import initializers, metrics, optimization, preprocessing, retrieval, supports, transforms
from ..measurements import FittedDetector
from ..projections import ER, RAAR, Constraints


@dataclass(frozen=True)
class Settings:
    """Every choice of a run. Change one with ``dataclasses.replace(settings, name=value)``."""

    # Calibration: one FF DFT bin is one FF camera pixel.
    wavelength: float
    focal_length: float
    camera_pixel_size: float
    bin_factor: int = 1
    # Camera windows (rows, columns); a center of None is the frame's `preprocessing.feature_center`.
    window_nf: tuple = (400, 400)
    center_nf: tuple | None = None
    window_ff: tuple = (400, 400)
    center_ff: tuple | None = None
    # Background: dark pixels are below threshold times the frame peak.
    background_mode: str = 'clip'
    background_threshold_nf: float = 0.005
    background_threshold_ff: float = 0.1
    # FF alignment onto the grid (rotation in radians, shift (dy, dx) in binned FF pixels).
    far_flip_ud: bool = True
    far_flip_lr: bool = False
    far_rotation: float = 0.
    far_shift: tuple = (0., 0.)
    # Disk support; a radius of None is half the FF autocorrelation radius.
    disk_radius: float | None = None
    disk_offset: tuple = (0, 0)
    autocorrelation_level: float = 1e-3
    # Batch of RAAR + ER runs, averaged, then refined with ER.
    raar_beta: float = 0.85
    raar_steps: int = 600
    er_steps: int = 200
    n_runs: int = 8
    seed: int = 0
    min_overlap: float = 0.5
    refine_steps: int = 50
    record_every: int = 1
    # AD refinement (L-BFGS) against both planes.
    ad_plane_weights: tuple = (0.8, 1.)
    ad_steps: int = 50
    ad_lr: float = 0.01
    ad_fit_far_detector: tuple = ()


@dataclass
class Result:
    """Everything a run produced. Fields are complex [1, 1, N, N] on the N x N Fourier grid."""

    settings: Settings
    center_nf: tuple
    center_ff: tuple
    near_crop: torch.Tensor      # raw NF camera window
    far_crop: torch.Tensor       # raw FF camera window
    background_nf: float
    background_ff: float
    window_size: int             # N
    near: torch.Tensor           # measured NF amplitude inside the support, unit energy
    far: torch.Tensor            # measured FF amplitude, aligned, unit energy
    support: torch.Tensor
    disk_radius: float
    batch_fields: torch.Tensor   # [n_runs, 1, N, N], RAAR + ER from random phases
    raar_history: dict
    er_history: dict
    best_run: int                # run with the highest final FF intensity PCC (0-based)
    overlap: torch.Tensor        # [n_runs, n_runs] overlaps between runs
    kept: torch.Tensor           # [n_runs] runs averaged into mean_field
    mean_field: torch.Tensor
    field: torch.Tensor          # RAAR + ER result: the mean refined with ER
    ad_field: torch.Tensor       # final result
    ad_history: dict

    @property
    def far_detector(self):
        """The fitted FF detector corrections, or None."""
        return self.ad_history.get('far_detector')

    @property
    def final_near(self):
        """The AD field with zero phase at the brightest measured NF pixel."""
        row, column = divmod(self.near[0, 0].argmax().item(), self.near.shape[-1])
        return self.ad_field * torch.exp(-1j * self.ad_field[0, 0, row, column].angle())

    @property
    def final_far(self):
        return transforms.fourier_transform(self.ad_field)

    def scores(self):
        """FF intensity PCC, FF and NF amplitude NMSE of the RAAR + ER and AD fields, as floats."""
        values = {}
        for name, x in (('raar_er', self.field), ('ad', self.ad_field)):
            agreement = metrics.far_field_agreement(transforms.fourier_transform(x), self.far)
            values[f'{name}_far_pcc'] = agreement['far_pcc'].item()
            values[f'{name}_far_nmse'] = agreement['far_nmse'].item()
            values[f'{name}_near_nmse'] = metrics.normalized_mse(x, self.near).item()
        values['ad_overlap_with_raar_er'] = metrics.quality(self.ad_field, self.field).sqrt().item()
        return values

    def save_mat(self, path, original=None, **metadata):
        """Write the run to a MATLAB .mat file; ``metadata`` (e.g. the data file name) is saved too.

        original: the source data, e.g. the dict `scipy.io.loadmat` returned for the
            camera file, saved unchanged as the struct ``original`` (loadmat's
            ``__header__``-like entries are dropped).

        Tensors keep their complex type with singleton dimensions dropped;
        ``batch_fields`` becomes N x N x n_runs. Pixel centers stay 0-based,
        ``best_run`` becomes 1-based. Requires scipy.
        """
        from scipy.io import savemat

        run = {field.name: getattr(self, field.name) for field in dataclasses.fields(self)}
        run.update(
            settings=dataclasses.asdict(self.settings),
            batch_fields=self.batch_fields.squeeze(1).permute(1, 2, 0),
            best_run=self.best_run + 1,
            final_near=self.final_near,
            final_far=self.final_far,
            scores=self.scores(),
            metadata=metadata,
            saved=datetime.datetime.now().isoformat(timespec='seconds'),
        )
        if original is not None:
            run['original'] = {key: value for key, value in original.items() if not key.startswith('__')}
        savemat(path, _to_matlab(run), do_compression=True, long_field_names=True)


def run(near_frame, far_frame, settings, device=None):
    """Reconstruct the NF field from one NF and one FF camera frame (arrays or tensors [H, W])."""
    s = settings
    center_nf = s.center_nf or preprocessing.feature_center(near_frame)
    center_ff = s.center_ff or preprocessing.feature_center(far_frame)
    near_crop = _window(near_frame, s.window_nf, center_nf, device)
    far_crop = _window(far_frame, s.window_ff, center_ff, device)
    if not (near_crop.isfinite().all() and far_crop.isfinite().all()):
        raise ValueError('The camera windows contain non-finite values.')

    pixel_size = s.bin_factor * s.camera_pixel_size
    window_size = preprocessing.window_size(s.wavelength, s.focal_length, pixel_size, pixel_size)
    grid = (window_size, window_size)
    background_nf = preprocessing.estimate_background(near_crop, s.background_threshold_nf)
    background_ff = preprocessing.estimate_background(far_crop, s.background_threshold_ff)
    near_prepared = preprocessing.prepare(near_crop, background_nf, grid, bin_factor=s.bin_factor,
                                          mode=s.background_mode)
    far = preprocessing.prepare(far_crop, background_ff, grid, bin_factor=s.bin_factor, mode=s.background_mode,
                                flip_ud=s.far_flip_ud, flip_lr=s.far_flip_lr, rotation=s.far_rotation,
                                shift=s.far_shift)

    disk_radius = s.disk_radius
    if disk_radius is None:
        disk_radius = supports.autocorrelation_radius(far, s.autocorrelation_level).item() / 2
    support = supports.disk_support(near_prepared, radius=disk_radius, offset=s.disk_offset)
    near = transforms.normalize_field(near_prepared * support, norm_type='energy')

    batch = Constraints(*(tensor.expand(s.n_runs, -1, -1, -1) for tensor in (near, far, support)))
    generator = torch.Generator(device=near.device).manual_seed(s.seed)
    start = transforms.apply_support(initializers.random_phases(batch.near, generator=generator), batch.support)
    raar_state, raar_history = retrieval.run(batch, RAAR(beta=s.raar_beta), s.raar_steps, init=start,
                                             record_every=s.record_every)
    batch_fields, er_history = retrieval.run(batch, ER(), s.er_steps, init=raar_state,
                                             record_every=s.record_every)
    best_run = int(er_history['far_pcc'][-1, :, 0].argmax())
    mean_field, overlap, kept = retrieval.average_runs(batch_fields, reference=best_run,
                                                       min_overlap=s.min_overlap)
    field, _ = retrieval.run(Constraints(near, far, support), ER(), s.refine_steps, init=mean_field)

    ad_field, ad_history = optimization.reconstruct(
        (near, far), support, init=field, loss='amplitude_mse', optimize_amplitude=True,
        plane_weights=s.ad_plane_weights, fit_far_detector=s.ad_fit_far_detector,
        iterations=s.ad_steps, record_every=s.record_every, keep_best=True,
        optimizer=partial(torch.optim.LBFGS, lr=s.ad_lr, max_iter=10, history_size=10,
                          line_search_fn='strong_wolfe'),
    )
    return Result(
        settings=s, center_nf=center_nf, center_ff=center_ff, near_crop=near_crop, far_crop=far_crop,
        background_nf=background_nf, background_ff=background_ff, window_size=window_size,
        near=near, far=far, support=support, disk_radius=disk_radius,
        batch_fields=batch_fields, raar_history=raar_history, er_history=er_history, best_run=best_run,
        overlap=overlap[0], kept=kept[:, 0], mean_field=mean_field, field=field,
        ad_field=ad_field, ad_history=ad_history,
    )


def _window(frame, size, center, device):
    window = preprocessing.crop(frame, size, center)
    if isinstance(window, torch.Tensor):
        return window.to(device, torch.float32)
    return torch.as_tensor(window.astype('float32'), device=device)  # numpy: torch lacks some integer types


def _to_matlab(value):
    """Convert values to types scipy.io.savemat writes as MATLAB arrays, structs and cells."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().squeeze()
    if isinstance(value, dict):
        return {key: _to_matlab(item) for key, item in value.items()}
    if value is None:
        return []
    if isinstance(value, (tuple, list)) and value and all(isinstance(item, str) for item in value):
        import numpy as np
        return np.array(value, dtype=object)  # cell array of strings
    if isinstance(value, FittedDetector):
        return _to_matlab(value.values())
    return value
