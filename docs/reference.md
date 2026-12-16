# Reference

Conventions and options of `speckleret`. See the [README](../README.md) for
installation, a quick start, and the package layout. Function docstrings give
the exact arguments.

## Data conventions

- Fields and images are `[N, C, H, W]` tensors. Every function treats each image
  (batch item and channel) independently, including best-field selection.
- The near plane is the object plane; the far plane is the detector, related by
  the centered unitary FFT `fftshift(fft2(ifftshift(x), norm='ortho'))` unless a
  propagation model is given.
- Measurements are field **amplitudes** unless wrapped in a `Measurement` of
  another kind. Float32 data give complex64 fields; float64 gives complex128.
- A **support** is a boolean object-plane mask. Detector **masks** (in
  `Measurement` or `Constraints`) mark observed detector pixels.
- A global phase cannot be recovered; `metrics.quality` ignores it, and plots
  should align it for display only.

## Experimental frames

`preprocessing` turns camera frames (real intensities, last two dimensions
`(H, W)`) into amplitudes ready for retrieval.

- `window_size(wavelength, focal_length, near_pixel, far_pixel)`: grid size N
  for which one far DFT bin is one far camera pixel, `lambda f / (dx_near dx_far)`,
  with effective pixel sizes (binning and magnification included).
- `feature_center(frame, threshold=0.05)`: `(row, column)` of the centroid of a
  frame's bright features. The median is taken as the background and pixels
  below `threshold` times the remaining peak are ignored, so the dark area does
  not pull the centroid toward the frame center.
- `crop(frame, size, center)`: window of `size` centered on `center`; raises if
  it extends beyond the frame.
- `estimate_background(frames, threshold)`: mean of the pixels darker than
  `threshold` times the peak of the mean frame.
- `prepare(frame, background, size, ...)`: background subtraction
  (`to_amplitude`: negative values folded with `mode='abs'` or zeroed with
  `'clip'`), amplitude binning (`bin_image`), alignment (`align`: flips, then a
  rotation and a sub-pixel shift by one bilinear resampling), zero padding to
  `size`, and unit-energy normalization. Returns `[1, 1, *size]`.

A far-field shift only adds a linear phase to the near field, which the
retrieval fits; a fractional shift also slightly blurs the far image through
the bilinear resampling, so prefer integer shifts.

`supports.autocorrelation_radius(far, level)` sizes a disk support: the inverse
FFT of the far intensity is the object autocorrelation, which extends to twice
the disk radius. It returns the radius at which its radial mean falls below
`level` times its peak; the disk radius is half of it. The autocorrelation does
not depend on where the object is, so the disk position must come from the
near image.

## Measurements and losses (AD)

`Measurement(data, kind, mask, weight, gain, background)` describes a detector
image with the model `expected = gain * |field|**2 + background`.

| kind | data | typical loss |
| --- | --- | --- |
| `'amplitude'` (default) | calibrated field amplitude | `amplitude_mse` |
| `'intensity'` | sensor intensity | `intensity_mse`, `huber_intensity` |
| `'counts'` | raw photon counts | `poisson` |

Unobserved pixels (`mask=False`) may hold any value, NaN included; a zero
`weight` is equivalent. `Measurement.amplitude()` gives the calibrated amplitude
`sqrt((I - background) / gain)`, used for starting fields and projections.

`FittedDetector(measurement, fit)` extends that model with learnable
corrections, one value per image:

`expected = gain_m * gain * blur(rotate(|field|**2)) + background_m + background * scale`

where `gain_m` and `background_m` belong to the measurement and `scale` is the
mean measured intensity of each image. `fit` lists the corrections to learn:

| correction | meaning | start |
| --- | --- | --- |
| `'gain'` | factor on the measurement's gain | 1 |
| `'background'` | offset, in units of `scale` | 0 |
| `'blur'` | variance, in pixels², of a periodic Gaussian blur of the intensity (partial coherence, pixel response); negative values act as 0 | 0 |
| `'rotation'` | angle in radians about `(H // 2, W // 2)`, counterclockwise as displayed | 0 |

It can replace the measurement in any loss. `values()` returns the fitted
corrections; `amplitude()` undoes gain and background only.

Losses compare the field at the detector with a measurement and return `[N, C]`:

- `normalized_mse`: weighted MSE divided by the weighted mean squared target.
- `huber`: Huber loss of residuals divided by the target RMS (`delta` in those units).
- `pearson`: `1 - correlation`; ignores the overall scale and offset.
- `poisson`: Poisson negative log-likelihood minus its data-only minimum
  (generalized KL divergence). Only meaningful for raw counts.

Each comes in an amplitude and an intensity `domain`; `losses.LOSSES` names the
combinations. Pass options with `functools.partial`, e.g.
`partial(losses.huber, delta=0.5)`.

## AD reconstruction

`optimization.reconstruct(measurements, support, ...)`:

- **Parameterization**: by default the near amplitude is fixed to the measured
  one and only the phase is fitted, against the far plane only. With
  `optimize_amplitude=True` the full complex field is fitted against both planes
  (equal `plane_weights` by default), so neither is a hard constraint.
- **Optimizer**: any `optimizer(parameters)` factory. Adam with `lr=0.1` by
  default; for L-BFGS use
  `partial(torch.optim.LBFGS, max_iter=5, line_search_fn='strong_wolfe')`.
  Per-image losses are summed, so first-order updates of one image do not depend
  on the others. L-BFGS shares one line search across the batch.
- **Result**: with `keep_best=True` (default) each image gets the evaluated
  field with the lowest objective, initial field included, so the objective
  never gets worse than the start. With `keep_best=False`, the last iterate.
- **History**: `iteration`, `loss`, `far_nmse`, `far_pcc` sampled every
  `record_every` steps (plus the first and last), and `best_loss`,
  `best_iteration` per image.
- **Propagation**: `forward(field)` can be any deterministic differentiable
  model, including a different detector size.
- **Far detector corrections**: `fit_far_detector`, empty by default, names
  the `FittedDetector` corrections fitted together with the field (any of
  `'gain'`, `'background'`, `'blur'`, `'rotation'`). The history then also
  holds each correction `[T, N, C]` and `far_detector`, set to the corrections
  of the returned field, and the far metrics use the measurement corrected for
  gain and background. No shift correction is needed: a far shift is a near
  phase tilt, which the field fits. With few constraints, gain and background
  can trade off against each other and the field can move to another solution:
  check its overlap with the starting field.

`optimization.hybrid_reconstruct` runs RAAR from several random starts, ranks
every iterate per image with the same objective as the refinement (masks,
weights and detector model included), and refines the best one with
`reconstruct`. It uses FFT propagation.

## Projection algorithms

`Constraints(near, far, support, near_mask=None, far_mask=None, forward, inverse)`
provides:

- `project_far` (P_M): replace the far amplitude by the measured one, keep the phase;
- `project_near` (P_S): zero outside the support, measured near amplitude inside;
- `far_error`: per-image normalized far amplitude MSE.

Unobserved pixels are left unconstrained by the projections. Algorithms are
objects called as `algorithm(x, constraints)`:

| Algorithm | Update |
| --- | --- |
| `ER()` | P_S P_M x |
| `SF()` | R_S P_M x, with R = 2P - I |
| `HIO(beta, enforce_magnitude)` | P_M x inside the support, x - beta P_M x outside |
| `DM(beta)` | difference map, gamma_S = 1/beta, gamma_M = -1/beta |
| `ASR()` | (R_S R_M x + x) / 2 |
| `HPR(beta)` | hybrid projection reflection |
| `RAAR(beta)` | beta ASR(x) + (1 - beta) P_M x |
| `OSS(beta, n_stages, positivity, enforce_magnitude)` | HIO with staged smoothing outside the support |
| `AP(near_weight)` | P_support(w P_S x + (1 - w) P_M x): least-squares compromise between both planes |

By default HIO and OSS impose only the support; `enforce_magnitude=True` also
imposes the measured near amplitude. Raw iterates of HIO, RAAR, DM and OSS keep
feedback outside the support: finish with a few `ER()` updates, or apply
`transforms.apply_support`, to obtain an object estimate.

### OSS

Oversampling smoothness ([Rodriguez et al. 2013](https://doi.org/10.1107/S0021889813002471)):
each update is HIO followed by a Fourier Gaussian low-pass of the whole field,
kept only outside the support (`transforms.fourier_gaussian_filter`, width in
Fourier bins). The run is split into `n_stages` near-equal stages (the first
ones get the remainder) whose width decreases linearly from `(H, W)` to
`(1/H, 1/W)`. Each stage starts from the previous stage's best iterate, ranked
per image by the scaled far R-factor (`metrics.fourier_r_factor`, with a
least-squares scale), and the last stage's best is returned.

The default is a complex, support-only extension suited to speckles.
`positivity=True` is the paper's real, nonnegative density mode: it only needs
the far amplitude, so pass a placeholder near amplitude such as
`torch.ones_like(far)` to `Constraints`.

### Runners

- `retrieval.run(constraints, algorithm, iterations, init=None)` returns the last
  iterate, or with `best_by=score` the per-image iterate of lowest score. History:
  `iteration`, `far_nmse`, `far_pcc`.
- `retrieval.run_restarts(...)` repeats `run` from random phases and returns,
  per image, the iterate with the lowest `score` (default: far NMSE) over all
  iterations of all restarts. Restarts run one after another.
- `retrieval.average_runs(fields, reference, min_overlap)` takes R runs of one
  image stacked along the batch dimension (e.g. a batch of random starts),
  leaves out the runs whose median overlap with the others is below
  `min_overlap`, aligns the global phase of the others to run `reference`, and
  averages them. Refine the mean with a few `ER()` updates: averaging
  attenuates what the runs disagree on.

## Propagation and sampling

`propagation.angular_spectrum` uses the exact scalar longitudinal wavenumber and
discards evanescent waves by default (`evanescent='decay'` attenuates them, for
forward propagation only). `propagation.fresnel` uses the paraxial transfer
function. Lengths are in meters; `pixel_size` may be `(dy, dx)`. The grid is
kept as is: choose the window, spacing and distance to avoid wraparound and
aliasing. For repeated use, build `transfer_function(...)` once and call
`propagate(field, transfer)`.

## Metrics

All metrics return `[N, C]` and accept a boolean mask or nonnegative weights.

- `normalized_mse`: amplitude MSE divided by the target's mean squared amplitude.
- `pearson`: correlation of amplitudes (pass intensities for intensity PCC).
- `quality`: squared normalized overlap, invariant to global phase and scale.
- `fourier_r_factor`: scaled L1 amplitude residual used by OSS.

Undefined correlations and overlaps (constant or empty images) are reported as
zero; this is a convention, not a measurement of disagreement.

## Benchmark output

`python -m benchmarks.reconstruction` prints the configuration, versions, timing
(reconstruction only, CUDA synchronized), the fraction of images whose far NMSE
is below `--success-nmse`, and per-image residuals: measured, noiseless,
support-restricted and observed-pixel far NMSE, R-factor, and overlap with the
known synthetic field. Success is a measurement criterion, not proof of unique
recovery. Compare timings on one machine only.
