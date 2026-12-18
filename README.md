# Speckle-Retrieval

Phase retrieval of complex optical fields from near-field and far-field
intensity measurements, with PyTorch (CPU or GPU). Two families of methods
share the same data conventions and can be chained:

- **projection algorithms** (ER, HIO, RAAR, OSS, ...), and
- **automatic-differentiation (AD) reconstruction**: gradient descent on the
  field, with detector models and robust or Poisson losses.

## Installation

Python 3.10 or newer. In a virtual environment:

```bash
python -m pip install -e ".[notebooks]"   # package + matplotlib and scipy, as used by the notebooks
python -m pip install -e ".[dev]"         # + test dependencies
```

For a particular CUDA build, install the matching PyTorch wheel first.

## Notebooks

- [Walkthrough](notebooks/pytorch_reconstruction_walkthrough.ipynb): simulated
  speckle field (bundled data); compares AD, RAAR followed by ER, and both chained.
- [Toy examples](notebooks/toy_examples.ipynb): Gaussian beams with polynomial
  phases, retrieved by Fourier and by Fresnel phase retrieval; the twin ambiguity.
- [Simulation examples](notebooks/simulation_examples.ipynb): batches of images,
  every projection algorithm, restarts, callbacks, noisy photon counts with a
  beam stop, and detectors at a finite distance.
- [Experimental data](notebooks/pytorch_reconstruction_experimental.ipynb):
  hollow-core fiber camera frames, with support, algorithm, and optimizer choices.
- [Experimental RAAR + ER, then AD](notebooks/raar_er_experimental.ipynb): one
  near/far camera pair; automatic window centering, a disk support sized from
  the far-field autocorrelation, a batch of RAAR + ER runs averaged into a
  consensus, then AD refinement against both planes, optionally fitting far
  detector corrections (gain, background, blur, rotation).
- [GRAFIC phase retrieval](notebooks/graphic_pr.ipynb): the same procedure in one
  call, `speckleret.pipelines.graphic.run`, with its diagnostic plots, export of
  the run to MATLAB, and a loop over a folder of shots.
- [GRAFIC transfer matrix](notebooks/graphic_tm.ipynb): the TM from the retrieved
  basis fields, their unknown complex factors fitted to the retrieved multi-shot
  fields of known input phases (cross-checked against the measured far fields),
  tested on held-out shots, diagnosed (alignment, drift, saturation, limits of
  the basis, input errors), analyzed by SVD, used to compute the phase-only
  inputs for a target field, and saved for MATLAB as a matrix `y = A x` with
  every multi-shot it predicts.

## Quick start

Data are tensors of shape `[N, C, H, W]` (batch, channel, height, width); every
image is processed independently. Measurements are **field amplitudes**, the
square roots of background-corrected intensities: `intensity.clamp_min(0).sqrt()`.

```python
import torch
from speckleret import metrics, optimization, retrieval, supports, transforms
from speckleret.projections import ER, RAAR, Constraints

# A synthetic object and its two measured amplitudes.
generator = torch.Generator().manual_seed(7)
reference = torch.randn(2, 1, 32, 32, dtype=torch.complex64, generator=generator)
support = supports.disk_support(reference, radius=8)
reference = transforms.apply_support(reference, support)
near = reference.abs()
far = transforms.fourier_transform(reference).abs()

# Projections: RAAR from 4 random starts, then an ER finish.
constraints = Constraints(near, far, support)
field, info = retrieval.run_restarts(constraints, RAAR(beta=0.9), iterations=200, restarts=4,
                                     generator=generator)
field, history = retrieval.run(constraints, ER(), iterations=50, init=field)

print('Far NMSE:', constraints.far_error(field))
print('Overlap with the reference:', metrics.quality(field, reference, support))

# AD refinement of that result (phase only, Adam by default).
refined, history = optimization.reconstruct((near, far), support, init=field, iterations=50)
```

Every solver returns `(field, history)`. Histories hold `iteration` and per-image
`[T, N, C]` diagnostics such as `far_nmse` and `far_pcc`; plot them with
`speckleret.plots.plot_history`. A low far-field residual alone does not prove
that the recovered field is correct: no algorithm guarantees unique recovery
from two intensity measurements, so compare several starts.

## Package layout

| Module | Contents |
| --- | --- |
| `preprocessing` | Experimental frames to amplitudes: window centering, cropping, background, binning, alignment, Fourier window size |
| `transforms` | Centered unitary FFTs, Fourier Gaussian filter, crop/pad, normalization, tilt removal, radial mean |
| `propagation` | Angular-spectrum and Fresnel free-space propagation |
| `supports` | Object supports: disk, square, threshold, shrinkwrap; disk radius from the far-field autocorrelation |
| `initializers` | Starting fields (flat or random phases, experimental heuristics) |
| `measurements` | `Measurement`: detector image, kind (amplitude/intensity/counts), mask, weights, gain, background; `FittedDetector`: learnable detector corrections |
| `losses` | Data-fidelity losses for AD (normalized MSE, Huber, Pearson, Poisson) |
| `projections` | `Constraints` and the algorithms ER, SF, HIO, DM, ASR, HPR, RAAR, OSS, AP |
| `retrieval` | `run`, `run_restarts` and `average_runs` for projection algorithms |
| `optimization` | `reconstruct` (AD, optionally with far detector corrections) and `hybrid_reconstruct` (RAAR restarts, then AD) |
| `pipelines.graphic` | GRAFIC NF/FF camera pair, RAAR + ER batch then AD, in one call: `run(near_frame, far_frame, Settings(...))`, a `Result` with every stage, `Result.save_mat` for MATLAB |
| `metrics` | Per-image NMSE, Pearson correlation, overlap quality, R-factor |
| `tracking` | Histories and per-image best fields shared by all solvers |
| `noise`, `plots` | Simulation noise and matplotlib helpers |

### Where to add things

- **A projection algorithm**: subclass `projections.Algorithm` and write its
  update with `constraints.project_far` and `constraints.project_near`.
  `ER`, `RAAR` and `OSS` are examples of increasing complexity.
- **A loss**: write `loss(field, measurement) -> [N, C]` in `losses` and add it
  to `losses.LOSSES`, or pass the function directly to `reconstruct(loss=...)`.
- **A propagation model**: pass any differentiable `forward(field)` to
  `reconstruct`, and `forward`/`inverse` to `Constraints` for projections.
- **Monitoring or early stopping**: pass `callback(iteration, field)` to any
  solver; returning `True` stops it.

[docs/reference.md](docs/reference.md) describes the conventions and options in
detail.

## Tests and benchmarks

```bash
python -m pytest -q
python -m benchmarks.reconstruction --method raar --restarts 4
python -m benchmarks.reconstruction --method hybrid --optimizer lbfgs --refinement-iterations 20
# Noisy photon counts, amplitude fitting, and missing far-field pixels:
python -m benchmarks.reconstruction --method hybrid --loss poisson --photons-per-peak 1000 --optimize-amplitude --detector-mask-fraction 0.1
# The original real, nonnegative OSS mode:
python -m benchmarks.reconstruction --method oss --object-type positive --iterations 2000 --photons-per-peak 1000
```

The tests check numerical identities, analytic propagation, the algorithm
definitions, per-image independence, selection, and seeded recoveries; CUDA
checks run when a GPU is available. The benchmark prints a JSON report of
timings and per-image residuals on simulated data.
