# Speckle-Retrieval

Phase retrieval of complex optical fields from near-field and far-field
measurements, implemented in PyTorch (`speckleret.torch`).

## Installation

Python 3.10 or newer is required. Install in a virtual environment:

```bash
python -m pip install -e .
# Plotting helpers used by the notebooks:
python -m pip install -e ".[plots]"
# Regression tests:
python -m pip install -e ".[dev]"
```

For a particular CUDA build, install the appropriate PyTorch wheel for your
machine before installing this package.

## Quick start

For an executed end-to-end example with the bundled GRIN speckle field, see
[the PyTorch reconstruction walkthrough](notebooks/pytorch_reconstruction_walkthrough.ipynb).
It compares Adam, RAAR followed by ER, and RAAR-ER followed by Adam on a shared
starting field, with side-by-side recovered phases and phase errors.

For experimental hollow-core camera data, see
[the experimental PyTorch reconstruction notebook](notebooks/pytorch_reconstruction_experimental.ipynb).
It loads the dated NF/FF NPZ pair, offers support and reconstruction choices,
and compares Fourier intensity PCC without modal decomposition.

Inputs have shape `[N,C,H,W]`: batch, channel, height, width. Magnitudes are
**field amplitudes**, not camera intensities. After background correction, a
nonnegative measured intensity is converted with `intensity.clamp_min(0).sqrt()`.
All arrays used together must be on the same device, with compatible precision.
Float32 amplitudes produce complex64 fields; float64 produces complex128.

This synthetic example requires no external data:

```python
import torch
from speckleret.torch import transforms, supports, retrieval, metrics

# Explicit CPU fallback also makes this example usable without CUDA.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
generator = torch.Generator(device=device).manual_seed(7)
reference = torch.randn(2, 1, 32, 32, dtype=torch.complex64,
                        device=device, generator=generator)
support = supports.disk_support(reference, radius=8)
reference = transforms.apply_support(reference, support)
near = reference.abs()
far = transforms.fourier_transform(reference).abs()

field, diagnostics = retrieval.run_restarts(
    (near, far), support=support, n_restarts=4,
    generator=torch.Generator(device=device).manual_seed(8),
    algorithm=retrieval.RAAR, max_iter=200, metric_every=20,
)
print('Far-field NMSE:', metrics.normalized_mse(
    transforms.fourier_transform(field), far).cpu())
print('Reference overlap:', metrics.quality(field, reference, mask=support).cpu())
```

Several RAAR starts followed by automatic-differentiation refinement:

```python
from speckleret.torch import optimization

field, diagnostics = optimization.hybrid_reconstruct(
    (near, far), support,
    n_restarts=4, projection_iter=100, refinement_iter=20,
    optimizer_class=torch.optim.LBFGS,
    optimizer_kwargs={'max_iter': 5, 'history_size': 10,
                      'line_search_fn': 'strong_wolfe'},
    generator=torch.Generator(device=device).manual_seed(11),
)
print('Before AD:', diagnostics['refinement']['initial_loss'].cpu())
print('After AD:', diagnostics['refinement']['final_loss'].cpu())
```

No algorithm here guarantees unique recovery of arbitrary fields from two
intensity measurements; try multiple starts and compare residuals in both planes.

## Package layout

| Module | Contents |
| --- | --- |
| `transforms` | Centered unitary FFTs, angular-spectrum and Fresnel propagation, cropping and padding |
| `supports` | Object support masks, shrinkwrap, Gaussian smoothing |
| `initializers` | Initial phases and fields for projection or gradient methods |
| `retrieval` | Projection algorithms (ER, HIO, RAAR, OSS, ...) and the batched `run`/`run_restarts` runners |
| `optimization` | Detector measurement losses and automatic-differentiation reconstruction |
| `metrics` | Per-image MSE, Pearson, overlap quality and Fourier R factor |
| `noise` | Synthetic intensity and phase noise |
| `plots` | Matplotlib helpers (requires the `plots` extra) |

See [docs/reference.md](docs/reference.md) for the detailed semantics of losses,
detector models, diagnostics, OSS scheduling, and propagation sampling, and
[CHANGELOG.md](CHANGELOG.md) for API changes and migration notes.

The former NumPy implementation and the notebooks that depend on it are archived,
unmaintained, in [legacy/](legacy/README.md).

## Validation and benchmarks

```bash
python -m pytest -q
python -m benchmarks.torch_reconstruction --method phase --device cpu
python -m benchmarks.torch_reconstruction --method raar --device cuda --restarts 4
python -m benchmarks.torch_reconstruction --method lbfgs --iterations 20 --lbfgs-inner-iterations 5
python -m benchmarks.torch_reconstruction --method hybrid --optimizer lbfgs --refinement-iterations 20
# Noisy two-plane counts, soft amplitude, and missing far-field pixels:
python -m benchmarks.torch_reconstruction --method hybrid --loss poisson --photons-per-peak 1000 --optimize-amplitude --detector-mask-fraction 0.1
# Original real/nonnegative OSS mode with Poisson-corrupted intensities:
python -m benchmarks.torch_reconstruction --method oss --object-type positive --iterations 2000 --photons-per-peak 1000
# Sensitivity to intensity noise and a one-pixel far-field calibration error:
python -m benchmarks.torch_reconstruction --method raar --noise-std 0.001 --shift-x 1
```

Tests cover numerical identities, analytic tilted-plane-wave propagation,
projection updates, cyclic gradients, support enforcement, rectangular/batched
fields, per-image selection, and seeded reconstruction. CUDA parity checks run
when CUDA is available. CPU CI covers Python 3.10 and 3.12.
