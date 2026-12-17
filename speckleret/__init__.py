"""Phase retrieval of complex optical fields from near- and far-field measurements.

Fields and images are PyTorch tensors of shape [N, C, H, W]; every image and
channel is processed independently.

Modules, from data to results:

- `preprocessing`: experimental frames to padded amplitudes (window centering,
  background, binning, flip/rotation/shift alignment, Fourier window size).
- `transforms`: centered FFTs, Fourier filtering, cropping and padding, tilt removal.
- `propagation`: angular-spectrum and Fresnel free-space propagation.
- `supports`: object-plane masks (disk, threshold, shrinkwrap) and the disk
  radius from the far-field autocorrelation.
- `initializers`: starting fields (flat or random phases).
- `measurements`: `Measurement`, a detector image with its detector model, and
  `FittedDetector`, the same with learnable gain, background, blur and rotation.
- `losses`: data-fidelity losses for gradient-based reconstruction.
- `projections`: `Constraints` and the projection algorithms (ER, HIO, RAAR, OSS, AP, ...).
- `retrieval`: running projection algorithms, with optional random restarts, and
  averaging runs that agree.
- `optimization`: reconstruction by automatic differentiation, and the
  projection-then-refinement pipeline.
- `pipelines`: complete procedures for particular setups in one call, e.g.
  `pipelines.graphic` (NF/FF camera pair, RAAR + ER batch then AD, MATLAB export).
- `metrics`: per-image error and agreement metrics.
- `tracking`: histories and per-image best fields shared by the solvers.
- `noise`, `plots`: simulation and display helpers.
"""
__version__ = '0.3'
