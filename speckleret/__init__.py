"""Phase retrieval of complex optical fields from near- and far-field measurements.

Fields and images are PyTorch tensors of shape [N, C, H, W]; every image and
channel is processed independently.

Modules, from data to results:

- `preprocessing`: experimental frames to padded amplitudes (background,
  binning, flip/rotation/shift alignment, Fourier window size).
- `transforms`: centered FFTs, Fourier filtering, cropping and padding.
- `propagation`: angular-spectrum and Fresnel free-space propagation.
- `supports`: object-plane masks (disk, threshold, shrinkwrap).
- `initializers`: starting fields (flat or random phases).
- `measurements`: `Measurement`, a detector image with its detector model.
- `losses`: data-fidelity losses for gradient-based reconstruction.
- `projections`: `Constraints` and the projection algorithms (ER, HIO, RAAR, OSS, ...).
- `retrieval`: running projection algorithms, with optional random restarts.
- `optimization`: reconstruction by automatic differentiation, and the
  projection-then-refinement pipeline.
- `metrics`: per-image error and agreement metrics.
- `tracking`: histories and per-image best fields shared by the solvers.
- `noise`, `plots`: simulation and display helpers.
"""
__version__ = '0.2'
