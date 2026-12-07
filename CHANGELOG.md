# Changelog

## Unreleased

- The NumPy implementation is no longer part of the package. It is archived,
  unmaintained, as `legacy/speckleret_legacy`, together with the notebooks that
  depend on it; see [legacy/README.md](legacy/README.md).
- Plotting helpers moved to `speckleret.torch.plots` (optional `plots` extra):
  `complex_to_hsv`, previously `speckleret.plots.complex_to_hsv`, and
  `report_convergence_results`, previously in `speckleret.torch.retrieval`.
  The unused NumPy-based `speckleret.torch.retrieval.show_retrieved_fields`
  was removed.
- Removed the `speckleret.torch.initializers` compatibility re-exports:
  use `optimization.gradient_descent` and `optimization.PhaseOnlyOptimizer`.
  The unused `initializers.PearsonImageLoss` and
  `initializers.batch_pearson_images` wrappers were removed; use
  `metrics.pearson`.
- `PhaseOnlyOptimizer` is now only a field parameterization: its historical
  `loss()` method and `loss_type`, `forward_model`, and `inverse_model`
  arguments were removed. Objectives live in `MeasurementLoss` and
  `reconstruct()`.
- Packaging metadata moved from `setup.py` to `pyproject.toml`;
  `requirements.txt` was removed. Runtime dependencies are reduced to PyTorch.

## PyTorch rewrite

### Migration from earlier PyTorch notebooks

- `quality()` now detects amplitude-profile errors. Use
  `weighted_phase_agreement()` to reproduce the old definition.
- The optimizer defaults to normalized amplitude MSE instead of Pearson and has
  no default learning-rate scheduler or console logging. Set
  `loss_type='pearson_amplitude'` to retain the previous objective with corrected
  Pearson normalization. `log_every` enables periodic logs.
- An optional `scheduler_factory(optimizer)` can supply a learning-rate scheduler;
  it is stepped every `scheduler_every` optimizer updates (default 10). Plateau
  schedulers require scalar transfers at that interval; fixed schedules avoid them.
- `cyclic_loss=True` now actually enforces the measured far-field amplitude before
  inverse propagation, and returned fields always respect the support.
- `HIO` now uses nonzero feedback outside the support. Its default is support-only
  HIO; `enforce_magnitude=True` imposes near-field amplitude inside the support too.
- Odd-sized FFT centering has changed to the conventional centered-origin formula.
  Regenerate odd-sized synthetic Fourier data rather than mixing it with the old
  NumPy convention. Even-sized unpadded transforms retain the previous convention.
- `fresnel_transform` retains the historical angular-spectrum meaning with a
  deprecation warning; its legacy `propagator` argument remains a phase in radians.
  New code should use the explicitly named propagation functions above.
- `OSS` now implements oversampling smoothness with staged Fourier filtering.
  Use `smoothed_projection` to retain the earlier global-blur heuristic; see the
  OSS section for the distinction between density and complex-field constraints.
- `spectral`, `truncated_spectral`, and `orthogonal` are deprecated heuristic names.
  Use `autocorrelation_svd`, `thresholded_random_phase`, and
  `random_phase_multistart`, respectively. In the thresholded initializer,
  `drop_fraction=0.25` discards the weakest 25%; the old implementation retained
  only the strongest 25%. The unused legacy `n_iter` argument has no effect.
- Operator-based power iteration and fixed-step intensity-gradient methods remain
  experimental. Their default operators are now a centered unitary FFT/adjoint
  pair; their applicability depends on the actual measurement model.

