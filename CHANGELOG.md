# Changelog

## 0.2 (unreleased): redesign

The package was reorganized into small single-purpose modules with one way to do
each thing. Numerical behavior is unchanged except where noted below; the
notebooks reproduce their previous results.

### Structure

- `speckleret.torch.*` is now `speckleret.*`. The NumPy implementation and the
  research notebooks built on it were removed; they remain in git history
  (commit `c46bcf4`).
- New modules: `propagation` (from `transforms`), `measurements`, `losses`,
  `projections` (algorithms, from `retrieval`) and `tracking` (shared history and
  per-image best-field bookkeeping). `retrieval` now only runs algorithms.
- Packaging is in `pyproject.toml` only; the only runtime dependency is PyTorch,
  matplotlib is the optional `plots` extra.

### Migration

| Before | Now |
| --- | --- |
| `retrieval.run((near, far), support, algorithm=retrieval.RAAR, algorithm_kwargs={'beta': .9}, max_iter=200)` | `retrieval.run(Constraints(near, far, support), RAAR(beta=.9), 200)` |
| `retrieval.P_S`, `P_M`, `R_S`, `R_M`, custom `projector_*`/`reflector_*` | `Constraints.project_near`, `project_far`; subclass `Algorithm` for new updates |
| `return_best=True`, `selection_loss=f` | `best_by=f` |
| `metric_every` | `record_every` |
| history `mse_fourier`, `pearson_fourier_intens`, `iterations` | `far_nmse` (normalized), `far_pcc` (correlation, not 1 - PCC), `iteration` |
| `run(..., target_field=x)` quality histories | `callback(iteration, field)` |
| `OSS` with `alpha`/`iteration`/`max_iter`, `oss_bandwidth` | `OSS(n_stages=...)` object; `OSS.update(x, c, alpha)` for a single step |
| `run_restarts(magnitudes, support, n_restarts=...)` | `run_restarts(constraints, algorithm, iterations, restarts=...)` |
| `optimization.reconstruct(..., input_type, masks, weights, gains, backgrounds)` | pass `Measurement(data, kind, mask, weight, gain, background)` objects |
| `optimizer_class=..., optimizer_kwargs={...}` | `optimizer=partial(torch.optim.Adam, lr=...)` |
| `max_iter`, `return_best` (AD) | `iterations`, `keep_best` |
| `forward_model` | `forward` |
| `loss_type='huber_amplitude', huber_delta=d` | `loss=partial(losses.huber, delta=d)` |
| `initialization='random', generator=g`, `init_phase=p` | `init=initializers.random_phases(near, g)`, `init=torch.polar(near, p)` |
| `rel_tol`/`patience`, `log_every`, `scheduler_factory` | `callback(step, field)` (return `True` to stop) |
| diagnostics `initial_loss`, `final_loss`, `best_loss` | history `loss[0]`, `loss[-1]`, `best_loss` |
| `hybrid_reconstruct(n_restarts, projection_iter, refinement_iter, projection_beta)` | `hybrid_reconstruct(restarts, projection_iterations, iterations, beta)` |
| `transforms.angular_spectrum_transform`, `fresnel_propagation`, `propagation_transfer_function` | `propagation.angular_spectrum`, `fresnel`, `transfer_function` + `propagate` |
| `transforms.fourier_gaussian_smoothing` | `transforms.fourier_gaussian_filter` |
| `supports.shrinkwrap(filter_sigma=...)`, `offsets=(x, y)` | `sigma=...`, `offset=(dy, dx)` |
| `metrics.pearson(..., inversed=True)`, `quality(..., squared, inversed)` | `1 - metrics.pearson(...)`, `metrics.quality(...)` (squared) |
| `speckleret.torch.plots.report_convergence_results` | `speckleret.plots.plot_history` |

### Behavior changes

- `run_restarts` runs the restarts one after another instead of stacking them in
  the batch: simpler, but slower for many tiny images. Each image keeps the
  iterate with the lowest score over all iterations and restarts, for every
  algorithm (OSS included, whose stage handoff is unchanged).
- AD best-field tracking also considers L-BFGS line-search evaluations, and every
  optimizer is stepped with a closure. L-BFGS gets no implicit defaults: pass
  `line_search_fn='strong_wolfe'` (and `history_size`) explicitly.
- Partially masked near-plane data are no longer filled with the image mean when
  fitting only the phase; use `optimize_amplitude=True` for such data.
- Transfer functions and filters are no longer cached; the `clear_*_cache`
  functions are gone.

### Removed

- `cyclic_loss`/`inverse_model`, `optimization.gradient_descent`, `MeasurementLoss`
  (now `Measurement` + `losses`), `PhaseOnlyOptimizer`/`ComplexFieldOptimizer`
  (now `PhaseField`/`ComplexField`).
- `smoothed_projection`, `metrics.weighted_phase_agreement`, `metrics.mae`,
  `metrics.dot_product`, `transforms.resize_image`, `noise.add_complex_noise`.
- `initializers.power_method`, `wirtinger_flow`, `gao_xu` and the deprecated
  `spectral`, `truncated_spectral`, `orthogonal` and `fresnel_transform` aliases.
- Most argument validation: invalid inputs now fail where they are used.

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

