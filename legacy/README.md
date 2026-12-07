# Legacy NumPy implementation

Archived for reference; not installed, tested, or maintained, and scheduled for
removal. Use the `speckleret` package for new work.

- `speckleret_legacy/`: the former NumPy package (`speckleret.retrieval`,
  `speckleret.retrievalmath`, and so on), renamed so that it does not shadow
  the installed `speckleret`.
- `notebooks/`: research notebooks built on it. Several also use the former
  `speckleret.torch` API, which no longer exists, and data or packages that are
  not in this repository (`mat73`, `h5py`, `waveoptics`, `hcmmf`, local files).

To run them exactly as they were, check out commit `c46bcf4`, the last one
before the archive, where they live in `notebooks/` with the original packages.
