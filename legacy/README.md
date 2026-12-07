# Legacy NumPy implementation

Archived for reference; it is not installed, tested, or maintained, and is
scheduled for removal. Use `speckleret.torch` for new work.

- `speckleret_legacy/`: the former NumPy package (`speckleret.retrieval`,
  `speckleret.retrievalmath`, and so on), renamed so it does not shadow the
  installed `speckleret` package.
- `notebooks/`: research notebooks that depend on it. Their imports now point to
  `speckleret_legacy`; some also need data or packages that are not in this
  repository (`mat73`, `h5py`, `waveoptics`, `hcmmf`, local measurement files).

To run them, install the main package with `pip install -e ".[plots]"`, add
`scipy` and `scikit-image`, and put this folder on the import path, for example:

```python
import sys
sys.path.insert(0, "path/to/Speckle-Retrieval/legacy")
import speckleret_legacy as spr
```
