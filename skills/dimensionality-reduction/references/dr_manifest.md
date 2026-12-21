# DR Manifest

Every DR run writes a `dr_manifest.json` in its output directory. It is a
typed sidecar describing the decoder and reconstruction quality. The data
itself lives in a nested per-split layout (mirroring `surrogate-modeling`):

```
<dr_run>/
  data_train/  X.npy  Y_<output_name>.npy  meta.json
  data_val/    X.npy  Y_<output_name>.npy  meta.json
  data_test/   X.npy  Y_<output_name>.npy  meta.json   # when test split present
  dr_manifest.json
  decode.py
  pca/  ...                       # or final/vae/  for VAE runs
```

Downstream skills (e.g. `regression`) consume the data through the
`from_surrogate` directive — they do not need to read the manifest. The
manifest is what you read when you need to decode latents back to field
space.

## Schema

```json
{
  "schema_version": 2,
  "kind": "dr_manifest",
  "method": "pca",                          // "pca" | "vae"
  "rank": 7,
  "feature_shape": [200],                   // per-sample shape of original Y
  "n_fields": 1,
  "field_sizes": null,                      // null or list[int]

  "output_name": "velocity",                // Y_<output_name>.npy holds latents
  "splits": ["train", "val", "test"],       // which data_<split>/ dirs were written

  "decoder": {
    "kind": "pca",                          // "pca" | "vae"
    "path": "pca",                          // dir, relative to manifest
    "load_fn": "pca.load_pca",
    "decode_fn": "pca.decode_pca"
  },

  "reconstruction": {
    "train_nrmse": 0.0012,
    "val_nrmse":   0.0021,
    "test_nrmse":  0.0023
  },

  "source": {
    "data_path": null,                      // set when upstream was a flat Y.npy
    "from_surrogate": "../sm_run",          // set when chained from surrogate-modeling
    "data_spec": "data_spec.json",
    "report":    "report.json"
  }
}
```

## Split conventions

- **train** — fit the decoder on these samples.
- **val** — rank selection. Excluded from the decoder fit.
- **test** — never touched by DR. Emitted only when test indices are supplied.

## Consuming from regression

```python
data = {
    "from_surrogate": "../reduction_run",   # the DR run dir
    "output": "velocity",                    # same name the s-m workspace used
}
```

`regression/run.py` resolves `X_*` and `Y_*` for all three splits from
`data_<split>/X.npy` and `data_<split>/Y_<output>.npy`. Decode predictions
back to field space via the companion `decode.py`:

```python
from decode import decode
Y_pred = decode(predict(model, X_new))
```
