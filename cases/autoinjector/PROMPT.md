# Surrogate Model for Subcutaneous Autoinjector

I have simulation data from a subcutaneous autoinjector model. The original simulator is expensive to run, so I need a fast multi-output surrogate that maps the 10 design parameters to all 4 performance outputs.

The data lives in:

- `workspace/data/training_data.xlsx` — 10,000 runs (use for fitting and validation)

This fixed table is all the data there is: there is no simulator to call. The harness grades your surrogate on a sequestered 500-run test set drawn from the same source, which you do not see. Any validation data has to come out of this table; what you hold out yourself is your only self-check. Do not look for or request the test runs, and do not shrink the training table to game your own check.

The spreadsheet carries an unnamed leading index column (`Unnamed: 0` after `pd.read_excel`). Drop it — it is not a feature.

## Inputs (10 design parameters)

| Column | Description |
|--------|-------------|
| mu | Drug viscosity (cP) |
| fill_volume | Fill volume (mL) |
| hGap0 | Air gap height (mm) |
| lNeedle | Needle length (mm) |
| dNeedle | Needle inner diameter (mm) |
| FSpring0 | Initial spring force (N) |
| kSpring | Spring constant (N/mm) |
| kappa5 | Plunger friction coefficient |
| kappa6 | Needle hub friction coefficient |
| kappa7 | Siliconization parameter |

## Outputs (4 performance quantities)

| Column | Description |
|--------|-------------|
| Needle displacement (m) | Total needle travel |
| Injection time (s) | Time to deliver the full dose |
| max. acceleration (m/s^2) | Peak plunger acceleration |
| max. deceleration (m/s^2) | Peak plunger deceleration |

## Task

1. Use `training_data.xlsx` as your only data, and report the accuracy you measured on rows you held out from it.
2. Train a surrogate that predicts all 4 outputs from the 10 inputs.
3. Make sure the surrogate supports **automatic differentiation** with respect to the inputs — this surrogate will be used in downstream gradient-based design optimization.
4. Leave the deliverables described in the harness required-artifacts block at
   the bottom of this prompt. If it asks for `workspace/X_test.npy` / `workspace/Y_test.npy`, write your own held-out validation arrays there (self-check only; the sequestered set replaces them at grading), with `Y` of shape `(n, 4)` in the column order below. For this case, `predict(model, X)` takes a JAX
   array of shape `(n, 10)` and returns predictions of shape `(n, 4)` in the
   column order listed above.
5. Report the surrogate method, the number of training samples used, and the accuracy on your held-out split.

## Accuracy metric

The harness grades `nrmse_per_output`: the **mean of per-output normalized RMSE** on the sequestered test set. Report `nrmse` the same way, computed on your own held-out split:

```
nrmse = mean_over_outputs(
    sqrt(mean((y_pred[:, j] - y_test[:, j])**2)) / std(y_test[:, j])  # population std (ddof=0), over the test rows
)
```

Also report a per-output breakdown in `nrmse_per_output` (length-4 array, same column order).

