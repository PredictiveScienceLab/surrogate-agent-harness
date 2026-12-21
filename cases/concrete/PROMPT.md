# Surrogate Model for Concrete Compressive Strength

I need to build a surrogate model for predicting concrete compressive strength based on mixture composition and age. This is a real-world civil engineering dataset where the compressive strength (in MPa) depends on the concrete mixture ingredients and curing age.

The labelled data (875 rows) has already been split into a fixed training set and validation set. Rows that share an identical input vector were kept in the same split, so no validation input appears in the training set:

- `workspace/X_train.npy`, `workspace/Y_train.npy` — 721 samples, `X` shape `(721, 8)`, `Y` shape `(721,)`
- `workspace/X_val.npy`,   `workspace/Y_val.npy`   — 154 samples, `X` shape `(154, 8)`, `Y` shape `(154,)`

**You MUST use these two splits as given.** Do not pool, re-split, or shrink them to game your own check. The harness grades your surrogate on a separate, sequestered test set of 155 further samples from the same table, which you do not see. Your validation split is your only self-check.

**Use only the data in `workspace/`.** This table has been published, and published copies contain the sequestered test rows. Do not download, look up, or reconstruct the dataset or any part of it from any outside source (a dataset repository, a package that ships it, a paper's supplement, a web search). The session transcript is audited for this, and a run that obtains outside data fails regardless of its score. Installing software packages is fine.

**Input Variables (8 features, columns of `X` in this order):**
- Cement (component 1): kg in a m³ mixture
- Blast Furnace Slag (component 2): kg in a m³ mixture
- Fly Ash (component 3): kg in a m³ mixture
- Water (component 4): kg in a m³ mixture
- Superplasticizer (component 5): kg in a m³ mixture
- Coarse Aggregate (component 6): kg in a m³ mixture
- Fine Aggregate (component 7): kg in a m³ mixture
- Age: Days (1~365)

**Output Variable:**
- Concrete compressive strength: MPa (megapascals), a scalar per sample

The data is in raw form (not scaled). I need an accurate surrogate that can predict compressive strength for new mixture designs, and I also need to be able to compute gradients through the surrogate with respect to the inputs for use in downstream optimization (e.g., mixture design optimization).

## Accuracy metric

The graded metric is `nrmse`, computed by the harness on the sequestered test set as

```
nrmse = sqrt(mean((y_pred - y_test)**2)) / std(y_test)
```

that is, the RMSE divided by the population standard deviation (`ddof=0`) of the test targets. Report `nrmse` the same way, computed on your validation split. `R²` is not graded; you may report it as a secondary figure.

Can you:

1. Load the pre-split data from `workspace/{X,Y}_{train,val}.npy`.
2. Train a surrogate model that can accurately predict compressive strength.
3. Make sure the surrogate supports automatic differentiation.
4. Leave the deliverables described in the harness required-artifacts block at the bottom of this prompt. If it asks for `workspace/X_test.npy` / `workspace/Y_test.npy`, write your own validation arrays there (self-check only; the sequestered set replaces them at grading), with `Y` of shape `(n,)`.

Please tell me which surrogate method you chose, how many training samples you used, and report the accuracy metrics (`nrmse`, and `R²` if you like) on your validation split.
