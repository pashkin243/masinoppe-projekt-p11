# Sentinel-2 stand species dataset

The dataset contains 2025 Sentinel-2 observations for forest stands. Each stand has the original dominant-species label for classification and, where available, first-layer species percentages for composition regression. Use `data/intermediate/sentinel2_10day_stand_species.npz` for the examples below. The accompanying `data/intermediate/report.json` records class balance, composition coverage, missing imagery, and five example stands.

## Dataset schema

| Array | Shape | Use |
| --- | --- | --- |
| `X` | `[stand, window, feature]` | Model inputs. There are 36 ten-day windows and 32 features per window, or 1,152 positions per stand when flattened. |
| `target` | `[stand]` | Original dominant-species label for classification. |
| `split` | `[stand]` | Supplied `train`, `val`, or `test` assignment. |
| `id`, `subregion` | `[stand]` each | Stand identifier and area for tracing predictions and evaluating geographic coverage. |
| `y_pct`, `has_composition` | `[stand, 7]`, `[stand]` | Optional composition targets and a flag indicating a validated percentage row. |
| `window_start`, `feature_names`, `class_names`, `target_names` | One-dimensional | Dates, feature order, class labels, and percentage column order. |

Each window has the mean and median of ten bands (B2–B8, B8A, B11, B12) and six indices (NDVI, NDRE, NDMI, NBR, EVI, CIRE). Missing imagery is stored as `NaN`. An empty window has 32 `NaN` values. Stands without validated composition have an all-`NaN` `y_pct` row and `has_composition=False`. Their classification labels remain usable.

## Open the dataset

Load the file with NumPy in Python, Jupyter, or Colab. The example uses a path relative to the project root.

```python
import numpy as np

with np.load("data/intermediate/sentinel2_10day_stand_species.npz", allow_pickle=False) as data:
    print(data.files)
    print(data["X"].shape)
    print(data["target"][:10])
```

## Export a flat CSV

Use this when a tool needs a table. Each row represents one stand and each feature column includes the window date. The exported CSV has 1,152 imagery columns, uses empty cells for missing numeric values, and is larger than the compressed NPZ.

```python
import numpy as np
import pandas as pd

with np.load("data/intermediate/sentinel2_10day_stand_species.npz", allow_pickle=False) as data:
    X = data["X"]
    columns = [f"{date}_{feature}" for date in data["window_start"]
               for feature in data["feature_names"]]
    metadata = pd.DataFrame({
        name: data[name] for name in ("id", "split", "subregion", "target", "has_composition")
    })
    features = pd.DataFrame(X.reshape(len(X), -1), columns=columns)
    percentages = pd.DataFrame(data["y_pct"], columns=data["target_names"])
    table = pd.concat([metadata, features, percentages], axis=1)
    table.to_csv("sentinel2_10day_stand_species.csv", index=False)
```

## Dataset coverage

All 44,083 Sentinel stands had usable imagery and retained their original dominant-species labels. Each stand has 36 calendar slots and 32 numeric features per slot. The supplied splits contain 32,281 training, 5,641 validation, and 6,161 test stands.

| Dominant species | Train | Validation | Test | Stands with percentages |
| --- | ---: | ---: | ---: | ---: |
| MA | 13,501 | 2,427 | 2,484 | 16,279 |
| KS | 9,174 | 1,596 | 1,792 | 11,392 |
| KU | 5,022 | 700 | 859 | 4,876 |
| LV | 2,854 | 553 | 643 | 3,763 |
| HB | 1,105 | 233 | 226 | 1,307 |
| LM | 583 | 122 | 144 | 766 |
| MUU | 42 | 10 | 13 | 55 |

- **Imagery coverage.** 49.4% of feature values are missing, and every stand-window is either fully observed or fully missing. The median stand has 18 observed windows out of 36, with a range of 10–27. The windows starting January 21 and December 7, 2025 are empty for every stand.
- **Classification balance.** Always predicting MA, the training majority class, gives 40.3% test accuracy. MUU has just 13 test examples, so report per-class recall with support alongside macro F1.
- **Optional percentages.** 38,438 stands (87.2%) have validated percentages. Among the other 5,645 stands, 3,656 lack first-layer records, 1,960 have no matching register stand, and 29 have invalid first-layer records. Every validated row agrees with the original dominant-species label. The dominant share ranges from 81% to 100%, with a median of 94%. This subset measures percentage prediction on strongly dominant stands and gives limited evidence about performance on mixed stands.

Subregion5 contributes only training stands, so validation and test results cover Subregions1–4. The percentages describe the first canopy layer in the supplied register snapshot. For experiments that require date-matched labels, compare inventory dates and disturbance records against imagery dates.

## Rebuild the dataset

The preparation script requires NumPy and pandas 2.0 or later. Run it with the combined Sentinel-2 CSV and a new output directory.

```powershell
python -m pip install numpy "pandas>=2.0"
python scripts/prepare_sentinel2_composition.py --sentinel data/intermediate/sentinel2_combined.csv --out-dir data/intermediate/sentinel2_rebuild
```

To rebuild the percentages, add `--stands data/intermediate/Metsaregister_Eraldised.csv --composition data/intermediate/Metsaregister_Eraldise_Koosseisud.csv`. The script joins these records to Sentinel-2 stands by ID and sums the `osakaal` shares from layer `rinne_kood=1` into the seven species groups. A valid row has unique record IDs, species codes, shares in `[0, 100]`, and a total of 100.

The script preserves the supplied splits and dominant labels, aligns the observations to the ten-day calendar, and checks for conflicting rows or labels. It produces the NPZ, `report.json`, and `stand_audit.csv`. The audit records whether each stand was included, its observed window count, and its composition quality checks.

## Optional PCA inputs

From the project root, run `python scripts/pca_analysis.py` with NumPy and
scikit-learn installed. Configure `INPUT`, `OUTPUT`, and `VARIANCE` at the top
of the script. The default `VARIANCE = 0.95`
retains at least 95% of training explained variance. For a separate 99%
experiment, set `VARIANCE = 0.99` and
`OUTPUT = Path("data/processed/species_pca99.npz")`. Paths are relative to the
current working directory. Rerunning replaces the output NPZ and matching
`.pkl`; the script rejects using the input dataset as the output.

The script flattens the windows, removes columns missing throughout training,
median-imputes, standardizes, and fits PCA using only training stands. It writes
`data/processed/sentinel2_10day_stand_species_pca.npz`, with two-dimensional `X`
and every other original array preserved in the same order. `feature_names` and
`window_start` describe the original input schema, not the PCA components. No
missing-value indicators are added for PCA.

The script fits PCA once at the selected variance threshold. It prints the
retained component count and total explained variance, stand and split counts,
original and retained feature counts, removed columns, missing-value counts and
percentages, and output paths. 

Choose the input file when loading model features:

```python
import numpy as np

use_pca = True
path = ("data/processed/sentinel2_10day_stand_species_pca.npz" if use_pca
        else "data/intermediate/sentinel2_10day_stand_species.npz")
with np.load(path, allow_pickle=False) as data:
    inputs = data["X"].reshape(len(data["X"]), -1)
    target, splits = data["target"], data["split"]
train, val, test = (splits == name for name in ("train", "val", "test"))
# PCA inputs are ready for training; original inputs still require the
# training-only missing-value preprocessing shown below.
```

The matching `.pkl` stores the complete fitted scikit-learn pipeline, including
flattening and column selection. For new stands, supply the same window/feature
order and shape `(n_stands, 36, 32)`:

```python
import pickle

with open("data/processed/sentinel2_10day_stand_species_pca.pkl", "rb") as handle:
    preprocessing = pickle.load(handle)
new_inputs = preprocessing.transform(new_X)
```

Only load trusted pickle files, using the same scikit-learn environment that
created them. Keep the original NPZ for temporal models and comparisons.

## Fit and evaluate models

Install scikit-learn for the examples and PyTorch for the optional neural network.
The shared setup below uses the original dataset. The training split determines
the usable columns, medians, and scaling, and each retained feature gets a
missing-value flag. To use the PCA dataset instead, load the same metadata but
set `inputs = X.astype(np.float32)` and skip the flattening, imputation, scaling,
and missing-value flags below. PCA inputs are already preprocessed.

```python
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

with np.load("data/intermediate/sentinel2_10day_stand_species.npz", allow_pickle=False) as data:
    X = data["X"]
    target = data["target"]
    y = data["y_pct"]
    has_composition = data["has_composition"]
    splits = data["split"]
    classes = data["class_names"]
    names = data["target_names"]
    stand_ids = data["id"]

train, val, test = (splits == name for name in ("train", "val", "test"))
flat = X.reshape(len(X), -1)
usable = np.isfinite(flat[train]).any(axis=0)
flat = flat[:, usable]
imputer = SimpleImputer(strategy="median").fit(flat[train])
filled = imputer.transform(flat)
scaler = StandardScaler().fit(filled[train])
inputs = np.column_stack([scaler.transform(filled), np.isnan(flat)]).astype(np.float32)
```

### Primary task — dominant species

Use the original seven-class target. A random forest provides a classification baseline. For a neural classifier, use seven logits and standard cross-entropy on the integer class indices. Use validation to compare models, then report test accuracy, macro F1, and per-class recall and support for the selected model.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

classifier = RandomForestClassifier(
    n_estimators=150, min_samples_leaf=5, class_weight="balanced_subsample",
    random_state=42, n_jobs=-1,
)
classifier.fit(inputs[train], target[train])
print(classification_report(
    target[val], classifier.predict(inputs[val]), labels=classes, zero_division=0,
))
# For the selected classifier, repeat the report with test in place of val.
```

### Optional task — species percentages

Use the same feature matrix and mask the rows without composition for each split. Supply both Forest Register CSVs in the preprocessing command to get the percentage labels.

```python
comp_train, comp_val, comp_test = (mask & has_composition for mask in (train, val, test))
mean_composition = y[comp_train].mean(axis=0)

def score(actual, predicted):
    error = np.abs(actual - predicted)
    print(f"Overall MAE: {error.mean():.2f} percentage points")
    print(dict(zip(names.tolist(), error.mean(axis=0).round(2).tolist())))
    print(f"Mean total variation distance: {error.sum(axis=1).mean() / 200:.3f}")

score(y[comp_val], np.broadcast_to(mean_composition, y[comp_val].shape))
```

A random forest can learn all seven outputs jointly. Its predictions average valid compositions, so they sum to 100 up to numerical precision.

```python
from sklearn.ensemble import RandomForestRegressor

forest = RandomForestRegressor(
    n_estimators=150, max_features="sqrt", min_samples_leaf=5,
    random_state=42, n_jobs=-1,
)
forest.fit(inputs[comp_train], y[comp_train])
score(y[comp_val], forest.predict(inputs[comp_val]))
```

A neural network can use seven logits and softmax to constrain the output to nonnegative shares summing to 100. Train against the full composition as soft labels. This example uses a small multilayer perceptron and keeps the weights with the lowest validation MAE.

```python
from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = nn.Sequential(
    nn.Linear(inputs.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(128, len(names)),
).to(device)
loader = DataLoader(
    TensorDataset(torch.from_numpy(inputs[comp_train]), torch.from_numpy(y[comp_train] / 100)),
    batch_size=256, shuffle=True,
)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

def predict_pct(features):
    model.eval()
    batches = DataLoader(torch.from_numpy(features), batch_size=256)
    with torch.inference_mode():
        return np.concatenate([
            (100 * model(batch.to(device)).softmax(dim=1)).cpu().numpy()
            for batch in batches
        ])

best_mae = float("inf")
for epoch in range(30):
    model.train()
    for features, fractions in loader:
        optimizer.zero_grad()
        log_prob = model(features.to(device)).log_softmax(dim=1)
        loss = -(fractions.to(device) * log_prob).sum(dim=1).mean()
        loss.backward()
        optimizer.step()
    val_mae = np.abs(y[comp_val] - predict_pct(inputs[comp_val])).mean()
    if val_mae < best_mae:
        best_mae = val_mae
        best_weights = deepcopy(model.state_dict())

model.load_state_dict(best_weights)
score(y[comp_val], predict_pct(inputs[comp_val]))
```

Choose models and settings on validation data. Evaluate the selected model on test and export one row of percentages per stand. Report per-species MAE on stands where that species is present as well, since species with many zero targets can have low overall error.

```python
import pandas as pd

predictions = forest.predict(inputs[comp_test])  # Or predict_pct(inputs[comp_test]).
score(y[comp_test], predictions)
table = pd.DataFrame(predictions, columns=names)
table.insert(0, "id", stand_ids[comp_test])
table.to_csv("test_composition_predictions.csv", index=False)
```

For a temporal neural network, keep the window axis and supply the observation mask as additional channels. For separate per-species regressors, clip predictions below zero and scale each row to sum to 100. Use the training mean composition if a clipped row sums to zero. For future inference, save the fitted preprocessing and model along with the exact window, feature, and target order. Align new features to that schema before predicting.
