# Method Summary

## Task

SHL 2026 locomotion / transportation mode classification from smartphone
sensor data, using pre-extracted tabular features at 100 Hz.

## Data preparation: raw sensors → tabular features

This repo's notebook/scripts start from the already-extracted `.npy` feature
files. The feature-extraction step that turns raw SHL sensor recordings into
those tabular features happens **upstream of this repo** (separate
notebooks, not included here). It is documented below for context.

**Raw input:** for each of 4 phone positions (`Bag`, `Hand`, `Hips`,
`Torso`), 9 raw sensor channels recorded at 100 Hz:

- Accelerometer: `Acc_x`, `Acc_y`, `Acc_z`
- Gyroscope: `Gyr_x`, `Gyr_y`, `Gyr_z`
- Magnetometer: `Mag_x`, `Mag_y`, `Mag_z`

**Framing:** the raw signals are cut into non-overlapping windows of 500
samples = 5 seconds at 100 Hz. Each window/frame becomes one row of the
tabular dataset.

**Per-frame feature extraction (237 features):**

| Group | Features per channel | Channels | Count |
|---|---|---|---|
| Statistical | mean, std, min, max, range, median, q25, q75, iqr, rms, energy, skewness, kurtosis (13) | 9 raw channels | 117 |
| First-difference | mean_abs_diff, std_diff, max_abs_diff, diff_energy (4) | 9 raw channels | 36 |
| Magnitude | mean, std, min, max, range, rms, energy (7) | Acc_mag, Gyr_mag, Mag_mag (3) | 21 |
| Pairwise correlation | Pearson correlation across the 5s window | all C(9,2) channel pairs | 36 |
| Spectral (FFT) | spectral_energy, dominant_freq, spectral_entropy (3) | 9 raw channels | 27 |
| **Total** | | | **237** |

Magnitude channels are `sqrt(x^2 + y^2 + z^2)` for each of Acc, Gyr, and Mag.
The full ordered list of feature names is generated programmatically
(statistical → diff → magnitude → correlation → spectral) and matches the
237 columns of `x_combined_train.npy` / `x_test_100hz.npy`.

**Position label:** the raw per-position extraction additionally appends a
`position_label` column (`0=Bag, 1=Hand, 2=Hips, 3=Torso`), giving 238
columns in the raw per-position `X_*_100hz.npy` files. For
`x_combined_train.npy` (used by this repo), that column has been removed,
leaving 237 features. If `x_test_100hz.npy` still has 238 columns,
`src/predict_tabpfn.py` and the notebook automatically drop the last column.

**Activity labels** (`y_*_100hz.npy`, values 0-7, converted from the raw
1-8 label files):

| Label | Activity |
|---|---|
| 0 | Still |
| 1 | Walk |
| 2 | Run |
| 3 | Bike |
| 4 | Car |
| 5 | Bus |
| 6 | Train |
| 7 | Subway |

## Input data

- `x_combined_train.npy` — combined tabular feature matrix, shape
  `(674583, 237)` (after removing the `position_label` column), `float32`.
- `y_combined_train.npy` — locomotion/transportation mode labels, shape
  `(674583,)`.
- Optional `x_test_100hz.npy` — test feature matrix for generating challenge
  submission predictions (237 or 238 columns; if 238, the last
  `position_label` column is dropped to match the training features).

Features and labels are cleaned with `np.nan_to_num` (NaN/inf → 0.0) before
use.

## Train / validation split

The combined dataset is split 80% train / 20% validation using
`sklearn.model_selection.train_test_split` with `test_size=0.20`,
`random_state=42`, and `stratify=y_combined`.

- Train shape: `(539666, 237)`
- Validation shape: `(134917, 237)`

## Model: TabPFN as a frozen foundation model

[TabPFN](https://github.com/PriorLabs/TabPFN) (`TabPFNClassifier`) is used as
a **frozen, pre-trained foundation model for tabular data**. No fine-tuning
of TabPFN's weights is performed anywhere in this project.

**Training protocol:**

1. A class-balanced "support set" is sampled from the training split: up to
   `N_PER_CLASS = 500` examples per class (fewer if a class has less than
   500 examples).
2. `TabPFNClassifier(device=...)` is instantiated and `clf.fit(X_support,
   y_support)` is called.
3. For TabPFN, `.fit()` does **not** run gradient-based training. It stores
   the support set, which TabPFN uses for in-context learning at inference
   time (a single forward pass through the frozen transformer).
4. Predictions for the full train and validation sets are produced via the
   standard classifier `.predict(...)` interface, in batches.

**Explicitly NOT used / NOT performed:**

- No `torch.optim` optimizer is created.
- No `loss.backward()` is called.
- No `optimizer.step()` is called.
- No gradient-based fine-tuning, LoRA, or weight updates of any kind to the
  TabPFN model.
- **Fine-tuned foundation-model parameters: 0.**

## Safe batched prediction

Because TabPFN inference can exceed GPU memory on smaller GPUs (e.g. 6GB),
predictions are produced in batches via `predict_in_batches` (see
`src/utils.py`). If a batch raises a CUDA out-of-memory error, the batch
size is halved and the batch is retried, down to a configurable minimum
batch size.

## Evaluation metrics

For both the train and validation splits:

- Accuracy
- Macro-averaged F1
- Weighted-averaged F1

### Reported results

From a completed run with `N_PER_CLASS = 500`:

| Split      | Accuracy | Macro F1 | Weighted F1 |
|------------|----------|----------|-------------|
| Train      | 0.8261   | 0.8431   | 0.8254      |
| Validation | 0.8249   | 0.8421   | 0.8242      |

These numbers come from `tabpfn_outputs_combined_80_20/metrics_tabpfn.json`
produced by the original run of this notebook. Re-running
`src/train_tabpfn.py` will regenerate `metrics_tabpfn.json` in the
configured output directory; exact numbers may vary slightly depending on
hardware, TabPFN version, and the support-set sample (random seed is fixed
at 42, but library versions can still cause small differences).

> TODO: If you re-run training and get different numbers, update this table
> and the corresponding `metrics_tabpfn.json`.

## Output files

Written to `<output_dir>` (see `configs/paths.json`):

- `metrics_tabpfn.json` — accuracy / macro-F1 / weighted-F1 for train and
  validation, plus run metadata (support size, shapes, label offset,
  device, fine-tuned parameter count).
- `train_predictions_tabpfn.npy` — predicted labels for the training split.
- `val_predictions_tabpfn.npy` — predicted labels for the validation split.
- `test_predictions_tabpfn.npy` — predicted labels for the test set (only if
  the test file is available).
- `submission_tabpfn.txt` — challenge submission file (test predictions
  repeated across columns in the required submission format), only if the
  test file is available.
