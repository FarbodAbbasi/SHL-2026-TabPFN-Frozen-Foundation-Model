# Method Summary

## Task

SHL 2026 locomotion / transportation mode classification from smartphone
sensor data, using pre-extracted tabular features at 100 Hz.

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
