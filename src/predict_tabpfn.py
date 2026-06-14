"""
Generate test-set predictions and a challenge submission file using the
frozen TabPFN classifier.

TabPFN is used purely as a frozen, pre-trained foundation model:
- No optimizer is created.
- No loss.backward() is called.
- No optimizer.step() is called.
- No gradient-based fine-tuning of TabPFN's weights occurs.
- Fine-tuned foundation-model parameters: 0.

Because TabPFN's .fit() call only stores an in-context support set (it does
not run gradient-based training), this script rebuilds the same support set
used in src/train_tabpfn.py (same data, same 80/20 split, same random seeds)
and re-fits the frozen classifier before predicting on the test set. This is
inexpensive compared to standard model training.

Usage
-----
1. Copy configs/paths_example.json to configs/paths.json and edit data_dir
   to point at your local copy of the SHL dataset.
2. Run:
       python src/predict_tabpfn.py

If the test file (x_test_file in configs/paths.json) is not found, this
script prints a message and exits without error - it does not fail the run.

Outputs (written to <output_dir> from configs/paths.json)
-----------------------------------------------------------
- test_predictions_tabpfn.npy
- submission_tabpfn.txt
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state
from tabpfn import TabPFNClassifier

try:
    import torch
except ImportError:
    torch = None

from utils import (
    check_file_exists,
    clear_gpu_cache,
    ensure_output_dir,
    load_config,
    predict_in_batches,
    print_dataset_shapes,
)


CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "paths.json"

# Must match src/train_tabpfn.py so the frozen support set is identical.
N_PER_CLASS = 500
TEST_PRED_BATCH_SIZE = 256

# Number of columns repeated in the submission matrix (matches the
# notebook's official submission format).
SUBMISSION_REPEAT_COLUMNS = 500


def load_array(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    print("Loading:", path)
    arr = np.load(path, allow_pickle=False)
    print("Shape:", arr.shape, "| dtype:", arr.dtype)
    return arr


def balanced_sample(X: np.ndarray, y: np.ndarray, n_per_class: int = 500, random_state: int = 42):
    rng = check_random_state(random_state)
    indices = []

    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        take = min(n_per_class, len(cls_idx))
        chosen = rng.choice(cls_idx, size=take, replace=False)
        indices.append(chosen)

    indices = np.concatenate(indices)
    rng.shuffle(indices)
    return X[indices], y[indices], indices


def main() -> None:
    cfg = load_config(CONFIG_PATH)

    data_dir = Path(cfg["data_dir"])
    output_dir = ensure_output_dir(cfg["output_dir"])

    x_test_path = data_dir / cfg["x_test_file"]

    if not check_file_exists(x_test_path, "test features"):
        print("Test file not found. Skipping test prediction.")
        return

    # ------------------------------------------------------
    # Rebuild the frozen support set (same as src/train_tabpfn.py)
    # ------------------------------------------------------
    x_combined_path = data_dir / cfg["x_combined_train_file"]
    y_combined_path = data_dir / cfg["y_combined_train_file"]

    check_file_exists(x_combined_path, "combined train features")
    check_file_exists(y_combined_path, "combined train labels")

    X_combined = load_array(x_combined_path)
    y_combined = load_array(y_combined_path).reshape(-1)

    X_combined = np.nan_to_num(X_combined, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    y_combined = y_combined.astype(int)

    X_train, _X_val, y_train, _y_val = train_test_split(
        X_combined,
        y_combined,
        test_size=0.20,
        random_state=42,
        stratify=y_combined,
    )

    original_labels = np.unique(y_train)
    if original_labels.min() == 1:
        y_train_model = y_train - 1
        label_offset = 1
    else:
        y_train_model = y_train.copy()
        label_offset = 0

    X_support, y_support, _ = balanced_sample(
        X_train, y_train_model, n_per_class=N_PER_CLASS, random_state=42
    )

    # ------------------------------------------------------
    # Initialize frozen TabPFN classifier and fit on support set
    # ------------------------------------------------------
    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    print("Using device:", device)

    clf = TabPFNClassifier(device=device)
    clf.fit(X_support, y_support)
    print("Frozen TabPFN is ready (0 fine-tuned parameters).")

    # ------------------------------------------------------
    # Load and clean test data
    # ------------------------------------------------------
    X_test = load_array(x_test_path)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # If the test file still has 238 columns and the last column is
    # position_label, drop it so it matches the 237 training features.
    if X_test.shape[1] == X_train.shape[1] + 1:
        print("Test has an extra column. Removing last (position) column...")
        X_test = X_test[:, :-1]

    assert X_test.shape[1] == X_train.shape[1], "Test feature count does not match train feature count"
    print_dataset_shapes(X_test=X_test)

    # ------------------------------------------------------
    # Predict
    # ------------------------------------------------------
    clear_gpu_cache()
    test_pred_model = predict_in_batches(
        clf, X_test, batch_size=TEST_PRED_BATCH_SIZE, min_batch_size=16
    )

    test_pred_original = test_pred_model + label_offset

    np.save(output_dir / "test_predictions_tabpfn.npy", test_pred_original)

    print("Test predictions shape:", test_pred_original.shape)
    print("Unique test predictions:", np.unique(test_pred_original, return_counts=True))

    # ------------------------------------------------------
    # Save challenge submission file
    # ------------------------------------------------------
    submission_matrix = np.repeat(
        test_pred_original.reshape(-1, 1),
        SUBMISSION_REPEAT_COLUMNS,
        axis=1,
    )

    submission_path = output_dir / "submission_tabpfn.txt"
    np.savetxt(submission_path, submission_matrix.astype(int), fmt="%d")

    print("Submission matrix shape:", submission_matrix.shape)
    print("Saved submission file:", submission_path)


if __name__ == "__main__":
    main()
