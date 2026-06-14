"""
Train and evaluate a frozen TabPFN classifier on the combined SHL 2026
tabular train set, using an 80/20 train/validation split.

This mirrors the logic in notebooks/SHL_2026_TabPFN_combined_80_20_OOM_FIXED.ipynb.

TabPFN is used purely as a frozen, pre-trained foundation model:
- No optimizer is created.
- No loss.backward() is called.
- No optimizer.step() is called.
- No gradient-based fine-tuning of TabPFN's weights occurs.
- Fine-tuned foundation-model parameters: 0.

The only "training" that happens is sklearn's standard classifier
.fit(X, y) call, which for TabPFN stores the in-context support set used
for in-context learning at inference time - it does not update model
weights via gradient descent.

Usage
-----
1. Copy configs/paths_example.json to configs/paths.json and edit data_dir
   to point at your local copy of the SHL dataset.
2. Run:
       python src/train_tabpfn.py

Outputs (written to <output_dir> from configs/paths.json)
-----------------------------------------------------------
- metrics_tabpfn.json
- train_predictions_tabpfn.npy
- val_predictions_tabpfn.npy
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
    compute_classification_metrics,
    ensure_output_dir,
    load_config,
    predict_in_batches,
    print_dataset_shapes,
    save_json_metrics,
)


# ============================================================
# Config
# ============================================================

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "paths.json"

# Number of support samples per class used to "fit" the frozen TabPFN model.
# TabPFN can run out of GPU memory with too many support samples.
# Start at 500 per class; reduce to 300 (or lower) if you hit OOM errors,
# or increase if you have a larger GPU.
N_PER_CLASS = 500

# Prediction batch sizes (safe_batch handles OOM by halving automatically).
TRAIN_PRED_BATCH_SIZE = 256
VAL_PRED_BATCH_SIZE = 256


# ============================================================
# Helpers
# ============================================================

def load_array(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    print("Loading:", path)
    arr = np.load(path, allow_pickle=False)
    print("Shape:", arr.shape, "| dtype:", arr.dtype)
    return arr


def balanced_sample(X: np.ndarray, y: np.ndarray, n_per_class: int = 500, random_state: int = 42):
    """Sample up to n_per_class examples per class for the TabPFN support set."""
    rng = check_random_state(random_state)
    indices = []

    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        take = min(n_per_class, len(cls_idx))
        chosen = rng.choice(cls_idx, size=take, replace=False)
        indices.append(chosen)
        print(f"Class {cls}: using {take} / {len(cls_idx)} samples")

    indices = np.concatenate(indices)
    rng.shuffle(indices)
    return X[indices], y[indices], indices


# ============================================================
# Main
# ============================================================

def main() -> None:
    cfg = load_config(CONFIG_PATH)

    data_dir = Path(cfg["data_dir"])
    output_dir = ensure_output_dir(cfg["output_dir"])

    x_combined_path = data_dir / cfg["x_combined_train_file"]
    y_combined_path = data_dir / cfg["y_combined_train_file"]

    check_file_exists(x_combined_path, "combined train features")
    check_file_exists(y_combined_path, "combined train labels")

    # ------------------------------------------------------
    # Load data
    # ------------------------------------------------------
    X_combined = load_array(x_combined_path)
    y_combined = load_array(y_combined_path).reshape(-1)

    print_dataset_shapes(X_combined=X_combined, y_combined=y_combined)

    assert X_combined.shape[0] == y_combined.shape[0], "X and y row counts do not match"

    # ------------------------------------------------------
    # Clean NaN / infinite values
    # ------------------------------------------------------
    X_combined = np.nan_to_num(X_combined, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    y_combined = y_combined.astype(int)

    # ------------------------------------------------------
    # 80% train / 20% validation split
    # ------------------------------------------------------
    X_train, X_val, y_train, y_val = train_test_split(
        X_combined,
        y_combined,
        test_size=0.20,
        random_state=42,
        stratify=y_combined,
    )

    print_dataset_shapes(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)

    # ------------------------------------------------------
    # Label normalization (1..8 -> 0..7 if needed)
    # ------------------------------------------------------
    original_labels = np.unique(y_train)
    print("Original train labels:", original_labels)

    if original_labels.min() == 1:
        y_train_model = y_train - 1
        y_val_model = y_val - 1
        label_offset = 1
    else:
        y_train_model = y_train.copy()
        y_val_model = y_val.copy()
        label_offset = 0

    print("Model train labels:", np.unique(y_train_model))
    print("LABEL_OFFSET:", label_offset)

    # ------------------------------------------------------
    # Balanced support set for frozen TabPFN
    # ------------------------------------------------------
    X_support, y_support, _ = balanced_sample(
        X_train,
        y_train_model,
        n_per_class=N_PER_CLASS,
        random_state=42,
    )

    print("Support set shape:", X_support.shape)
    print("Support label distribution:", np.unique(y_support, return_counts=True))

    # ------------------------------------------------------
    # Initialize frozen TabPFN classifier
    # ------------------------------------------------------
    # No optimizer, no loss.backward(), no optimizer.step(), no fine-tuning.
    # .fit() here only sets the in-context support set for TabPFN.
    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    print("Using device:", device)

    clf = TabPFNClassifier(device=device)
    clf.fit(X_support, y_support)
    print("Frozen TabPFN is ready (0 fine-tuned parameters).")

    # ------------------------------------------------------
    # Predict train and validation sets (safe batched prediction)
    # ------------------------------------------------------
    clear_gpu_cache()
    train_pred_model = predict_in_batches(
        clf, X_train, batch_size=TRAIN_PRED_BATCH_SIZE, min_batch_size=16
    )

    clear_gpu_cache()
    val_pred_model = predict_in_batches(
        clf, X_val, batch_size=VAL_PRED_BATCH_SIZE, min_batch_size=16
    )

    # ------------------------------------------------------
    # Metrics
    # ------------------------------------------------------
    train_metrics = compute_classification_metrics(y_train_model, train_pred_model)
    val_metrics = compute_classification_metrics(y_val_model, val_pred_model)

    print("=" * 80)
    print("TRAIN RESULTS")
    print("=" * 80)
    for k, v in train_metrics.items():
        print(f"Train {k}: {v}")

    print("=" * 80)
    print("VALIDATION RESULTS")
    print("=" * 80)
    for k, v in val_metrics.items():
        print(f"Validation {k}: {v}")

    # ------------------------------------------------------
    # Save predictions and metrics
    # ------------------------------------------------------
    train_pred_original = train_pred_model + label_offset
    val_pred_original = val_pred_model + label_offset

    np.save(output_dir / "train_predictions_tabpfn.npy", train_pred_original)
    np.save(output_dir / "val_predictions_tabpfn.npy", val_pred_original)

    metrics = {
        "train_accuracy": train_metrics["accuracy"],
        "train_macro_f1": train_metrics["macro_f1"],
        "train_weighted_f1": train_metrics["weighted_f1"],
        "validation_accuracy": val_metrics["accuracy"],
        "validation_macro_f1": val_metrics["macro_f1"],
        "validation_weighted_f1": val_metrics["weighted_f1"],
        "n_per_class_support": int(N_PER_CLASS),
        "train_shape": list(X_train.shape),
        "validation_shape": list(X_val.shape),
        "label_offset": int(label_offset),
        "device": device,
        "fine_tuned_foundation_model_parameters": 0,
    }

    save_json_metrics(metrics, output_dir / "metrics_tabpfn.json")
    print("Saved outputs in:", output_dir)


if __name__ == "__main__":
    main()
