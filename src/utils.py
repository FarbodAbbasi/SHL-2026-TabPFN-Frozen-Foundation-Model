"""
Shared helper functions for the SHL 2026 TabPFN (frozen foundation model) project.

These utilities are intentionally simple and dependency-light so they can be
reused from the notebook, train_tabpfn.py, and predict_tabpfn.py without any
extra setup.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

try:
    import torch
except ImportError:  # pragma: no cover - torch is an optional runtime dep here
    torch = None


# ============================================================
# Config loading
# ============================================================

def load_config(config_path: str | Path = "configs/paths.json") -> Dict[str, Any]:
    """
    Load the local paths configuration.

    Parameters
    ----------
    config_path : str or Path
        Path to a JSON file (see configs/paths_example.json for the expected
        keys: data_dir, output_dir, x_combined_train_file,
        y_combined_train_file, x_test_file).

    Returns
    -------
    dict
        The parsed configuration.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist. The error message points the user
        at configs/paths_example.json.
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "Copy configs/paths_example.json to configs/paths.json and edit "
            "the paths for your machine."
        )

    with open(config_path, "r") as f:
        cfg = json.load(f)

    return cfg


# ============================================================
# Output directory handling
# ============================================================

def ensure_output_dir(output_dir: str | Path) -> Path:
    """
    Create the output directory (and any parents) if it does not exist.

    Parameters
    ----------
    output_dir : str or Path
        Directory to create.

    Returns
    -------
    Path
        The output directory as a Path object.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


# ============================================================
# Metrics saving
# ============================================================

def save_json_metrics(metrics: Dict[str, Any], output_path: str | Path) -> None:
    """
    Save a metrics dictionary as a formatted JSON file.

    Parameters
    ----------
    metrics : dict
        Metrics to save. Values should be JSON-serializable (use
        float()/int()/list() for numpy types).
    output_path : str or Path
        Destination .json file path. Parent directories are created if
        needed.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print("Saved metrics to:", output_path)


# ============================================================
# Metric computation
# ============================================================

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute accuracy, macro F1, and weighted F1 for a set of predictions.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth labels.
    y_pred : np.ndarray
        Predicted labels.

    Returns
    -------
    dict
        Dictionary with keys "accuracy", "macro_f1", "weighted_f1".
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }


# ============================================================
# GPU memory helpers
# ============================================================

def clear_gpu_cache() -> None:
    """Run garbage collection and clear the CUDA cache, if torch + CUDA are available."""
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# Safe batched prediction
# ============================================================

def predict_in_batches(
    model,
    X: np.ndarray,
    batch_size: int = 256,
    min_batch_size: int = 16,
) -> np.ndarray:
    """
    Run model.predict(X) in batches, automatically halving the batch size if
    a CUDA out-of-memory error is raised.

    This lets prediction run on small GPUs (e.g. 6GB) without manual tuning.

    Parameters
    ----------
    model : object
        A fitted model exposing a .predict(X) method (e.g. TabPFNClassifier).
    X : np.ndarray
        Input features to predict on.
    batch_size : int, optional
        Initial batch size, by default 256.
    min_batch_size : int, optional
        Smallest batch size to try before giving up and re-raising the error,
        by default 16.

    Returns
    -------
    np.ndarray
        Concatenated predictions for all rows of X.
    """
    preds = []
    start = 0
    current_batch_size = batch_size
    n = len(X)

    while start < n:
        end = min(start + current_batch_size, n)
        print(f"Predicting rows {start:,} to {end:,} / {n:,} | batch_size={current_batch_size}")

        try:
            batch_pred = model.predict(X[start:end])
            preds.append(batch_pred)
            start = end

        except Exception as e:
            error_text = str(e).lower()
            is_oom = (
                "out of memory" in error_text
                or ("cuda" in error_text and "memory" in error_text)
                or e.__class__.__name__.lower().endswith("outofmemoryerror")
            )

            if is_oom and current_batch_size > min_batch_size:
                clear_gpu_cache()
                new_batch_size = max(min_batch_size, current_batch_size // 2)
                print(f"CUDA OOM. Reducing batch size: {current_batch_size} -> {new_batch_size}")
                current_batch_size = new_batch_size
            else:
                raise e

    return np.concatenate(preds)


# ============================================================
# File existence check
# ============================================================

def check_file_exists(path: str | Path, description: str = "file") -> bool:
    """
    Check whether a file exists and print a short status message.

    Parameters
    ----------
    path : str or Path
        Path to check.
    description : str, optional
        Human-readable description used in the printed message.

    Returns
    -------
    bool
        True if the file exists, False otherwise.
    """
    path = Path(path)
    exists = path.exists()

    if exists:
        print(f"Found {description}: {path}")
    else:
        print(f"Missing {description}: {path}")

    return exists


# ============================================================
# Dataset shape printing
# ============================================================

def print_dataset_shapes(**arrays: np.ndarray) -> None:
    """
    Print the shape and dtype of one or more numpy arrays.

    Parameters
    ----------
    **arrays : np.ndarray
        Arrays to describe, passed as keyword arguments, e.g.
        print_dataset_shapes(X_train=X_train, y_train=y_train).
    """
    for name, arr in arrays.items():
        if arr is None:
            print(f"{name}: None")
            continue
        print(f"{name}: shape={arr.shape}, dtype={arr.dtype}")
