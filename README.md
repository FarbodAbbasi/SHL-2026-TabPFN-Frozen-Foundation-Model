# SHL 2026 — TabPFN as a Frozen Foundation Model

This project addresses the **SHL 2026 challenge**: classifying locomotion /
transportation modes (e.g. still, walk, run, bike, car, bus, train, subway)
from smartphone sensor data, using pre-extracted tabular features sampled
at 100 Hz.

## Approach: TabPFN, frozen, no fine-tuning

[TabPFN](https://github.com/PriorLabs/TabPFN) is used as a **frozen,
pre-trained foundation model for tabular data**. This project does **not**
fine-tune TabPFN in any way:

- No `torch.optim` optimizer is created.
- No `loss.backward()` is called.
- No `optimizer.step()` is called.
- No gradient-based fine-tuning, adapters, or weight updates to TabPFN.
- **Fine-tuned foundation-model parameters: 0.**

TabPFN's `.fit(X, y)` call only stores a class-balanced "support set" used
for in-context learning at inference time — it does not train the model's
weights. All "learning" happens via TabPFN's frozen, pre-trained
in-context-learning mechanism.

See [`reports/method_summary.md`](reports/method_summary.md) for full
methodology and reported metrics.

## Dataset

**The SHL dataset is not included in this repository.** You must obtain it
yourself (e.g. from the SHL 2026 challenge organizers) and point this
project at your local copy via `configs/paths.json`.

Expected files (after your own feature-extraction pipeline):

- `x_combined_train.npy` — combined training feature matrix, shape
  `(N, 237)`.
- `y_combined_train.npy` — combined training labels, shape `(N,)`.
- `x_test_100hz.npy` (optional) — test feature matrix for generating
  challenge submission predictions.

## Project structure

```
SHL-2026-TabPFN-Frozen-Foundation-Model/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── SHL_2026_TabPFN_combined_80_20_OOM_FIXED.ipynb   # main project notebook
├── src/
│   ├── train_tabpfn.py     # train + evaluate frozen TabPFN (80/20 split)
│   ├── predict_tabpfn.py   # generate test predictions + submission file
│   └── utils.py            # shared helper functions
├── configs/
│   └── paths_example.json  # template config (copy to paths.json)
├── reports/
│   └── method_summary.md   # methodology and results
└── outputs/                 # generated files (gitignored)
```

## Setup

1. **Install requirements** (Python 3.10+ recommended):

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure paths.** Copy the example config and edit it to point at your
   local copy of the SHL dataset:

   ```bash
   cp configs/paths_example.json configs/paths.json
   ```

   Edit `configs/paths.json`:

   ```json
   {
     "data_dir": "path/to/SHL_dataset_Tabular",
     "output_dir": "outputs/tabpfn_outputs_combined_80_20",
     "x_combined_train_file": "x_combined_train.npy",
     "y_combined_train_file": "y_combined_train.npy",
     "x_test_file": "x_test_100hz.npy"
   }
   ```

   - `data_dir`: folder containing your prepared `.npy` feature/label files.
   - `output_dir`: where predictions and metrics are written (relative paths
     are resolved relative to the project root).
   - `x_test_file` is optional — if the file doesn't exist, test prediction
     is skipped automatically.

   `configs/paths.json` is gitignored so your local paths are never
   committed.

## Running the notebook

Open `notebooks/SHL_2026_TabPFN_combined_80_20_OOM_FIXED.ipynb` and run all
cells. The notebook:

1. Loads paths from `configs/paths.json`.
2. Loads and cleans the combined train arrays.
3. Splits 80% train / 20% validation (stratified, seed 42).
4. Builds a class-balanced support set (up to 500 samples/class) and fits a
   frozen `TabPFNClassifier` on it.
5. Predicts train and validation labels using safe batched prediction
   (auto-recovers from CUDA OOM by shrinking batch size).
6. Reports accuracy, macro-F1, and weighted-F1 for both splits.
7. Saves predictions and `metrics_tabpfn.json`.
8. Optionally generates test predictions and a challenge submission file, if
   the test file exists.

## Running the scripts

Equivalent functionality is available as standalone scripts:

```bash
# Train + evaluate (80/20 split), save metrics + predictions
python src/train_tabpfn.py

# Generate test predictions + submission file (skips safely if no test file)
python src/predict_tabpfn.py
```

Both scripts auto-detect CUDA and fall back to CPU if no GPU is available.

## Outputs

All outputs are written to `<output_dir>` from `configs/paths.json`
(default: `outputs/tabpfn_outputs_combined_80_20/`), which is gitignored:

- `metrics_tabpfn.json` — accuracy, macro-F1, weighted-F1 for train/val,
  plus run metadata.
- `train_predictions_tabpfn.npy`
- `val_predictions_tabpfn.npy`
- `test_predictions_tabpfn.npy` (if test data available)
- `submission_tabpfn.txt` (if test data available)

## Reported results

See [`reports/method_summary.md`](reports/method_summary.md) for the metrics
table from a completed run. Re-running the pipeline regenerates
`metrics_tabpfn.json` with fresh numbers.
