#!/usr/bin/env python3
"""
OptiBash Phase 3 - Dual-Engine ML Training Core
================================================
Ingests the unified ``training_dataset.csv`` produced by Phase 2 and
trains two complementary models:

    1. **Gatekeeper** — IsolationForest anomaly detector that flags code
       profiles where standard ``-O3`` leaves performance on the table.
    2. **Flag Optimizer** — XGBoost multi-output classifier that predicts
       the optimal 30-bit GCC flag vector for anomalous code.

Both models are serialised to ``models/weights/`` via joblib.

Target: Ubuntu 22.04 LTS
Dependencies: scikit-learn, xgboost, pandas, numpy, joblib
"""

import argparse
import os
import sys
import textwrap
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FEATURE_COLUMNS: list[str] = [
    "cyclomatic_complexity",
    "max_loop_depth",
    "branch_density",
    "basic_block_count",
    "instruction_count_proxy",
    "memory_access_density",
]

NUM_FLAGS: int = 30
TEST_SIZE: float = 0.20
RANDOM_STATE: int = 42

WEIGHTS_DIR_NAME: str = "weights"

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

BANNER = r"""
  ___        _   _ ____            _
 / _ \ _ __ | |_(_) __ )  __ _ ___| |__
| | | | '_ \| __| |  _ \ / _` / __| '_ \
| |_| | |_) | |_| | |_) | (_| \__ \ | | |
 \___/| .__/ \__|_|____/ \__,_|___/_| |_|
      |_|   Phase 3 — Dual-Engine ML Core
"""

# ---------------------------------------------------------------------------
# Bitstring conversion utilities
# ---------------------------------------------------------------------------

def bitstring_to_array(bs, width: int = NUM_FLAGS) -> np.ndarray:
    """Convert a '0'/'1' string (or int) into a 1-D int array of length *width*.

    Pandas may read all-zero bitstrings as integer ``0``; this function
    handles that transparently by zero-padding to *width*.
    """
    if not isinstance(bs, str):
        bs = str(int(bs)).zfill(width)
    if len(bs) != width:
        raise ValueError(
            f"Expected bitstring of length {width}, got {len(bs)}: '{bs}'"
        )
    return np.array([int(ch) for ch in bs], dtype=np.int32)


def expand_flag_vectors(series: pd.Series) -> np.ndarray:
    """Convert a Pandas Series of bitstrings into (N, 30) int matrix."""
    return np.vstack(series.apply(bitstring_to_array).values)


# ---------------------------------------------------------------------------
# Synthetic dataset generator (for validation when real corpus is small)
# ---------------------------------------------------------------------------

def generate_synthetic_dataset(
    n_samples: int = 500,
    anomaly_ratio: float = 0.30,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Create a synthetic training dataset that mirrors real column schema.

    Used for validation when the actual PolyBench-C corpus has not yet been
    processed.  The synthetic data preserves realistic feature distributions
    and label correlations.
    """
    rng = np.random.RandomState(seed)

    n_anomalies = int(n_samples * anomaly_ratio)
    n_normal = n_samples - n_anomalies

    rows = []

    # --- Normal samples (label 0): well-optimised by -O3 -------------------
    for i in range(n_normal):
        cc = rng.randint(1, 15)
        ld = rng.randint(0, 3)
        bd = round(rng.uniform(0.01, 0.08), 6)
        bb = rng.randint(3, 25)
        icp = rng.randint(5, 50)
        mad = round(rng.uniform(0.0, 0.15), 6)
        baseline = round(rng.uniform(10, 200), 4)
        speedup = round(rng.uniform(-2.0, 5.0), 4)
        best = round(baseline * (1 - speedup / 100), 4)
        vec = "0" * NUM_FLAGS
        rows.append({
            "file": f"synthetic_normal_{i}.c",
            "cyclomatic_complexity": cc,
            "max_loop_depth": ld,
            "branch_density": bd,
            "basic_block_count": bb,
            "instruction_count_proxy": icp,
            "memory_access_density": mad,
            "baseline_time_ms": baseline,
            "best_time_ms": best,
            "speedup_percent": speedup,
            "best_flag_vector": vec,
            "ground_truth_label": 0,
        })

    # --- Anomaly samples (label 1): -O3 leaves performance on the table ----
    for i in range(n_anomalies):
        cc = rng.randint(8, 60)
        ld = rng.randint(2, 6)
        bd = round(rng.uniform(0.04, 0.20), 6)
        bb = rng.randint(10, 80)
        icp = rng.randint(20, 200)
        mad = round(rng.uniform(0.05, 0.40), 6)
        baseline = round(rng.uniform(50, 800), 4)
        speedup = round(rng.uniform(5.1, 35.0), 4)
        best = round(baseline * (1 - speedup / 100), 4)
        vec_bits = rng.randint(0, 2, size=NUM_FLAGS)
        vec = "".join(str(b) for b in vec_bits)
        rows.append({
            "file": f"synthetic_anomaly_{i}.c",
            "cyclomatic_complexity": cc,
            "max_loop_depth": ld,
            "branch_density": bd,
            "basic_block_count": bb,
            "instruction_count_proxy": icp,
            "memory_access_density": mad,
            "baseline_time_ms": baseline,
            "best_time_ms": best,
            "speedup_percent": speedup,
            "best_flag_vector": vec,
            "ground_truth_label": 1,
        })

    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Model 1 — Gatekeeper (IsolationForest anomaly detection)
# ---------------------------------------------------------------------------

def train_gatekeeper(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple:
    """Train an IsolationForest fitted on label-0 (normal) code profiles.

    The forest learns the distribution of "normal" code and flags outliers
    as optimisation anomalies (label 1).

    Returns
    -------
    (model, scaler, metrics_dict)
    """
    # Fit scaler on training data only.
    scaler = StandardScaler()

    # Fit IsolationForest on the "normal" (label 0) training subset.
    normal_mask = y_train == 0
    X_normal = X_train[normal_mask]

    scaler.fit(X_normal)
    X_normal_scaled = scaler.transform(X_normal)

    # contamination = approximate anomaly ratio in the full dataset.
    anomaly_ratio = float((y_train == 1).sum()) / len(y_train)
    contamination = max(0.01, min(anomaly_ratio, 0.5))

    iso_forest = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_samples="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iso_forest.fit(X_normal_scaled)

    # Predict on test set.
    X_test_scaled = scaler.transform(X_test)
    raw_preds = iso_forest.predict(X_test_scaled)
    # IsolationForest: 1 = inlier (normal), -1 = outlier (anomaly)
    # Map to our labels: inlier(1) -> 0, outlier(-1) -> 1
    y_pred = np.where(raw_preds == -1, 1, 0)

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    report = classification_report(
        y_test, y_pred,
        target_names=["Normal (O3-OK)", "Anomaly (Optimizable)"],
        zero_division=0,
    )

    metrics = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "classification_report": report,
    }

    return iso_forest, scaler, metrics


# ---------------------------------------------------------------------------
# Model 2 — Flag Optimizer (XGBoost multi-output classifier)
# ---------------------------------------------------------------------------

def train_flag_optimizer(
    X_train: np.ndarray,
    y_train_labels: np.ndarray,
    y_train_flags: np.ndarray,
    X_test: np.ndarray,
    y_test_labels: np.ndarray,
    y_test_flags: np.ndarray,
    scaler: StandardScaler,
) -> tuple:
    """Train a multi-output XGBoost classifier on anomaly-labelled samples.

    Only trains on samples where ``ground_truth_label == 1``.  Predicts
    the optimal 30-bit flag vector from the 6 static features.

    Returns
    -------
    (model, metrics_dict)
    """
    # Filter to anomaly-only training samples.
    anom_train_mask = y_train_labels == 1
    X_anom_train = X_train[anom_train_mask]
    Y_anom_train = y_train_flags[anom_train_mask]

    if len(X_anom_train) == 0:
        print("[OptiBash] WARNING: No anomaly samples in training set. "
              "Flag Optimizer training skipped.", file=sys.stderr)
        return None, {"error": "No anomaly training samples"}

    X_anom_scaled = scaler.transform(X_anom_train)

    # XGBoost base learner for each of the 30 flag bits.
    base_xgb = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )

    multi_clf = MultiOutputClassifier(base_xgb, n_jobs=-1)
    multi_clf.fit(X_anom_scaled, Y_anom_train)

    # Evaluate on anomaly-only test samples.
    anom_test_mask = y_test_labels == 1
    X_anom_test = X_test[anom_test_mask]
    Y_anom_test = y_test_flags[anom_test_mask]

    if len(X_anom_test) == 0:
        print("[OptiBash] WARNING: No anomaly samples in test set. "
              "Flag Optimizer evaluation skipped.", file=sys.stderr)
        return multi_clf, {"hamming_loss": None, "avg_bit_accuracy": None}

    X_anom_test_scaled = scaler.transform(X_anom_test)
    Y_pred = multi_clf.predict(X_anom_test_scaled)

    h_loss = hamming_loss(Y_anom_test, Y_pred)
    avg_bit_acc = 1.0 - h_loss

    # Per-bit accuracy breakdown.
    per_bit_acc = np.mean(Y_anom_test == Y_pred, axis=0)

    metrics = {
        "hamming_loss": round(h_loss, 6),
        "avg_bit_accuracy": round(avg_bit_acc, 6),
        "per_bit_accuracy": np.round(per_bit_acc, 4).tolist(),
        "n_train_anomalies": int(anom_train_mask.sum()),
        "n_test_anomalies": int(anom_test_mask.sum()),
    }

    return multi_clf, metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="train",
        description=(
            "OptiBash Phase 3 — Dual-Engine ML Training Core.  "
            "Trains the Gatekeeper (IsolationForest) and Flag Optimizer "
            "(XGBoost multi-output) from the unified training dataset."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset/training_dataset.csv",
        help="Path to the unified training CSV (default: dataset/training_dataset.csv).",
    )
    parser.add_argument(
        "--weights-dir",
        type=str,
        default="models/weights",
        help="Directory to save trained model artefacts (default: models/weights/).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        default=False,
        help=(
            "Generate a synthetic dataset for validation when the real "
            "corpus is too small.  The synthetic data is appended to (or "
            "replaces) the loaded CSV."
        ),
    )
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=500,
        help="Number of synthetic samples to generate (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help=f"Random seed (default: {RANDOM_STATE}).",
    )
    return parser


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------

def _section(title: str) -> str:
    bar = "=" * 72
    return f"\n{bar}\n  {title}\n{bar}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point — full training pipeline."""
    parser = build_parser()
    args = parser.parse_args()

    print(BANNER)

    # ------------------------------------------------------------------
    # 1. Load / generate data
    # ------------------------------------------------------------------
    dataset_path = Path(args.dataset).resolve()

    if dataset_path.is_file():
        print(f"[Data] Loading dataset: {dataset_path}")
        df = pd.read_csv(dataset_path)
        print(f"[Data] Loaded {len(df)} row(s) from CSV.")
    else:
        df = pd.DataFrame()
        print(f"[Data] Dataset file not found: {dataset_path}")

    if args.synthetic or len(df) < 20:
        if len(df) < 20 and not args.synthetic:
            print(f"[Data] Dataset too small ({len(df)} rows) for "
                  f"meaningful training.  Auto-enabling synthetic mode.")
        n = args.synthetic_samples
        print(f"[Data] Generating {n} synthetic samples (seed={args.seed}) ...")
        syn_df = generate_synthetic_dataset(n_samples=n, seed=args.seed)
        df = pd.concat([df, syn_df], ignore_index=True)
        print(f"[Data] Total dataset size: {len(df)} rows.")

    # ------------------------------------------------------------------
    # 2. Validate required columns
    # ------------------------------------------------------------------
    required = set(FEATURE_COLUMNS) | {
        "ground_truth_label",
        "best_flag_vector",
        "speedup_percent",
    }
    missing = required - set(df.columns)
    if missing:
        print(f"[Data] FATAL: Missing columns: {missing}", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------
    # 3. Prepare feature / target matrices
    # ------------------------------------------------------------------
    X = df[FEATURE_COLUMNS].values.astype(np.float64)
    y_label = df["ground_truth_label"].values.astype(np.int32)
    y_flags = expand_flag_vectors(df["best_flag_vector"])

    label_dist = pd.Series(y_label).value_counts().sort_index()
    print(f"\n[Data] Label distribution:")
    print(f"  Normal  (0): {label_dist.get(0, 0)}")
    print(f"  Anomaly (1): {label_dist.get(1, 0)}")

    # ------------------------------------------------------------------
    # 4. Train / Test split (stratified on ground_truth_label)
    # ------------------------------------------------------------------
    (
        X_train, X_test,
        y_label_train, y_label_test,
        y_flags_train, y_flags_test,
    ) = train_test_split(
        X, y_label, y_flags,
        test_size=TEST_SIZE,
        random_state=args.seed,
        stratify=y_label,
    )

    print(f"\n[Split] Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ------------------------------------------------------------------
    # 5. Train Model 1 — Gatekeeper (IsolationForest)
    # ------------------------------------------------------------------
    print(_section("Model 1: Gatekeeper (IsolationForest)"))
    print("[Gatekeeper] Training on label-0 (Normal) feature distribution ...")

    gatekeeper, scaler, gk_metrics = train_gatekeeper(
        X_train, y_label_train, X_test, y_label_test,
    )

    print(f"\n[Gatekeeper] Results on held-out test set:")
    print(f"  Precision : {gk_metrics['precision']}")
    print(f"  Recall    : {gk_metrics['recall']}")
    print(f"  F1-Score  : {gk_metrics['f1_score']}")
    print(f"\n{gk_metrics['classification_report']}")

    # ------------------------------------------------------------------
    # 6. Train Model 2 — Flag Optimizer (XGBoost Multi-Output)
    # ------------------------------------------------------------------
    print(_section("Model 2: Flag Optimizer (XGBoost Multi-Output)"))
    print("[Flag Optimizer] Training on anomaly-only (label-1) subset ...")

    flag_optimizer, fo_metrics = train_flag_optimizer(
        X_train, y_label_train, y_flags_train,
        X_test, y_label_test, y_flags_test,
        scaler,
    )

    if flag_optimizer is not None:
        print(f"\n[Flag Optimizer] Results on anomaly test samples:")
        print(f"  Hamming Loss       : {fo_metrics['hamming_loss']}")
        print(f"  Avg Bit Accuracy   : {fo_metrics['avg_bit_accuracy']}")
        print(f"  Train Anomalies    : {fo_metrics['n_train_anomalies']}")
        print(f"  Test  Anomalies    : {fo_metrics['n_test_anomalies']}")

        if fo_metrics.get("per_bit_accuracy") is not None:
            accs = fo_metrics["per_bit_accuracy"]
            top5 = sorted(enumerate(accs), key=lambda x: x[1], reverse=True)[:5]
            bot5 = sorted(enumerate(accs), key=lambda x: x[1])[:5]
            print(f"\n  Top-5 bit accuracies : "
                  + ", ".join(f"bit{i}={a:.2%}" for i, a in top5))
            print(f"  Bot-5 bit accuracies : "
                  + ", ".join(f"bit{i}={a:.2%}" for i, a in bot5))
    else:
        print("\n[Flag Optimizer] SKIPPED — no anomaly training data.")

    # ------------------------------------------------------------------
    # 7. Serialise models
    # ------------------------------------------------------------------
    print(_section("Serialisation"))

    weights_dir = Path(args.weights_dir).resolve()
    weights_dir.mkdir(parents=True, exist_ok=True)

    gk_path = weights_dir / "gatekeeper.pkl"
    scaler_path = weights_dir / "gatekeeper_scaler.pkl"
    joblib.dump(gatekeeper, gk_path)
    joblib.dump(scaler, scaler_path)
    print(f"  [Saved] {gk_path}  ({gk_path.stat().st_size / 1024:.1f} KB)")
    print(f"  [Saved] {scaler_path}")

    if flag_optimizer is not None:
        fo_path = weights_dir / "flag_optimizer.pkl"
        joblib.dump(flag_optimizer, fo_path)
        print(f"  [Saved] {fo_path}  "
              f"({fo_path.stat().st_size / 1024:.1f} KB)")

    # ------------------------------------------------------------------
    # 8. Final summary
    # ------------------------------------------------------------------
    print(_section("Training Complete"))
    summary = textwrap.dedent(f"""\
      Gatekeeper
        Precision  : {gk_metrics['precision']}
        Recall     : {gk_metrics['recall']}
        F1-Score   : {gk_metrics['f1_score']}

      Flag Optimizer
        Hamming Loss     : {fo_metrics.get('hamming_loss', 'N/A')}
        Avg Bit Accuracy : {fo_metrics.get('avg_bit_accuracy', 'N/A')}

      Weights saved to : {weights_dir}
    """)
    print(summary)


if __name__ == "__main__":
    main()
