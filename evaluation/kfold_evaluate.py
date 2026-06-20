#!/usr/bin/env python3
"""
OptiBash Phase 6 - 5-Fold Cross-Validation Evaluator
====================================================
Performs a strict 5-Fold Cross-Validation on the dataset to prove that
the Speedup Retention metric is statistically stable and independent of
a single train/test split.

For each fold:
  - Fits a new StandardScaler on Train ONLY.
  - Trains a fresh XGBoost MultiOutputClassifier on Train ONLY.
  - Predicts flags for Test fold.
  - Compiles and executes (20 runs for median) the predicted flags.
  - Calculates Uncapped Speedup Retention (ignoring Oracle Speedup < 2.0%).

Target OS: Ubuntu 22.04 LTS (WSL) / Windows
Dependencies: scikit-learn, xgboost, pandas, numpy, joblib
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FLAG_POOL: list[str] = [
    "-funroll-loops", "-ftree-vectorize", "-fpeel-loops", "-finline-functions",
    "-fpredictive-commoning", "-fgcse-after-reload", "-ftree-loop-distribution",
    "-ftree-loop-distribute-patterns", "-fsched-pressure", "-fipa-cp-clone",
    "-ftree-partial-pre", "-fvect-cost-model=dynamic", "-ftree-slp-vectorize",
    "-funswitch-loops", "-fgcse-sm", "-fgcse-las", "-fipa-pta", "-ftree-loop-im",
    "-fivopts", "-ftree-loop-ivcanon", "-floop-interchange", "-floop-unroll-and-jam",
    "-ftree-loop-optimize", "-fmodulo-sched", "-fmodulo-sched-allow-regmoves",
    "-fselective-scheduling", "-fsel-sched-pipelining",
    "-freschedule-modulo-scheduled-loops", "-falign-functions=64", "-falign-loops=32",
]

FEATURE_COLUMNS: list[str] = [
    "cyclomatic_complexity", "max_loop_depth", "branch_density",
    "basic_block_count", "instruction_count_proxy", "memory_access_density",
]

NUM_FLAGS: int = 30
RANDOM_STATE: int = 42

EXEC_RUNS: int = 20
COMPILE_TIMEOUT_S: int = 15
EXEC_TIMEOUT_S: int = 15

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def bitstring_to_array(bs, width: int = NUM_FLAGS) -> np.ndarray:
    if not isinstance(bs, str):
        bs = str(int(bs)).zfill(width)
    if len(bs) != width:
        raise ValueError(f"Expected bitstring of length {width}, got {len(bs)}: '{bs}'")
    return np.array([int(ch) for ch in bs], dtype=np.int32)

def expand_flag_vectors(series: pd.Series) -> np.ndarray:
    return np.vstack(series.apply(bitstring_to_array).values)

def find_polybench_utilities(start_path: Path) -> Path | None:
    current = start_path.resolve().parent
    while current != current.parent:
        if (current / "utilities" / "polybench.c").is_file():
            return current
        current = current.parent
    return None

def compile_source(source: Path, output_bin: Path, flags: list[str]) -> bool:
    cmd = ["g++", "-O3"]
    cmd.extend(flags)
    
    poly_root = find_polybench_utilities(source)
    if poly_root:
        util_dir = poly_root / "utilities"
        polybench_c = util_dir / "polybench.c"
        cmd.extend(["-I", str(util_dir), str(polybench_c), "-DSMALL_DATASET", "-DPOLYBENCH_TIME"])
    
    cmd.extend(["-o", str(output_bin), str(source)])
    
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=COMPILE_TIMEOUT_S)
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except FileNotFoundError:
        print("[OptiBash] FATAL: 'g++' not found.", file=sys.stderr)
        sys.exit(1)

def execute_binary(binary: Path, runs: int = EXEC_RUNS) -> float | None:
    times_ms = []
    for _ in range(runs):
        try:
            t0 = time.perf_counter()
            proc = subprocess.run([str(binary)], capture_output=True, text=True, timeout=EXEC_TIMEOUT_S)
            wall_elapsed = (time.perf_counter() - t0) * 1000.0
            if proc.returncode != 0:
                return None
                
            out_str = proc.stdout.strip()
            try:
                elapsed = float(out_str) * 1000.0
            except ValueError:
                elapsed = wall_elapsed
                
            times_ms.append(elapsed)
        except (subprocess.TimeoutExpired, OSError):
            return None
            
    if not times_ms:
        return None
        
    times_ms.sort()
    return times_ms[len(times_ms) // 2]

# ---------------------------------------------------------------------------
# Main Logic
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="OptiBash 5-Fold Cross-Validation Evaluator")
    parser.add_argument("--dataset", type=str, default="dataset/training_dataset.csv", help="Path to training CSV")
    parser.add_argument("--work-dir", type=str, default=".optibash_kfold_work", help="Temporary directory for compiled binaries")
    args = parser.parse_args()

    # 1. Load Data
    try:
        df = pd.read_csv(args.dataset)
    except FileNotFoundError as e:
        print(f"[OptiBash] Error loading dataset: {e}", file=sys.stderr)
        sys.exit(1)

    # Filter for Anomalies (Label 1)
    anomalies = df[df["ground_truth_label"] == 1].reset_index(drop=True)
    if anomalies.empty:
        print("[OptiBash] No anomalies found in dataset. Nothing to evaluate.")
        sys.exit(0)
        
    print(f"[OptiBash] K-Fold Evaluating {len(anomalies)} anomalous files...")

    # Prepare features and targets
    X = anomalies[FEATURE_COLUMNS].values.astype(np.float64)
    Y = expand_flag_vectors(anomalies["best_flag_vector"])

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    bin_ext = ".exe" if sys.platform == "win32" else ""

    # 2. Repeated KFold Setup
    print("\n" + "=" * 60)
    print("  OptiBash 10x 5-Fold Cross-Validation")
    print("=" * 60)

    all_run_averages = []

    for run_idx, seed in enumerate(range(1, 11), start=1):
        print(f"\n[Run {run_idx}/10] (Random Seed: {seed})")
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        fold_retentions = []

        # 3. The Loop
        for fold_idx, (train_index, test_index) in enumerate(kf.split(X)):
            X_train, X_test = X[train_index], X[test_index]
            Y_train, Y_test = Y[train_index], Y[test_index]
            test_df = anomalies.iloc[test_index].copy()
            
            # Fit scaler on Train ONLY
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train XGBoost MultiOutput on Train ONLY (Fixed n_jobs=1 for reproducibility)
            base_xgb = XGBClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8, use_label_encoder=False,
                eval_metric="logloss", random_state=seed, n_jobs=1, verbosity=0
            )
            multi_clf = MultiOutputClassifier(base_xgb, n_jobs=1)
            multi_clf.fit(X_train_scaled, Y_train)
            
            # Predict on Test
            Y_pred = multi_clf.predict(X_test_scaled)
            
            # Compile and Execute
            fold_results = []
            for i, (_, row) in enumerate(test_df.iterrows()):
                source_path = Path(row["file"])
                baseline_ms = float(row["baseline_time_ms"])
                oracle_speedup = float(row["speedup_percent"])
                
                if oracle_speedup < 2.0 or not source_path.is_file():
                    continue
                    
                pred_bits = Y_pred[i]
                active_flags = [FLAG_POOL[idx] for idx, bit in enumerate(pred_bits) if bit == 1]
                
                out_bin = work_dir / f"r{run_idx}_f{fold_idx}_e{i}{bin_ext}"
                
                if not compile_source(source_path, out_bin, active_flags):
                    continue
                    
                xgboost_ms = execute_binary(out_bin)
                if xgboost_ms is None:
                    continue
                    
                if baseline_ms > 0:
                    xgb_speedup = ((baseline_ms - xgboost_ms) / baseline_ms) * 100.0
                else:
                    xgb_speedup = 0.0
                    
                if oracle_speedup > 0:
                    retention = max(0.0, (xgb_speedup / oracle_speedup) * 100.0)
                    fold_results.append(retention)
                    
            fold_avg_retention = sum(fold_results) / len(fold_results) if fold_results else 0.0
            fold_retentions.append(fold_avg_retention)
            
        run_avg = sum(fold_retentions) / len(fold_retentions) if fold_retentions else 0.0
        all_run_averages.append(run_avg)
        print(f"  -> Run {run_idx} Global CV Average Retention: {run_avg:.2f}%")

    # Cleanup
    shutil.rmtree(work_dir, ignore_errors=True)

    # 4. Final Output Summary
    print("\n" + "=" * 60)
    print("  10x K-Fold Results Summary")
    print("-" * 60)
    for i, ret in enumerate(all_run_averages, start=1):
        print(f"  Run {i:<22} : {ret:>10.2f}%")
    print("-" * 60)
    
    mean_val = np.mean(all_run_averages)
    std_val = np.std(all_run_averages)
    print(f"  Final Aggregated Retention  : {mean_val:.2f}% ± {std_val:.2f}%")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
