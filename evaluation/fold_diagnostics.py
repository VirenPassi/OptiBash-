#!/usr/bin/env python3
"""
OptiBash Phase 7 - Per-Fold Diagnostic Report
=============================================
Runs a 5-Fold CV and logs detailed metrics (File Name, Category, 
Oracle Speedup, XGBoost Speedup, Retention) for every test file in every fold.
Helps diagnose variance across folds (e.g., specific kernel families 
dominating high/low retention).

Target OS: Ubuntu 22.04 LTS (WSL)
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

from kfold_evaluate import (
    FLAG_POOL, FEATURE_COLUMNS, NUM_FLAGS, RANDOM_STATE, 
    EXEC_RUNS, COMPILE_TIMEOUT_S, EXEC_TIMEOUT_S,
    expand_flag_vectors, compile_source, execute_binary
)

def infer_category(fpath: str) -> str:
    """Infer PolyBench category from path."""
    parts = Path(fpath).parts
    for cat in ["linear-algebra", "datamining", "stencils", "medley"]:
        if cat in parts:
            return cat
    return "other"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="dataset/training_dataset.csv")
    parser.add_argument("--work-dir", type=str, default=".optibash_diag_work")
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.dataset)
    except FileNotFoundError:
        print("[OptiBash] Error loading dataset.", file=sys.stderr)
        sys.exit(1)

    anomalies = df[df["ground_truth_label"] == 1].reset_index(drop=True)
    if anomalies.empty:
        print("[OptiBash] No anomalies found.")
        sys.exit(0)

    X = anomalies[FEATURE_COLUMNS].values.astype(np.float64)
    Y = expand_flag_vectors(anomalies["best_flag_vector"])

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    bin_ext = ".exe" if sys.platform == "win32" else ""

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    print("\n" + "=" * 90)
    print(f"{'OptiBash 5-Fold Diagnostic Report':^90}")
    print("=" * 90)

    global_retentions = []

    for fold_idx, (train_index, test_index) in enumerate(kf.split(X)):
        print(f"\n--- FOLD {fold_idx + 1}/5 ---")
        
        X_train, X_test = X[train_index], X[test_index]
        Y_train, Y_test = Y[train_index], Y[test_index]
        test_df = anomalies.iloc[test_index].copy()
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        base_xgb = XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, use_label_encoder=False,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1, verbosity=0
        )
        multi_clf = MultiOutputClassifier(base_xgb, n_jobs=-1)
        multi_clf.fit(X_train_scaled, Y_train)
        
        Y_pred = multi_clf.predict(X_test_scaled)
        
        print(f"{'File Name':<25} | {'Category':<15} | {'Oracle %':<10} | {'XGBoost %':<10} | {'Retention %':<11}")
        print("-" * 80)
        
        fold_retentions = []
        
        for i, (_, row) in enumerate(test_df.iterrows()):
            source_path = Path(row["file"])
            fname = source_path.name
            category = infer_category(row["file"])
            baseline_ms = float(row["baseline_time_ms"])
            oracle_speedup = float(row["speedup_percent"])
            
            if oracle_speedup < 2.0 or not source_path.is_file():
                continue
                
            pred_bits = Y_pred[i]
            active_flags = [FLAG_POOL[idx] for idx, bit in enumerate(pred_bits) if bit == 1]
            
            out_bin = work_dir / f"diag_f{fold_idx}_e{i}{bin_ext}"
            
            if not compile_source(source_path, out_bin, active_flags):
                print(f"{fname:<25} | {category:<15} | {oracle_speedup:>9.2f}% | {'ERR(Compile)':>10} | {'N/A':>10}")
                continue
                
            xgboost_ms = execute_binary(out_bin)
            if xgboost_ms is None:
                print(f"{fname:<25} | {category:<15} | {oracle_speedup:>9.2f}% | {'ERR(Exec)':>10} | {'N/A':>10}")
                continue
                
            xgb_speedup = ((baseline_ms - xgboost_ms) / baseline_ms) * 100.0 if baseline_ms > 0 else 0.0
            retention = max(0.0, (xgb_speedup / oracle_speedup) * 100.0) if oracle_speedup > 0 else 0.0
            fold_retentions.append(retention)
            
            print(f"{fname:<25} | {category:<15} | {oracle_speedup:>9.2f}% | {xgb_speedup:>9.2f}% | {retention:>10.2f}%")
            
        fold_avg = sum(fold_retentions) / len(fold_retentions) if fold_retentions else 0.0
        global_retentions.append(fold_avg)
        print("-" * 80)
        print(f"Fold {fold_idx + 1} Average Retention: {fold_avg:.2f}%\n")

    shutil.rmtree(work_dir, ignore_errors=True)
    
    global_avg = sum(global_retentions) / len(global_retentions) if global_retentions else 0.0
    print("=" * 90)
    print(f"Global CV Average Retention: {global_avg:.2f}%")
    print("=" * 90 + "\n")

if __name__ == "__main__":
    main()
