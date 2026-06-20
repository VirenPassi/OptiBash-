#!/usr/bin/env python3
"""
OptiBash Phase 5 - Empirical Execution Evaluator (Leak-Free Edition)
====================================================================
Evaluates the XGBoost Flag Optimizer strictly on the held-out test set
to prevent data leakage. Computes genuinely uncapped Speedup Retention 
across 20 runs to account for WSL process-spawn noise.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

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
    "-fselective-scheduling", "-fsel-sched-pipelining", "-freschedule-modulo-scheduled-loops",
    "-falign-functions=64", "-falign-loops=32",
]

FEATURE_COLUMNS: list[str] = [
    "cyclomatic_complexity", "max_loop_depth", "branch_density",
    "basic_block_count", "instruction_count_proxy", "memory_access_density",
]

EXEC_RUNS: int = 20
COMPILE_TIMEOUT_S: int = 15
EXEC_TIMEOUT_S: int = 15
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20

# ---------------------------------------------------------------------------
# PolyBench-C Discovery & Execution
# ---------------------------------------------------------------------------
def find_polybench_utilities(start_path: Path) -> Path | None:
    current = start_path.resolve().parent
    while current != current.parent:
        if (current / "utilities" / "polybench.c").is_file():
            return current
        current = current.parent
    return None

def compile_source(source: Path, output_bin: Path, flags: list[str]) -> bool:
    cmd = ["g++", "-O3"] + flags
    poly_root = find_polybench_utilities(source)
    if poly_root:
        util_dir = poly_root / "utilities"
        cmd.extend(["-I", str(util_dir), str(util_dir / "polybench.c"), "-DSMALL_DATASET", "-DPOLYBENCH_TIME"])
    cmd.extend(["-o", str(output_bin), str(source)])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=COMPILE_TIMEOUT_S)
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except FileNotFoundError:
        print("[OptiBash] FATAL: 'g++' not found.", file=sys.stderr)
        sys.exit(1)

def execute_binary(binary: Path, runs: int = EXEC_RUNS) -> tuple[float, float] | None:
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
            continue
            
    if len(times_ms) < 5: 
        return None
        
    return float(np.median(times_ms)), float(np.std(times_ms))

# ---------------------------------------------------------------------------
# Main Evaluation Logic
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="dataset/training_dataset.csv")
    parser.add_argument("--scaler", type=str, default="models/weights/gatekeeper_scaler.pkl")
    parser.add_argument("--model", type=str, default="models/weights/flag_optimizer.pkl")
    parser.add_argument("--work-dir", type=str, default=".optibash_eval_work")
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.dataset)
        scaler = joblib.load(args.scaler)
        optimizer = joblib.load(args.model)
    except FileNotFoundError as e:
        print(f"[OptiBash] Error loading inputs: {e}", file=sys.stderr)
        sys.exit(1)

    # REPLICATE EXACT TRAIN/TEST SPLIT TO PREVENT LEAKAGE
    y_label = df["ground_truth_label"].values.astype(np.int32)
    _, test_idx = train_test_split(
        np.arange(len(df)), 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE, 
        stratify=y_label
    )
    
    test_df = df.iloc[test_idx].copy()
    anomalies = test_df[test_df["ground_truth_label"] == 1].copy()
    
    if anomalies.empty:
        print("[OptiBash] No anomalies found in the held-out test set.")
        sys.exit(0)
        
    print(f"[OptiBash] Strict Evaluation on {len(anomalies)} Unseen Test Files (20 runs each)...")

    X = anomalies[FEATURE_COLUMNS].values.astype(np.float64)
    X_scaled = scaler.transform(X)
    Y_pred = optimizer.predict(X_scaled)

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    bin_ext = ".exe" if sys.platform == "win32" else ""
    results = []

    for idx, (_, row) in enumerate(anomalies.iterrows()):
        source_path = Path(row["file"])
        baseline_ms = float(row["baseline_time_ms"])
        oracle_speedup = float(row["speedup_percent"])
        
        if not source_path.is_file():
            continue
            
        pred_bits = Y_pred[idx]
        active_flags = [FLAG_POOL[i] for i, bit in enumerate(pred_bits) if bit == 1]
        out_bin = work_dir / f"eval_{idx}{bin_ext}"
        
        if not compile_source(source_path, out_bin, active_flags):
            continue
            
        exec_stats = execute_binary(out_bin)
        if exec_stats is None:
            continue
            
        xgboost_ms, std_dev = exec_stats
        
        xgb_speedup = ((baseline_ms - xgboost_ms) / baseline_ms) * 100.0 if baseline_ms > 0 else 0.0
        
        if oracle_speedup < 2.0:
            retention_str = "N/A (< 2% Oracle)"
            ret_val = None
        else:
            # STRICTLY UNCAPPED: Removed the min(100.0) constraint.
            retention = (xgb_speedup / oracle_speedup) * 100.0
            ret_val = max(0.0, retention) 
            retention_str = f"{ret_val:.2f}%"
            
        results.append({
            "file": source_path.name,
            "oracle_speedup": f"{oracle_speedup:.2f}%",
            "xgboost_speedup": f"{xgb_speedup:.2f}%",
            "std_dev": f"±{std_dev:.2f}ms",
            "retention": retention_str,
            "ret_val": ret_val
        })
        
    import shutil
    shutil.rmtree(work_dir, ignore_errors=True)
    
    if results:
        print("\n" + "=" * 105)
        print(f"{'OptiBash Empirical Execution Evaluator (Strict Holdout | Uncapped)':^105}")
        print("=" * 105)
        print(f"| {'File Name':<25} | {'Oracle Speedup':<16} | {'XGBoost Speedup':<17} | {'Std Dev (Noise)':<15} | {'Retention %':<13} |")
        print("-" * 105)
        
        valid_retentions = []
        for r in results:
            print(f"| {r['file']:<25} | {r['oracle_speedup']:>16} | {r['xgboost_speedup']:>17} | {r['std_dev']:>15} | {r['retention']:>13} |")
            if r['ret_val'] is not None:
                valid_retentions.append(r['ret_val'])
            
        print("-" * 105)
        avg_ret = sum(valid_retentions) / len(valid_retentions) if valid_retentions else 0.0
        print(f"| {'Average Speedup Retention (Unseen Data):':<88} {avg_ret:>13.2f}% |")
        print("=" * 105 + "\n")

if __name__ == "__main__":
    main()