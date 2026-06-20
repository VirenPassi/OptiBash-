#!/usr/bin/env python3
"""
OptiBash Phase 4 - Statistically-Gated Retraining Engine
========================================================
Evaluates a candidate "Shadow Model" against the "Production Model"
using Welch's t-test to prevent model degradation from noisy CI environments.

Target OS: Cross-platform
Dependencies: scipy, pandas, numpy, joblib
"""

import argparse
import os
import shutil
import sys
import textwrap
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SPEEDUP_THRESHOLD_PCT = 2.0
P_VALUE_THRESHOLD = 0.05
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Telemetry Simulation
# ---------------------------------------------------------------------------
def simulate_ci_telemetry(
    num_samples: int = 100, 
    seed: int = RANDOM_STATE
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulates CI runner execution times for production and shadow models.
    Injects random Gaussian noise to simulate runner volatility.
    The shadow times are slightly faster on average but highly noisy.
    
    Returns:
        (prod_times, shadow_times) arrays in milliseconds.
    """
    rng = np.random.RandomState(seed)
    
    # Base execution time ~ 100ms
    base_time = 100.0
    
    # Production is base_time with some variance
    # Let's say mean = 100ms, std = 15ms
    prod_times = rng.normal(loc=base_time, scale=15.0, size=num_samples)
    
    # Shadow is ~3% faster (mean = 97ms), but highly noisy (std = 25ms)
    shadow_times = rng.normal(loc=base_time * 0.97, scale=25.0, size=num_samples)
    
    # Ensure no negative times
    prod_times = np.clip(prod_times, 1.0, None)
    shadow_times = np.clip(shadow_times, 1.0, None)
    
    return prod_times, shadow_times

# ---------------------------------------------------------------------------
# Statistical Gate
# ---------------------------------------------------------------------------
def evaluate_shadow_model(prod_times: np.ndarray, shadow_times: np.ndarray) -> dict:
    """
    Evaluates the shadow model against production using Welch's t-test.
    """
    prod_mean = np.mean(prod_times)
    shadow_mean = np.mean(shadow_times)
    
    # Absolute percentage improvement (how much faster is shadow vs prod)
    speedup_pct = ((prod_mean - shadow_mean) / prod_mean) * 100.0
    
    # Welch's t-test (equal_var=False)
    # Null hypothesis: Prod and Shadow means are identical
    # Alternative: Shadow is faster (shadow_mean < prod_mean)
    
    try:
        # scipy >= 1.6.0 supports alternative
        res = stats.ttest_ind(prod_times, shadow_times, equal_var=False, alternative='greater')
        p_value = res.pvalue
    except TypeError:
        # Fallback for older scipy
        stat, p_two_sided = stats.ttest_ind(prod_times, shadow_times, equal_var=False)
        if stat > 0:
            p_value = p_two_sided / 2
        else:
            p_value = 1.0 - (p_two_sided / 2)

    accepted = (speedup_pct > SPEEDUP_THRESHOLD_PCT) and (p_value < P_VALUE_THRESHOLD)
    
    return {
        "prod_mean_ms": prod_mean,
        "shadow_mean_ms": shadow_mean,
        "speedup_percent": speedup_pct,
        "p_value": p_value,
        "accepted": accepted
    }

# ---------------------------------------------------------------------------
# Main Logic
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="OptiBash Shadow Model Evaluator")
    parser.add_argument("--prod-model", type=str, default="models/weights/production_model.pkl", help="Path to production model")
    parser.add_argument("--shadow-model", type=str, default="models/weights/shadow_model.pkl", help="Path to candidate shadow model")
    parser.add_argument("--samples", type=int, default=100, help="Number of telemetry samples to simulate")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed for simulation")
    args = parser.parse_args()

    prod_path = Path(args.prod_model).resolve()
    shadow_path = Path(args.shadow_model).resolve()

    # Ensure files exist (create dummies if they don't)
    prod_path.parent.mkdir(parents=True, exist_ok=True)
    shadow_path.parent.mkdir(parents=True, exist_ok=True)
    
    if not prod_path.exists():
        print(f"[Init] Creating dummy production model at {prod_path}")
        joblib.dump({"model_version": "production_dummy"}, prod_path)
    
    if not shadow_path.exists():
        print(f"[Init] Creating dummy shadow model at {shadow_path}")
        joblib.dump({"model_version": "shadow_dummy"}, shadow_path)
        
    print(f"\n[OptiBash MLOps] Evaluating Shadow Model vs Production Model")
    print(f"  Production : {prod_path}")
    print(f"  Shadow     : {shadow_path}")
    print(f"  Samples    : {args.samples}")
    print(f"  Gate       : Speedup > {SPEEDUP_THRESHOLD_PCT}% AND p-value < {P_VALUE_THRESHOLD}")
    
    # 1. Simulate Telemetry
    prod_times, shadow_times = simulate_ci_telemetry(num_samples=args.samples, seed=args.seed)
    
    # 2. Evaluate
    results = evaluate_shadow_model(prod_times, shadow_times)
    
    # 3. Report
    print("\n" + "=" * 60)
    print("  STATISTICAL GATE REPORT (Welch's t-test)")
    print("=" * 60)
    print(f"  Production Mean : {results['prod_mean_ms']:>8.4f} ms")
    print(f"  Shadow Mean     : {results['shadow_mean_ms']:>8.4f} ms")
    print(f"  Speedup         : {results['speedup_percent']:>8.4f} %")
    print(f"  p-value         : {results['p_value']:>8.4f}")
    print("-" * 60)
    
    decision = "ACCEPTED" if results["accepted"] else "REJECTED"
    print(f"  PROMOTION DECISION : {decision}")
    print("=" * 60 + "\n")
    
    # 4. Action
    if results["accepted"]:
        print(f"[Action] Promoting Shadow Model to Production...")
        try:
            shutil.copy2(shadow_path, prod_path)
            print(f"[Success] {shadow_path.name} -> {prod_path.name}")
        except Exception as e:
            print(f"[Error] Failed to copy model: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        print(f"[Action] Shadow Model rejected. Production model remains unchanged.")

if __name__ == "__main__":
    main()
