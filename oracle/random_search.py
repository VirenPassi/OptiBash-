#!/usr/bin/env python3
"""
OptiBash Phase 1b - Offline Optimization Oracle (Random Search)
===============================================================
Discovers optimal GCC flag combinations for C/C++ source files using
randomised search over a 30-flag pool.  Establishes independent ground
truth labels (speedup > 5 % => 1, else 0) without ML data leakage.

Target: Ubuntu 22.04 LTS with system GCC.
"""

import argparse
import csv
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Flag Pool - 30 influential GCC optimisation flags
# ---------------------------------------------------------------------------

FLAG_POOL: list[str] = [
    "-funroll-loops",
    "-ftree-vectorize",
    "-fpeel-loops",
    "-finline-functions",
    "-fpredictive-commoning",
    "-fgcse-after-reload",
    "-ftree-loop-distribution",
    "-ftree-loop-distribute-patterns",
    "-fsched-pressure",
    "-fipa-cp-clone",
    "-ftree-partial-pre",
    "-fvect-cost-model=dynamic",
    "-ftree-slp-vectorize",
    "-funswitch-loops",
    "-fgcse-sm",
    "-fgcse-las",
    "-fipa-pta",
    "-ftree-loop-im",
    "-fivopts",
    "-ftree-loop-ivcanon",
    "-floop-interchange",
    "-floop-unroll-and-jam",
    "-ftree-loop-optimize",
    "-fmodulo-sched",
    "-fmodulo-sched-allow-regmoves",
    "-fselective-scheduling",
    "-fsel-sched-pipelining",
    "-freschedule-modulo-scheduled-loops",
    "-falign-functions=64",
    "-falign-loops=32",
]

assert len(FLAG_POOL) == 30, (
    f"Flag pool must contain exactly 30 entries, got {len(FLAG_POOL)}"
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXEC_RUNS: int = 3              # Repetitions per timing measurement
COMPILE_TIMEOUT_S: int = 12      # Hard wall-clock cap on compilation
EXEC_TIMEOUT_S: int = 5         # Hard wall-clock cap on binary execution
SPEEDUP_THRESHOLD_PCT: float = 5.0  # Label boundary

CSV_HEADER: list[str] = [
    "file",
    "baseline_time_ms",
    "best_time_ms",
    "speedup_percent",
    "best_flag_vector",
    "ground_truth_label",
]

# ---------------------------------------------------------------------------
# Platform helpers
# ---------------------------------------------------------------------------

_BIN_SUFFIX = ".exe" if sys.platform == "win32" else ""


# ---------------------------------------------------------------------------
# Compilation & Execution
# ---------------------------------------------------------------------------

def compile_source(
    source: str,
    output: str,
    extra_flags: list[str] | None = None,
) -> bool:
    """Compile *source* with ``g++ -O3 [extra_flags] -o output``.
    Includes auto-detection for PolyBench-C utility headers.
    """
    cmd = ["g++", "-O3"]
    if extra_flags:
        cmd.extend(extra_flags)
        
    src_path = Path(source).resolve()
    
    # --- POLYBENCH AUTO-LINKER FIX ---
    # Traverse up to 5 parent directories looking for the 'utilities/polybench.c' file
    polybench_util_dir = None
    curr = src_path.parent
    for _ in range(5):
        if (curr / "utilities" / "polybench.c").exists():
            polybench_util_dir = curr / "utilities"
            break
        curr = curr.parent

    if polybench_util_dir:
        # Include the local directory first for kernels that #include local headers (e.g. 2mm.h)
        cmd.extend(["-I", str(src_path.parent)])
        # Link the polybench headers and utility C file
        cmd.extend(["-I", str(polybench_util_dir)])
        cmd.append(str(polybench_util_dir / "polybench.c"))
        # Force SMALL_DATASET so the 200 search iterations finish in a reasonable time
        # Enable POLYBENCH_TIME for in-process timing to avoid subprocess overhead
        cmd.extend(["-DSMALL_DATASET", "-DPOLYBENCH_TIME"])
    # ---------------------------------

    cmd.extend(["-o", output, str(src_path)])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=COMPILE_TIMEOUT_S,
            text=True,
        )
        # If compilation fails, we return False (Oracle will log 'SKIP')
        if proc.returncode != 0:
            return False
        return True
    except subprocess.TimeoutExpired:
        return False
    except FileNotFoundError:
        print(
            "[OptiBash] FATAL: 'g++' not found on PATH. "
            "Install GCC (apt install g++) and retry.",
            file=sys.stderr,
        )
        sys.exit(1)

def measure_median_runtime(binary: str, runs: int = EXEC_RUNS) -> float | None:
    """Execute *binary* ``runs`` times; return median wall-clock time in **ms**.

    Returns ``None`` if any run fails or exceeds the timeout.
    """
    times_ms: list[float] = []
    for _ in range(runs):
        try:
            t0 = time.perf_counter()
            proc = subprocess.run(
                [binary],
                capture_output=True,
                timeout=EXEC_TIMEOUT_S,
                text=True,
            )
            wall_elapsed = (time.perf_counter() - t0) * 1000.0
            if proc.returncode != 0:
                return None
                
            # Attempt to parse in-process timing from stdout (PolyBench outputs seconds)
            out_str = proc.stdout.strip()
            try:
                # If stdout is a float, it's the POLYBENCH_TIME in seconds. Convert to ms.
                elapsed = float(out_str) * 1000.0
            except ValueError:
                # Fallback to wall-clock time for non-PolyBench files or files without timing print
                elapsed = wall_elapsed
                
            times_ms.append(elapsed)
        except subprocess.TimeoutExpired:
            return None
        except OSError:
            return None

    times_ms.sort()
    return times_ms[len(times_ms) // 2]


# ---------------------------------------------------------------------------
# Vector utilities
# ---------------------------------------------------------------------------

def flags_from_vector(vec: list[int]) -> list[str]:
    """Map a 30-bit binary vector to the corresponding active flags."""
    return [FLAG_POOL[i] for i, bit in enumerate(vec) if bit == 1]


def vector_to_bitstring(vec: list[int]) -> str:
    """Serialise a binary vector to a continuous '0'/'1' string."""
    return "".join(str(b) for b in vec)


# ---------------------------------------------------------------------------
# Random Search Engine
# ---------------------------------------------------------------------------

def random_search(source: str, budget: int, work_dir: str) -> dict:
    """Run *budget* iterations of random search over the flag pool.

    Parameters
    ----------
    source : str
        Absolute path to a C/C++ file containing ``main()``.
    budget : int
        Number of random configurations to evaluate.
    work_dir : str
        Temporary directory for compiled binaries.

    Returns
    -------
    dict
        Row dict matching ``CSV_HEADER``.
    """
    source = str(Path(source).resolve())

    # ---- Baseline measurement (g++ -O3 only) -----------------------------
    baseline_bin = os.path.join(work_dir, f"baseline{_BIN_SUFFIX}")
    print("[OptiBash] Compiling baseline (g++ -O3) ...")
    if not compile_source(source, baseline_bin):
        raise RuntimeError(f"Baseline compilation failed: {source}")

    baseline_time = measure_median_runtime(baseline_bin)
    if baseline_time is None:
        raise RuntimeError(f"Baseline execution failed: {source}")

    print(f"[OptiBash] Baseline -O3 median time: {baseline_time:.4f} ms")

    # ---- Search loop ------------------------------------------------------
    import concurrent.futures

    def compile_candidate(it):
        vec = [random.randint(0, 1) for _ in range(30)]
        active = flags_from_vector(vec)
        candidate_bin = os.path.join(work_dir, f"candidate_{it}{_BIN_SUFFIX}")
        
        if not compile_source(source, candidate_bin, extra_flags=active):
            return it, None, active, vec
            
        return it, candidate_bin, active, vec

    best_time: float = baseline_time
    best_vector: list[int] = [0] * 30
    discarded: int = 0
    
    compiled_candidates = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as executor:
        futures = [executor.submit(compile_candidate, it) for it in range(1, budget + 1)]
        for future in concurrent.futures.as_completed(futures):
            compiled_candidates.append(future.result())
            
    compiled_candidates.sort(key=lambda x: x[0])
            
    # Execution phase must be strictly sequential to avoid timing contamination
    for it, candidate_bin, active, vec in compiled_candidates:
        if candidate_bin is None:
            discarded += 1
            print(f"  [{it:>{len(str(budget))}}/{budget}] SKIP  (compile fail / timeout)")
            continue
            
        cand_time = measure_median_runtime(candidate_bin)
        if cand_time is None:
            discarded += 1
            print(f"  [{it:>{len(str(budget))}}/{budget}] SKIP  (exec fail / timeout)")
            continue
            
        tag = ""
        if cand_time < best_time:
            best_time = cand_time
            best_vector = vec
            tag = " << NEW BEST"
            
        print(f"  [{it:>{len(str(budget))}}/{budget}] "
              f"{cand_time:>10.4f} ms  ({len(active):>2} flags){tag}")

    # ---- Summary ----------------------------------------------------------
    if baseline_time > 0:
        speedup_pct = ((baseline_time - best_time) / baseline_time) * 100.0
    else:
        speedup_pct = 0.0

    label = 1 if speedup_pct > SPEEDUP_THRESHOLD_PCT else 0

    print(f"\n[OptiBash] Search complete.  Discarded: {discarded}/{budget}")
    print(f"[OptiBash] Baseline : {baseline_time:.4f} ms")
    print(f"[OptiBash] Best     : {best_time:.4f} ms")
    print(f"[OptiBash] Speedup  : {speedup_pct:.2f} %")
    print(f"[OptiBash] Label    : {label}")

    return {
        "file": source,
        "baseline_time_ms": round(baseline_time, 4),
        "best_time_ms": round(best_time, 4),
        "speedup_percent": round(speedup_pct, 4),
        "best_flag_vector": vector_to_bitstring(best_vector),
        "ground_truth_label": label,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="random_search",
        description=(
            "OptiBash Phase 1b - Offline Optimization Oracle.  "
            "Discovers optimal GCC flag combinations for C/C++ source "
            "files via Random Search."
        ),
    )
    parser.add_argument(
        "--input",
        required=True,
        type=str,
        help="Path to a C/C++ source file with a main() entry point.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=100,
        help="Number of random search iterations (default: 100).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="oracle_labels.csv",
        help="Output CSV file path (default: oracle_labels.csv).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (optional).",
    )
    return parser


def main() -> None:
    """Entry point."""
    parser = build_parser()
    args = parser.parse_args()

    src = Path(args.input).resolve()
    if not src.is_file():
        parser.error(f"Source file not found: {args.input}")

    if args.seed is not None:
        random.seed(args.seed)

    # Temporary work directory for compiled binaries.
    work_dir = src.parent / ".optibash_oracle_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = random_search(str(src), args.budget, str(work_dir))
    finally:
        # Cleanup
        shutil.rmtree(str(work_dir), ignore_errors=True)

    # ---- Write CSV --------------------------------------------------------
    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerow(result)

    print(f"\n[OptiBash] Wrote results to {out_path}")

    # Echo full row for engineer verification.
    print("\n--- Oracle Results (CSV Row) ---")
    for key, val in result.items():
        print(f"  {key}: {val}")
    print()


if __name__ == "__main__":
    main()
