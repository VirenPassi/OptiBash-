#!/usr/bin/env python3
"""
OptiBash Phase 2 - Dataset Generation Integrator
=================================================
Orchestrates the Feature Extractor (Phase 0) and the Offline Oracle
(Phase 1b) to produce a unified ML training dataset from a directory
of C/C++ benchmark files.

For each source file the pipeline:
    1. Extracts 6 static structural features via libclang AST traversal.
    2. Runs the Random Search oracle to discover the best GCC flag
       combination and compute a ground-truth label.
    3. Merges both result dicts into a single CSV row and appends it
       to the output file.

Target: Ubuntu 22.04 LTS

# --------------------------------------------------------------------------
# CORPUS DOWNLOAD INSTRUCTIONS
# --------------------------------------------------------------------------
# OptiBash is designed to work with PolyBench/C as its primary benchmark
# corpus.  To download and prepare it:
#
#   Option A — Git clone:
#       git clone https://github.com/MatthiasJReworked/PolyBenchC-4.2.1.git polybench-c
#
#   Option B — wget + tar:
#       wget https://downloads.sourceforge.net/project/polybench/polybench-c-4.2.1.tar.gz
#       tar -xzf polybench-c-4.2.1.tar.gz
#
#   Then run:
#       python dataset/build_dataset.py \\
#           --corpus polybench-c \\
#           --budget 200 \\
#           --output dataset/training_dataset.csv
#
#   Each .c file under the corpus root will be processed.  Files without
#   a compilable main() are automatically skipped by the oracle stage.
#
#   For custom benchmark suites, ensure every file has a self-contained
#   main() entry point (or is at least compilable with g++ -O3).
# --------------------------------------------------------------------------
"""

import argparse
import csv
import os
import shutil
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so sibling packages are importable
# when this script is invoked directly (e.g.  python dataset/build_dataset.py)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from feature_extractor.extract_features import CppFeatureExtractor  # noqa: E402
from oracle.random_search import random_search                      # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_SOURCE_EXTENSIONS = frozenset({".c", ".cpp"})

#: Unified CSV header — 6 static features + 5 oracle outputs + label.
CSV_HEADER: list[str] = [
    # Static structural features (Phase 0)
    "file",
    "cyclomatic_complexity",
    "max_loop_depth",
    "branch_density",
    "basic_block_count",
    "instruction_count_proxy",
    "memory_access_density",
    # Oracle outputs (Phase 1b)
    "baseline_time_ms",
    "best_time_ms",
    "speedup_percent",
    "best_flag_vector",
    # Ground truth
    "ground_truth_label",
]


# ---------------------------------------------------------------------------
# Directory scanner
# ---------------------------------------------------------------------------

def collect_corpus_files(corpus_dir: str) -> list[str]:
    """Recursively find all ``.c`` / ``.cpp`` files under *corpus_dir*.

    Returns a sorted list of absolute paths.
    """
    found: list[str] = []
    for root, _dirs, files in os.walk(corpus_dir):
        for fname in files:
            if Path(fname).suffix.lower() in VALID_SOURCE_EXTENSIONS:
                found.append(os.path.join(root, fname))
    found.sort()
    return found


# ---------------------------------------------------------------------------
# Merge helper
# ---------------------------------------------------------------------------

def merge_results(features: dict, oracle: dict) -> dict:
    """Combine Feature Extractor and Oracle outputs into a single CSV row.

    The ``ground_truth_label`` from the Oracle takes precedence over the
    empty placeholder produced by the Feature Extractor.
    """
    return {
        "file":                    features["file"],
        "cyclomatic_complexity":   features["cyclomatic_complexity"],
        "max_loop_depth":          features["max_loop_depth"],
        "branch_density":          features["branch_density"],
        "basic_block_count":       features["basic_block_count"],
        "instruction_count_proxy": features["instruction_count_proxy"],
        "memory_access_density":   features["memory_access_density"],
        "baseline_time_ms":        oracle["baseline_time_ms"],
        "best_time_ms":            oracle["best_time_ms"],
        "speedup_percent":         oracle["speedup_percent"],
        "best_flag_vector":        oracle["best_flag_vector"],
        "ground_truth_label":      oracle["ground_truth_label"],
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def build_dataset(
    corpus_dir: str,
    output_csv: str,
    budget: int,
    seed: int | None,
) -> None:
    """Main pipeline: iterate corpus → extract → oracle → append CSV."""

    files = collect_corpus_files(corpus_dir)
    if not files:
        print(f"[OptiBash] ERROR: No .c / .cpp files found under {corpus_dir}",
              file=sys.stderr)
        sys.exit(1)

    total = len(files)
    print(f"[OptiBash] Corpus: {corpus_dir}")
    print(f"[OptiBash] Files found: {total}")
    print(f"[OptiBash] Oracle budget per file: {budget}")
    print(f"[OptiBash] Output: {output_csv}")
    print("=" * 72)

    extractor = CppFeatureExtractor()
    output_path = Path(output_csv).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Prepare CSV — write header once.
    header_written = output_path.exists() and output_path.stat().st_size > 0
    csv_fh = open(output_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_fh, fieldnames=CSV_HEADER)
    if not header_written:
        writer.writeheader()
        csv_fh.flush()

    succeeded = 0
    failed = 0

    if seed is not None:
        import random
        random.seed(seed)

    try:
        for idx, fpath in enumerate(files, start=1):
            fname = Path(fpath).name
            print(f"\n[{idx}/{total}] Processing: {fname}")
            t0 = time.perf_counter()

            try:
                # --- Phase 0: Feature Extraction ----------------------------
                print(f"  [Feature Extractor] Parsing AST ...")
                features = extractor.extract(fpath)

                # --- Phase 1b: Oracle Random Search -------------------------
                work_dir = Path(fpath).parent / ".optibash_work"
                work_dir.mkdir(parents=True, exist_ok=True)

                try:
                    print(f"  [Oracle] Running random search "
                          f"(budget={budget}) ...")
                    oracle_result = random_search(
                        source=fpath,
                        budget=budget,
                        work_dir=str(work_dir),
                    )
                finally:
                    shutil.rmtree(str(work_dir), ignore_errors=True)

                # --- Merge & Append -----------------------------------------
                row = merge_results(features, oracle_result)
                writer.writerow(row)
                csv_fh.flush()

                elapsed = time.perf_counter() - t0
                label = row["ground_truth_label"]
                speedup = row["speedup_percent"]
                succeeded += 1

                print(f"  [{idx}/{total}] Processed {fname} -> "
                      f"Label: {label}  Speedup: {speedup}%  "
                      f"({elapsed:.1f}s)")

            except Exception as exc:
                failed += 1
                print(f"  [{idx}/{total}] FAILED {fname}: {exc}",
                      file=sys.stderr)
                continue

    finally:
        csv_fh.close()

    # --- Summary ------------------------------------------------------------
    print("\n" + "=" * 72)
    print(f"[OptiBash] Dataset generation complete.")
    print(f"  Succeeded : {succeeded}/{total}")
    print(f"  Failed    : {failed}/{total}")
    print(f"  Output    : {output_path}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="build_dataset",
        description=(
            "OptiBash Phase 2 - Dataset Generation Integrator.  "
            "Orchestrates the Feature Extractor and Offline Oracle to "
            "produce a unified ML training dataset from a C/C++ "
            "benchmark corpus."
        ),
    )
    parser.add_argument(
        "--corpus",
        required=True,
        type=str,
        help=(
            "Path to a directory containing C/C++ benchmark files "
            "(e.g. PolyBench-C root).  Scanned recursively for "
            ".c and .cpp files."
        ),
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=200,
        help="Oracle random-search budget per file (default: 200).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="dataset/training_dataset.csv",
        help="Output CSV path (default: dataset/training_dataset.csv).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Global random seed for reproducibility (optional).",
    )
    return parser


def main() -> None:
    """Entry point."""
    parser = build_parser()
    args = parser.parse_args()

    corpus = Path(args.corpus).resolve()
    if not corpus.is_dir():
        parser.error(f"Corpus directory not found: {args.corpus}")

    build_dataset(
        corpus_dir=str(corpus),
        output_csv=args.output,
        budget=args.budget,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
