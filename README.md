# OptiBash: CI-Native Selective Compiler Optimization Framework

OptiBash is an MLOps framework designed to automate and intelligently select C/C++ compiler optimization flags. By analyzing the structural topology of source code, it replaces generic `-O3` compilation with targeted flag vectors that maximize execution speed without the overhead of exhaustive iterative compilation.

## Architecture Overview

OptiBash is built on three core pillars:

1. **Isolation Forest Gatekeeper (Anomaly Detection):** 
   A semi-supervised model that profiles incoming code against a baseline distribution of kernels that are already well-optimized by `-O3`. It acts as a fast filter, mapping standard code directly to `-O3` and routing only statistically anomalous or complex code (which would benefit from custom optimizations) to the heavy predictor.

2. **XGBoost Multi-Output Flag Predictor:** 
   For code that passes the gatekeeper, this predictor ingests static AST telemetry (Cyclomatic Complexity, Loop Depth, Operator Density, etc.) and generates a 30-bit dense vector corresponding to the optimal combination of specific GCC optimization flags.

3. **Welch's t-test MLOps Shield:** 
   A statistical retraining gate designed to protect against model degradation. Before a "Shadow Model" is promoted to production, it is rigorously evaluated against the live model using Welch's t-test on simulated CI telemetry, ensuring it statistically outperforms the baseline despite inherent OS and runner noise.

## Evaluation Highlights

OptiBash achieves state-of-the-art results on the PolyBench-C benchmark suite. When evaluated against an exhaustive 5-hour Offline Oracle Random Search, the XGBoost predictor achieves **~70% Speedup Retention** in fractions of a second.

This performance was rigorously validated via a strict **10-repeat 5-Fold Cross-Validation** utilizing perfectly isolated in-process OS timing, demonstrating extreme model stability and statistically significant optimization gains.

## Directory Structure

```text
optibash/
├── feature_extractor/  # Libclang bindings for extracting structural AST telemetry
├── oracle/             # 5-hour random search engine to discover ground-truth flags
├── dataset/            # Pipeline to orchestrate the extractor and oracle on corpora
├── models/             # Dual-engine ML core: Isolation Forest & XGBoost Predictor
├── evaluation/         # Scripts for k-fold CV, diagnostic logging, and benchmarking
└── retraining/         # Statistical shadow evaluator for safe CI integration
```

## Installation & Usage

1. **Prerequisites:** Ubuntu 22.04 LTS (WSL), `g++` 11+, and Python 3.10+.
2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Execute K-Fold Cross-Validation:**
   To reproduce the evaluation metrics locally, run the 10x 5-Fold evaluation script on the pre-built dataset:
   ```bash
   python3 evaluation/kfold_evaluate.py
   ```
