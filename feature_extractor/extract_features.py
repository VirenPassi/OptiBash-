#!/usr/bin/env python3
"""
OptiBash Phase 0 — Structural Feature Extractor
================================================
Extracts topological AST metrics from C/C++ source code via libclang.
Target: Ubuntu 22.04 LTS with system LLVM/Clang libraries.

Metrics Extracted:
    - Cyclomatic Complexity
    - Max Loop Depth
    - Branch Density
    - Basic Block Count
    - Instruction Count Proxy
    - Memory Access Density
"""

import argparse
import csv
import glob
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Robust libclang shared-library discovery
# ---------------------------------------------------------------------------

def _discover_libclang() -> None:
    """Locate and register the libclang shared library.

    Resolution order:
        1. LIBCLANG_PATH environment variable (explicit override).
        2. Glob search across ``/usr/lib/llvm-*/lib/`` (newest first).
        3. Common Debian/Ubuntu fallback paths.
        4. Windows development fallback (LLVM installer default).
        5. Fall through — let the binding try the default loader.
    """
    from clang import cindex

    # 1. Explicit environment override
    env_path = os.environ.get("LIBCLANG_PATH")
    if env_path and os.path.isfile(env_path):
        cindex.Config.set_library_file(env_path)
        return

    # 2. Glob across versioned LLVM installations (newest first)
    candidates: list[str] = sorted(
        glob.glob("/usr/lib/llvm-*/lib/libclang.so.1"), reverse=True
    )

    # 3. Additional Debian/Ubuntu standard paths
    candidates += [
        "/usr/lib/x86_64-linux-gnu/libclang-1.so",
        "/usr/lib/libclang.so.1",
        "/usr/lib/libclang.so",
    ]

    # 4. Windows development convenience
    if sys.platform == "win32":
        candidates += sorted(
            glob.glob(r"C:\Program Files\LLVM\bin\libclang.dll"), reverse=True
        )
        candidates += sorted(
            glob.glob(r"C:\Program Files (x86)\LLVM\bin\libclang.dll"), reverse=True
        )

    for path in candidates:
        if os.path.isfile(path):
            try:
                cindex.Config.set_library_file(path)
                return
            except Exception:
                continue

    # 5. Fall through — clang.cindex will attempt default dlopen/LoadLibrary.


# Run discovery before any Index creation.
_discover_libclang()

from clang.cindex import CursorKind, Index, TypeKind  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_CPP_EXTENSIONS = frozenset(
    {".c", ".cc", ".cpp", ".cxx", ".c++", ".h", ".hh", ".hpp", ".hxx"}
)

BRANCH_KINDS = frozenset(
    {
        CursorKind.IF_STMT,
        CursorKind.FOR_STMT,
        CursorKind.WHILE_STMT,
        CursorKind.DO_STMT,
        CursorKind.CASE_STMT,
        CursorKind.CONDITIONAL_OPERATOR,
    }
)

LOOP_KINDS = frozenset(
    {CursorKind.FOR_STMT, CursorKind.WHILE_STMT, CursorKind.DO_STMT}
)

CC_INCREMENT_KINDS = frozenset(
    {
        CursorKind.IF_STMT,
        CursorKind.FOR_STMT,
        CursorKind.WHILE_STMT,
        CursorKind.DO_STMT,
        CursorKind.CASE_STMT,
        CursorKind.CONDITIONAL_OPERATOR,
    }
)

INSTRUCTION_PROXY_KINDS = frozenset(
    {CursorKind.BINARY_OPERATOR, CursorKind.UNARY_OPERATOR, CursorKind.CALL_EXPR}
)

CSV_HEADER = [
    "file",
    "cyclomatic_complexity",
    "max_loop_depth",
    "branch_density",
    "basic_block_count",
    "instruction_count_proxy",
    "memory_access_density",
    "ground_truth_label",
]


# ---------------------------------------------------------------------------
# Feature Extractor
# ---------------------------------------------------------------------------

class CppFeatureExtractor:
    """Extract structural topological metrics from C/C++ source files.

    Metrics are reset on every call to :meth:`extract` so a single instance
    can safely process multiple files in sequence.
    """

    def __init__(self) -> None:
        self._index = Index.create()
        self._reset()

    # -- internal bookkeeping ------------------------------------------------

    def _reset(self) -> None:
        """Zero all accumulators before processing a new file."""
        self.cyclomatic_complexity: int = 1  # base value
        self.max_loop_depth: int = 0
        self._current_loop_depth: int = 0
        self.branch_count: int = 0
        self.statement_count: int = 0
        self.basic_block_count: int = 0
        self.instruction_count_proxy: int = 0
        self.memory_access_count: int = 0

    # -- operator helper -----------------------------------------------------

    @staticmethod
    def _operator_spelling(node) -> str | None:
        """Return the operator token spelling for a BINARY_OPERATOR node.

        Locates the token sitting between the left and right children by
        counting the tokens consumed by the left child.
        """
        children = list(node.get_children())
        if len(children) != 2:
            return None
        left_token_count = sum(1 for _ in children[0].get_tokens())
        all_tokens = list(node.get_tokens())
        if left_token_count < len(all_tokens):
            return all_tokens[left_token_count].spelling
        return None

    # -- recursive visitor ---------------------------------------------------

    def _visit(self, node) -> None:
        """Recursively walk *node* and accumulate metrics."""
        kind = node.kind

        # --- statement count (denominator for branch density) ---------------
        self.statement_count += 1

        # --- cyclomatic complexity ------------------------------------------
        if kind in CC_INCREMENT_KINDS:
            self.cyclomatic_complexity += 1
            self.branch_count += 1

        if kind == CursorKind.BINARY_OPERATOR:
            op = self._operator_spelling(node)
            if op in ("&&", "||"):
                self.cyclomatic_complexity += 1

        # --- loop depth tracking -------------------------------------------
        if kind in LOOP_KINDS:
            self._current_loop_depth += 1
            if self._current_loop_depth > self.max_loop_depth:
                self.max_loop_depth = self._current_loop_depth

        # --- basic block count ----------------------------------------------
        if kind == CursorKind.COMPOUND_STMT:
            self.basic_block_count += 1
        if kind in BRANCH_KINDS:
            self.basic_block_count += 1  # control-flow divergence leader

        # --- instruction count proxy ----------------------------------------
        if kind in INSTRUCTION_PROXY_KINDS:
            self.instruction_count_proxy += 1

        # --- memory access density ------------------------------------------
        if kind == CursorKind.ARRAY_SUBSCRIPT_EXPR:
            self.memory_access_count += 1
        elif kind == CursorKind.MEMBER_REF_EXPR:
            self.memory_access_count += 1
        elif kind == CursorKind.UNARY_OPERATOR:
            # Detect pointer dereference (*ptr)
            tokens = list(node.get_tokens())
            if tokens and tokens[0].spelling == "*":
                self.memory_access_count += 1
        elif kind == CursorKind.DECL_REF_EXPR:
            try:
                if node.type.kind == TypeKind.POINTER:
                    self.memory_access_count += 1
            except Exception:
                pass

        # --- recurse --------------------------------------------------------
        for child in node.get_children():
            self._visit(child)

        # --- loop depth: decrement on exit ----------------------------------
        if kind in LOOP_KINDS:
            self._current_loop_depth -= 1

    # -- public API ----------------------------------------------------------

    def extract(self, filepath: str) -> dict:
        """Parse *filepath* and return a dict of computed metrics.

        Only nodes inside ``FUNCTION_DECL`` or ``CXX_METHOD`` bodies are
        traversed so that global includes and declarations do not contaminate
        function-level telemetry.
        """
        self._reset()
        filepath = str(Path(filepath).resolve())

        tu = self._index.parse(
            filepath,
            args=["-x", "c++", "-std=c++17"],
            options=0x01,  # CXTranslationUnit_DetailedPreprocessingRecord
        )
        if tu is None:
            raise RuntimeError(f"libclang failed to parse: {filepath}")

        # Walk top-level, descend only into function / method bodies.
        self._walk_toplevel(tu.cursor, filepath)

        branch_density = (
            self.branch_count / self.statement_count
            if self.statement_count > 0
            else 0.0
        )
        memory_access_density = (
            self.memory_access_count / self.instruction_count_proxy
            if self.instruction_count_proxy > 0
            else 0.0
        )

        return {
            "file": filepath,
            "cyclomatic_complexity": self.cyclomatic_complexity,
            "max_loop_depth": self.max_loop_depth,
            "branch_density": round(branch_density, 6),
            "basic_block_count": self.basic_block_count,
            "instruction_count_proxy": self.instruction_count_proxy,
            "memory_access_density": round(memory_access_density, 6),
            "ground_truth_label": "",
        }

    def _walk_toplevel(self, cursor, filepath: str) -> None:
        """Find FUNCTION_DECL / CXX_METHOD nodes in *filepath* and visit."""
        for node in cursor.get_children():
            # Skip nodes originating from included headers.
            if node.location.file and node.location.file.name != filepath:
                continue

            if node.kind in (CursorKind.FUNCTION_DECL, CursorKind.CXX_METHOD):
                # Only process definitions (nodes that have a body).
                if node.is_definition():
                    for child in node.get_children():
                        if child.kind == CursorKind.COMPOUND_STMT:
                            self._visit(child)
            else:
                # Recurse into namespaces, classes, etc.
                self._walk_toplevel(node, filepath)


# ---------------------------------------------------------------------------
# Directory scanning
# ---------------------------------------------------------------------------

def collect_source_files(directory: str) -> list[str]:
    """Recursively collect C/C++ source files under *directory*."""
    results: list[str] = []
    for root, _, files in os.walk(directory):
        for fname in sorted(files):
            if Path(fname).suffix.lower() in VALID_CPP_EXTENSIONS:
                results.append(os.path.join(root, fname))
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="extract_features",
        description=(
            "OptiBash Phase 0 — Extract structural topological metrics "
            "from C/C++ source code via libclang AST traversal."
        ),
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input",
        type=str,
        help="Path to a single C/C++ source file.",
    )
    input_group.add_argument(
        "--dir",
        type=str,
        help="Path to a directory of C/C++ source files (recursive scan).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="features.csv",
        help="Output CSV file path (default: features.csv).",
    )
    return parser


def main() -> None:
    """Entry point."""
    parser = build_parser()
    args = parser.parse_args()

    # Resolve input files.
    if args.input:
        source_path = Path(args.input).resolve()
        if not source_path.is_file():
            parser.error(f"File not found: {args.input}")
        files = [str(source_path)]
    else:
        dir_path = Path(args.dir).resolve()
        if not dir_path.is_dir():
            parser.error(f"Directory not found: {args.dir}")
        files = collect_source_files(str(dir_path))
        if not files:
            parser.error(f"No C/C++ files found under: {args.dir}")

    extractor = CppFeatureExtractor()
    rows: list[dict] = []

    for fpath in files:
        print(f"[OptiBash] Processing: {fpath}")
        try:
            metrics = extractor.extract(fpath)
            rows.append(metrics)
        except Exception as exc:
            print(f"[OptiBash] ERROR processing {fpath}: {exc}", file=sys.stderr)

    # Write CSV output.
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OptiBash] Wrote {len(rows)} row(s) to {output_path}")

    # Echo results to stdout for engineer verification.
    print("\n--- Extracted Metrics ---")
    for row in rows:
        for key, val in row.items():
            print(f"  {key}: {val}")
        print()


if __name__ == "__main__":
    main()
