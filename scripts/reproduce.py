#!/usr/bin/env python3
"""Check prerequisites or reproduce the public constrained-GP experiment."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CN_SPEC = ROOT / "configs" / "factor_repair_cn.json"
US_SPEC = ROOT / "configs" / "factor_repair_us.json"
FINAL_RUN = ROOT / "runs" / "residual_typed_gp"
PUBLIC_RESULTS = ROOT / "results"
MODULES = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("sympy", "sympy"),
    ("pyarrow", "pyarrow"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
)


def _data_roots() -> list[Path]:
    roots = []
    for path in (CN_SPEC, US_SPEC):
        specification = json.loads(path.read_text(encoding="utf-8"))
        roots.append(ROOT / specification["data_root"])
    return roots


def check() -> int:
    failures: list[str] = []
    print(f"Python: {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        failures.append("Python 3.10 or newer is required")

    for module, package in MODULES:
        present = importlib.util.find_spec(module) is not None
        print(f"dependency {package}: {'ok' if present else 'missing'}")
        if not present:
            failures.append(
                f"missing {package}; install with `python -m pip install -e '.[research]'`")

    for root in _data_roots():
        panels = list(root.glob("*/*.parquet")) if root.is_dir() else []
        present = bool(panels)
        print(f"data {root.relative_to(ROOT)}: "
              f"{'ok' if present else 'missing'}")
        if not present:
            failures.append(f"missing prepared data: {root.relative_to(ROOT)}")

    expected_run = ("daily.csv", "performance.csv", "protocol.json")
    run_complete = all((FINAL_RUN / name).is_file() for name in expected_run)
    print(f"completed formal replay: {'available' if run_complete else 'not present'}")
    print("LLM/API credentials: not used")

    if failures:
        print("\nPrerequisite check failed:", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        return 1
    print("\nPrerequisites are ready. Use --all for the full replay or "
          "--artifacts to refresh the public bundle from an existing replay.")
    return 0


def _run(arguments: list[str], label: str) -> None:
    print(f"\n== {label} ==", flush=True)
    env = os.environ.copy()
    path_parts = [str(ROOT / "src"), str(ROOT)]
    if env.get("PYTHONPATH"):
        path_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(path_parts)
    subprocess.run(
        [sys.executable, *arguments], cwd=ROOT, env=env, check=True)


def publish_artifacts() -> None:
    required = (
        "daily.csv", "performance.csv", "quarterly.csv", "operations.csv",
        "protocol.json", "equivalence_audit.json",
    )
    missing = [name for name in required if not (FINAL_RUN / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "The formal replay is incomplete; run --all first. Missing: "
            + ", ".join(missing))
    _run(["scripts/analysis/audit_residual_typed_gp.py"],
         "refresh robustness audit")
    _run(["scripts/export_public_results.py"], "export public result bundle")
    _run([
        "plots/current_validation/plot.py",
        "--input", str(PUBLIC_RESULTS / "daily.csv"),
        "--output", str(PUBLIC_RESULTS / "main_result.png"),
    ], "render public figure")


def reproduce_all() -> None:
    if check() != 0:
        raise SystemExit(1)
    print("\nFull mode recomputes both markets and can take a long time.", flush=True)
    steps = (
        (["scripts/analysis/build_repair_candidate_panel.py",
          "--market", "all", "--conditions"],
         "build China repair-candidate panels"),
        (["scripts/analysis/evaluate_us_external.py"],
         "build US repair-candidate panel"),
        (["scripts/analysis/evaluate_market_specific_operations.py"],
         "replay the protected simple-operation policy"),
        (["scripts/analysis/evaluate_residual_typed_gp.py"],
         "run protected residual typed GP"),
    )
    for arguments, label in steps:
        _run(arguments, label)
    publish_artifacts()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check", action="store_true",
        help="check dependencies and data only (the default)")
    modes.add_argument(
        "--artifacts", action="store_true",
        help="refresh the compact public bundle from an existing formal replay")
    modes.add_argument(
        "--all", action="store_true",
        help="run the full, potentially long two-market reproduction")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.all:
        reproduce_all()
    elif args.artifacts:
        publish_artifacts()
    else:
        return check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
