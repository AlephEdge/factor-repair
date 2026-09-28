#!/usr/bin/env python3
"""Export the compact, auditable result bundle intended for source control."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "runs" / "residual_typed_gp"
DEFAULT_OUTPUT = ROOT / "results"

# These files are sufficient to inspect the reported result, reconstruct the
# public figure, audit every deployed expression, and inspect the GP trace.
# Replay caches and saved portfolio states are deliberately omitted because
# they are derived, large, and tied to the local run directory.
CSV_FILES = (
    "daily.csv",
    "performance.csv",
    "quarterly.csv",
    "operations.csv",
    "decisions.csv",
    "program_catalog.csv",
    "gp_search_log.csv",
    "robustness.csv",
    "universe_robustness.csv",
    "quarter_robustness.csv",
)
JSON_FILES = (
    "protocol.json",
    "equivalence_audit.json",
)
REQUIRED_COLUMNS = {
    "daily.csv": {"date", "country", "market", "policy", "net_return"},
    "performance.csv": {"country", "policy", "net_total_return"},
    "quarterly.csv": {"country", "policy", "quarter", "return_"},
    "operations.csv": {
        "country", "quarter", "selected_relative_program_id",
        "selected_expression_template",
    },
    "decisions.csv": {"country", "market", "quarter", "factor", "expression"},
    "program_catalog.csv": {"relative_program_id", "mode", "intensity"},
    "gp_search_log.csv": {"country", "quarter", "record_type", "payload"},
    "robustness.csv": {
        "country", "primary_comparison", "primary_total_return_delta",
        "primary_relative_wealth_gain", "primary_bootstrap_ci_lower_2_5",
        "primary_bootstrap_ci_upper_97_5", "relative_wealth_gain",
    },
    "universe_robustness.csv": {
        "country", "market", "primary_comparison",
        "primary_delta_total_return", "mechanism_delta_total_return",
    },
    "quarter_robustness.csv": {
        "country", "quarter", "gain_vs_original",
        "primary_log_relative_contribution", "gain_vs_market_state",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _header(path: Path) -> set[str]:
    first = path.open(encoding="utf-8").readline().rstrip("\r\n")
    return set(first.split(","))


def _portable_string(value: str) -> str:
    """Replace repository-local absolute paths with repository-relative ones."""
    root = str(ROOT.resolve())
    value = value.replace(root + "/", "")
    if value == root:
        return "."
    # Do not publish a workstation path if a later protocol gains one outside
    # the repository.  Preserve its basename so the field remains useful.
    if value.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", value):
        return f"<local-path>/{Path(value).name}"
    return value


def _portable_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _portable_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable_json(item) for item in value]
    if isinstance(value, str):
        return _portable_string(value)
    return value


def export(source: Path, output: Path) -> list[dict[str, Any]]:
    source = source.resolve()
    output.mkdir(parents=True, exist_ok=True)
    missing = [name for name in (*CSV_FILES, *JSON_FILES)
               if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Result bundle is incomplete in {source}: {', '.join(missing)}")

    manifest: list[dict[str, Any]] = []
    for name in CSV_FILES:
        source_path = source / name
        required = REQUIRED_COLUMNS[name]
        missing_columns = required.difference(_header(source_path))
        if missing_columns:
            raise ValueError(
                f"{source_path} is missing columns {sorted(missing_columns)}")
        destination = output / name
        shutil.copyfile(source_path, destination)
        content = destination.read_text(encoding="utf-8", errors="strict")
        if str(ROOT.resolve()) in content or "/Users/" in content:
            destination.unlink()
            raise ValueError(f"{name} contains a local absolute path")
        manifest.append({
            "path": name,
            "bytes": destination.stat().st_size,
            "sha256": _sha256(destination),
        })

    for name in JSON_FILES:
        source_path = source / name
        value = _portable_json(json.loads(source_path.read_text(encoding="utf-8")))
        destination = output / name
        destination.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        content = destination.read_text(encoding="utf-8")
        if str(ROOT.resolve()) in content or "/Users/" in content:
            destination.unlink()
            raise ValueError(f"{name} still contains a local absolute path")
        manifest.append({
            "path": name,
            "bytes": destination.stat().st_size,
            "sha256": _sha256(destination),
        })

    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps({
            "source": "runs/residual_typed_gp",
            "files": sorted(manifest, key=lambda item: item["path"]),
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    files = export(args.source, args.output)
    total = sum(int(item["bytes"]) for item in files)
    print(f"exported {len(files)} result files ({total / 1024 / 1024:.2f} MiB)")
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
