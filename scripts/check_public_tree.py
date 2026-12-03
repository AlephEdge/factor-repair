#!/usr/bin/env python3
"""Fail when the staged/public Git tree contains private or stale artifacts."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 20 * 1024 * 1024
FORBIDDEN_SUFFIXES = {".pdf", ".zip", ".parquet"}
FORBIDDEN_PREFIXES = ("runs/", ".venv/")
PAPER_INVENTORY = "possible_dir/paper_files.sha256"
PAPER_ACCOUNT_TABLE = re.compile(
    r"revision_reproducibility/(mechanisms|timing)/(sp500|nasdaq100|csi300|star50|sse50|csi1000)/"
    r"(daily|factor_daily|complete_shadows)\.parquet"
)
ALLOWED_DATA = {"data/README.md"}
ALLOWED_DOCS = set()
ALLOWED_ROOT = {
    ".gitattributes",
    ".gitignore",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
}
ALLOWED_WORKFLOWS = {".github/workflows/tests.yml"}
ALLOWED_BIB = {
    "bib/README.md",
    "bib/references.bib",
    "bib/factor_libraries/qlib-v0.9.7/Alpha158_all_categories_5day_42.json",
    "bib/factor_libraries/qlib-v0.9.7/Alpha158_complete_158.json",
    "bib/factor_libraries/qlib-v0.9.7/LICENSE",
    "bib/factor_libraries/qlib-v0.9.7/README.md",
    "bib/factor_libraries/qlib-v0.9.7/loader.py",
    "bib/factor_libraries/qlib-v0.9.7/ops.py",
    "bib/factor_libraries/qlib-v0.9.7/rolling.pyx",
    "bib/factor_libraries/qlib-v0.9.7/source.json",
}
ALLOWED_CONFIGS = {
    "configs/own_factor_capacity.json",
    "configs/rolling_payoff.json",
    "configs/profit_refinement.json",
    "configs/method_comparison.json",
    "configs/method_refinement.json",
    "configs/method_selected.json",
    "configs/factor_groups.json",
    "configs/coarse_tuning.json",
    "configs/README.md",
    "configs/factor_repair_cn.json",
    "configs/factor_repair_us.json",
    "configs/us_external_protocol.json",
    "configs/unified_benchmark.json",
}
ALLOWED_GP_MODULES = {
    "gp_repair/__init__.py",
    "gp_repair/__main__.py",
    "gp_repair/market_operator_gp.py",
    "gp_repair/residual_typed_gp.py",
    "gp_repair/event_repair.py",
    "gp_repair/repair_validity.py",
    "gp_repair/typed_repair_gp.py",
}
ALLOWED_ANALYSIS = {
    "scripts/analysis/README.md",
    "scripts/analysis/audit_residual_typed_gp.py",
    "scripts/analysis/build_repair_candidate_panel.py",
    "scripts/analysis/evaluate_market_specific_operations.py",
    "scripts/analysis/evaluate_online_policy_portfolio.py",
    "scripts/analysis/evaluate_residual_typed_gp.py",
    "scripts/analysis/evaluate_typed_repair_gp.py",
    "scripts/analysis/evaluate_us_external.py",
}
ALLOWED_SCRIPTS = {
    "scripts/run_paper_comparison.py",
    "scripts/run_b_new_study.py",
    "scripts/run_own_factor_capacity.py",
    "scripts/run_rolling_payoff.py",
    "scripts/select_profit_versions.py",
    "scripts/report_signal_preservation.py",
    "scripts/search_profit_exact_payoff.py",
    "scripts/search_profit_nonlinear_recovery.py",
    "scripts/search_profit_scaled_decision.py",
    "scripts/run_profit_study.py",
    "scripts/export_profit_refinement.py",
    "scripts/search_profit_discrete.py",
    "scripts/run_profit_refinement.py",
    "scripts/search_profit_payoff.py",
    "scripts/search_profit_payoff_dynamic.py",
    "scripts/search_profit_recovery.py",
    "scripts/search_profit_learned.py",
    "scripts/search_profit_utility.py",
    "scripts/search_profit_decision.py",
    "scripts/run_method_comparison.py",
    "scripts/report_factor_statistics.py",
    "scripts/run_coarse_tuning.py",
    "scripts/report_coarse_tuning.py",
    "scripts/diagnose_measurement_noise.py",
    "scripts/search_measurement_repair.py",
    "scripts/export_method_comparison.py",
    "scripts/evaluate_signals.py",
    "scripts/validate_study.py",
    "scripts/build_qlib_us_data.py",
    "scripts/build_research_data.py",
    "scripts/check_public_tree.py",
    "scripts/export_public_results.py",
    "scripts/reproduce.py",
    "scripts/fetch_unified_data.py",
    "scripts/fetch_sse50_membership.py",
    "scripts/fetch_sse_announcements.py",
    "scripts/fetch_unified_cn_benchmarks.py",
    "scripts/build_unified_panels.py",
    "scripts/build_star50_membership.py",
    "scripts/prepare_unified_membership.py",
    "scripts/run_unified_study.py",
    "scripts/run_b_study.py",
    "scripts/run_repair_ablations.py",
    "scripts/run_second_stage_comparison.py",
    "scripts/run_event_trigger_repair.py",
    "scripts/report_event_trigger_repair.py",
    "scripts/run_repair_validity.py",
    "scripts/report_repair_validity.py",
    "scripts/diagnose_repair_capacity.py",
    "scripts/run_factorwise_pilot.py",
    "scripts/run_static_calibration.py",
    "scripts/run_gp_node_penalty.py",
    "scripts/report_repair_ablations.py",
    "scripts/supplement_unified_us.py",
    "scripts/summarize_unified_study.py",
    "scripts/recover_unified_market.py",
    "scripts/fetch_unified_us_dolt.py",
}
ALLOWED_PLOTS = {
    "plots/current_validation/plot_b_vs_b_new.py",
    "plots/current_validation/plot_preservation.py",
    "plots/README.md",
    "plots/current_validation/README.md",
    "plots/current_validation/plot_unified.py",
    "plots/current_validation/plot_daily_example.py",
}
ALLOWED_SLIDES = set()
ALLOWED_RESULTS = {
    "results/method_preservation.csv",
    "results/factor_preservation.csv",
    "results/preservation_protocol.json",
    "results/profit_comparison.csv",
    "results/daily_returns.pdf",
    "results/measurement_repair_comparison.csv",
    "results/measurement_repair_candidates.csv",
    "results/measurement_repair_performance.csv",
    "results/measurement_repair_protocol.json",
    "results/measurement_noise_reconstruction.csv",
    "results/measurement_noise_validation.csv",
    "results/measurement_noise_dependencies.csv",
    "results/measurement_noise_correlations.csv",
    "results/measurement_noise_training_length.csv",
    "results/measurement_noise_protocol.json",
    "results/method_daily.csv",
    "results/method_performance.csv",
    "results/method_prediction.csv",
    "results/method_comparison.csv",
    "results/method_refinement.csv",
    "results/method_protocol.json",
    "results/method_recovery.csv",
    "results/development_comparison.csv",
    "results/factor_repair_cases.csv",
    "results/factor_repair_by_method.csv",
    "results/factor_repair_by_factor.csv",
    "results/factor_repair_by_group.csv",
    "results/factor_repair_quarters.csv",
    "results/factor_repair_group_performance.csv",
    "results/factor_statistics_protocol.json",
    "results/coarse_tuning_performance.csv",
    "results/coarse_tuning_comparison.csv",
    "results/coarse_tuning_candidates.csv",
    "results/coarse_tuning_execution_validation.csv",
    "results/coarse_tuning_protocol.json",
    "results/validation_performance.csv",
    "results/validation_comparison.csv",
    "results/validation_protocol.json",
    "results/README.md",
    "results/data_sources.json",
    "results/factor_performance.csv",
    "results/factor_summary.csv",
    "results/factor_directions.json",
    "results/base_operations.csv",
    "results/daily.csv",
    "results/equivalence_audit.json",
    "results/main_result.pdf",
    "results/manifest.json",
    "results/performance.csv",
    "results/protocol.json",
    "results/quarter_robustness.csv",
    "results/quarterly.csv",
}
ALLOWED_RESULTS.update(f"results/paper_comparison/{name}.csv" for name in (
    "sp500", "nasdaq100", "csi300", "csi1000", "star50", "sse50", "summary", "metrics", "archive_nav_difference"))
ALLOWED_TESTS = {
    "tests/test_paper_comparison.py",
    "tests/test_b_new_study.py",
    "tests/test_own_factor_capacity.py",
    "tests/test_rolling_payoff.py",
    "tests/test_profit_versions.py",
    "tests/test_signal_preservation.py",
    "tests/test_preservation_figure.py",
    "tests/test_profit_exact_payoff.py",
    "tests/test_profit_nonlinear_recovery.py",
    "tests/test_profit_scaled_decision.py",
    "tests/test_profit_study.py",
    "tests/test_profit_exports.py",
    "tests/test_profit_discrete.py",
    "tests/test_profit_payoff.py",
    "tests/test_profit_payoff_dynamic.py",
    "tests/test_profit_recovery.py",
    "tests/test_profit_learned.py",
    "tests/test_profit_utility.py",
    "tests/test_profit_decision.py",
    "tests/test_method_comparison.py",
    "tests/test_refined_measurement.py",
    "tests/test_refined_error.py",
    "tests/test_refined_condition.py",
    "tests/test_refined_learned.py",
    "tests/test_refined_decision.py",
    "tests/test_method_exports.py",
    "tests/test_factor_statistics.py",
    "tests/test_signal_account_details.py",
    "tests/test_coarse_tuning.py",
    "tests/test_measurement_noise.py",
    "tests/test_measurement_variants.py",
    "tests/test_exploratory_a.py",
    "tests/test_exploratory_b.py",
    "tests/test_exploratory_c.py",
    "tests/test_exploratory_d.py",
    "tests/test_error_method.py",
    "tests/test_measurement_method.py",
    "tests/test_meta_method.py",
    "tests/test_comparison_figure.py",
    "tests/test_research_interfaces.py",
    "tests/test_validation.py",
    "tests/support.py",
    "tests/test_alpha158.py",
    "tests/test_audit_residual_typed_gp.py",
    "tests/test_data_evaluation.py",
    "tests/test_expressions.py",
    "tests/test_factor_sets.py",
    "tests/test_market_operator_gp.py",
    "tests/test_market_specific_operations.py",
    "tests/test_residual_typed_gp.py",
    "tests/test_residual_typed_runner.py",
    "tests/test_typed_repair_gp.py",
    "tests/test_typed_repair_runner.py",
    "tests/test_unified_study.py",
    "tests/test_b_study.py",
    "tests/test_b_exports.py",
    "tests/test_repair_ablations.py",
    "tests/test_event_repair.py",
    "tests/test_repair_validity.py",
    "tests/test_repair_capacity.py",
    "tests/test_factorwise_pilot.py",
}
SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(rb"AKIA[0-9A-Z]{16}"),
    re.compile(rb"gh[pousr]_[0-9A-Za-z]{30,}"),
    re.compile(rb"xox[baprs]-[0-9A-Za-z-]{20,}"),
    re.compile(rb"sk-[0-9A-Za-z_-]{32,}"),
)
WORKSTATION_PATH = re.compile(rb"/(?:Users|home)/[0-9A-Za-z._-]+/")
MARKDOWN_LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")


def tracked_files() -> list[Path]:
    output = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT)
    return sorted({Path(item.decode()) for item in output.split(b"\0")
                   if item and (ROOT / item.decode()).is_file()})


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paper_inventory(tracked: set[Path], errors: list[str]) -> dict[str, str]:
    """Read the reviewed file list for the published paper and its research accounts."""
    inventory = Path(PAPER_INVENTORY)
    if inventory not in tracked:
        return {}
    records = {}
    for line in (ROOT / inventory).read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ((?:possible_dir|revision_reproducibility)/.+)", line)
        if not match:
            errors.append(f"invalid paper inventory entry: {line[:100]}")
            continue
        digest, name = match.groups()
        relative = Path(name)
        if (name in records or relative.as_posix() != name or relative not in tracked
                or any(part.startswith(".") or part == "__pycache__" for part in relative.parts)
                or "llm_injections" in relative.parts or relative.name == "llm_allocation.json"):
            errors.append(f"invalid or missing paper file: {name}")
            continue
        records[name] = digest
    return records


def is_allowed_public_path(name: str) -> bool:
    exact = (
        ALLOWED_ROOT
        | ALLOWED_WORKFLOWS
        | ALLOWED_BIB
        | ALLOWED_DATA
        | ALLOWED_DOCS
        | ALLOWED_CONFIGS
        | ALLOWED_GP_MODULES
        | ALLOWED_ANALYSIS
        | ALLOWED_SCRIPTS
        | ALLOWED_PLOTS
        | ALLOWED_SLIDES
        | ALLOWED_RESULTS
        | ALLOWED_TESTS
    )
    if name in exact or name == PAPER_INVENTORY:
        return True
    return name.startswith("src/factor_repair/") and name.endswith(".py")


def check_manifest(tracked: set[Path], errors: list[str]) -> None:
    manifest_path = ROOT / "results" / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"invalid results manifest: {exc}")
        return
    for record in manifest.get("files", []):
        path = ROOT / "results" / record["path"]
        relative = path.relative_to(ROOT)
        if relative not in tracked:
            errors.append(f"manifest file is not tracked: {relative}")
        if not path.is_file():
            errors.append(f"manifest file is missing: {relative}")
        elif path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            errors.append(f"manifest mismatch: {relative}")


def check_links(files: list[Path], tracked: set[Path], errors: list[str]) -> None:
    for relative in files:
        if relative.suffix.lower() != ".md":
            continue
        text = (ROOT / relative).read_text(encoding="utf-8")
        for target in MARKDOWN_LINK.findall(text):
            target = target.strip().split("#", 1)[0].strip("<>")
            if not target or re.match(r"^[a-z]+:", target):
                continue
            try:
                resolved = (ROOT / relative.parent / target).resolve()
                local = resolved.relative_to(ROOT.resolve())
            except ValueError:
                errors.append(f"link leaves repository: {relative} -> {target}")
                continue
            directory_present = any(
                str(item).startswith(str(local).rstrip("/") + "/")
                for item in tracked
            )
            if local not in tracked and not directory_present:
                errors.append(f"link target is not public: {relative} -> {target}")


def main() -> int:
    files = tracked_files()
    tracked = set(files)
    errors: list[str] = []
    paper = paper_inventory(tracked, errors)
    for relative in files:
        name = relative.as_posix()
        path = ROOT / relative
        if name not in paper and not is_allowed_public_path(name):
            errors.append(f"path is not in the public allowlist: {name}")
        if name.startswith(FORBIDDEN_PREFIXES):
            errors.append(f"forbidden path: {name}")
        if name.startswith("data/") and name not in ALLOWED_DATA:
            errors.append(f"market data must not be tracked: {name}")
        if name.startswith("docs/") and name not in ALLOWED_DOCS:
            errors.append(f"stale/extra document: {name}")
        if name.startswith("configs/") and name not in ALLOWED_CONFIGS:
            errors.append(f"legacy configuration: {name}")
        if name.startswith("gp_repair/") and name not in ALLOWED_GP_MODULES:
            errors.append(f"legacy GP module: {name}")
        if name.startswith("scripts/analysis/") and name not in ALLOWED_ANALYSIS:
            errors.append(f"legacy analysis script: {name}")
        # Only checksummed research reports and derived account tables are published.
        paper_binary = name in paper and (relative.suffix.lower() == ".pdf" or PAPER_ACCOUNT_TABLE.fullmatch(name))
        result_plot = name in {"results/main_result.pdf", "results/daily_returns.pdf"}
        if relative.suffix.lower() in FORBIDDEN_SUFFIXES and not (paper_binary or result_plot):
            errors.append(f"binary research artifact: {name}")
        if path.stat().st_size > MAX_FILE_BYTES:
            errors.append(f"file exceeds 20 MiB: {name}")
        content = path.read_bytes()
        if name in paper and hashlib.sha256(content).hexdigest() != paper[name]:
            errors.append(f"paper inventory checksum mismatch: {name}")
        if WORKSTATION_PATH.search(content):
            errors.append(f"workstation path in: {name}")
        if any(pattern.search(content) for pattern in SECRET_PATTERNS):
            errors.append(f"possible secret in: {name}")

    check_links(files, tracked, errors)
    check_manifest(tracked, errors)
    if errors:
        print("Public-tree check failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print(f"Public-tree check passed: {len(files)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
