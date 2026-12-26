"""Verify published research inputs without a Git checkout or network access."""
import csv
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocol"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_archived_protocol():
    expected, filename = (PROTOCOL / "protocol_sha256.txt").read_text().split()
    assert filename == "prospective_protocol.json"
    assert digest(PROTOCOL / filename) == expected
    plan = json.loads((PROTOCOL / filename).read_text())
    for name, value in plan["locked_files"].items():
        assert digest(PROTOCOL / name) == value, name


def test_factor_order_formulas_and_signs_match_protocol():
    plan = json.loads((ROOT / "configs/replay.json").read_text())
    signs = json.loads((PROTOCOL / "factor_directions.json").read_text())["directions"]
    with (PROTOCOL / "formulas.csv").open(encoding="utf-8", newline="") as f:
        factors = [
            dict(
                name=r["factor"],
                formula=r["formula"],
                direction=int(r["direction_2018_sp500"]),
            )
            for r in csv.DictReader(f)
        ]
    assert len(factors) == len(signs) == 41
    assert {item["name"]: item["direction"] for item in factors} == signs
    assert factors == plan["factors"]


def test_document_links_resolve():
    files = [ROOT / "README.md"]
    for folder in ("docs", "results", "protocol"):
        files.extend((ROOT / folder).glob("*.md"))
    for path in files:
        text = path.read_text(encoding="utf-8")
        for href in re.findall(r'\]\(([^)]+)\)|(?:href|src)="([^"]+)"', text):
            url = urlsplit(href[0] or href[1])
            if not url.scheme and url.path:
                target = (path.parent / unquote(url.path)).resolve()
                assert target.is_relative_to(ROOT) and target.exists(), (
                    path.name,
                    url.path,
                )


def test_digest_inventory():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert digest(ROOT / name) == expected, name
