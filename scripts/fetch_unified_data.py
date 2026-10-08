#!/usr/bin/env python3
"""Resumable common-provider download; missing constituent history fails closed."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_membership(path, start, end):
    frame = pd.read_csv(path, dtype={"asset": str})
    required = {"asset", "start", "end"}
    if not required <= set(frame):
        raise ValueError(f"{path}: requires {sorted(required)}")
    frame["start"] = pd.to_datetime(frame.start)
    frame["end"] = pd.to_datetime(frame.end)
    frame = frame[(frame.start <= pd.Timestamp(end)) & (frame.end >= pd.Timestamp(start))]
    if (frame.start > frame.end).any():
        raise ValueError(f"{path}: reversed membership interval")
    return frame


def fetch_one(symbol, root, plan, retries):
    path = root / "bars" / f"{symbol}.parquet"
    if path.exists():
        frame = pd.read_parquet(path)
        return {"symbol": symbol, "status": "cached", "rows": len(frame), "sha256": sha(path)}
    error = ""
    for attempt in range(retries):
        try:
            # Extra sessions are only used to settle the last May return.
            frame = yf.Ticker(symbol).history(
                start=plan["raw_start"], end="2026-06-04", auto_adjust=False,
                actions=True, timeout=30, raise_errors=True,
            )
            if frame.empty:
                raise ValueError("empty history")
            frame.index = frame.index.tz_localize(None)
            frame.index.name = "date"
            frame = frame.reset_index()
            frame.to_parquet(path, index=False)
            return {"symbol": symbol, "status": "downloaded", "rows": len(frame),
                    "start": str(frame.date.min().date()), "end": str(frame.date.max().date()),
                    "sha256": sha(path)}
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < retries:
                time.sleep(2 * (attempt + 1))
    return {"symbol": symbol, "status": "failed", "error": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/unified_benchmark.json")
    parser.add_argument("--markets", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, help="connectivity smoke test only")
    args = parser.parse_args()
    plan = json.loads((ROOT / args.plan).read_text())
    root = ROOT / plan["data_root"]
    (root / "bars").mkdir(parents=True, exist_ok=True)
    (root / "membership").mkdir(exist_ok=True)
    markets = args.markets or list(plan["markets"])
    symbols, missing = set(), []
    membership_hashes = {}
    for market in markets:
        spec = plan["markets"][market]
        path = root / "membership" / f"{market}.csv"
        if not path.exists():
            missing.append(market)
            continue
        frame = load_membership(path, plan["raw_start"], plan["end"])
        symbols.update(frame.asset)
        symbols.add(spec["benchmark"])
        membership_hashes[market] = sha(path)
    symbols = sorted(symbols)
    if args.limit:
        symbols = symbols[:args.limit]
    print(f"{len(symbols)} unique symbols; missing history: {missing}", flush=True)
    log = root / "fetch_log.jsonl"
    records = []
    with log.open("a") as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(fetch_one, s, root, plan, args.retries): s for s in symbols}
        for i, job in enumerate(as_completed(jobs), 1):
            result = job.result()
            records.append(result)
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            print(f"{i}/{len(jobs)} {result['symbol']} {result['status']}", flush=True)
    manifest = {"status": "incomplete" if missing or any(r['status']=='failed' for r in records) else "downloaded",
                "missing_memberships": missing, "membership_sha256": membership_hashes,
                "plan_sha256": sha(ROOT / args.plan), "plan": plan,
                "symbols": records, "yfinance_version": yf.__version__,
                "smoke_test": bool(args.limit)}
    # Independent country downloads must not overwrite each other's audit.
    tag = "_".join(markets)
    (root / f"download_manifest_{tag}.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"status": manifest['status'], "failed": sum(r['status']=='failed' for r in records),
                      "missing_memberships": missing}, indent=2))


if __name__ == "__main__":
    main()
