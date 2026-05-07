#!/usr/bin/env python
"""Launch the CSI300/CSI1000 and 10/30-day AlphaJungle experiment matrix."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AlphaJungle paper-style experiment matrix.")
    parser.add_argument("--provider-uri", default="~/.qlib/qlib_data/cn_data")
    parser.add_argument("--output-dir", default="examples/benchmarks/AlphaJungle/output")
    parser.add_argument("--max-generations", type=int, default=3000)
    parser.add_argument("--llm", choices=["heuristic", "openai"], default="heuristic")
    parser.add_argument("--train-models", action="store_true")
    parser.add_argument("--include-baselines", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run_command(cmd: list[str], dry_run: bool) -> None:
    print(" ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def main(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parent
    universes = [
        ("csi300", "SH000300", 300),
        ("csi1000", "SH000905", 1000),
    ]
    for market, benchmark, market_size in universes:
        for horizon in (10, 30):
            common = [
                "--provider-uri",
                args.provider_uri,
                "--market",
                market,
                "--benchmark",
                benchmark,
                "--market-size",
                str(market_size),
                "--horizon",
                str(horizon),
                "--output-dir",
                args.output_dir,
            ]
            if args.include_baselines:
                run_command([sys.executable, str(root / "native_baseline.py"), *common], args.dry_run)
            search_cmd = [
                sys.executable,
                str(root / "workflow.py"),
                *common,
                "--max-generations",
                str(args.max_generations),
                "--llm",
                args.llm,
                "--alpha-counts",
                "10",
                "50",
                "100",
            ]
            if args.train_models:
                search_cmd.append("--train-models")
            run_command(search_cmd, args.dry_run)


if __name__ == "__main__":
    main(parse_args())
