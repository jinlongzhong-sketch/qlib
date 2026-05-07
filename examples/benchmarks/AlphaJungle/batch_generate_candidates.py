#!/usr/bin/env python
"""Generate and screen many offline AlphaJungle candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import qlib
from qlib.constant import REG_CN, REG_US

from alphajungle import AlphaEvaluator, AlphaRecord, AlphaZoo, FormulaEngine, FrequentSubtreeAvoider
from alphajungle.llm import HeuristicAlphaGenerator


def date_slice(df: pd.DataFrame | pd.Series, start: str, end: str):
    return df.loc[pd.IndexSlice[pd.Timestamp(start) : pd.Timestamp(end), :]]


def evaluation_row(formula: str, evaluation=None, error: str | None = None) -> dict:
    row = {"formula": formula}
    if evaluation is None:
        row["error"] = error
        row["effective"] = False
        return row
    row.update(
        {
            "score": evaluation.score,
            **evaluation.metrics,
            **{f"score_{key}": value for key, value in evaluation.dimension_scores.items()},
            "effective": evaluation.is_effective,
            "error": error,
        }
    )
    return row


def add_to_zoo(zoo: AlphaZoo, evaluation, values_source: str) -> bool:
    record = AlphaRecord(
        formula=evaluation.formula,
        name=evaluation.name,
        score=evaluation.score,
        metrics=evaluation.metrics,
        dimension_scores=evaluation.dimension_scores,
        qlib_expression=evaluation.qlib_expression,
        portrait={"source": values_source},
        refinement_history=[],
    )
    return zoo.add(record, evaluation.values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate and evaluate offline AlphaJungle candidates.")
    parser.add_argument("--provider-uri", default="~/.qlib/qlib_data/cn_data")
    parser.add_argument("--region", choices=["cn", "us"], default="cn")
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--start-time", default="2019-01-01")
    parser.add_argument("--end-time", default="2020-08-01")
    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--train-end", default="2019-12-31")
    parser.add_argument("--horizon", type=int, choices=[10, 30], default=10)
    parser.add_argument("--max-window", type=int, default=252)
    parser.add_argument("--candidate-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="examples/benchmarks/AlphaJungle/output_batch_candidates")
    parser.add_argument("--use-fsa", action="store_true", default=False)
    parser.add_argument("--fsa-top-k", type=int, default=3)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--overwrite", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    region = REG_US if args.region == "us" else REG_CN
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"{args.market}_{args.horizon}d"
    candidates_path = output_dir / f"generated_candidates_{suffix}.csv"
    evaluations_path = output_dir / f"candidate_evaluations_{suffix}.csv"
    zoo_jsonl_path = output_dir / f"zoo_{suffix}.jsonl"
    zoo_csv_path = output_dir / f"zoo_{suffix}.csv"
    summary_path = output_dir / f"summary_{suffix}.json"

    if args.overwrite:
        for path in [candidates_path, evaluations_path, zoo_jsonl_path, zoo_csv_path, summary_path]:
            if path.exists():
                path.unlink()

    qlib.init(provider_uri=args.provider_uri, region=region)

    engine = FormulaEngine(max_window=args.max_window)
    evaluator = AlphaEvaluator(engine=engine)
    market = engine.load_market_data(args.market, args.start_time, args.end_time)
    labels = engine.make_label(market, args.horizon)
    train_market = date_slice(market, args.train_start, args.train_end)
    train_labels = date_slice(labels, args.train_start, args.train_end)

    fsa = FrequentSubtreeAvoider(engine=engine, top_k=args.fsa_top_k) if args.use_fsa else None
    generator = HeuristicAlphaGenerator(seed=args.seed, engine=engine)
    candidates = generator.generate_candidates(args.candidate_count, fsa=fsa)
    pd.DataFrame({"formula": candidates}).to_csv(candidates_path, index=False)

    zoo = AlphaZoo(zoo_jsonl_path)
    rows = []
    for idx, formula in enumerate(candidates, start=1):
        try:
            evaluation = evaluator.evaluate(formula, train_market, train_labels, zoo)
            if evaluation.is_effective:
                add_to_zoo(zoo, evaluation, values_source="batch_generate_candidates")
                if fsa is not None:
                    fsa.update(zoo)
            rows.append(evaluation_row(formula, evaluation=evaluation))
        except Exception as exc:
            rows.append(evaluation_row(formula, error=str(exc)))

        if args.progress_every and idx % args.progress_every == 0:
            effective = sum(1 for row in rows if row.get("effective"))
            print(f"evaluated={idx}/{len(candidates)} effective_rows={effective} zoo={len(zoo)}", flush=True)
            pd.DataFrame(rows).to_csv(evaluations_path, index=False)
            zoo.to_frame().to_csv(zoo_csv_path, index=False)

    evaluations = pd.DataFrame(rows)
    evaluations.to_csv(evaluations_path, index=False)
    zoo_frame = zoo.to_frame()
    zoo_frame.to_csv(zoo_csv_path, index=False)

    summary = {
        "candidate_count": len(candidates),
        "evaluated": len(evaluations),
        "valid": int(evaluations["rank_ic"].notna().sum()) if "rank_ic" in evaluations else 0,
        "effective_rows": int(evaluations["effective"].fillna(False).sum()) if "effective" in evaluations else 0,
        "zoo_size": len(zoo),
        "best_rank_ic": float(evaluations["rank_ic"].max()) if "rank_ic" in evaluations else None,
        "best_rank_ir": float(evaluations["rank_ir"].max()) if "rank_ir" in evaluations else None,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if len(zoo_frame):
        print(
            zoo_frame.sort_values("rank_ic", ascending=False)
            [["formula", "rank_ic", "rank_ir", "turnover", "max_corr", "score"]]
            .head(20)
            .to_string(index=False),
            flush=True,
        )


if __name__ == "__main__":
    main()
