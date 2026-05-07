#!/usr/bin/env python
"""Train downstream models from an existing AlphaJungle zoo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import qlib
from qlib.constant import REG_CN, REG_US

from alphajungle import AlphaEvaluator, AlphaZoo, FormulaEngine
from alphajungle.zoo import AlphaRecord
from workflow import build_dataset, build_feature_frame, make_port_config, train_model


def date_slice(df: pd.DataFrame | pd.Series, start: str, end: str):
    return df.loc[pd.IndexSlice[pd.Timestamp(start) : pd.Timestamp(end), :]]


def metric_value(record: AlphaRecord, metric: str, valid_metrics: dict[str, dict] | None = None) -> float:
    if metric == "score":
        return float(record.score)
    if metric == "quality":
        rank_ic = float(record.metrics.get("rank_ic", 0.0))
        rank_ir = float(record.metrics.get("rank_ir", 0.0))
        diversity = float(record.dimension_scores.get("diversity", 1.0 - record.metrics.get("max_corr", 0.0)))
        complexity = float(record.metrics.get("complexity", 0.0))
        return rank_ic + 0.02 * rank_ir + 0.02 * diversity - 0.001 * complexity
    if metric == "robust10":
        valid = (valid_metrics or {}).get(record.formula, {})
        rank_ic = float(record.metrics.get("rank_ic", 0.0))
        rank_ir = float(record.metrics.get("rank_ir", 0.0))
        valid_rank_ic = float(valid.get("rank_ic") or 0.0)
        valid_rank_ir = float(valid.get("rank_ir") or 0.0)
        turnover = float(record.metrics.get("turnover", 0.0))
        valid_turnover = float(valid.get("turnover") or turnover)
        diversity = float(record.dimension_scores.get("diversity", 1.0 - record.metrics.get("max_corr", 0.0)))
        complexity = float(record.metrics.get("complexity", 0.0))
        return (
            2.0 * min(rank_ic, valid_rank_ic)
            + 0.02 * min(rank_ir, valid_rank_ir)
            + 0.03 * diversity
            - 0.004 * max(turnover, valid_turnover)
            - 0.0015 * complexity
        )
    return float(record.metrics.get(metric, record.score))


def evaluate_valid_records(
    records: list[AlphaRecord],
    evaluator: AlphaEvaluator,
    valid_market: pd.DataFrame,
    valid_labels: pd.DataFrame,
) -> dict[str, dict]:
    valid_metrics = {}
    for record in records:
        try:
            evaluation = evaluator.evaluate(record.formula, valid_market, valid_labels, zoo=None)
            valid_metrics[record.formula] = {
                "ic": evaluation.metrics["ic"],
                "rank_ic": evaluation.metrics["rank_ic"],
                "rank_ir": evaluation.metrics["rank_ir"],
                "turnover": evaluation.metrics["turnover"],
                "error": None,
            }
        except Exception as exc:
            valid_metrics[record.formula] = {
                "ic": None,
                "rank_ic": None,
                "rank_ir": None,
                "turnover": None,
                "error": str(exc),
            }
    return valid_metrics


def select_records(
    records: list[AlphaRecord],
    args: argparse.Namespace,
    count: int,
    valid_metrics: dict[str, dict] | None = None,
) -> list[AlphaRecord]:
    filtered = []
    for record in records:
        rank_ic = float(record.metrics.get("rank_ic", float("-inf")))
        rank_ir = float(record.metrics.get("rank_ir", float("-inf")))
        turnover = float(record.metrics.get("turnover", float("inf")))
        max_corr = float(record.metrics.get("max_corr", float("inf")))
        complexity = float(record.metrics.get("complexity", float("inf")))
        if args.min_rank_ic is not None and rank_ic < args.min_rank_ic:
            continue
        if args.min_rank_ir is not None and rank_ir < args.min_rank_ir:
            continue
        if args.max_turnover is not None and turnover > args.max_turnover:
            continue
        if args.max_corr is not None and max_corr > args.max_corr:
            continue
        if args.max_complexity is not None and complexity > args.max_complexity:
            continue
        if args.min_valid_rank_ic is not None or args.min_valid_rank_ir is not None:
            valid = (valid_metrics or {}).get(record.formula, {})
            valid_rank_ic = valid.get("rank_ic")
            valid_rank_ir = valid.get("rank_ir")
            valid_turnover = valid.get("turnover")
            if args.min_valid_rank_ic is not None and (
                valid_rank_ic is None or valid_rank_ic < args.min_valid_rank_ic
            ):
                continue
            if args.min_valid_rank_ir is not None and (
                valid_rank_ir is None or valid_rank_ir < args.min_valid_rank_ir
            ):
                continue
            if args.max_valid_turnover is not None and (
                valid_turnover is None or valid_turnover > args.max_valid_turnover
            ):
                continue
        filtered.append(record)
    return sorted(
        filtered,
        key=lambda record: metric_value(record, args.selection_metric, valid_metrics),
        reverse=True,
    )[:count]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train models from an existing AlphaJungle zoo.")
    parser.add_argument("--provider-uri", default="~/.qlib/qlib_data/cn_data")
    parser.add_argument("--region", choices=["cn", "us"], default="cn")
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--market-size", type=int, default=300)
    parser.add_argument("--benchmark", default="SH000300")
    parser.add_argument("--start-time", default="2019-01-01")
    parser.add_argument("--end-time", default="2020-08-01")
    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--train-end", default="2019-12-31")
    parser.add_argument("--valid-start", default="2020-01-01")
    parser.add_argument("--valid-end", default="2020-04-30")
    parser.add_argument("--test-start", default="2020-05-01")
    parser.add_argument("--test-end", default="2020-08-01")
    parser.add_argument("--horizon", type=int, choices=[10, 30], default=10)
    parser.add_argument("--zoo-path", required=True)
    parser.add_argument("--alpha-counts", nargs="+", type=int, default=[10, 30, 50])
    parser.add_argument("--models", nargs="+", default=["lightgbm"])
    parser.add_argument("--selection-metric", default="rank_ir")
    parser.add_argument("--min-rank-ic", type=float, default=None)
    parser.add_argument("--min-rank-ir", type=float, default=None)
    parser.add_argument("--min-valid-rank-ic", type=float, default=None)
    parser.add_argument("--min-valid-rank-ir", type=float, default=None)
    parser.add_argument("--max-turnover", type=float, default=None)
    parser.add_argument("--max-valid-turnover", type=float, default=None)
    parser.add_argument("--max-corr", type=float, default=None)
    parser.add_argument("--max-complexity", type=float, default=None)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--output-dir", default="examples/benchmarks/AlphaJungle/output_existing_zoo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    region = REG_US if args.region == "us" else REG_CN
    qlib.init(provider_uri=args.provider_uri, region=region)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    engine = FormulaEngine()
    market = engine.load_market_data(args.market, args.start_time, args.end_time)
    labels = engine.make_label(market, args.horizon)
    zoo = AlphaZoo(args.zoo_path)
    if len(zoo) == 0:
        raise RuntimeError(f"empty zoo: {args.zoo_path}")

    valid_metrics = None
    if args.min_valid_rank_ic is not None or args.min_valid_rank_ir is not None:
        evaluator = AlphaEvaluator(engine=engine)
        valid_market = date_slice(market, args.valid_start, args.valid_end)
        valid_labels = date_slice(labels, args.valid_start, args.valid_end)
        valid_metrics = evaluate_valid_records(zoo.records, evaluator, valid_market, valid_labels)
        pd.DataFrame(
            [{"formula": formula, **metrics} for formula, metrics in valid_metrics.items()]
        ).to_csv(output_dir / f"valid_evaluations_{args.market}_{args.horizon}d.csv", index=False)
        positive_valid = sum(
            1
            for metrics in valid_metrics.values()
            if metrics.get("rank_ic") is not None
            and (args.min_valid_rank_ic is None or metrics["rank_ic"] >= args.min_valid_rank_ic)
            and (args.min_valid_rank_ir is None or metrics["rank_ir"] >= args.min_valid_rank_ir)
        )
        print(f"valid-filter candidates={positive_valid}/{len(zoo)}", flush=True)

    rows = []
    topk = args.topk or max(1, int(args.market_size * 0.1))
    port_config = make_port_config(args.benchmark, args.test_start, args.test_end, topk, args.horizon, region)

    for alpha_count in args.alpha_counts:
        selected = select_records(zoo.records, args, alpha_count, valid_metrics=valid_metrics)
        if len(selected) < alpha_count:
            print(f"skip alpha_count={alpha_count}; only {len(selected)} alphas available")
            continue

        features = build_feature_frame(selected, market, engine)
        dataset = build_dataset(
            features=features,
            labels=labels,
            train_start=args.train_start,
            train_end=args.train_end,
            valid_start=args.valid_start,
            valid_end=args.valid_end,
            test_start=args.test_start,
            test_end=args.test_end,
        )

        selected_path = output_dir / f"selected_{args.market}_{args.horizon}d_{alpha_count}.csv"
        pd.DataFrame(
            [
                {
                    "rank": idx + 1,
                    "formula": record.formula,
                    "score": record.score,
                    "selection_value": metric_value(record, args.selection_metric, valid_metrics),
                    "valid_ic": (valid_metrics or {}).get(record.formula, {}).get("ic"),
                    "valid_rank_ic": (valid_metrics or {}).get(record.formula, {}).get("rank_ic"),
                    "valid_rank_ir": (valid_metrics or {}).get(record.formula, {}).get("rank_ir"),
                    "valid_turnover": (valid_metrics or {}).get(record.formula, {}).get("turnover"),
                    **record.metrics,
                    **{f"score_{key}": value for key, value in record.dimension_scores.items()},
                }
                for idx, record in enumerate(selected)
            ]
        ).to_csv(selected_path, index=False)

        for model_name in args.models:
            metrics = train_model(
                model_name,
                dataset,
                feature_dim=features.shape[1],
                port_config=port_config,
                experiment_name=f"alphajungle_existing_{args.market}_{args.horizon}d_{alpha_count}_{model_name}",
            )
            row = {
                "model": model_name,
                "alpha_count": alpha_count,
                "selection_metric": args.selection_metric,
                "min_rank_ic": args.min_rank_ic,
                "min_rank_ir": args.min_rank_ir,
                "min_valid_rank_ic": args.min_valid_rank_ic,
                "min_valid_rank_ir": args.min_valid_rank_ir,
                "max_turnover": args.max_turnover,
                "max_valid_turnover": args.max_valid_turnover,
                "max_corr": args.max_corr,
                "max_complexity": args.max_complexity,
                **metrics,
            }
            rows.append(row)
            print(json.dumps(row, indent=2, default=str), flush=True)
            pd.DataFrame(rows).to_csv(output_dir / f"model_results_{args.market}_{args.horizon}d.csv", index=False)


if __name__ == "__main__":
    main()
