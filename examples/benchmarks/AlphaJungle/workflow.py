#!/usr/bin/env python
"""Run a staged AlphaJungle reproduction on top of Qlib.

Examples:
    python examples/benchmarks/AlphaJungle/workflow.py \
        --provider-uri ~/.qlib/qlib_data/cn_data \
        --market csi300 --benchmark SH000300 --horizon 10 --max-generations 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

import qlib
from qlib.constant import REG_CN, REG_US

from alphajungle import (
    AlphaEvaluator,
    AlphaRecord,
    AlphaZoo,
    FormulaEngine,
    FrequentSubtreeAvoider,
    HeuristicAlphaGenerator,
    MCTSSearch,
    OpenAIAlphaGenerator,
    SearchConfig,
)


def date_slice(df: pd.DataFrame | pd.Series, start: str, end: str):
    if isinstance(df, pd.Series):
        return df.loc[pd.IndexSlice[pd.Timestamp(start) : pd.Timestamp(end), :]]
    return df.loc[pd.IndexSlice[pd.Timestamp(start) : pd.Timestamp(end), :], :]


def build_feature_frame(records: Iterable[AlphaRecord], market: pd.DataFrame, engine: FormulaEngine) -> pd.DataFrame:
    columns = {}
    for idx, record in enumerate(records):
        name = f"ALPHA{idx:03d}"
        columns[name] = engine.evaluate(record.formula, market)
    if not columns:
        raise RuntimeError("no alpha records available for feature construction")
    features = pd.DataFrame(columns).replace([float("inf"), float("-inf")], pd.NA)
    return features.fillna(0.0)


def build_dataset(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    train_start: str,
    train_end: str,
    valid_start: str,
    valid_end: str,
    test_start: str,
    test_end: str,
) -> DatasetH:
    from qlib.data.dataset import DatasetH
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.data.dataset.loader import StaticDataLoader

    data_loader = StaticDataLoader({"feature": features, "label": labels})
    handler = DataHandlerLP(
        instruments=None,
        start_time=features.index.get_level_values("datetime").min(),
        end_time=features.index.get_level_values("datetime").max(),
        data_loader=data_loader,
        infer_processors=[
            "ProcessInf",
            {"class": "CSZScoreNorm", "kwargs": {"fields_group": "feature"}},
            {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
        ],
        learn_processors=[
            "DropnaLabel",
            {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}},
        ],
    )
    return DatasetH(
        handler=handler,
        segments={
            "train": (train_start, train_end),
            "valid": (valid_start, valid_end),
            "test": (test_start, test_end),
        },
    )


def make_port_config(benchmark: str, test_start: str, test_end: str, topk: int, horizon: int, region: str):
    n_drop = max(1, int(topk / max(horizon, 1)))
    is_cn = region == REG_CN
    return {
        "executor": {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
        },
        "strategy": {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy",
            "kwargs": {"signal": "<PRED>", "topk": topk, "n_drop": n_drop},
        },
        "backtest": {
            "start_time": test_start,
            "end_time": test_end,
            "account": 100000000,
            "benchmark": benchmark,
            "exchange_kwargs": {
                "freq": "day",
                "limit_threshold": 0.095 if is_cn else None,
                "deal_price": "close",
                "open_cost": 0.0015,
                "close_cost": 0.0015,
                "min_cost": 5 if is_cn else 0,
            },
        },
    }


def train_model(model_name: str, dataset: DatasetH, feature_dim: int, port_config: dict, experiment_name: str) -> dict:
    from qlib.workflow import R
    from qlib.workflow.recorder import MLflowRecorder
    from qlib.workflow.record_temp import PortAnaRecord, SigAnaRecord, SignalRecord

    # The working tree for paper reproduction often contains binary PDFs.
    # Qlib's default diff snapshot decodes `git diff` as UTF-8 and can fail.
    MLflowRecorder._log_uncommitted_code = lambda self: None

    if model_name == "lightgbm":
        from qlib.contrib.model.gbdt import LGBModel

        model = LGBModel(
            loss="mse",
            num_leaves=32,
            max_depth=8,
            learning_rate=0.05,
            lambda_l1=0.1,
            lambda_l2=0.1,
            num_boost_round=200,
            early_stopping_rounds=50,
        )
    elif model_name == "mlp":
        from qlib.contrib.model.pytorch_nn import DNNModelPytorch

        model = DNNModelPytorch(
            loss="mse",
            lr=0.001,
            optimizer="adam",
            max_steps=2000,
            batch_size=1024,
            early_stop_rounds=5,
            eval_steps=50,
            GPU=-1,
            pt_model_uri="alphajungle.models.PaperMLP",
            pt_model_kwargs={"input_dim": feature_dim, "layers": (256, 128, 64), "dropout": 0.3},
        )
    else:
        raise ValueError(f"unknown model: {model_name}")

    with R.start(experiment_name=experiment_name):
        model.fit(dataset)
        recorder = R.get_recorder()
        R.save_objects(**{"params.pkl": model})
        SignalRecord(model, dataset, recorder).generate()
        SigAnaRecord(recorder, ana_long_short=False, ann_scaler=252).generate()
        PortAnaRecord(recorder, port_config, "day").generate()
        metrics = recorder.list_metrics()
    return dict(metrics)


def run_search(args: argparse.Namespace) -> None:
    region = REG_US if args.region == "us" else REG_CN
    qlib.init(provider_uri=args.provider_uri, region=region)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    engine = FormulaEngine(max_window=args.max_window)
    market = engine.load_market_data(args.market, args.start_time, args.end_time)
    labels = engine.make_label(market, args.horizon)
    train_market = date_slice(market, args.train_start, args.train_end)
    train_labels = date_slice(labels, args.train_start, args.train_end)

    zoo = AlphaZoo(output_dir / f"zoo_{args.market}_{args.horizon}d.jsonl")
    fsa = FrequentSubtreeAvoider(engine=engine, top_k=args.fsa_top_k) if args.use_fsa else None
    evaluator = AlphaEvaluator(engine=engine)
    generator = (
        OpenAIAlphaGenerator(model=args.llm_model, engine=engine, prompt_log=output_dir / "prompt_log.jsonl")
        if args.llm == "openai"
        else HeuristicAlphaGenerator(seed=args.seed, engine=engine, prompt_log=output_dir / "prompt_log.jsonl")
    )
    search = MCTSSearch(
        evaluator=evaluator,
        generator=generator,
        fsa=fsa,
        config=SearchConfig(
            exploration_weight=args.exploration_weight,
            initial_budget=args.initial_budget,
            budget_increment=args.budget_increment,
            max_generations=args.max_generations,
            seed=args.seed,
        ),
    )
    evaluations = search.run(train_market, train_labels, zoo, seed_formula=args.seed_formula)

    pd.DataFrame(
        [
            {
                "formula": ev.formula,
                "score": ev.score,
                **ev.metrics,
                **{f"score_{k}": v for k, v in ev.dimension_scores.items()},
            }
            for ev in evaluations
        ]
    ).to_csv(output_dir / f"evaluations_{args.market}_{args.horizon}d.csv", index=False)
    zoo.to_frame().to_csv(output_dir / f"zoo_{args.market}_{args.horizon}d.csv", index=False)

    if not args.train_models:
        print(f"Search complete. Effective alphas: {len(zoo)}. Results saved to {output_dir}")
        return

    experiment_rows = []
    for alpha_count in args.alpha_counts:
        selected = zoo.top(alpha_count, metric="rank_ir")
        if len(selected) < alpha_count:
            print(f"Skip alpha_count={alpha_count}; only {len(selected)} effective alphas available.")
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
        topk = args.topk or max(1, int(args.market_size * 0.1))
        port_config = make_port_config(args.benchmark, args.test_start, args.test_end, topk, args.horizon, region)
        for model_name in args.models:
            metrics = train_model(
                model_name,
                dataset,
                feature_dim=features.shape[1],
                port_config=port_config,
                experiment_name=f"alphajungle_{args.market}_{args.horizon}d_{alpha_count}_{model_name}",
            )
            row = {"model": model_name, "alpha_count": alpha_count, **metrics}
            experiment_rows.append(row)
            print(json.dumps(row, indent=2, default=str))
    pd.DataFrame(experiment_rows).to_csv(output_dir / f"model_results_{args.market}_{args.horizon}d.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce the AlphaJungle alpha mining loop.")
    parser.add_argument("--provider-uri", default="~/.qlib/qlib_data/cn_data")
    parser.add_argument("--region", choices=["cn", "us"], default="cn")
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--market-size", type=int, default=300)
    parser.add_argument("--benchmark", default="SH000300")
    parser.add_argument("--start-time", default="2011-01-01")
    parser.add_argument("--end-time", default="2024-11-30")
    parser.add_argument("--train-start", default="2011-01-01")
    parser.add_argument("--train-end", default="2019-12-31")
    parser.add_argument("--valid-start", default="2020-01-01")
    parser.add_argument("--valid-end", default="2020-12-31")
    parser.add_argument("--test-start", default="2021-01-01")
    parser.add_argument("--test-end", default="2024-11-30")
    parser.add_argument("--horizon", type=int, choices=[10, 30], default=10)
    parser.add_argument("--max-window", type=int, default=252)
    parser.add_argument("--max-generations", type=int, default=300)
    parser.add_argument("--initial-budget", type=int, default=3)
    parser.add_argument("--budget-increment", type=int, default=1)
    parser.add_argument("--exploration-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-formula", default=None)
    parser.add_argument("--llm", choices=["heuristic", "openai"], default="heuristic")
    parser.add_argument("--llm-model", default="gpt-4.1")
    parser.add_argument("--use-fsa", action="store_true", default=True)
    parser.add_argument("--no-fsa", dest="use_fsa", action="store_false")
    parser.add_argument("--fsa-top-k", type=int, default=3)
    parser.add_argument("--train-models", action="store_true")
    parser.add_argument("--models", nargs="+", default=["lightgbm", "mlp"])
    parser.add_argument("--alpha-counts", nargs="+", type=int, default=[10, 50, 100])
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--output-dir", default="examples/benchmarks/AlphaJungle/output")
    return parser.parse_args()


if __name__ == "__main__":
    run_search(parse_args())
