#!/usr/bin/env python
"""Run Qlib-native Alpha158/Alpha360 baselines with paper-style dates."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import qlib
from qlib.constant import REG_CN, REG_US
from qlib.data.dataset import DatasetH
from qlib.utils import init_instance_by_config

from workflow import make_port_config, train_model


def build_dataset(args: argparse.Namespace, alpha_set: str) -> DatasetH:
    label = ([f"Ref($close, -{args.horizon})/$close - 1"], ["LABEL0"])
    handler_config = {
        "class": alpha_set,
        "module_path": "qlib.contrib.data.handler",
        "kwargs": {
            "instruments": args.market,
            "start_time": args.start_time,
            "end_time": args.end_time,
            "fit_start_time": args.train_start,
            "fit_end_time": args.train_end,
            "label": label,
        },
    }
    return init_instance_by_config(
        {
            "class": "DatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": handler_config,
                "segments": {
                    "train": (args.train_start, args.train_end),
                    "valid": (args.valid_start, args.valid_end),
                    "test": (args.test_start, args.test_end),
                },
            },
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run native Qlib Alpha baselines for AlphaJungle comparison.")
    parser.add_argument("--provider-uri", default="~/.qlib/qlib_data/cn_data")
    parser.add_argument("--region", choices=["cn", "us"], default="cn")
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--market-size", type=int, default=300)
    parser.add_argument("--benchmark", default="SH000300")
    parser.add_argument("--alpha-sets", nargs="+", default=["Alpha158", "Alpha360"])
    parser.add_argument("--models", nargs="+", default=["lightgbm", "mlp"])
    parser.add_argument("--horizon", type=int, choices=[10, 30], default=10)
    parser.add_argument("--start-time", default="2011-01-01")
    parser.add_argument("--end-time", default="2024-11-30")
    parser.add_argument("--train-start", default="2011-01-01")
    parser.add_argument("--train-end", default="2019-12-31")
    parser.add_argument("--valid-start", default="2020-01-01")
    parser.add_argument("--valid-end", default="2020-12-31")
    parser.add_argument("--test-start", default="2021-01-01")
    parser.add_argument("--test-end", default="2024-11-30")
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--output-dir", default="examples/benchmarks/AlphaJungle/output")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    region = REG_US if args.region == "us" else REG_CN
    qlib.init(provider_uri=args.provider_uri, region=region)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    topk = args.topk or max(1, int(args.market_size * 0.1))
    port_config = make_port_config(args.benchmark, args.test_start, args.test_end, topk, args.horizon, region)

    rows = []
    for alpha_set in args.alpha_sets:
        dataset = build_dataset(args, alpha_set)
        feature_dim = dataset.prepare("train", col_set="feature").shape[1]
        for model_name in args.models:
            metrics = train_model(
                model_name=model_name,
                dataset=dataset,
                feature_dim=feature_dim,
                port_config=port_config,
                experiment_name=f"alphajungle_baseline_{alpha_set}_{args.horizon}d_{model_name}",
            )
            rows.append({"alpha_set": alpha_set, "model": model_name, **metrics})
    pd.DataFrame(rows).to_csv(output_dir / f"native_baselines_{args.market}_{args.horizon}d.csv", index=False)


if __name__ == "__main__":
    main(parse_args())
