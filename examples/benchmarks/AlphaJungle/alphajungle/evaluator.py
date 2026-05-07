"""Multi-dimensional alpha evaluation for AlphaJungle reproduction."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from qlib.contrib.eva.alpha import calc_ic
except ModuleNotFoundError:
    def calc_ic(pred: pd.Series, label: pd.Series, date_col="datetime", dropna=False):
        df = pd.DataFrame({"pred": pred, "label": label})
        if dropna:
            df = df.dropna()
        ic = df.groupby(level=date_col, group_keys=False).apply(lambda item: item["pred"].corr(item["label"]))
        ric = df.groupby(level=date_col, group_keys=False).apply(
            lambda item: item["pred"].rank().corr(item["label"].rank())
        )
        return ic, ric

from .formula import FormulaEngine
from .zoo import AlphaZoo


@dataclass
class AlphaEvaluation:
    formula: str
    name: str
    score: float
    metrics: dict[str, float]
    dimension_scores: dict[str, float]
    values: pd.Series
    qlib_expression: str | None

    @property
    def is_effective(self) -> bool:
        return (
            self.metrics.get("rank_ic", -math.inf) >= 0.015
            and self.metrics.get("rank_ir", -math.inf) >= 0.3
            and self.metrics.get("turnover", math.inf) <= 1.6
            and self.metrics.get("max_corr", 0.0) < 0.8
        )


class AlphaEvaluator:
    """Score generated formulas with the dimensions used by the paper."""

    def __init__(
        self,
        engine: FormulaEngine | None = None,
        top_quantile: float = 0.1,
        target_turnover: float = 1.6,
    ):
        self.engine = engine or FormulaEngine()
        self.top_quantile = top_quantile
        self.target_turnover = target_turnover

    def evaluate(
        self,
        formula: str,
        market: pd.DataFrame,
        label: pd.Series | pd.DataFrame,
        zoo: AlphaZoo | None = None,
    ) -> AlphaEvaluation:
        values = self.engine.evaluate(formula, market)
        if isinstance(label, pd.DataFrame):
            label_series = label.iloc[:, 0]
        else:
            label_series = label
        values, label_series = values.align(label_series, join="inner")

        ic, rank_ic = calc_ic(values, label_series, dropna=True)
        rank_ic_mean = float(rank_ic.mean()) if len(rank_ic) else np.nan
        rank_ic_std = float(rank_ic.std(ddof=0)) if len(rank_ic) else np.nan
        ic_mean = float(ic.mean()) if len(ic) else np.nan
        rank_ir = rank_ic_mean / (rank_ic_std + FormulaEngine.EPS)
        turnover = self._daily_turnover(values)
        max_corr = self._max_corr(values, zoo)
        complexity = self._complexity(formula)

        metrics = {
            "ic": self._finite(ic_mean),
            "rank_ic": self._finite(rank_ic_mean),
            "rank_ic_std": self._finite(rank_ic_std),
            "rank_ir": self._finite(rank_ir),
            "turnover": self._finite(turnover),
            "max_corr": self._finite(max_corr),
            "complexity": float(complexity),
        }
        dimension_scores = {
            "effectiveness": self._score_relative(metrics["rank_ic"], zoo, "rank_ic", high_is_good=True),
            "stability": self._score_relative(metrics["rank_ir"], zoo, "rank_ir", high_is_good=True),
            "turnover": max(0.0, min(1.0, 1.0 - metrics["turnover"] / max(self.target_turnover, FormulaEngine.EPS))),
            "diversity": max(0.0, min(1.0, 1.0 - metrics["max_corr"])),
            "overfitting_risk": self._overfit_score(metrics, formula),
        }
        score = float(np.mean(list(dimension_scores.values())))
        try:
            qlib_expression = self.engine.to_qlib_expression(formula)
        except Exception:
            qlib_expression = None
        return AlphaEvaluation(
            formula=formula,
            name=self.engine.safe_name(formula),
            score=score,
            metrics=metrics,
            dimension_scores=dimension_scores,
            values=values,
            qlib_expression=qlib_expression,
        )

    def _score_relative(self, value: float, zoo: AlphaZoo | None, metric: str, high_is_good: bool) -> float:
        if not np.isfinite(value):
            return 0.0
        if not zoo or len(zoo) == 0:
            if metric == "rank_ic":
                return max(0.0, min(1.0, (value + 0.01) / 0.06))
            if metric == "rank_ir":
                return max(0.0, min(1.0, value / 1.5))
            return 0.5

        other = [rec.metrics.get(metric) for rec in zoo if np.isfinite(rec.metrics.get(metric, np.nan))]
        if not other:
            return 0.5
        if high_is_good:
            return float(np.mean([value >= item for item in other]))
        return float(np.mean([value <= item for item in other]))

    def _daily_turnover(self, values: pd.Series) -> float:
        holdings: list[set] = []
        for _, daily in values.dropna().groupby(level="datetime"):
            count = max(1, int(len(daily) * self.top_quantile))
            holdings.append(set(daily.nlargest(count).index.get_level_values("instrument")))
        if len(holdings) <= 1:
            return 0.0
        turnovers = []
        for prev, cur in zip(holdings, holdings[1:]):
            if not prev and not cur:
                turnovers.append(0.0)
            else:
                turnovers.append(len(prev.symmetric_difference(cur)) / max(len(prev), 1))
        return float(np.mean(turnovers))

    def _max_corr(self, values: pd.Series, zoo: AlphaZoo | None) -> float:
        if not zoo or not zoo.values:
            return 0.0
        corrs = []
        for other in zoo.values.values():
            left, right = values.align(other, join="inner")
            joined = pd.DataFrame({"left": left, "right": right}).dropna()
            if len(joined) > 2:
                corrs.append(abs(float(joined["left"].corr(joined["right"]))))
        return max(corrs) if corrs else 0.0

    def _overfit_score(self, metrics: dict[str, float], formula: str) -> float:
        complexity = metrics["complexity"]
        penalty = min(0.6, complexity / 60.0)
        if metrics["rank_ir"] < 0:
            penalty += 0.2
        if metrics["turnover"] > self.target_turnover:
            penalty += 0.1
        return max(0.0, min(1.0, 1.0 - penalty))

    @staticmethod
    def _complexity(formula: str) -> int:
        try:
            tree = ast.parse(formula, mode="eval")
        except SyntaxError:
            return 100
        return sum(isinstance(node, (ast.Call, ast.BinOp, ast.UnaryOp)) for node in ast.walk(tree))

    @staticmethod
    def _finite(value: float) -> float:
        return float(value) if np.isfinite(value) else float("nan")
