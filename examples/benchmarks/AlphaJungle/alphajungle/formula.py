"""Formula parsing and execution for AlphaJungle-style alphas.

The paper describes formulaic alphas with operators such as Ma, Pct,
Corr, and Zscore.  This module evaluates that small DSL on Qlib OHLCV
data with a conservative AST interpreter instead of Python eval.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd


class FormulaValidationError(ValueError):
    """Raised when a generated alpha formula is invalid or unsafe."""


@dataclass(frozen=True)
class FormulaSpec:
    name: str
    formula: str
    qlib_expression: str | None = None


class FormulaEngine:
    """Evaluate AlphaJungle formulas on a Qlib-style market dataframe."""

    DEFAULT_FIELDS = ("open", "high", "low", "close", "volume", "vwap")
    EPS = 1e-12

    def __init__(self, fields: Iterable[str] | None = None, max_window: int = 252):
        self.fields = tuple(fields or self.DEFAULT_FIELDS)
        self.field_set = set(self.fields)
        self.max_window = max_window

    def load_market_data(
        self,
        instruments,
        start_time: str,
        end_time: str,
        freq: str = "day",
        fields: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Load raw OHLCV data from Qlib and normalize the index/columns."""

        from qlib.data import D

        selected = tuple(fields or self.fields)
        exprs = [f"${field}" for field in selected]
        if isinstance(instruments, str):
            instruments = D.instruments(instruments)
        df = D.features(instruments, exprs, start_time, end_time, freq=freq)
        df.columns = list(selected)
        return self.normalize_market_data(df)

    def normalize_market_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a dataframe indexed by (datetime, instrument)."""

        if not isinstance(df.index, pd.MultiIndex) or df.index.nlevels != 2:
            raise FormulaValidationError("market data must use a two-level MultiIndex")

        names = list(df.index.names)
        if names == ["instrument", "datetime"]:
            df = df.swaplevel()
        elif names != ["datetime", "instrument"]:
            # Qlib sometimes leaves index names unset in intermediate objects.
            first_level = df.index.get_level_values(0)
            if np.issubdtype(first_level.dtype, np.datetime64):
                df = df.copy()
                df.index = df.index.set_names(["datetime", "instrument"])
            else:
                df = df.swaplevel()
                df.index = df.index.set_names(["datetime", "instrument"])

        df = df.sort_index()
        rename = {col: str(col).strip("$").lower() for col in df.columns}
        df = df.rename(columns=rename)
        missing = self.field_set.difference(df.columns)
        if missing:
            raise FormulaValidationError(f"market data missing fields: {sorted(missing)}")
        return df

    def make_label(self, market: pd.DataFrame, horizon: int) -> pd.DataFrame:
        """Create a future close-to-close return label for a horizon."""

        horizon = self._as_int_window(horizon, name="horizon")
        close = market["close"]
        future = self._shift(close, -horizon, allow_future=True)
        label = (future / (close + self.EPS)) - 1.0
        return label.to_frame("LABEL0")

    def validate(self, formula: str) -> ast.Expression:
        """Parse and validate a formula without executing it."""

        formula = self._preprocess(formula)
        try:
            tree = ast.parse(formula, mode="eval")
        except SyntaxError as exc:
            raise FormulaValidationError(str(exc)) from exc
        self._validate_node(tree.body)
        return tree

    def evaluate(self, formula: str, market: pd.DataFrame) -> pd.Series:
        """Evaluate a formula on market data."""

        market = self.normalize_market_data(market)
        tree = self.validate(formula)
        result = self._eval_node(tree.body, market)
        if np.isscalar(result):
            raise FormulaValidationError("formula must depend on at least one market field")
        result = pd.Series(result, index=market.index, name=self.safe_name(formula))
        result = result.replace([np.inf, -np.inf], np.nan).astype("float64")
        if result.notna().sum() == 0:
            raise FormulaValidationError("formula produced only NaN/inf values")
        return result

    def safe_name(self, formula: str, prefix: str = "ALPHA") -> str:
        slug = re.sub(r"[^0-9A-Za-z]+", "_", formula).strip("_").upper()
        return f"{prefix}_{slug[:80]}" if slug else prefix

    def to_qlib_expression(self, formula: str) -> str:
        """Translate the supported subset to a Qlib expression string."""

        tree = self.validate(formula)
        return self._qlib_node(tree.body)

    def _preprocess(self, formula: str) -> str:
        formula = formula.strip()
        formula = formula.replace("^", "**")
        formula = re.sub(r"\bma\s*\(", "Ma(", formula, flags=re.IGNORECASE)
        return formula

    def _validate_node(self, node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            self._validate_node(node.body)
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                raise FormulaValidationError(f"unsupported binary operator: {type(node.op).__name__}")
            self._validate_node(node.left)
            self._validate_node(node.right)
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise FormulaValidationError(f"unsupported unary operator: {type(node.op).__name__}")
            self._validate_node(node.operand)
        elif isinstance(node, ast.Name):
            if node.id.lower() not in self.field_set:
                raise FormulaValidationError(f"unknown field: {node.id}")
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)):
                raise FormulaValidationError("only numeric constants are allowed")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise FormulaValidationError("only direct function calls are allowed")
            if node.keywords:
                raise FormulaValidationError("keyword arguments are not supported")
            op = node.func.id
            if op not in self._operators():
                raise FormulaValidationError(f"unsupported operator: {op}")
            for arg in node.args:
                self._validate_node(arg)
            self._check_arity(op, len(node.args))
        else:
            raise FormulaValidationError(f"unsupported syntax: {type(node).__name__}")

    def _eval_node(self, node: ast.AST, market: pd.DataFrame):
        if isinstance(node, ast.Name):
            return market[node.id.lower()]
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            value = self._eval_node(node.operand, market)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, market)
            right = self._eval_node(node.right, market)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / (right + self.EPS)
            if isinstance(node.op, ast.Pow):
                return np.power(left, right)
        if isinstance(node, ast.Call):
            op = node.func.id
            args = [self._eval_node(arg, market) for arg in node.args]
            return self._operators()[op](*args)
        raise FormulaValidationError(f"unsupported syntax: {type(node).__name__}")

    def _operators(self) -> dict[str, Callable]:
        return {
            "Abs": np.abs,
            "Sign": np.sign,
            "Sin": np.sin,
            "Cos": np.cos,
            "Tanh": np.tanh,
            "Log": lambda x: np.log(np.abs(x) + self.EPS),
            "Delay": lambda x, n: self._shift(x, self._as_int_window(n, "Delay")),
            "Diff": lambda x, n: x - self._shift(x, self._as_int_window(n, "Diff")),
            "Pct": lambda x, n: x / (self._shift(x, self._as_int_window(n, "Pct")) + self.EPS) - 1.0,
            "Ma": lambda x, n: self._rolling(x, n, "mean"),
            "Mean": lambda x, n: self._rolling(x, n, "mean"),
            "Med": lambda x, n: self._rolling(x, n, "median"),
            "Sum": lambda x, n: self._rolling(x, n, "sum"),
            "Std": lambda x, n: self._rolling(x, n, "std"),
            "Max": lambda x, n: self._rolling(x, n, "max"),
            "Min": lambda x, n: self._rolling(x, n, "min"),
            "Rank": lambda x, n: self._rolling_rank(x, n),
            "Skew": lambda x, n: self._rolling(x, n, "skew"),
            "Kurt": lambda x, n: self._rolling(x, n, "kurt"),
            "Vari": lambda x, n: self._rolling(x, n, "std") / (self._rolling(x, n, "mean") + self.EPS),
            "Zscore": lambda x, n: (x - self._rolling(x, n, "mean")) / (self._rolling(x, n, "std") + self.EPS),
            "Autocorr": lambda x, t, n: self._pair_rolling(x, self._shift(x, self._as_int_window(n, "Autocorr lag")), t, "corr"),
            "Greater": np.maximum,
            "Less": np.minimum,
            "Corr": lambda x, y, n: self._pair_rolling(x, y, n, "corr"),
            "Cov": lambda x, y, n: self._pair_rolling(x, y, n, "cov"),
        }

    def _check_arity(self, op: str, argc: int) -> None:
        arity = {
            "Abs": 1,
            "Sign": 1,
            "Sin": 1,
            "Cos": 1,
            "Tanh": 1,
            "Log": 1,
            "Delay": 2,
            "Diff": 2,
            "Pct": 2,
            "Ma": 2,
            "Mean": 2,
            "Med": 2,
            "Sum": 2,
            "Std": 2,
            "Max": 2,
            "Min": 2,
            "Rank": 2,
            "Skew": 2,
            "Kurt": 2,
            "Vari": 2,
            "Zscore": 2,
            "Autocorr": 3,
            "Greater": 2,
            "Less": 2,
            "Corr": 3,
            "Cov": 3,
        }[op]
        if argc != arity:
            raise FormulaValidationError(f"{op} expects {arity} args, got {argc}")

    def _as_int_window(self, value, name: str) -> int:
        if isinstance(value, pd.Series):
            raise FormulaValidationError(f"{name} window must be a constant")
        if not float(value).is_integer():
            raise FormulaValidationError(f"{name} window must be an integer")
        value = int(value)
        if value <= 0 or value > self.max_window:
            raise FormulaValidationError(f"{name} window out of range: {value}")
        return value

    def _shift(self, series: pd.Series, periods: int, allow_future: bool = False) -> pd.Series:
        if periods < 0 and not allow_future:
            raise FormulaValidationError("future references are not allowed in alpha formulas")
        return self._by_instrument(series, lambda part: part.shift(periods))

    def _rolling(self, series: pd.Series, window, method: str) -> pd.Series:
        window = self._as_int_window(window, method)

        def func(part: pd.Series) -> pd.Series:
            rolling = part.rolling(window, min_periods=1)
            return getattr(rolling, method)()

        return self._by_instrument(series, func)

    def _rolling_rank(self, series: pd.Series, window) -> pd.Series:
        window = self._as_int_window(window, "Rank")

        def rank_last(values: np.ndarray) -> float:
            values = values[~np.isnan(values)]
            if len(values) == 0:
                return np.nan
            return pd.Series(values).rank(pct=True).iloc[-1]

        return self._by_instrument(series, lambda part: part.rolling(window, min_periods=1).apply(rank_last, raw=True))

    def _pair_rolling(self, left: pd.Series, right: pd.Series, window, method: str) -> pd.Series:
        window = self._as_int_window(window, method)
        left, right = left.align(right, join="inner")
        pieces: list[pd.Series] = []
        for inst, left_part in left.groupby(level="instrument", sort=False):
            right_part = right.xs(inst, level="instrument", drop_level=False)
            left_part = self._drop_inst_level(left_part)
            right_part = self._drop_inst_level(right_part)
            if method == "corr":
                out = left_part.rolling(window, min_periods=2).corr(right_part)
            elif method == "cov":
                out = left_part.rolling(window, min_periods=2).cov(right_part)
            else:
                raise FormulaValidationError(f"unsupported pair rolling method: {method}")
            pieces.append(self._restore_inst_level(out, inst))
        return pd.concat(pieces).sort_index() if pieces else pd.Series(dtype="float64")

    def _by_instrument(self, series: pd.Series, func: Callable[[pd.Series], pd.Series]) -> pd.Series:
        pieces: list[pd.Series] = []
        for inst, part in series.groupby(level="instrument", sort=False):
            out = func(self._drop_inst_level(part))
            pieces.append(self._restore_inst_level(out, inst))
        return pd.concat(pieces).sort_index() if pieces else pd.Series(dtype="float64")

    @staticmethod
    def _drop_inst_level(series: pd.Series) -> pd.Series:
        series = series.droplevel("instrument").sort_index()
        series.index.name = "datetime"
        return series

    @staticmethod
    def _restore_inst_level(series: pd.Series, instrument) -> pd.Series:
        series = pd.Series(series)
        series.index = pd.MultiIndex.from_arrays(
            [series.index, [instrument] * len(series)],
            names=["datetime", "instrument"],
        )
        return series

    def _qlib_node(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return f"${node.id.lower()}"
        if isinstance(node, ast.Constant):
            return str(node.value)
        if isinstance(node, ast.UnaryOp):
            value = self._qlib_node(node.operand)
            return value if isinstance(node.op, ast.UAdd) else f"(-{value})"
        if isinstance(node, ast.BinOp):
            left = self._qlib_node(node.left)
            right = self._qlib_node(node.right)
            op = {
                ast.Add: "+",
                ast.Sub: "-",
                ast.Mult: "*",
                ast.Div: "/",
                ast.Pow: "**",
            }[type(node.op)]
            return f"({left}{op}{right})"
        if isinstance(node, ast.Call):
            op = node.func.id
            args = [self._qlib_node(arg) for arg in node.args]
            if op in {"Ma", "Mean"}:
                return f"Mean({args[0]},{args[1]})"
            if op == "Delay":
                return f"Ref({args[0]},{args[1]})"
            if op == "Diff":
                return f"({args[0]}-Ref({args[0]},{args[1]}))"
            if op == "Pct":
                return f"({args[0]}/(Ref({args[0]},{args[1]})+{self.EPS})-1)"
            if op == "Zscore":
                return f"(({args[0]}-Mean({args[0]},{args[1]}))/(Std({args[0]},{args[1]})+{self.EPS}))"
            if op == "Vari":
                return f"(Std({args[0]},{args[1]})/(Mean({args[0]},{args[1]})+{self.EPS}))"
            unsupported = {"Sin", "Cos", "Tanh", "Autocorr"}
            if op in unsupported:
                raise FormulaValidationError(f"{op} is executable by FormulaEngine but not translatable to Qlib DSL")
            mapped = {"Med": "Med", "Abs": "Abs"}.get(op, op)
            return f"{mapped}({','.join(args)})"
        raise FormulaValidationError(f"unsupported syntax: {type(node).__name__}")
