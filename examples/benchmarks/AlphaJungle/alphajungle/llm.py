"""LLM adapters for AlphaJungle reproduction.

The default generator is deterministic and offline-friendly so the pipeline
can be tested without API keys.  OpenAI support is optional and selected only
when explicitly configured.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .formula import FormulaEngine, FormulaValidationError
from .fsa import FrequentSubtreeAvoider
from .zoo import AlphaRecord, AlphaZoo


@dataclass
class GenerationResult:
    formula: str
    portrait: dict[str, Any]
    suggestion: str
    raw_response: str


class AlphaGenerator(Protocol):
    def generate_seed(self, zoo: AlphaZoo | None = None) -> GenerationResult:
        ...

    def refine(
        self,
        formula: str,
        weak_dimension: str,
        zoo: AlphaZoo,
        context: list[dict[str, Any]],
        fsa: FrequentSubtreeAvoider | None = None,
    ) -> GenerationResult:
        ...


class PromptLogger:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None

    def log(self, kind: str, prompt: str, response: str) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"time": time.time(), "kind": kind, "prompt": prompt, "response": response}
        with self.path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


class HeuristicAlphaGenerator:
    """Local generator used for smoke tests and low-cost reproduction runs."""

    STRONG_SEED_FORMULAS = [
        "-Corr(close, volume, 20)",
        "-Ma(Corr(close, volume, 20), 10)",
        "-Corr(Pct(close, 10), Pct(volume, 10), 30)",
        "-Zscore(Ma(volume, 20) / Ma(volume, 60) - 1, 60)",
        "-Zscore(Cov(close, volume, 30), 60)",
        "-Zscore(Ma(Abs(Pct(close, 5)) * Pct(volume, 5), 10), 30)",
        "-Zscore(Vari(volume, 20), 60)",
    ]
    WINDOWS = (3, 5, 10, 15, 20, 25, 30, 40, 50, 60, 90, 120)
    PRICE_FIELDS = ("close", "vwap", "open", "high", "low")

    BASE_FORMULAS = [
        *STRONG_SEED_FORMULAS,
        "Zscore(Ma(close - vwap, 20), 30)",
        "Std(Pct(vwap, 20), 25) * Sum(volume, 40) / volume",
        "Corr(close, volume, 50) * Zscore(Ma(close - vwap, 30), 40)",
        "Diff(Ma(volume, 20), 3) / Ma(volume, 60)",
        "Corr(Pct(close, 10), Pct(volume, 10), 10) * Skew(volume, 20)",
        "Ma(Corr(volume, close, 20) * Skew(high - low, 20), 10)",
        "Pct(close, 20) * Ma(volume, 30) / volume",
        "Ma(Pct(close, 10) * Pct(volume, 10) / Std(Pct(close, 10), 15), 20)",
    ]

    def __init__(self, seed: int = 42, engine: FormulaEngine | None = None, prompt_log: str | Path | None = None):
        self.random = random.Random(seed)
        self.engine = engine or FormulaEngine()
        self.logger = PromptLogger(prompt_log)

    def generate_seed(self, zoo: AlphaZoo | None = None) -> GenerationResult:
        return self._pick_formula("seed", "Generate an initial interpretable alpha.", None)

    def refine(
        self,
        formula: str,
        weak_dimension: str,
        zoo: AlphaZoo,
        context: list[dict[str, Any]],
        fsa: FrequentSubtreeAvoider | None = None,
    ) -> GenerationResult:
        prompt = self._prompt(formula, weak_dimension, zoo, context, fsa)
        candidates = self._candidates_for_dimension(formula, weak_dimension)
        self.random.shuffle(candidates)
        for candidate in candidates:
            try:
                self.engine.validate(candidate)
            except FormulaValidationError:
                continue
            if fsa is not None and fsa.violates(candidate):
                continue
            return self._result(candidate, weak_dimension, prompt, candidate)
        return self._pick_formula(weak_dimension, prompt, fsa)

    def _pick_formula(self, kind: str, prompt: str, fsa: FrequentSubtreeAvoider | None) -> GenerationResult:
        candidates = list(self.BASE_FORMULAS)
        self.random.shuffle(candidates)
        for formula in candidates:
            if fsa is None or not fsa.violates(formula):
                return self._result(formula, kind, prompt, formula)
        return self._result(candidates[0], kind, prompt, candidates[0])

    def _result(self, formula: str, suggestion: str, prompt: str, raw_response: str) -> GenerationResult:
        portrait = {
            "name": self.engine.safe_name(formula, prefix="alpha").lower(),
            "description": f"Formula refined for {suggestion}; it combines price, volume, and smoothing operators.",
            "formula": formula,
        }
        self.logger.log("heuristic", prompt, raw_response)
        return GenerationResult(formula=formula, portrait=portrait, suggestion=suggestion, raw_response=raw_response)

    def generate_candidates(
        self,
        count: int,
        fsa: FrequentSubtreeAvoider | None = None,
        include_base: bool = True,
        max_attempts: int | None = None,
    ) -> list[str]:
        """Generate a validated, de-duplicated candidate pool for offline screening."""

        max_attempts = max_attempts or max(count * 40, 1000)
        candidates: list[str] = []
        seen: set[str] = set()
        base_pool = list(self.BASE_FORMULAS)

        def add(formula: str) -> bool:
            formula = self._normalize_formula(formula)
            if formula in seen or len(formula) > 320:
                return False
            try:
                self.engine.validate(formula)
            except FormulaValidationError:
                return False
            if fsa is not None and fsa.violates(formula):
                return False
            seen.add(formula)
            candidates.append(formula)
            return True

        if include_base:
            for formula in base_pool:
                add(formula)
                add(self._flip_sign(formula))

        attempts = 0
        while len(candidates) < count and attempts < max_attempts:
            attempts += 1
            operation = self.random.choice(
                ["template", "parameter", "sign", "subtree", "wrap", "crossover"]
            )
            if operation == "template":
                formula = self._random_template()
            elif operation == "parameter":
                formula = self._perturb_parameters(self.random.choice(base_pool + candidates))
            elif operation == "sign":
                formula = self._flip_sign(self.random.choice(base_pool + candidates))
            elif operation == "subtree":
                formula = self._replace_subtree(self.random.choice(base_pool + candidates))
            elif operation == "wrap":
                formula = self._wrap_formula(self.random.choice(base_pool + candidates))
            else:
                left = self.random.choice(base_pool + candidates)
                right = self.random.choice(base_pool + candidates)
                formula = self._crossover(left, right)

            if add(formula):
                base_pool.append(formula)

        return candidates[:count]

    def _prompt(
        self,
        formula: str,
        weak_dimension: str,
        zoo: AlphaZoo,
        context: list[dict[str, Any]],
        fsa: FrequentSubtreeAvoider | None,
    ) -> str:
        examples = [record.formula for record in zoo.sample_examples(k=1)]
        fsa_text = fsa.prompt_fragment() if fsa else ""
        return (
            f"Refine formula `{formula}` for {weak_dimension}. "
            f"Examples: {examples}. Context length: {len(context)}. {fsa_text}"
        ).strip()

    def _candidates_for_dimension(self, formula: str, weak_dimension: str) -> list[str]:
        if weak_dimension == "turnover":
            return [
                f"Ma({formula}, 10)",
                f"Zscore(Ma({formula}, 20), 30)",
                "Zscore(Ma(close - vwap, 30), 40)",
            ]
        if weak_dimension == "diversity":
            return [
                "Corr(Pct(high, 10), Pct(volume, 20), 20) * Std(low - vwap, 30)",
                "Autocorr(volume, 30, 5) * Zscore(Pct(vwap, 20), 20)",
                "Ma(Skew(high - low, 20) * Corr(volume, close, 20), 10)",
            ]
        if weak_dimension == "stability":
            return [
                f"Zscore(Ma({formula}, 15), 30)",
                "Ma(Pct(close, 20) * Pct(volume, 20), 15) + Skew(close - vwap, 30)",
                "Std(close - vwap, 25) / Std(vwap, 40)",
            ]
        if weak_dimension == "overfitting_risk":
            return [
                "Zscore(Ma(close - vwap, 20), 30)",
                "Pct(close, 20) * Ma(volume, 30) / volume",
                "Diff(Ma(volume, 20), 3) / Ma(volume, 60)",
            ]
        return [
            "Corr(close, volume, 50) * Zscore(Ma(close - vwap, 30), 40)",
            "Std(Pct(vwap, 20), 25) * Sum(volume, 40) / volume",
            "Ma(Pct(close, 10) * Pct(volume, 10) / Std(Pct(close, 10), 15), 20)",
        ]

    def _normalize_formula(self, formula: str) -> str:
        return re.sub(r"\s+", " ", formula).strip()

    def _window(self, minimum: int = 3) -> int:
        options = [window for window in self.WINDOWS if window >= minimum]
        return self.random.choice(options)

    def _price_field(self) -> str:
        return self.random.choice(self.PRICE_FIELDS)

    def _flip_sign(self, formula: str) -> str:
        formula = formula.strip()
        if formula.startswith("-"):
            return formula[1:].strip()
        return f"-({formula})"

    def _perturb_parameters(self, formula: str) -> str:
        def replace(match: re.Match[str]) -> str:
            value = int(match.group(0))
            if value not in self.WINDOWS and value not in (4, 6, 8, 12, 18, 24, 36, 48):
                return match.group(0)
            return str(self._window())

        return re.sub(r"\b\d+\b", replace, formula)

    def _replace_subtree(self, formula: str) -> str:
        replacements = [
            (r"\bclose\b", self._price_field()),
            (r"\bvwap\b", self._price_field()),
            (r"\bvolume\b", f"Ma(volume, {self._window()})"),
            (r"\bPct\(([^,]+),\s*\d+\)", rf"Diff(\1, {self._window()})"),
            (r"\bCorr\(([^,]+),\s*([^,]+),\s*\d+\)", rf"Cov(\1, \2, {self._window()})"),
            (r"\bZscore\((.+),\s*\d+\)$", rf"Rank(\1, {self._window()})"),
        ]
        pattern, replacement = self.random.choice(replacements)
        mutated = re.sub(pattern, replacement, formula, count=1)
        if mutated == formula:
            return self._wrap_formula(formula)
        return mutated

    def _wrap_formula(self, formula: str) -> str:
        window = self._window()
        wrapper = self.random.choice(["Ma", "Zscore", "Rank", "Tanh"])
        if wrapper == "Tanh":
            return f"Tanh({formula})"
        return f"{wrapper}({formula}, {window})"

    def _crossover(self, left: str, right: str) -> str:
        window = self._window()
        other_window = self._window()
        template = self.random.choice(
            [
                "Zscore(({left}) + ({right}), {window})",
                "Zscore(({left}) - ({right}), {window})",
                "Ma({left}, {window}) + Ma({right}, {other_window})",
                "Ma({left}, {window}) - Ma({right}, {other_window})",
                "({left}) * ({right})",
                "Zscore(({left}) / (Abs({right}) + 1), {window})",
                "Corr({left}, {right}, {window})",
                "Cov({left}, {right}, {window})",
                "Greater({left}, {right})",
                "Less({left}, {right})",
            ]
        )
        return template.format(left=left, right=right, window=window, other_window=other_window)

    def _random_template(self) -> str:
        price = self._price_field()
        other_price = self._price_field()
        short = self.random.choice((3, 5, 10, 15))
        medium = self.random.choice((15, 20, 25, 30, 40))
        long = self.random.choice((50, 60, 90, 120))
        smooth = self.random.choice((5, 10, 15, 20, 30))
        norm = self.random.choice((20, 30, 40, 60, 90))
        return self.random.choice(
            [
                f"-Corr({price}, volume, {medium})",
                f"-Ma(Corr({price}, volume, {medium}), {smooth})",
                f"-Corr(Pct({price}, {short}), Pct(volume, {short}), {medium})",
                f"-Zscore(Ma(volume, {medium}) / Ma(volume, {long}) - 1, {norm})",
                f"-Zscore(Cov({price}, volume, {medium}), {norm})",
                f"-Zscore(Ma(Abs(Pct({price}, {short})) * Pct(volume, {short}), {smooth}), {norm})",
                f"-Zscore(Vari(volume, {medium}), {norm})",
                f"Zscore(Corr({price}, volume, {medium}) - Corr({other_price}, volume, {long}), {norm})",
                f"Zscore(Ma({price}, {short}) / Ma({price}, {medium}) - 1, {norm})",
                f"-Zscore(Std(Pct({price}, {short}), {medium}), {norm})",
                f"Zscore((close - Min(low, {medium})) / (Max(high, {medium}) - Min(low, {medium})), {norm})",
                f"-Zscore((Max(high, {medium}) - close) / close, {norm})",
                f"Rank(Corr(Pct({price}, {short}), Pct(volume, {short}), {medium}), {norm})",
                f"Zscore(Autocorr(Pct({price}, {short}), {medium}, {short}), {norm})",
                f"-Zscore(Autocorr(Pct(volume, {short}), {medium}, {short}), {norm})",
            ]
        )


class OpenAIAlphaGenerator(HeuristicAlphaGenerator):
    """OpenAI-backed generator with heuristic fallback on invalid responses."""

    def __init__(
        self,
        model: str = "gpt-4.1",
        seed: int = 42,
        engine: FormulaEngine | None = None,
        prompt_log: str | Path | None = None,
    ):
        super().__init__(seed=seed, engine=engine, prompt_log=prompt_log)
        self.model = model
        self._client = None

    @property
    def client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("openai package is required for OpenAIAlphaGenerator") from exc
            self._client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        return self._client

    def refine(
        self,
        formula: str,
        weak_dimension: str,
        zoo: AlphaZoo,
        context: list[dict[str, Any]],
        fsa: FrequentSubtreeAvoider | None = None,
    ) -> GenerationResult:
        prompt = self._prompt(formula, weak_dimension, zoo, context, fsa)
        prompt += (
            "\nReturn JSON with keys name, description, formula. "
            "Use only these fields: open, high, low, close, volume, vwap. "
            "Use only supported operators: Abs, Sign, Log, Delay, Diff, Pct, Ma, Med, Sum, Std, Max, Min, "
            "Rank, Skew, Kurt, Vari, Zscore, Autocorr, Greater, Less, Corr, Cov."
        )
        response = self.client.responses.create(
            model=self.model,
            input=prompt,
            temperature=1.0,
        )
        text = response.output_text
        self.logger.log("openai_refine", prompt, text)
        try:
            payload = json.loads(text)
            candidate = payload["formula"]
            self.engine.validate(candidate)
            if fsa is not None and fsa.violates(candidate):
                raise FormulaValidationError("candidate violates FSA constraints")
            return GenerationResult(candidate, payload, weak_dimension, text)
        except Exception:
            return super().refine(formula, weak_dimension, zoo, context, fsa)
