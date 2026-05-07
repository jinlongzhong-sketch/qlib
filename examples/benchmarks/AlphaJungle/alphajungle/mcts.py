"""MCTS search loop for AlphaJungle reproduction."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .evaluator import AlphaEvaluation, AlphaEvaluator
from .fsa import FrequentSubtreeAvoider
from .llm import AlphaGenerator
from .zoo import AlphaRecord, AlphaZoo


@dataclass
class SearchConfig:
    exploration_weight: float = 1.0
    initial_budget: int = 3
    budget_increment: int = 1
    max_generations: int = 300
    seed: int = 42


@dataclass
class AlphaNode:
    formula: str
    evaluation: AlphaEvaluation
    parent: "AlphaNode | None" = None
    children: list["AlphaNode"] = field(default_factory=list)
    visits: int = 1
    q_value: float = 0.0
    refinement_history: list[dict[str, Any]] = field(default_factory=list)

    def path(self) -> list["AlphaNode"]:
        cur: AlphaNode | None = self
        nodes = []
        while cur is not None:
            nodes.append(cur)
            cur = cur.parent
        return list(reversed(nodes))


class MCTSSearch:
    """LLM-guided MCTS over alpha formulas."""

    def __init__(
        self,
        evaluator: AlphaEvaluator,
        generator: AlphaGenerator,
        fsa: FrequentSubtreeAvoider | None = None,
        config: SearchConfig | None = None,
    ):
        self.evaluator = evaluator
        self.generator = generator
        self.fsa = fsa
        self.config = config or SearchConfig()
        self.random = np.random.default_rng(self.config.seed)
        self.nodes: list[AlphaNode] = []

    def run(
        self,
        market: pd.DataFrame,
        label: pd.Series | pd.DataFrame,
        zoo: AlphaZoo,
        seed_formula: str | None = None,
    ) -> list[AlphaEvaluation]:
        """Run one AlphaJungle search and return all evaluations."""

        if seed_formula is None:
            seed_result = self.generator.generate_seed(zoo)
            seed_formula = seed_result.formula
        seed_eval = self.evaluator.evaluate(seed_formula, market, label, zoo)
        root = AlphaNode(formula=seed_formula, evaluation=seed_eval, q_value=seed_eval.score)
        self.nodes = [root]
        evaluations = [seed_eval]
        self._maybe_add_to_zoo(zoo, seed_eval, portrait={})

        budget = self.config.initial_budget
        best_score = seed_eval.score
        generated = 0
        while generated < min(budget, self.config.max_generations):
            selected = self._select_node(root)
            weak_dimension = self._sample_weak_dimension(selected.evaluation.dimension_scores)
            result = self.generator.refine(
                selected.formula,
                weak_dimension,
                zoo,
                self._context(selected),
                self.fsa,
            )
            try:
                evaluation = self.evaluator.evaluate(result.formula, market, label, zoo)
            except Exception as exc:
                selected.refinement_history.append(
                    {"dimension": weak_dimension, "formula": result.formula, "error": str(exc)}
                )
                generated += 1
                continue

            history = selected.refinement_history + [
                {
                    "dimension": weak_dimension,
                    "from": selected.formula,
                    "to": result.formula,
                    "score": evaluation.score,
                    "metrics": evaluation.metrics,
                }
            ]
            child = AlphaNode(
                formula=result.formula,
                evaluation=evaluation,
                parent=selected,
                q_value=evaluation.score,
                refinement_history=history,
            )
            selected.children.append(child)
            self.nodes.append(child)
            self._backpropagate(child)
            self._maybe_add_to_zoo(zoo, evaluation, result.portrait, history)
            evaluations.append(evaluation)
            if evaluation.score > best_score:
                best_score = evaluation.score
                budget = min(self.config.max_generations, budget + self.config.budget_increment)
            generated += 1
        return evaluations

    def _select_node(self, root: AlphaNode) -> AlphaNode:
        total_visits = max(1, sum(node.visits for node in self.nodes))

        def uct(node: AlphaNode) -> float:
            exploration = self.config.exploration_weight * math.sqrt(math.log(total_visits + 1) / (node.visits + 1))
            virtual_expansion = 1.0 / (1.0 + len(node.children))
            return node.q_value + exploration + 0.05 * virtual_expansion

        return max(self.nodes or [root], key=uct)

    def _backpropagate(self, node: AlphaNode) -> None:
        reward = node.evaluation.score
        for ancestor in node.path():
            ancestor.visits += 1
            ancestor.q_value = max(ancestor.q_value, reward)

    def _sample_weak_dimension(self, scores: dict[str, float]) -> str:
        keys = list(scores.keys())
        raw = np.array([1.0 - scores[key] for key in keys], dtype="float64")
        if raw.sum() <= 0:
            return str(self.random.choice(keys))
        probs = np.exp(raw) / np.exp(raw).sum()
        return str(self.random.choice(keys, p=probs))

    def _maybe_add_to_zoo(
        self,
        zoo: AlphaZoo,
        evaluation: AlphaEvaluation,
        portrait: dict[str, Any],
        history: list[dict[str, Any]] | None = None,
    ) -> None:
        if not evaluation.is_effective:
            return
        record = AlphaRecord(
            formula=evaluation.formula,
            name=evaluation.name,
            score=evaluation.score,
            metrics=evaluation.metrics,
            dimension_scores=evaluation.dimension_scores,
            qlib_expression=evaluation.qlib_expression,
            portrait=portrait,
            refinement_history=history or [],
        )
        if zoo.add(record, evaluation.values) and self.fsa is not None:
            self.fsa.update(zoo)

    def _context(self, node: AlphaNode) -> list[dict[str, Any]]:
        parent = node.parent.formula if node.parent is not None else None
        siblings = [child.formula for child in node.parent.children] if node.parent is not None else []
        children = [child.formula for child in node.children]
        return [
            {
                "formula": node.formula,
                "score": node.evaluation.score,
                "metrics": node.evaluation.metrics,
                "parent": parent,
                "siblings": siblings,
                "children": children,
                "history": node.refinement_history[-5:],
            }
        ]
