"""Frequent Subtree Avoidance for generated alpha formulas."""

from __future__ import annotations

import ast
from collections import Counter

from .formula import FormulaEngine, FormulaValidationError
from .zoo import AlphaZoo


class FrequentSubtreeAvoider:
    """Mine frequent abstract formula fragments and avoid reusing them."""

    def __init__(self, engine: FormulaEngine | None = None, top_k: int = 3, min_support: float = 0.1):
        self.engine = engine or FormulaEngine()
        self.top_k = top_k
        self.min_support = min_support
        self.forbidden: set[str] = set()

    def update(self, zoo: AlphaZoo) -> set[str]:
        support_counter: Counter[str] = Counter()
        for record in zoo:
            support_counter.update(set(self.extract(record.formula)))
        if len(zoo) == 0:
            self.forbidden = set()
            return self.forbidden
        ranked = [
            item
            for item, count in support_counter.most_common()
            if count / max(len(zoo), 1) >= self.min_support and self._is_nontrivial(item)
        ]
        self.forbidden = set(ranked[: self.top_k])
        return self.forbidden

    def extract(self, formula: str) -> list[str]:
        try:
            tree = self.engine.validate(formula)
        except FormulaValidationError:
            return []
        genes = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and self._leaves_are_fields(node):
                genes.append(self._abstract(node))
        return genes

    def violates(self, formula: str) -> bool:
        if not self.forbidden:
            return False
        return bool(set(self.extract(formula)).intersection(self.forbidden))

    def prompt_fragment(self) -> str:
        if not self.forbidden:
            return ""
        patterns = ", ".join(sorted(self.forbidden))
        return f"Avoid using these frequent formula structures: [{patterns}]."

    def _leaves_are_fields(self, node: ast.AST) -> bool:
        for leaf in ast.walk(node):
            if isinstance(leaf, ast.Name) and leaf.id.lower() not in self.engine.field_set:
                return False
        return True

    def _abstract(self, node: ast.AST) -> str:
        if isinstance(node, ast.Call):
            args = ",".join(self._abstract(arg) for arg in node.args)
            return f"{node.func.id}({args})"
        if isinstance(node, ast.Name):
            return node.id.lower()
        if isinstance(node, ast.Constant):
            return "t" if isinstance(node.value, (int, float)) else "const"
        if isinstance(node, ast.BinOp):
            op = {
                ast.Add: "+",
                ast.Sub: "-",
                ast.Mult: "*",
                ast.Div: "/",
                ast.Pow: "^",
            }.get(type(node.op), "?")
            return f"({self._abstract(node.left)}{op}{self._abstract(node.right)})"
        if isinstance(node, ast.UnaryOp):
            prefix = "-" if isinstance(node.op, ast.USub) else "+"
            return f"{prefix}{self._abstract(node.operand)}"
        return "?"

    @staticmethod
    def _is_nontrivial(pattern: str) -> bool:
        return "(" in pattern and pattern.count(",") >= 1
