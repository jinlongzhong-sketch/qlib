"""Alpha repository used by the AlphaJungle reproduction."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class AlphaRecord:
    formula: str
    name: str
    score: float
    metrics: dict[str, float]
    dimension_scores: dict[str, float]
    qlib_expression: str | None = None
    portrait: dict[str, Any] = field(default_factory=dict)
    refinement_history: list[dict[str, Any]] = field(default_factory=list)


class AlphaZoo:
    """In-memory alpha repository with optional JSONL persistence."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.records: list[AlphaRecord] = []
        self.values: dict[str, pd.Series] = {}
        if self.path and self.path.exists():
            self.load()

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    def formulas(self) -> set[str]:
        return {record.formula for record in self.records}

    def add(self, record: AlphaRecord, values: pd.Series | None = None) -> bool:
        if record.formula in self.formulas():
            return False
        self.records.append(record)
        if values is not None:
            self.values[record.formula] = values.copy()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        return True

    def top(self, k: int, metric: str = "rank_ir") -> list[AlphaRecord]:
        return sorted(self.records, key=lambda rec: rec.metrics.get(metric, rec.score), reverse=True)[:k]

    def sample_examples(self, k: int = 1, metric: str = "rank_ic") -> list[AlphaRecord]:
        return self.top(k, metric=metric)

    def load(self) -> None:
        if not self.path:
            return
        self.records.clear()
        with self.path.open("r", encoding="utf-8") as fp:
            for line in fp:
                if line.strip():
                    self.records.append(AlphaRecord(**json.loads(line)))

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for record in self.records:
            row = {
                "name": record.name,
                "formula": record.formula,
                "score": record.score,
                "qlib_expression": record.qlib_expression,
            }
            row.update(record.metrics)
            row.update({f"score_{k}": v for k, v in record.dimension_scores.items()})
            rows.append(row)
        return pd.DataFrame(rows)
