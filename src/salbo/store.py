"""Atomic JSONL persistence for checkpointing, warm-starting, and stateless CLI loops."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .space import Config


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class JsonlStore:
    """Append-only JSONL log storing evaluated (config, context, outcome) records."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)

    def append(
        self,
        config: Config,
        outcome: Any,
        *,
        context: dict[str, Any] | None = None,
        feasible: bool = True,
        reason: str = "",
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "config": config,
            "context": context,
            "feasible": bool(feasible),
            "score": None if not feasible else outcome,
            "reason": reason,
        }
        line = json.dumps(record, default=_json_default) + "\n"
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()

    def load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        records: list[dict[str, Any]] = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    records.append(json.loads(raw))
                except json.JSONDecodeError:
                    # Tolerate a truncated trailing line after an interrupted crash.
                    continue
        return records
