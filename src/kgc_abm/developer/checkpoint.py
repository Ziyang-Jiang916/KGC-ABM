from __future__ import annotations

from pathlib import Path
from typing import Any, Type

from kgc_abm.utils import dump_json, ensure_dir, load_json


class CheckpointManager:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = ensure_dir(output_dir)
        self.checkpoint_dir = ensure_dir(self.output_dir / "checkpoints")

    def save(self, simulation: Any, suffix: str | None = None) -> str:
        name = suffix or f"round_{simulation.world.current_round:04d}"
        path = self.checkpoint_dir / f"checkpoint_{name}.json"
        dump_json(path, simulation.to_dict())
        return str(path)

    def load(self, path: str | Path, simulation_cls: Type[Any]) -> Any:
        payload = load_json(path)
        if payload is None:
            raise FileNotFoundError(path)
        return simulation_cls.from_dict(payload)
