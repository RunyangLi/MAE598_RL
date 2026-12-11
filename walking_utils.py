"""Shared official EvoGym environments, robot loading and device selection."""
from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import evogym.envs  # noqa: F401 -- registers the official environments
from evogym import WorldObject

ROOT = Path(__file__).resolve().parent
DEFAULT_TASKS = ("Walker-v0", "BridgeWalker-v0")
# Only include environments registered by this installed official EvoGym package.
# Keep the original default suite separate from the explicit --env choices.
TASKS = tuple(sorted(
    name for name, spec in gym.envs.registry.items()
    if isinstance(spec.entry_point, str) and spec.entry_point.startswith("evogym.envs.")
))
DEFAULT_ROBOT = ROOT / "assets" / "speed_bot.json"


def resolve_device(requested: str = "auto") -> str:
    """Prefer physical CUDA 1, honoring an existing CUDA_VISIBLE_DEVICES mask."""
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if requested == "auto":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if not count:
            device = "cpu"
        elif visible is not None:
            entries = [part.strip() for part in visible.split(",")]
            index = entries.index("1") if "1" in entries else 0
            device = f"cuda:{index}" if index < count else "cuda:0"
        else:
            device = "cuda:1" if count > 1 else "cuda:0"
    else:
        device = str(torch.device(requested))
    if device.startswith("cuda"):
        index = torch.device(device).index
        index = 0 if index is None else index
        if index >= count:
            raise ValueError(f"Requested {device}, but only {count} CUDA devices are visible")
        # Exercise the device now so unavailable CUDA does not fail halfway into a run.
        torch.empty(1, device=device)
        print(f"Device: {device} ({torch.cuda.get_device_name(index)}); CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}", flush=True)
    elif device == "cpu":
        print("Device: cpu", flush=True)
    else:
        raise ValueError("Use auto, cpu, or cuda:N")
    return device


def load_robot(path: Path = DEFAULT_ROBOT) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path).expanduser().resolve()
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            body = data["body"].copy()
            connections = data["connections"].copy()
    else:
        robot = WorldObject.from_json(str(path))
        body, connections = robot.get_structure(), robot.get_connections()
    if body.ndim != 2 or not np.any((body == 3) | (body == 4)):
        raise ValueError(f"Robot must be a 2D grid with at least one actuator: {path}")
    return body, connections


def make_env(task: str, body: np.ndarray, connections: np.ndarray,
             render_mode: str | None = None, rescale_actions: bool = False) -> gym.Env:
    if task not in TASKS:
        raise ValueError(f"Supported tasks: {TASKS}; got {task}")
    env = gym.make(task, body=body.copy(), connections=connections.copy(), render_mode=render_mode)
    if rescale_actions:
        env = gym.wrappers.RescaleAction(env, min_action=-1.0, max_action=1.0)
    return env


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def find_run(task: str, root: Path = ROOT / "runs") -> Path:
    task_root = Path(root) / task
    pointer = task_root / "latest.json"
    if pointer.is_file():
        run = task_root / json.loads(pointer.read_text(encoding="utf-8"))["run_name"]
        if (run / "best_model.zip").is_file():
            return run
    candidates = sorted(task_root.glob("*/best_model.zip"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No trained {task} model in {task_root}; run train.py first")
    return candidates[-1].parent


def package_versions() -> dict[str, str]:
    return {name: importlib.metadata.version(name) for name in
            ("evogym", "gymnasium", "numpy", "torch", "stable-baselines3", "imageio")}
