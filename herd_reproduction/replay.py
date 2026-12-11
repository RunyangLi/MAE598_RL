#!/usr/bin/env python3
"""Replay a HERD/Algorithm-4 ObstacleTraverser checkpoint with frozen statistics."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

if not sys.flags.no_user_site:
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.execv(sys.executable, [sys.executable, "-s", *sys.argv])

BASE = Path(__file__).resolve().parent
EVOGYM_ROOT = BASE.parent
sys.path.insert(0, str(EVOGYM_ROOT))

import numpy as np
import torch

from walking_utils import resolve_device
from herd.design import valid_body
from herd.envs import MorphologyEnv
from herd.experiment import load_checkpoint, write_json
from herd.policy import stack_observations, to_torch

# Use an explicit module name: this file is also named replay.py.
_render_spec = importlib.util.spec_from_file_location("_walking_render_helpers", EVOGYM_ROOT / "replay.py")
_render_helpers = importlib.util.module_from_spec(_render_spec)
assert _render_spec.loader is not None
_render_spec.loader.exec_module(_render_helpers)
rendering_display = _render_helpers.rendering_display


class StreamingGif:
    """Write each paletted frame immediately, retaining no episode frame list.

    Pillow's incremental GIF encoder accepts duration in milliseconds. A local
    palette on later frames avoids color corruption when quantization changes.
    The global NETSCAPE loop extension is written with loop=0 (infinite).
    """

    def __init__(self, path: Path, duration_ms: float):
        self.path = path
        self.duration_ms = max(10, int(duration_ms / 10) * 10)
        self.count = 0

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("wb")
        return self

    def append_data(self, frame: np.ndarray) -> None:
        from PIL import GifImagePlugin, Image

        image = Image.fromarray(frame).quantize(colors=256)
        if self.count == 0:
            header, _ = GifImagePlugin.getheader(image, info={"loop": 0, "duration": self.duration_ms})
            for block in header:
                self.handle.write(block)
        for block in GifImagePlugin.getdata(
            image, duration=self.duration_ms, disposal=2,
            include_color_table=self.count > 0,
        ):
            self.handle.write(block)
        self.count += 1

    def __exit__(self, *_):
        try:
            if self.count:
                self.handle.write(b";")
        finally:
            self.handle.close()


def normalizer_fingerprint(normalizer) -> str:
    digest = hashlib.sha256()
    state = normalizer.state()
    for name in ("cells", "global_obs", "returns"):
        for key in ("mean", "var", "count"):
            digest.update(f"{name}.{key}".encode())
            digest.update(np.asarray(state[name][key], dtype=np.float64).tobytes())
    digest.update(np.asarray(state["gamma"], dtype=np.float64).tobytes())
    return digest.hexdigest()


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", choices=("best", "final"), default="best")
    parser.add_argument("--device", default="auto", help="auto prefers CUDA 1; also cpu or cuda:N")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, help="Default: checkpoint training seed + 100000, as in validation")
    parser.add_argument("--gif", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=400)
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument("--fps", type=float, default=50., help="Simulation steps per second in exported media")
    parser.add_argument("--max-steps", type=int, help="Optional shorter evaluation; default is official task limit (1000)")
    parser.add_argument("--output", type=Path, help="Default: RUN_DIR/replay.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.frame_skip < 1 or args.width < 1 or args.height < 1:
        parser.error("episodes, frame-skip, width and height must be positive")
    if not math.isfinite(args.fps) or args.fps <= 0 or (args.render and args.fps <= 1):
        parser.error("fps must be positive and finite (greater than 1 for interactive rendering)")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    exporting = bool(args.gif or args.video)
    if args.render and exporting:
        parser.error("--render is mutually exclusive with --gif/--video")
    if args.video and (args.width % 2 or args.height % 2):
        parser.error("MP4 width and height must be even")
    if args.gif and args.video and args.gif.resolve() == args.video.resolve():
        parser.error("GIF and video output paths must differ")

    run_dir = args.run_dir.expanduser().resolve()
    checkpoint_path = run_dir / f"{args.checkpoint}_model.pt"
    if not checkpoint_path.is_file():
        parser.error(f"checkpoint does not exist: {checkpoint_path}")
    device = resolve_device(args.device)
    torch.set_num_threads(1)
    state, model, normalizer, design = load_checkpoint(checkpoint_path, device)
    config = state["config"]
    task = config.get("task")
    if task != "ObstacleTraverser-v0":
        parser.error(f"this replay supports ObstacleTraverser-v0; checkpoint task is {task!r}")
    if not valid_body(design.body):
        parser.error(
            "checkpoint's CEM-mean design is disconnected or has no actuator; "
            "use --checkpoint best. No body repair is performed."
        )
    model.eval()
    before_normalizer = normalizer_fingerprint(normalizer)
    seed = args.seed if args.seed is not None else int(config.get("seed", 0)) + 100000
    gif_path = args.gif.expanduser().resolve() if args.gif else None
    video_path = args.video.expanduser().resolve() if args.video else None
    mode = "human" if args.render else ("rgb_array" if exporting else None)
    records: list[dict[str, Any]] = []
    frame_count = 0
    gif_duration_ms = None
    print(f"Task: {task}; checkpoint: {checkpoint_path}; device: {device}", flush=True)

    with rendering_display(exporting or args.render, args.render, args.width, args.height):
        env = MorphologyEnv(task, design.body, design.groups, render_mode=mode)
        try:
            official_limit = int(env.raw_env.spec.max_episode_steps)
            limit = official_limit if args.max_steps is None else args.max_steps
            if not 1 <= limit <= official_limit:
                parser.error(f"max-steps must lie in 1..{official_limit} (official task limit)")
            if env.global_dim != model.global_dim:
                raise ValueError(f"checkpoint global_dim={model.global_dim}, environment requires {env.global_dim}")
            if mode is not None:
                viewer = env.raw_env.unwrapped.default_viewer
                viewer.set_resolution((args.width, args.height))
                viewer.set_target_rps(args.fps if args.render else None)

            with ExitStack() as stack:
                gif_writer = video_writer = None
                if gif_path:
                    gif_writer = stack.enter_context(StreamingGif(gif_path, 1000 * args.frame_skip / args.fps))
                    gif_duration_ms = gif_writer.duration_ms
                if video_path:
                    import imageio.v2 as imageio

                    video_path.parent.mkdir(parents=True, exist_ok=True)
                    video_writer = stack.enter_context(imageio.get_writer(
                        video_path, format="FFMPEG", mode="I", fps=args.fps / args.frame_skip,
                        codec="libx264", pixelformat="yuv420p", macro_block_size=None,
                    ))

                def capture() -> None:
                    nonlocal frame_count
                    if not exporting:
                        return
                    frame = np.asarray(env.render(), dtype=np.uint8)
                    if frame.shape != (args.height, args.width, 3):
                        raise RuntimeError(f"unexpected RGB frame shape: {frame.shape}")
                    if gif_writer is not None:
                        gif_writer.append_data(frame)
                    if video_writer is not None:
                        video_writer.append_data(frame)
                    frame_count += 1

                for episode in range(args.episodes):
                    raw, _ = env.reset(seed=seed + episode)
                    total = 0.0
                    terminated = truncated = False
                    capture()
                    if args.render:
                        env.render()
                    for step in range(1, limit + 1):
                        observation = normalizer.observations(stack_observations([raw]), update=False)
                        with torch.no_grad():
                            action = model.deterministic_actions(to_torch(observation, device))
                        raw, reward, terminated, truncated, info = env.step(action[0].cpu().numpy())
                        total += float(reward)
                        if exporting and (step % args.frame_skip == 0 or terminated or truncated or step == limit):
                            capture()
                        if terminated or truncated:
                            break
                    completed = bool(terminated or truncated)
                    record = {
                        "episode": episode, "seed": seed + episode, "return": total, "steps": step,
                        "x_start_m": info["x_start_m"], "x_end_m": info["x_end_m"],
                        "displacement_m": info["displacement_m"],
                        "goal_reached": bool(terminated and info["x_end_m"] > 7.9),
                        "terminated": bool(terminated), "truncated": bool(truncated),
                        "episode_completed": completed,
                        "evaluation_limit_reached": not completed,
                        "stop_reason": "terminated" if terminated else ("time_limit" if truncated else "evaluation_limit"),
                    }
                    records.append(record)
                    print(json.dumps(record), flush=True)
        finally:
            env.close()

    after_normalizer = normalizer_fingerprint(normalizer)
    if after_normalizer != before_normalizer:
        raise RuntimeError("replay changed checkpoint normalization statistics")
    returns = [record["return"] for record in records]
    mean_return = float(np.mean(returns))
    recorded_score = state.get("validation_score")
    if recorded_score is not None:
        recorded_score = float(recorded_score)
    completed = all(record["episode_completed"] for record in records)
    comparison_performed = completed and recorded_score is not None and math.isfinite(recorded_score)
    absolute_error = abs(mean_return - recorded_score) if comparison_performed else None
    recorded_validation = {
        "recorded_score": recorded_score,
        "iteration": int(state["iteration"]),
        "selection_kind": state.get("selection_kind", "cem_mean"),
        "comparison_performed": comparison_performed,
        "tolerance": 1e-5,
        "absolute_error": absolute_error,
        "matches": bool(absolute_error <= 1e-5) if comparison_performed else None,
        "reason": None if comparison_performed else (
            "partial episode: evaluation stopped before termination/truncation" if not completed
            else "checkpoint has no finite recorded validation score"
        ),
    }
    metrics = {
        "task": task, "method": config.get("method"), "checkpoint": str(checkpoint_path),
        "checkpoint_kind": args.checkpoint, "run_dir": str(run_dir), "device": device,
        "deterministic": True, "normalizer_update": False, "normalizer_unchanged": True,
        "normalizer_sha256": before_normalizer,
        "official_max_episode_steps": official_limit, "evaluation_max_steps": limit,
        "returns": returns, "mean_return": mean_return, "std_return": float(np.std(returns)),
        "displacements_m": [record["displacement_m"] for record in records],
        "mean_displacement_m": float(np.mean([record["displacement_m"] for record in records])),
        "goal_rate": float(np.mean([record["goal_reached"] for record in records])),
        "steps": sum(record["steps"] for record in records), "episodes": records,
        "recorded_validation": recorded_validation,
        "export": {
            "gif": str(gif_path) if gif_path else None, "video": str(video_path) if video_path else None,
            "width": args.width if exporting else None, "height": args.height if exporting else None,
            "frames": frame_count, "frame_skip": args.frame_skip,
            "simulation_fps": args.fps, "video_fps": args.fps / args.frame_skip if video_path else None,
            "gif_frame_duration_ms": gif_duration_ms, "gif_loop": 0 if gif_path else None,
            "encoding": "incremental paletted GIF / streaming libx264 MP4",
        },
    }
    output = args.output.expanduser().resolve() if args.output else run_dir / "replay.json"
    write_json(output, metrics)
    print(f"Mean return: {mean_return:.8f}; recorded validation: {json.dumps(recorded_validation)}", flush=True)
    print(f"Replay metrics saved to {output}", flush=True)
    if gif_path:
        print(f"GIF saved to {gif_path}", flush=True)
    if video_path:
        print(f"MP4 saved to {video_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
