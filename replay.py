#!/usr/bin/env python3
"""Evaluate a saved official EvoGym policy and optionally export an animation."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
from typing import Iterator

# Conda otherwise imports unrelated packages from ~/.local for this Python version.
if not sys.flags.no_user_site:
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.execv(sys.executable, [sys.executable, "-s", *sys.argv])

import numpy as np
from stable_baselines3 import PPO

from walking_utils import (
    ROOT,
    TASKS,
    find_run,
    load_robot,
    make_env,
    resolve_device,
    write_json,
)


@contextmanager
def rendering_display(enabled: bool, interactive: bool, width: int, height: int) -> Iterator[None]:
    """Supply an X display for off-screen OpenGL without changing the host."""
    if not enabled or os.environ.get("DISPLAY"):
        yield
        return
    if interactive:
        raise RuntimeError("--render needs a desktop DISPLAY; use --gif or --video on a headless machine.")

    bundled = ROOT / ".tools" / "usr" / "bin" / "Xvfb"
    executable = shutil.which("Xvfb") or (str(bundled) if bundled.is_file() else None)
    if executable is None:
        raise RuntimeError("GIF/video rendering needs Xvfb when DISPLAY is unset. Run ./setup.sh first.")

    read_fd, write_fd = os.pipe()
    process = None
    previous_display = os.environ.get("DISPLAY")
    try:
        with tempfile.TemporaryFile(mode="w+b") as error_log:
            process = subprocess.Popen(
                [
                    executable,
                    "-displayfd", str(write_fd),
                    "-screen", "0", f"{max(width, 800)}x{max(height, 600)}x24",
                    "-nolisten", "tcp", "-ac",
                ],
                pass_fds=(write_fd,),
                stdout=subprocess.DEVNULL,
                stderr=error_log,
            )
            os.close(write_fd)
            write_fd = -1
            ready, _, _ = select.select([read_fd], [], [], 15)
            display_number = os.read(read_fd, 64).decode().strip() if ready else ""
            if not display_number.isdigit() or process.poll() is not None:
                error_log.seek(0)
                detail = error_log.read().decode(errors="replace").strip()
                raise RuntimeError(f"Could not start Xvfb: {detail or 'display startup timed out'}")
            os.environ["DISPLAY"] = f":{display_number}"
            yield
    finally:
        os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)
        if previous_display is None:
            os.environ.pop("DISPLAY", None)
        else:
            os.environ["DISPLAY"] = previous_display
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def center_x(env) -> float:
    """BenchmarkBase.object_pos_at_time returns positions in meters."""
    base = env.unwrapped
    return float(np.mean(base.object_pos_at_time(base.get_time(), "robot")[0]))


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--env", choices=TASKS, help="Task to replay (default: Walker-v0, or infer from --run-dir).")
    cli.add_argument("--run-dir", type=Path, help="Saved run; otherwise use the latest completed run for --env.")
    cli.add_argument("--model", choices=("best", "final"), default="best")
    cli.add_argument("--device", default="auto", help="auto prefers CUDA 1; also accepts cpu or cuda:N.")
    cli.add_argument("--episodes", type=int, default=3)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--render", action="store_true", help="Show an interactive desktop window.")
    cli.add_argument("--gif", type=Path, help="Export all evaluated episodes into this GIF.")
    cli.add_argument("--video", type=Path, help="Export all evaluated episodes into this MP4.")
    cli.add_argument("--max-steps", type=int, default=None,
                     help="Optional shorter evaluation limit; default is the official environment TimeLimit.")
    cli.add_argument("--fps", type=float, default=50, help="Simulation steps per second in exported media.")
    cli.add_argument("--frame-skip", type=int, default=2, help="Capture every N simulation steps.")
    cli.add_argument("--width", type=int, default=800)
    cli.add_argument("--height", type=int, default=400)
    cli.add_argument("--output", type=Path, help="Metrics JSON (default: RUN_DIR/replay_evaluation.json).")
    return cli


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    if args.episodes < 1 or (args.max_steps is not None and args.max_steps < 1):
        cli.error("--episodes and an explicitly supplied --max-steps must be positive.")
    if args.frame_skip < 1 or args.fps <= 0 or args.width < 1 or args.height < 1:
        cli.error("--frame-skip, --fps, --width and --height must be positive.")
    if args.render and args.fps <= 1:
        cli.error("Interactive EvoGym rendering requires --fps greater than 1.")
    if args.video and (args.width % 2 or args.height % 2):
        cli.error("MP4 requires even --width and --height.")
    exporting = bool(args.gif or args.video)
    if args.render and exporting:
        cli.error("Use --render for an interactive window, or --gif/--video for off-screen export.")
    if args.gif and args.video and args.gif.resolve() == args.video.resolve():
        cli.error("--gif and --video must use different output paths.")

    run_dir = args.run_dir.expanduser().resolve() if args.run_dir else find_run(args.env or "Walker-v0")
    config_path = run_dir / "config.json"
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    task = config["env_id"]
    if task not in TASKS:
        cli.error(f"Unsupported environment in {config_path}: {task}")
    if args.env is not None and args.env != task:
        cli.error(f"--env {args.env} differs from the saved run's environment {task}.")

    checkpoint = run_dir / f"{args.model}_model.zip"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing saved policy: {checkpoint}")
    body, connections = load_robot(run_dir / "robot.npz")
    device = resolve_device(args.device)
    model = PPO.load(checkpoint, device=device)
    print(f"Task: {task}; policy: {checkpoint}; device: {model.device}", flush=True)

    records = []
    frames_written = 0
    mode = "human" if args.render else ("rgb_array" if exporting else None)
    with rendering_display(exporting or args.render, args.render, args.width, args.height):
        env = make_env(task, body, connections, render_mode=mode,
                       rescale_actions=config.get("rescale_actions", False))
        try:
            official_max_steps = env.spec.max_episode_steps
            if official_max_steps is None:
                raise RuntimeError(f"Official environment has no episode TimeLimit: {task}")
            if args.max_steps is not None and args.max_steps > official_max_steps:
                cli.error(f"--max-steps cannot exceed {task}'s official limit of {official_max_steps}.")
            max_steps = args.max_steps if args.max_steps is not None else official_max_steps
            # These two task-specific thresholds are verified against official walk.py.
            # Other tasks use different success conditions; do not infer success from x.
            goal_x_m = {"Walker-v0": 9.9, "BridgeWalker-v0": 6.0}.get(task)
            if mode is not None:
                viewer = env.unwrapped.default_viewer
                viewer.set_resolution((args.width, args.height))
                viewer.set_target_rps(args.fps if args.render else None)

            with ExitStack() as stack:
                gif_writer = video_writer = None
                if args.gif:
                    import imageio.v3 as iio

                    args.gif = args.gif.expanduser().resolve()
                    args.gif.parent.mkdir(parents=True, exist_ok=True)
                    # Explicitly use Pillow: duration is milliseconds in this plugin.
                    # Palette frames keep the buffered GIF much smaller than RGB frames.
                    gif_writer = stack.enter_context(iio.imopen(args.gif, "w", plugin="pillow"))
                if args.video:
                    import imageio.v2 as imageio

                    args.video = args.video.expanduser().resolve()
                    args.video.parent.mkdir(parents=True, exist_ok=True)
                    video_writer = stack.enter_context(imageio.get_writer(
                        args.video, format="FFMPEG", mode="I", fps=args.fps / args.frame_skip,
                        codec="libx264", pixelformat="yuv420p", macro_block_size=None,
                    ))

                def capture() -> None:
                    nonlocal frames_written
                    if not exporting:
                        return
                    frame = np.asarray(env.render(), dtype=np.uint8)
                    if frame.ndim != 3 or frame.shape[-1] != 3:
                        raise RuntimeError(f"Expected an RGB frame; received shape {frame.shape}.")
                    if gif_writer is not None:
                        gif_writer.write(
                            frame, is_batch=False, duration=1000 * args.frame_skip / args.fps,
                            loop=0, bits=8,
                        )
                    if video_writer is not None:
                        video_writer.append_data(frame)
                    frames_written += 1

                for episode in range(args.episodes):
                    seed = args.seed + episode
                    obs, _ = env.reset(seed=seed)
                    initial_x = center_x(env)
                    total_reward = 0.0
                    terminated = truncated = False
                    capture()
                    if args.render:
                        env.render()
                    for step in range(1, max_steps + 1):
                        action, _ = model.predict(obs, deterministic=True)
                        obs, reward, terminated, truncated, _ = env.step(action)
                        # Count terminal rewards before testing the stop condition.
                        total_reward += float(reward)
                        if exporting and (step % args.frame_skip == 0 or terminated or truncated or step == max_steps):
                            capture()
                        if terminated or truncated:
                            break
                    final_x = center_x(env)
                    limit_reached = bool(not terminated and not truncated and step == max_steps)
                    record = {
                        "episode": episode + 1,
                        "seed": seed,
                        "return": total_reward,
                        "steps": step,
                        "x_start_m": initial_x,
                        "x_end_m": final_x,
                        "displacement_m": final_x - initial_x,
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "evaluation_limit_reached": limit_reached,
                        "stop_reason": "terminated" if terminated else ("time_limit" if truncated else "evaluation_limit"),
                        "goal_reached": bool(terminated and final_x > goal_x_m) if goal_x_m is not None else None,
                    }
                    records.append(record)
                    print(json.dumps(record, ensure_ascii=False), flush=True)
        finally:
            env.close()

    returns = np.array([item["return"] for item in records], dtype=float)
    metrics = {
        "env_id": task,
        "run_dir": str(run_dir),
        "model": str(checkpoint),
        "device": str(model.device),
        "deterministic": True,
        "max_steps": max_steps,
        "official_max_episode_steps": official_max_steps,
        "evaluation_limit_override": args.max_steps,
        "goal_definition": f"terminated and robot center x > {goal_x_m} m" if goal_x_m is not None else None,
        "goal_note": "Success is only classified for verified Walker-v0 and BridgeWalker-v0 thresholds; other tasks report official return and termination without an inferred success label.",
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "mean_displacement_m": float(np.mean([item["displacement_m"] for item in records])),
        "goal_rate": float(np.mean([item["goal_reached"] for item in records])) if goal_x_m is not None else None,
        "frames_written": frames_written,
        "export_fps": args.fps / args.frame_skip if exporting else None,
        "gif": str(args.gif) if args.gif else None,
        "video": str(args.video) if args.video else None,
        "episodes": records,
    }
    output = args.output.expanduser().resolve() if args.output else run_dir / "replay_evaluation.json"
    write_json(output, metrics)
    print(f"Mean return: {metrics['mean_return']:.6f}; metrics saved to {output}", flush=True)
    if args.gif:
        print(f"GIF saved to {args.gif}", flush=True)
    if args.video:
        print(f"Video saved to {args.video}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
