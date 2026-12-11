"""Train a fixed robot's PPO controller on an unchanged official EvoGym task."""
from __future__ import annotations

import os
import sys
if not sys.flags.no_user_site:
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.execv(sys.executable, [sys.executable, "-s", *sys.argv])

import argparse
from datetime import datetime
from functools import partial
from pathlib import Path
import platform
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from walking_utils import (ROOT, TASKS, DEFAULT_TASKS, DEFAULT_ROBOT, load_robot, make_env,
                           package_versions, resolve_device, write_json)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--env", choices=(*TASKS, "all"), default="all",
                        help="Explicit official task; all runs the original Walker-v0 and BridgeWalker-v0 suite only.")
    result.add_argument("--total-timesteps", type=positive_int, default=1_000_000)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--device", default="auto", help="auto prefers CUDA 1, then CUDA 0, then CPU")
    result.add_argument("--n-envs", type=positive_int, default=4)
    result.add_argument("--vec-env", choices=("dummy", "subproc"), default="subproc")
    result.add_argument("--n-steps", type=positive_int, default=128)
    result.add_argument("--batch-size", type=positive_int, default=128)
    result.add_argument("--n-epochs", type=positive_int, default=4)
    result.add_argument("--learning-rate", type=float, default=2.5e-4)
    result.add_argument("--eval-interval", type=positive_int, default=50_000,
                        help="evaluation interval in aggregate environment transitions")
    result.add_argument("--eval-episodes", type=positive_int, default=5)
    result.add_argument("--checkpoint-interval", type=positive_int, default=100_000)
    result.add_argument("--log-interval", type=positive_int, default=20,
                        help="log every N rollouts")
    result.add_argument("--torch-threads", type=positive_int, default=1)
    result.add_argument("--robot", type=Path, default=DEFAULT_ROBOT)
    result.add_argument("--rescale-actions", action="store_true",
                        help="map policy actions [-1,1] to EvoGym actuator targets [0.6,1.6]")
    result.add_argument("--save-transitions", action="store_true",
                        help="save every training environment transition to RUN_DIR/transitions.h5 (excludes evaluation)")
    result.add_argument("--output-dir", type=Path, default=ROOT / "runs")
    return result


def random_baseline(task, body, connections, seed, episodes):
    env = make_env(task, body, connections)
    rewards, lengths = [], []
    try:
        for episode in range(episodes):
            env.reset(seed=seed + episode)
            env.action_space.seed(seed + episode)
            total = 0.0
            for step in range(env.spec.max_episode_steps):
                _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
                total += reward
                if terminated or truncated:
                    break
            rewards.append(float(total))
            lengths.append(step + 1)
    finally:
        env.close()
    return {"returns": rewards, "lengths": lengths, "mean_return": float(np.mean(rewards))}


def policy_metrics(model, env, episodes):
    rewards, lengths = evaluate_policy(model, env, n_eval_episodes=episodes,
                                       deterministic=True, return_episode_rewards=True)
    return {"returns": [float(x) for x in rewards], "lengths": [int(x) for x in lengths],
            "mean_return": float(np.mean(rewards)), "std_return": float(np.std(rewards))}


def plot_curve(run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    progress = pd.read_csv(run_dir / "progress.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if "rollout/ep_rew_mean" in progress:
        rows = progress.dropna(subset=["rollout/ep_rew_mean"])
        ax.plot(rows["time/total_timesteps"], rows["rollout/ep_rew_mean"], label="Training episode mean", alpha=.8)
    archive = run_dir / "evaluations.npz"
    if archive.is_file():
        with np.load(archive) as evaluations:
            x, y = evaluations["timesteps"], evaluations["results"]
        ax.plot(x, y.mean(axis=1), "o-", label="Deterministic evaluation")
    ax.set(xlabel="Environment transitions (all workers)", ylabel="Official episode return",
           title=run_dir.parent.name)
    ax.grid(alpha=.25)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "training_curve.png", dpi=160)
    plt.close(fig)
    # Optimizer diagnostics come directly from SB3's recorded CSV values.
    # Missing columns stay explicitly missing rather than being interpolated.
    panels = [
        ("train/policy_gradient_loss", "Policy gradient loss"),
        ("train/value_loss", "Value loss"),
        ("train/entropy_loss", "Entropy loss"),
        ("train/approx_kl", "Approximate KL"),
        ("train/clip_fraction", "Clip fraction"),
        ("train/explained_variance", "Explained variance"),
        ("train/loss", "Optimizer loss"),
        ("train/learning_rate", "Learning rate"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, (column, title) in zip(axes.flat, panels):
        if column in progress and "time/total_timesteps" in progress:
            rows = progress.dropna(subset=[column, "time/total_timesteps"])
        else:
            rows = progress.iloc[:0]
        if len(rows):
            ax.plot(rows["time/total_timesteps"], rows[column], linewidth=1.3)
        else:
            ax.text(.5, .5, "Not recorded in this run", ha="center", va="center", transform=ax.transAxes)
        ax.set(title=title, xlabel="Training transitions")
        ax.grid(alpha=.25)
    fig.suptitle(f"{run_dir.parent.name}: PPO diagnostics from progress.csv")
    fig.tight_layout()
    fig.savefig(run_dir / "ppo_diagnostics.png", dpi=160)
    plt.close(fig)


def train_task(args, task, device):
    started = datetime.now(ZoneInfo("America/Phoenix"))
    run_name = f"{started:%Y%m%d_%H%M%S_%f}_seed{args.seed}"
    run_dir = args.output_dir.expanduser().resolve() / task / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    body, connections = load_robot(args.robot)
    np.savez_compressed(run_dir / "robot.npz", body=body, connections=connections)
    parameters = dict(learning_rate=args.learning_rate, n_steps=args.n_steps,
                      batch_size=args.batch_size, n_epochs=args.n_epochs,
                      gamma=.99, gae_lambda=.95, vf_coef=.5, max_grad_norm=.5,
                      ent_coef=.01, clip_range=.1)
    config = {"env_id": task, "seed": args.seed, "device": device,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "started_at": started.isoformat(), "total_timesteps_requested": args.total_timesteps,
              "n_envs": args.n_envs, "vec_env": args.vec_env,
              "eval_interval": args.eval_interval, "eval_episodes": args.eval_episodes,
              "hyperparameters": parameters, "policy": "MlpPolicy",
              "normalize_observations": False, "normalize_rewards": False,
              "rescale_actions": args.rescale_actions,
              "robot_source": str(args.robot.expanduser().resolve()),
              "robot_shape": list(body.shape), "robot_body": body.tolist(),
              "versions": package_versions(), "python": platform.python_version(),
              "torch_threads": args.torch_threads, "status": "running"}
    config["transition_data"] = {
        "enabled": args.save_transitions,
        "path": str(run_dir / "transitions.h5") if args.save_transitions else None,
        "transition_count": 0,
        "scope": "PPO training transitions only; excludes random baselines and evaluation",
    }
    write_json(run_dir / "config.json", config)
    env_factory = partial(make_env, task, body, connections, rescale_actions=args.rescale_actions)
    vec_cls = SubprocVecEnv if args.vec_env == "subproc" and args.n_envs > 1 else DummyVecEnv
    training_env = evaluation_env = transition_recorder = None
    start_clock = time.monotonic()
    try:
        training_env = make_vec_env(env_factory, n_envs=args.n_envs, seed=args.seed,
                                    monitor_dir=str(run_dir / "monitor"), vec_env_cls=vec_cls)
        evaluation_env = make_vec_env(env_factory, n_envs=1, seed=args.seed + 10_000)
        model = PPO("MlpPolicy", training_env, device=device, seed=args.seed, verbose=1, **parameters)
        model.set_logger(configure(str(run_dir), ["stdout", "csv"]))
        print(f"\n{task}: training {args.total_timesteps:,} transitions -> {run_dir}\n", flush=True)
        baseline = random_baseline(task, body, connections, args.seed + 20_000, args.eval_episodes)
        untrained = policy_metrics(model, evaluation_env, args.eval_episodes)
        # Always provide a valid best model, including runs shorter than eval_interval.
        evaluation_interval = min(args.eval_interval, args.total_timesteps)
        callback_items = [
            EvalCallback(evaluation_env, best_model_save_path=str(run_dir),
                         log_path=str(run_dir), eval_freq=max(1, evaluation_interval // args.n_envs),
                         n_eval_episodes=args.eval_episodes, deterministic=True, render=False),
            CheckpointCallback(save_freq=max(1, args.checkpoint_interval // args.n_envs),
                               save_path=str(run_dir / "checkpoints"), name_prefix="ppo"),
        ]
        if args.save_transitions:
            from transition_recorder import TransitionRecorder
            transition_recorder = TransitionRecorder(run_dir / "transitions.h5", task, args.seed)
            callback_items.insert(0, transition_recorder)
        callbacks = CallbackList(callback_items)
        try:
            model.learn(total_timesteps=args.total_timesteps, callback=callbacks,
                        log_interval=args.log_interval)
        except KeyboardInterrupt:
            model.save(run_dir / "interrupted_model")
            config.update(status="interrupted", total_timesteps_actual=model.num_timesteps)
            write_json(run_dir / "config.json", config)
            print(f"Interrupted model saved: {run_dir / 'interrupted_model.zip'}", flush=True)
            raise
        model.save(run_dir / "final_model")
        if transition_recorder is not None:
            transition_recorder.close()
            config["transition_data"].update(transition_recorder.summary)
            if transition_recorder.transition_count != model.num_timesteps:
                raise RuntimeError("Saved transition count does not match PPO training timesteps")
        if not (run_dir / "best_model.zip").is_file():
            model.save(run_dir / "best_model")
        best_model = PPO.load(run_dir / "best_model.zip", device=device)
        best = policy_metrics(best_model, evaluation_env, args.eval_episodes)
        final = policy_metrics(model, evaluation_env, args.eval_episodes)
        # EvalCallback runs before the rollout's final optimizer update.
        # Include that final update in the selection used by default replay.
        if final["mean_return"] > best["mean_return"]:
            model.save(run_dir / "best_model")
            best = final.copy()
        elapsed = time.monotonic() - start_clock
        metrics = {"env_id": task, "seed": args.seed, "device": device,
                   "timesteps": model.num_timesteps, "elapsed_seconds": elapsed,
                   "random_baseline": baseline, "untrained_policy": untrained,
                   "best_policy": best, "final_policy": final,
                   "note": "Official raw rewards, including terminal reward. Fixed robot and deterministic policy; episodes can be identical."}
        write_json(run_dir / "evaluation.json", metrics)
        config.update(status="complete", total_timesteps_actual=model.num_timesteps,
                      elapsed_seconds=elapsed, finished_at=datetime.now(ZoneInfo("America/Phoenix")).isoformat())
        write_json(run_dir / "config.json", config)
        plot_curve(run_dir)
        write_json(run_dir.parent / "latest.json", {"run_name": run_name})
        print(f"\nDONE {task}: random={baseline['mean_return']:.4f}, untrained={untrained['mean_return']:.4f}, best={best['mean_return']:.4f}, final={final['mean_return']:.4f}; {elapsed:.1f}s\nSaved: {run_dir}\n", flush=True)
        return metrics
    finally:
        if transition_recorder is not None:
            transition_recorder.close()
            config["transition_data"].update(transition_recorder.summary)
            write_json(run_dir / "config.json", config)
        if training_env is not None:
            training_env.close()
        if evaluation_env is not None:
            evaluation_env.close()


def main():
    argument_parser = parser()
    args = argument_parser.parse_args()
    rollout_size = args.n_steps * args.n_envs
    if args.batch_size < 2 or args.batch_size > rollout_size or rollout_size < 2:
        argument_parser.error("batch-size must be >=2 and <= n-steps * n-envs; rollout must contain >=2 transitions")
    if rollout_size % args.batch_size:
        argument_parser.error("n-steps * n-envs must be divisible by batch-size")
    if args.learning_rate <= 0:
        argument_parser.error("learning-rate must be positive")
    torch.set_num_threads(args.torch_threads)
    device = resolve_device(args.device)
    tasks = DEFAULT_TASKS if args.env == "all" else (args.env,)
    for task in tasks:
        train_task(args, task, device)


if __name__ == "__main__":
    main()
