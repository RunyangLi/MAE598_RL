"""Check device selection and real headless episodes in selected official tasks."""
import os
import sys
if not sys.flags.no_user_site:
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.execv(sys.executable, [sys.executable, "-s", *sys.argv])

import argparse
import json
import numpy as np
import torch
from stable_baselines3.common.env_checker import check_env
from walking_utils import DEFAULT_TASKS, TASKS, load_robot, make_env, package_versions, resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', nargs='+', choices=TASKS, default=list(DEFAULT_TASKS))
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    print(json.dumps(package_versions(), indent=2))
    device = resolve_device(args.device)
    body, connections = load_robot()
    print(f"Robot body:\n{body}")
    for task in args.env:
        env = make_env(task, body, connections)
        try:
            check_env(env, warn=True, skip_render_check=True)
            obs, _ = env.reset(seed=42)
            env.action_space.seed(42)
            reward_sum = 0.0
            for step in range(env.spec.max_episode_steps):
                obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
                assert np.isfinite(obs).all() and np.isfinite(reward)
                reward_sum += reward
                if terminated or truncated:
                    break
            print(f"{task}: obs={env.observation_space.shape}, action={env.action_space.shape}, steps={step+1}, return={reward_sum:.6f}, terminated={terminated}, truncated={truncated}")
            # Check action remapping against the actual simulator, not just bounds:
            # a normalized command of -0.2 must produce the original length 1.0.
            mapped = make_env(task, body, connections, rescale_actions=True)
            try:
                env.reset(seed=42)
                mapped.reset(seed=42)
                raw_step = env.step(np.ones(env.action_space.shape))
                mapped_step = mapped.step(np.full(mapped.action_space.shape, -0.2))
                np.testing.assert_allclose(raw_step[0], mapped_step[0], rtol=0, atol=1e-10)
                np.testing.assert_allclose(raw_step[1], mapped_step[1], rtol=0, atol=1e-10)
                assert raw_step[2:4] == mapped_step[2:4]
                print(f"{task}: optional action mapping preserves physical transitions: PASS")
            finally:
                mapped.close()
        finally:
            env.close()
    print(f"PASS: {len(args.env)} selected official tasks, reset/step/TimeLimit, and {device} verified")


if __name__ == "__main__":
    main()
