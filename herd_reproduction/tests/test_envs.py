"""Real-simulator checks for HERD's modern morphology adapter (no mocks of physics)."""

from pathlib import Path
import json
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import numpy as np
import evogym
from evogym import get_full_connectivity

from herd.envs import MorphologyEnv, TASKS


def full_design():
    body = np.full((5, 5), 3, dtype=np.int64)
    groups = np.repeat(np.arange(5), 5).reshape(5, 5)
    return body, groups


def irregular_design():
    # Includes an upper-right-neighbor corner case, holes and empty outer cells.
    body = np.array([
        [0, 3, 3, 0, 0],
        [3, 3, 0, 3, 0],
        [3, 2, 3, 3, 0],
        [0, 3, 0, 3, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.int64)
    return body, np.arange(25, dtype=np.int64).reshape(5, 5)


class MorphologyEnvPhysicsTests(unittest.TestCase):
    def test_reset_step_observation_shapes_and_design_replacement(self):
        for task in TASKS:
            with self.subTest(task=task):
                env = MorphologyEnv(task, *full_design())
                try:
                    obs, info = env.reset(seed=42)
                    self.assertEqual(obs["cells"].shape, (25, 23))
                    self.assertEqual(obs["cells"].dtype, np.float32)
                    expected_global_dim = 14 if task == "ObstacleTraverser-v0" else 3
                    self.assertEqual(env.global_dim, expected_global_dim)
                    self.assertEqual(obs["global"].shape, (expected_global_dim,))
                    self.assertEqual(obs["global"].dtype, np.float32)
                    self.assertEqual(obs["groups"].shape, (25,))
                    self.assertEqual(obs["groups"].dtype, np.int64)
                    for field in ("occupied", "actuator", "group_occupied", "group_actuator"):
                        self.assertEqual(obs[field].shape, (25,))
                        self.assertEqual(obs[field].dtype, np.bool_)
                    self.assertEqual(obs["group_matrix"].shape, (25, 25))
                    np.testing.assert_allclose(obs["group_matrix"].sum(axis=1)[:5], 1)
                    np.testing.assert_array_equal(obs["group_occupied"][:5], True)
                    self.assertNotIn("raw_return", info)
                    self.assertFalse(info["episode_closed"])
                    if task == "Walker-v0":
                        self.assertEqual(obs["global"][2], 0.0)
                    stepped, reward, terminated, truncated, info = env.step(np.zeros(25))
                    self.assertTrue(np.isfinite(stepped["cells"]).all())
                    self.assertTrue(np.isfinite(reward))
                    self.assertFalse(terminated or truncated)
                    self.assertEqual(info["raw_episode_length"], 1)
                    previous_raw = env.raw_env
                    obs, info = env.set_design(*irregular_design(), seed=7)
                    self.assertIsNot(env.raw_env, previous_raw)
                    self.assertEqual(info["raw_episode_length"], 0)
                    np.testing.assert_array_equal(obs["occupied"], irregular_design()[0].ravel() != 0)
                    # Empty groups remain represented in the averaging matrix.
                    np.testing.assert_array_equal(obs["group_matrix"], np.eye(25, dtype=np.float32))
                finally:
                    env.close()
                    env.close()  # Closing an already closed worker is harmless.

    def test_same_component_receives_identical_real_actuator_commands(self):
        body, groups = full_design()
        env = MorphologyEnv("Walker-v0", body, groups)
        try:
            env.reset(seed=42)
            received = []
            actual_step = env.raw_env.step

            def recording_step(physical):
                received.append(np.asarray(physical).copy())
                return actual_step(physical)  # Run the real official simulator.

            env.raw_env.step = recording_step
            commands = np.zeros(25)
            commands[:5] = [-0.8, -0.2, 0.1, 0.4, 0.9]
            env.step(commands)
            self.assertEqual(len(received), 1)
            expected_rows = np.array([0.6, 0.8, 1.1, 1.4, 1.6])
            np.testing.assert_allclose(received[0].reshape(5, 5), np.repeat(expected_rows[:, None], 5, axis=1))
            np.testing.assert_array_equal(received[0], env.last_physical_action)
        finally:
            env.close()

    def test_transition_matches_direct_official_task_with_physical_actions(self):
        for task in TASKS:
            with self.subTest(task=task):
                body, groups = full_design()
                wrapped = MorphologyEnv(task, body, groups)
                direct = gym.make(task, body=body, connections=get_full_connectivity(body))
                try:
                    wrapped.reset(seed=42)
                    direct.reset(seed=42)
                    rng = np.random.default_rng(1337)
                    raw_return = 0.0
                    for _ in range(20):
                        commands = rng.uniform(-0.8, 0.9, 25)
                        # Construct physical action independently, row by row.
                        physical = np.concatenate([np.full(5, min(1.6, max(0.6, commands[row] + 1.0))) for row in range(5)])
                        _, reference_reward, reference_done, reference_limit, _ = direct.step(physical)
                        obs, reward, done, limit, info = wrapped.step(commands)
                        raw_return += reference_reward
                        self.assertAlmostEqual(reward, reference_reward, places=13)
                        self.assertEqual((done, limit), (reference_done, reference_limit))
                        np.testing.assert_allclose(
                            wrapped.base_env.object_pos_at_time(wrapped.base_env.get_time(), "robot"),
                            direct.unwrapped.object_pos_at_time(direct.unwrapped.get_time(), "robot"),
                            rtol=0, atol=1e-13,
                        )
                        np.testing.assert_allclose(obs["global"][:2], direct.unwrapped.get_vel_com_obs("robot"), rtol=1e-6, atol=1e-8)
                        if task == "ObstacleTraverser-v0":
                            expected_global = np.concatenate((
                                direct.unwrapped.get_vel_com_obs("robot"),
                                [direct.unwrapped.object_orientation_at_time(direct.unwrapped.get_time(), "robot")],
                                direct.unwrapped.get_floor_obs("robot", ["ground"], 5),
                            ))
                            np.testing.assert_allclose(obs["global"], expected_global, rtol=1e-6, atol=1e-8)
                        self.assertAlmostEqual(info["displacement_m"], raw_return, places=12)
                        if done or limit:
                            self.assertAlmostEqual(info["raw_return"], raw_return, places=12)
                            break
                finally:
                    wrapped.close()
                    direct.close()

    def test_corner_indices_match_initial_point_mass_geometry(self):
        body, groups = irregular_design()
        env = MorphologyEnv("Walker-v0", body, groups)
        try:
            obs, _ = env.reset(seed=42)
            indices = env.corner_indices
            np.testing.assert_array_equal(indices[body.ravel() == 0], -1)
            self.assertEqual(env.n_point_masses, int(indices.max()) + 1)
            actual_points = env.base_env.object_pos_at_time(0, "robot")
            self.assertEqual(actual_points.shape, (2, env.n_point_masses))
            expected = np.full_like(actual_points, np.nan)
            for row, col in zip(*np.nonzero(body)):
                for corner, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                    point = indices[row * 5 + col, corner]
                    position = np.array([col + dx, 5 - row - dy]) * 0.1
                    if np.isfinite(expected[:, point]).all():
                        np.testing.assert_allclose(expected[:, point], position, rtol=0, atol=1e-14)
                    expected[:, point] = position
            self.assertTrue(np.isfinite(expected).all())
            expected -= expected.mean(axis=1, keepdims=True)
            actual_relative = actual_points - actual_points.mean(axis=1, keepdims=True)
            np.testing.assert_allclose(actual_relative, expected, rtol=0, atol=1e-13)
            for voxel in np.flatnonzero(body):
                corner_features = expected[:, indices[voxel]].reshape(8)
                np.testing.assert_allclose(obs["cells"][voxel, :8], corner_features, rtol=1e-6, atol=1e-8)
            np.testing.assert_array_equal(obs["cells"][body.ravel() == 0, :8], 0)
        finally:
            env.close()

    def test_official_500_step_time_limit_and_completed_raw_return(self):
        env = MorphologyEnv("Walker-v0", *full_design())
        try:
            env.reset(seed=42)
            total_reward = 0.0
            for step in range(1, 501):
                _, reward, terminated, truncated, info = env.step(np.zeros(25))
                total_reward += reward
                self.assertFalse(terminated)
                self.assertEqual(truncated, step == 500)
                if step < 500:
                    self.assertNotIn("raw_return", info)
            self.assertEqual(info["raw_episode_length"], 500)
            self.assertTrue(info["episode_closed"])
            self.assertTrue(info["time_limit"])
            self.assertAlmostEqual(info["raw_return"], total_reward, places=13)
            with self.assertRaises(RuntimeError):
                env.step(np.zeros(25))
            _, info = env.reset(seed=42)
            self.assertEqual(info["raw_episode_length"], 0)
            self.assertNotIn("raw_return", info)
        finally:
            env.close()

    def test_obstacle_world_and_official_1000_step_time_limit(self):
        # ObstacleTraverser is 1000 steps in both releases; 500 applies to Walker.
        world_file = "envs/sim_files/ObstacleTraverser-v0.json"
        official_world = Path(evogym.__file__).parent / world_file
        vendor_world = Path(__file__).resolve().parents[1] / "vendor/HERD/evogym" / world_file
        current = json.loads(official_world.read_text())
        self.assertEqual(list(current["objects"]), ["ground"])
        if vendor_world.exists():
            self.assertEqual(json.loads(vendor_world.read_text()), current)
        env = MorphologyEnv("ObstacleTraverser-v0", *full_design())
        try:
            obs, _ = env.reset(seed=42)
            self.assertEqual(env.raw_env.spec.max_episode_steps, 1000)
            self.assertEqual(env.base_env.sight_dist, 5)
            self.assertIn("ground", env.base_env.world.objects)
            self.assertEqual(obs["global"].shape, (14,))
            total = 0.0
            for step in range(1, 1001):
                _, reward, terminated, truncated, info = env.step(np.zeros(25))
                total += reward
                self.assertFalse(terminated)
                self.assertEqual(truncated, step == 1000)
                if step < 1000:
                    self.assertNotIn("raw_return", info)
            self.assertTrue(info["episode_closed"])
            self.assertTrue(info["time_limit"])
            self.assertEqual(info["raw_episode_length"], 1000)
            self.assertAlmostEqual(info["raw_return"], total, places=13)
        finally:
            env.close()

    def test_obstacle_terminal_reward_branches_are_preserved(self):
        # Controlled task-logic branch tests, distinct from the real-physics
        # transition comparisons above. They do not claim a learned goal gait.
        for branch, expected_adjustment in (("goal", 2.0), ("unstable", -3.0), ("flipped", -3.0)):
            with self.subTest(branch=branch):
                env = MorphologyEnv("ObstacleTraverser-v0", *full_design())
                try:
                    env.reset(seed=42)
                    base = env.base_env
                    original_position = base.object_pos_at_time
                    original_x = float(original_position(0, "robot")[0].mean())
                    if branch == "goal":
                        def goal_position(time, name):
                            points = original_position(time, name).copy()
                            if name == "robot":
                                points[0] += 8.0
                            return points
                        context = patch.object(base, "object_pos_at_time", side_effect=goal_position)
                        original_x += 8.0
                    elif branch == "unstable":
                        # Force only the simulator instability signal to exercise
                        # the official penalty branch; positions remain valid.
                        context = patch("evogym.envs.traverse.StairsBase.step", return_value=True)
                    else:
                        context = patch.object(base, "object_orientation_at_time", return_value=np.pi)
                    with context:
                        _, reward, terminated, truncated, info = env.step(np.zeros(25))
                        final_x = float(base.object_pos_at_time(base.get_time(), "robot")[0].mean())
                    self.assertTrue(terminated)
                    self.assertFalse(truncated)
                    self.assertAlmostEqual(reward, final_x - original_x + expected_adjustment, places=12)
                    self.assertAlmostEqual(info["raw_return"], reward, places=12)
                    self.assertTrue(info["episode_closed"])
                    self.assertFalse(info["time_limit"])
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
