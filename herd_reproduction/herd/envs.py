"""Modern EvoGym adapter for HERD's component-based morphology controller.

The physics and raw task rewards come from the installed official EvoGym tasks.
The released HERD fork interprets controller commands as offsets from actuator
length 1.0; ``step`` preserves that convention explicitly.  Walker's three-slot
global observation is padded with a zero orientation to share a controller with
BridgeWalker. ObstacleTraverser has a 14-slot global observation containing
velocity, orientation, and 11 terrain heights. All observation/reward
normalization belongs to the learner.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

import evogym.envs  # noqa: F401 -- registers the official Gymnasium tasks
from evogym import get_full_connectivity, has_actuator, is_connected


TASKS = ("Walker-v0", "BridgeWalker-v0", "ObstacleTraverser-v0")
GRID_SIZE = 5
N_CELLS = GRID_SIZE * GRID_SIZE


def voxel_corner_indices(body: np.ndarray) -> tuple[np.ndarray, int]:
    """Map each voxel's four corners to simulator point-mass indices.

    Adapted from drdh/HERD commit 9fbdf8c, examples/modular_envs/wrappers/
    modular_wrapper_codesign.py:428-472 (it credits Mark Horton/EvoGym issue 6).
    Corner order is top-left, top-right, bottom-left, bottom-right.  Empty cells
    retain four -1 entries.  Preserve the allocation order, including the upper
    right neighbor case: simply deduplicating arbitrary coordinates can reorder
    the simulator's points.
    """
    body = np.asarray(body)
    next_index = 0
    by_corner = np.full(tuple(body.shape) + (2, 2), -1, dtype=np.int64)
    for row in range(body.shape[0]):
        for col in range(body.shape[1]):
            if body[row, col] == 0:
                continue
            upper = row > 0 and body[row - 1, col] != 0
            left = col > 0 and body[row, col - 1] != 0
            right = col + 1 < body.shape[1] and body[row, col + 1] != 0
            upper_right = row > 0 and col + 1 < body.shape[1] and body[row - 1, col + 1] != 0
            if upper:
                by_corner[row, col, 0, :] = by_corner[row - 1, col, 1, :]
            if left:
                by_corner[row, col, :, 0] = by_corner[row, col - 1, :, 1]
            if not (upper or left):
                by_corner[row, col, 0, 0] = next_index
                next_index += 1
            if not upper:
                if right and upper_right:
                    by_corner[row, col, 0, 1] = by_corner[row - 1, col + 1, 1, 0]
                else:
                    by_corner[row, col, 0, 1] = next_index
                    next_index += 1
            if not left:
                by_corner[row, col, 1, 0] = next_index
                next_index += 1
            by_corner[row, col, 1, 1] = next_index
            next_index += 1
    return by_corner.reshape(body.size, 4), next_index


class MorphologyEnv:
    """One official task instance with a fixed design and 25 component commands.

    ``groups[row, col]`` indexes one shared command in ``step(actions[25])``.
    Each component must consist of one material type.  This adapter never
    resets automatically on termination or truncation.
    """

    def __init__(self, task: str, body: np.ndarray, groups: np.ndarray,
                 render_mode: str | None = None) -> None:
        if task not in TASKS:
            raise ValueError(f"Supported tasks are {TASKS}; got {task!r}")
        self.task = task
        self.global_dim = 14 if task == "ObstacleTraverser-v0" else 3
        self.render_mode = render_mode
        self._closed = True
        self._install_design(body, groups)

    @staticmethod
    def _validate_design(body: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        body_array = np.asarray(body)
        group_array = np.asarray(groups)
        if body_array.shape != (GRID_SIZE, GRID_SIZE) or group_array.shape != body_array.shape:
            raise ValueError("body and groups must both be 5x5 arrays")
        if not np.all(np.isfinite(body_array)) or not np.all(body_array == body_array.astype(np.int64)):
            raise ValueError("body materials must be finite integers")
        if not np.all(np.isfinite(group_array)) or not np.all(group_array == group_array.astype(np.int64)):
            raise ValueError("group labels must be finite integers")
        body_array = body_array.astype(np.int64, copy=True)
        group_array = group_array.astype(np.int64, copy=True)
        if np.any(body_array < 0) or np.any(body_array > 4):
            raise ValueError("material IDs must be in 0..4")
        if np.any(group_array < 0) or np.any(group_array >= N_CELLS):
            raise ValueError("group labels must be in 0..24")
        if not is_connected(body_array) or not has_actuator(body_array):
            raise ValueError("a morphology must be connected and contain an actuator")
        for label in np.unique(group_array):
            if np.unique(body_array[group_array == label]).size != 1:
                raise ValueError(f"component {label} contains more than one material")
        return body_array, group_array

    def _install_design(self, body: np.ndarray, groups: np.ndarray) -> None:
        self.body, self.groups = self._validate_design(body, groups)
        flat_body, flat_groups = self.body.ravel(), self.groups.ravel()
        self.occupied = flat_body != 0
        self.actuator = (flat_body == 3) | (flat_body == 4)
        self.group_matrix = np.zeros((N_CELLS, N_CELLS), dtype=np.float32)
        self.group_occupied = np.zeros(N_CELLS, dtype=bool)
        self.group_actuator = np.zeros(N_CELLS, dtype=bool)
        for label in np.unique(flat_groups):
            member = flat_groups == label
            self.group_matrix[label, member] = 1.0 / np.count_nonzero(member)
            self.group_occupied[label] = np.any(self.occupied[member])
            self.group_actuator[label] = np.any(self.actuator[member])
        self.corner_indices, self.n_point_masses = voxel_corner_indices(self.body)
        self._type_features = np.eye(5, dtype=np.float32)[flat_body]
        self._row_features = np.eye(GRID_SIZE, dtype=np.float32)[np.arange(N_CELLS) // GRID_SIZE]
        self._col_features = np.eye(GRID_SIZE, dtype=np.float32)[np.arange(N_CELLS) % GRID_SIZE]
        self.raw_env = gym.make(
            self.task, body=self.body.copy(), connections=get_full_connectivity(self.body),
            render_mode=self.render_mode,
        )
        self._closed = False
        self._episode_closed = True
        self._return = 0.0
        self._length = 0
        self._x_start = 0.0
        self.last_physical_action: np.ndarray | None = None

    @property
    def base_env(self):
        return self.raw_env.unwrapped

    def _center_x(self) -> float:
        base = self.base_env
        return float(np.mean(base.object_pos_at_time(base.get_time(), "robot")[0]))

    def _observation(self) -> dict[str, np.ndarray]:
        base = self.base_env
        relative = np.asarray(base.get_relative_pos_obs("robot")).reshape(2, -1)
        if relative.shape[1] != self.n_point_masses:
            raise RuntimeError(
                f"voxel corner mapping has {self.n_point_masses} points, simulator has {relative.shape[1]}"
            )
        corner_features = np.zeros((N_CELLS, 8), dtype=np.float32)
        indices = self.corner_indices[self.occupied]
        corner_features[self.occupied] = relative[:, indices].transpose(1, 0, 2).reshape(-1, 8)
        cells = np.concatenate(
            (corner_features, self._type_features, self._row_features, self._col_features), axis=1,
        ).astype(np.float32, copy=False)
        velocity = base.get_vel_com_obs("robot")
        orientation = 0.0
        if self.task in ("BridgeWalker-v0", "ObstacleTraverser-v0"):
            orientation = float(base.object_orientation_at_time(base.get_time(), "robot"))
        global_features = np.asarray([velocity[0], velocity[1], orientation], dtype=np.float32)
        if self.task == "ObstacleTraverser-v0":
            # Exact released HERD wrapper / official WalkingBumpy task features.
            # The ground terrain and sight_dist=5 give 2*5+1=11 height readings.
            terrain = np.asarray(base.get_floor_obs("robot", ["ground"], base.sight_dist), dtype=np.float32)
            global_features = np.concatenate((global_features, terrain))
        return {
            "cells": cells,
            "global": global_features,
            "groups": self.groups.ravel().copy(),
            "occupied": self.occupied.copy(),
            "actuator": self.actuator.copy(),
            "group_matrix": self.group_matrix.copy(),
            "group_occupied": self.group_occupied.copy(),
            "group_actuator": self.group_actuator.copy(),
        }

    def _info(self, original: dict[str, Any], *, terminated: bool = False,
              truncated: bool = False) -> dict[str, Any]:
        info = dict(original)
        x_end = self._center_x()
        info.update({
            "raw_episode_length": self._length,
            "x_start_m": self._x_start,
            "x_end_m": x_end,
            "displacement_m": x_end - self._x_start,
            "episode_closed": bool(terminated or truncated),
            "time_limit": bool(truncated),
        })
        if terminated or truncated:
            info["raw_return"] = self._return
        return info

    def reset(self, seed: int | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if self._closed:
            raise RuntimeError("cannot reset a closed environment; construct or set_design first")
        _, info = self.raw_env.reset(seed=seed)
        self._return, self._length = 0.0, 0
        self._x_start = self._center_x()
        self._episode_closed = False
        self.last_physical_action = None
        return self._observation(), self._info(info)

    def step(self, component_actions: np.ndarray):
        if self._closed or self._episode_closed:
            raise RuntimeError("call reset() before stepping a new or completed episode")
        commands = np.asarray(component_actions, dtype=np.float64)
        if commands.shape != (N_CELLS,) or not np.all(np.isfinite(commands)):
            raise ValueError("component_actions must be a finite array with shape (25,)")
        voxel_commands = commands[self.groups.ravel()]
        # HERD fork BenchmarkBase.step (base.py:383-390) adds 1.0 before clipping.
        physical = np.clip(voxel_commands[self.actuator] + 1.0, 0.6, 1.6)
        self.last_physical_action = physical.copy()
        _, reward, terminated, truncated, info = self.raw_env.step(physical)
        self._length += 1
        self._return += float(reward)
        self._episode_closed = bool(terminated or truncated)
        return (
            self._observation(), float(reward), bool(terminated), bool(truncated),
            self._info(info, terminated=bool(terminated), truncated=bool(truncated)),
        )

    def set_design(self, body: np.ndarray, groups: np.ndarray, seed: int | None = None):
        """Replace a worker's design; close old physics and reset the new task."""
        body, groups = self._validate_design(body, groups)
        self.close()
        self._install_design(body, groups)
        return self.reset(seed=seed)

    def render(self):
        if self._closed:
            raise RuntimeError("cannot render a closed environment")
        return self.raw_env.render()

    def close(self) -> None:
        if not self._closed:
            try:
                self.raw_env.close()
            finally:
                self._closed = True
                self._episode_closed = True
