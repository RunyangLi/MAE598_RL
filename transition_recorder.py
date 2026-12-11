"""Append actual SB3 training transitions to one buffered, lossless HDF5 file.

This callback belongs only in ``model.learn``. Evaluation/baseline interactions
are intentionally outside its scope. No policy parameters or rewards are changed.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class TransitionRecorder(BaseCallback):
    """Record Box-observation/action PPO rollouts before TimeLimit bootstrapping.

    ``actions`` are raw policy samples. ``env_actions`` are the clipped/unscaled
    actions actually passed to the training VecEnv, before any action wrapper.
    ``next_obs`` uses terminal_observation on done, never the automatic-reset
    observation. Episode and within-episode step indices are zero based.
    """

    def __init__(self, path: str | Path, task: str, seed: int,
                 flush_transitions: int = 4096):
        super().__init__(verbose=0)
        if flush_transitions < 1:
            raise ValueError("flush_transitions must be positive")
        self.path = Path(path).expanduser().resolve()
        self.task, self.seed = str(task), int(seed)
        self.flush_transitions = int(flush_transitions)
        self._file: h5py.File | None = None
        self._buffer: list[dict[str, np.ndarray]] = []
        self._buffer_count = 0
        self._saved_count = 0
        self._closed = False
        self._episode_index: np.ndarray | None = None
        self._episode_step: np.ndarray | None = None
        self._n_envs: int | None = None
        self._first_model_timestep: int | None = None
        self._last_model_timestep: int | None = None
        self._error: str | None = None

    @property
    def transition_count(self) -> int:
        return int(self._saved_count + self._buffer_count)

    @property
    def summary(self) -> dict[str, Any]:
        """JSON-serializable state, including counts persisted to disk."""
        return {"path": str(self.path), "task": self.task, "seed": self.seed,
                "transition_count": self.transition_count,
                "saved_transition_count": int(self._saved_count),
                "buffered_transition_count": int(self._buffer_count),
                "n_envs": self._n_envs, "closed": self._closed,
                "first_model_timestep": self._first_model_timestep,
                "last_model_timestep": self._last_model_timestep,
                "error": self._error,
                "scope": "actual training VecEnv transitions only; excludes evaluation and baseline",
                "format": "HDF5, appendable chunked datasets, lossless LZF"}

    def _init_callback(self) -> None:
        if self._closed or self._file is not None:
            raise RuntimeError("TransitionRecorder instances cannot be reused across learn calls")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive create: a new run must never overwrite an old trajectory.
        self._file = h5py.File(self.path, "x")
        self._n_envs = int(self.training_env.num_envs)
        self._episode_index = np.zeros(self._n_envs, dtype=np.int64)
        self._episode_step = np.zeros(self._n_envs, dtype=np.int64)
        self._first_model_timestep = int(self.model.num_timesteps)
        self._last_model_timestep = int(self.model.num_timesteps)
        metadata = {
            "schema_version": 1, "task": self.task, "seed": self.seed,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "n_envs": self._n_envs, "state": "recording", "transition_count": 0,
            "scope": "training rollouts only; no random baseline or evaluation interactions",
            "obs_definition": "model._last_obs before environment step; dtype preserved",
            "next_obs_definition": "next VecEnv observation; on done replaced with infos.terminal_observation",
            "actions_definition": "raw sampled policy actions before clipping/rescaling",
            "env_actions_definition": "clipped_actions passed to VecEnv.step; before optional Gym action wrapper",
            "reward_definition": "VecEnv reward copied before SB3 TimeLimit value bootstrapping",
            "termination_definition": "SB3 VecEnv convention: truncated=done and TimeLimit.truncated; terminated=done and not truncated; simultaneous raw Gym flags cannot be recovered",
            "index_definition": "env_index, episode_index, episode_step are zero based; model_timestep is 1-based aggregate transition count; vector_step is 1-based callback step",
            "policy_value_definition": "value prediction for obs before action; NaN if unavailable",
            "policy_log_prob_definition": "log probability of raw sampled action; NaN if unavailable",
            "flush_transitions": self.flush_transitions,
            "initial_model_timestep": self._first_model_timestep,
        }
        for key, value in metadata.items():
            self._file.attrs[key] = value
        self._file.flush()

    @staticmethod
    def _numpy(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    def _optional_scalar(self, key: str, n_envs: int) -> np.ndarray:
        value = self.locals.get(key)
        if value is None:
            return np.full(n_envs, np.nan, dtype=np.float32)
        result = self._numpy(value).reshape(-1)
        if result.shape != (n_envs,):
            raise ValueError(f"Unexpected {key} shape: {result.shape}")
        return result.copy()

    def _on_step(self) -> bool:
        try:
            self._record_step()
        except BaseException as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            if self._file is not None:
                self._file.attrs["error"] = self._error
            # Flush transitions already accepted before propagating the error.
            self.close()
            raise
        return True

    def _record_step(self) -> None:
        if self._closed or self._file is None:
            raise RuntimeError("Cannot record into a closed/uninitialized HDF5 file")
        n_envs = int(self._n_envs)
        obs = self._numpy(self.model._last_obs).copy()
        next_obs = self._numpy(self.locals["new_obs"]).copy()
        if obs.dtype.kind == "O" or next_obs.dtype.kind == "O":
            raise TypeError("TransitionRecorder requires array observations, not dict/object observations")
        if obs.shape != next_obs.shape or obs.shape[0] != n_envs:
            raise ValueError(f"Observation shape mismatch: {obs.shape}, {next_obs.shape}")
        dones = np.asarray(self.locals["dones"], dtype=np.bool_).reshape(n_envs).copy()
        infos = self.locals["infos"]
        truncated = np.zeros(n_envs, dtype=np.bool_)
        for env_index, done in enumerate(dones):
            if not done:
                continue
            terminal = infos[env_index].get("terminal_observation")
            if terminal is None:
                raise ValueError(f"Missing terminal_observation for done environment {env_index}; refusing to record reset state as next_obs")
            next_obs[env_index] = self._numpy(terminal)
            truncated[env_index] = bool(infos[env_index].get("TimeLimit.truncated", False))
        timestep = int(self.model.num_timesteps)
        if timestep - int(self._last_model_timestep) != n_envs:
            raise ValueError("Non-contiguous training transitions; callback must be called once per VecEnv step")
        actions = self._numpy(self.locals["actions"]).copy()
        env_actions = self._numpy(self.locals["clipped_actions"]).copy()
        rewards = self._numpy(self.locals["rewards"]).reshape(n_envs).copy()
        if actions.shape[0] != n_envs or env_actions.shape[0] != n_envs:
            raise ValueError("Action batch does not match number of environments")
        record = {
            "obs": obs, "next_obs": next_obs,
            "actions": actions, "env_actions": env_actions, "reward": rewards,
            "done": dones, "terminated": dones & ~truncated, "truncated": truncated,
            "env_index": np.arange(n_envs, dtype=np.int32),
            "episode_index": self._episode_index.copy(),
            "episode_step": self._episode_step.copy(),
            "model_timestep": np.arange(timestep - n_envs + 1, timestep + 1, dtype=np.int64),
            "vector_step": np.full(n_envs, self.n_calls, dtype=np.int64),
            "policy_value": self._optional_scalar("values", n_envs),
            "policy_log_prob": self._optional_scalar("log_probs", n_envs),
        }
        self._buffer.append(record)
        self._buffer_count += n_envs
        self._last_model_timestep = timestep
        self._episode_step += 1
        self._episode_index += dones.astype(np.int64)
        self._episode_step[dones] = 0
        if self._buffer_count >= self.flush_transitions:
            self.flush()

    def flush(self) -> None:
        if self._file is None or not self._buffer:
            return
        arrays = {key: np.concatenate([row[key] for row in self._buffer], axis=0)
                  for key in self._buffer[0]}
        old_count = self._saved_count
        new_count = old_count + self._buffer_count
        try:
            for key, array in arrays.items():
                if key not in self._file:
                    self._file.create_dataset(
                        key, shape=(0, *array.shape[1:]),
                        maxshape=(None, *array.shape[1:]), dtype=array.dtype,
                        chunks=(min(self.flush_transitions, 4096), *array.shape[1:]),
                        compression="lzf", shuffle=True)
                dataset = self._file[key]
                if dataset.dtype != array.dtype or dataset.shape[1:] != array.shape[1:]:
                    raise ValueError(f"Recorded field {key} changed shape/dtype during training")
                dataset.resize(new_count, axis=0)
                dataset[old_count:new_count] = array
            self._file.attrs["transition_count"] = new_count
            self._file.attrs["last_model_timestep"] = int(self._last_model_timestep)
            self._file.flush()
        except BaseException:
            # Keep all fields aligned to the last complete persisted batch.
            for dataset in self._file.values():
                dataset.resize(old_count, axis=0)
            self._file.attrs["transition_count"] = old_count
            self._file.flush()
            raise
        self._saved_count = new_count
        self._buffer.clear()
        self._buffer_count = 0

    def close(self) -> None:
        """Flush and close; repeated successful calls are safe."""
        if self._closed:
            return
        if self._file is not None:
            try:
                self.flush()
                self._file.attrs["state"] = "error" if self._error else "closed"
                self._file.attrs["closed_utc"] = datetime.now(timezone.utc).isoformat()
                self._file.attrs["summary_json"] = json.dumps(dict(self.summary, closed=True))
                self._file.flush()
            except BaseException as exc:
                self._error = f"{type(exc).__name__}: {exc}"
                self._file.attrs["state"] = "error"
                self._file.attrs["error"] = self._error
                self._file.flush()
                raise
            finally:
                self._file.close()
                self._file = None
                self._closed = True
        else:
            self._closed = True

    def _on_training_end(self) -> None:
        self.close()
