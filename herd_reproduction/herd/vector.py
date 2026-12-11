"""Persistent CPU simulator workers; only the parent uses CUDA."""
from __future__ import annotations
import multiprocessing as mp
import traceback
import numpy as np
from .envs import MorphologyEnv
from .policy import stack_observations


def _worker(connection, task):
    env = None
    try:
        while True:
            command, argument = connection.recv()
            if command == "close":
                connection.send((True, None))
                break
            if command == "design":
                body, groups, seed = argument
                if env is None:
                    env = MorphologyEnv(task, body, groups)
                    result = env.reset(seed=seed)
                else:
                    result = env.set_design(body, groups, seed=seed)
            elif command == "step":
                result = env.step(argument)
            elif command == "reset":
                result = env.reset(seed=argument)
            else:
                raise ValueError(command)
            connection.send((True, result))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send((False, traceback.format_exc()))
        except (OSError, BrokenPipeError):
            pass
    finally:
        if env is not None:
            env.close()
        connection.close()


class SimulatorPool:
    def __init__(self, task, n_envs):
        context = mp.get_context("forkserver")
        self.connections, self.processes = [], []
        for _ in range(n_envs):
            parent, child = context.Pipe()
            process = context.Process(target=_worker, args=(child, task), daemon=True)
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)
        self.n_envs = n_envs

    @staticmethod
    def _receive(connection):
        success, result = connection.recv()
        if not success:
            raise RuntimeError("Simulator worker failed:\n" + result)
        return result

    def design(self, design, seed):
        for rank, connection in enumerate(self.connections):
            connection.send(("design", (design.body, design.groups, seed+rank)))
        results = [self._receive(c) for c in self.connections]
        return stack_observations([x[0] for x in results])

    def step(self, actions):
        for connection, action in zip(self.connections, actions):
            connection.send(("step", action))
        results = [self._receive(c) for c in self.connections]
        observation, reward, terminated, truncated, info = zip(*results)
        return stack_observations(observation), np.asarray(reward), np.asarray(terminated), np.asarray(truncated), list(info)

    def reset_finished(self, observation, done, seed):
        for rank in np.flatnonzero(done):
            self.connections[rank].send(("reset", seed+int(rank)))
        for rank in np.flatnonzero(done):
            reset_observation, _ = self._receive(self.connections[rank])
            for key in observation:
                observation[key][rank] = reset_observation[key]
        return observation

    def close(self):
        for process, connection in zip(self.processes, self.connections):
            try:
                if process.is_alive():
                    connection.send(("close", None))
            except (OSError, BrokenPipeError):
                pass
        for process, connection in zip(self.processes, self.connections):
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            connection.close()
