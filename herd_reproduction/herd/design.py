"""HERD's design search, independent of simulator and controller packages.

The geometry follows Dong, Zhang and Zhang, ICLR 2024, equations (1), (2),
(5), (6) and Algorithms 1, 2, 4.  The paper PDF and machine-readable settings
are kept in ../sources.  This is a new NumPy implementation, not an import of
the old simulator or its globally modified Python paths.

Explicit implementation choices: deterministic NumPy k-means++ (10 restarts),
equal weighting of previous cluster centroids; two valid uniform actuator
roots under a virtual empty root; finite valid-body mutation tree; tau=1.2;
ordinary iid CEM without the released repository's extra elite replay.  Sigma
is operationally a standard deviation, following the released sampler rather
than the paper's ambiguous use of the word variance.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np


GRID_SHAPE = (5, 5)
MATERIAL_COUNT = 5
CACHE_VERSION = 1


def _component_count(occupied: np.ndarray) -> int:
    """Count physical four-neighbour components, including isolated cells."""
    remaining = {tuple(x) for x in np.argwhere(occupied)}
    count = 0
    while remaining:
        count += 1
        queue = [remaining.pop()]
        while queue:
            row, col = queue.pop()
            for neighbour in ((row - 1, col), (row + 1, col),
                              (row, col - 1), (row, col + 1)):
                if neighbour in remaining:
                    remaining.remove(neighbour)
                    queue.append(neighbour)
    return count


def valid_body(body: np.ndarray) -> bool:
    """EvoGym robot validity: legal grid, an actuator, one connected body."""
    body = np.asarray(body)
    if body.shape != GRID_SHAPE or not np.issubdtype(body.dtype, np.number):
        return False
    if not np.isfinite(body).all() or np.any(body != np.floor(body)):
        return False
    if np.any((body < 0) | (body >= MATERIAL_COUNT)):
        return False
    if not np.any((body == 3) | (body == 4)):
        return False
    return _component_count(body != 0) == 1


@dataclass(frozen=True)
class Design:
    body: np.ndarray
    groups: np.ndarray
    node_id: int = -1
    level: int = -1

    def __post_init__(self) -> None:
        body = np.asarray(self.body)
        groups = np.asarray(self.groups)
        if body.shape != GRID_SHAPE or groups.shape != GRID_SHAPE:
            raise ValueError("body and groups must both be 5x5 grids")
        if not np.isfinite(body).all() or np.any(body != np.floor(body)):
            raise ValueError("body must contain finite integer material IDs")
        if np.any((body < 0) | (body >= MATERIAL_COUNT)):
            raise ValueError("material IDs must be between 0 and 4")
        if not np.isfinite(groups).all() or np.any(groups != np.floor(groups)) or np.any(groups < 0):
            raise ValueError("group IDs must be finite nonnegative integers")
        # Own immutable arrays: caller mutation must not corrupt a cached hierarchy.
        body = np.array(body, dtype=np.int64, copy=True)
        groups = np.array(groups, dtype=np.int64, copy=True)
        body.setflags(write=False)
        groups.setflags(write=False)
        object.__setattr__(self, "body", body)
        object.__setattr__(self, "groups", groups)

    def stats(self) -> dict[str, int]:
        occupied = self.body != 0
        actuators = (self.body == 3) | (self.body == 4)
        return {
            "group_count": int(np.unique(self.groups).size),
            "active_group_count": int(np.unique(self.groups[occupied]).size),
            "actuator_group_count": int(np.unique(self.groups[actuators]).size),
            "occupied_voxels": int(occupied.sum()),
            "actuator_voxels": int(actuators.sum()),
            "physical_connected_components": _component_count(occupied),
            "hierarchy_level": int(self.level),
        }


def _curvature(curvature: float) -> float:
    curvature = float(curvature)
    if not math.isfinite(curvature) or curvature <= 0:
        raise ValueError("curvature must be finite and positive")
    return curvature


def expmap0(v: np.ndarray, curvature: float = 1.0) -> np.ndarray:
    """Origin exponential map; zero maps to zero; result is float64."""
    curvature = _curvature(curvature)
    v = np.asarray(v, dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError("tangent vectors must be finite")
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    argument = np.sqrt(curvature) * norm
    # tanh can round to one for large input, which would leave the open ball.
    radius = np.minimum(np.tanh(argument), 1.0 - 1e-12)
    factor = np.divide(radius, argument, out=np.ones_like(argument), where=argument > 0)
    return v * factor


def logmap0(z: np.ndarray, curvature: float = 1.0) -> np.ndarray:
    """Inverse of expmap0 away from the explicitly clipped disk boundary."""
    curvature = _curvature(curvature)
    z = np.asarray(z, dtype=np.float64)
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    argument = np.sqrt(curvature) * norm
    if not np.isfinite(z).all() or np.any(argument >= 1):
        raise ValueError("points must be finite and strictly inside the Poincare ball")
    factor = np.divide(np.arctanh(argument), argument,
                       out=np.ones_like(argument), where=argument > 0)
    return z * factor


def hyperbolic_distance(z: np.ndarray, w: np.ndarray,
                        curvature: float = 1.0) -> np.ndarray:
    """Equation (1), with NumPy broadcasting across all leading dimensions."""
    curvature = _curvature(curvature)
    z, w = np.asarray(z, dtype=np.float64), np.asarray(w, dtype=np.float64)
    z2, w2 = np.sum(z * z, axis=-1), np.sum(w * w, axis=-1)
    if (not np.isfinite(z).all() or not np.isfinite(w).all()
            or np.any(curvature * z2 >= 1) or np.any(curvature * w2 >= 1)):
        raise ValueError("distance arguments must lie strictly inside the Poincare ball")
    denominator = (1 - curvature * z2) * (1 - curvature * w2)
    ratio = 2 * curvature * np.sum((z - w) ** 2, axis=-1) / denominator
    return np.arccosh(np.maximum(1.0, 1.0 + ratio)) / np.sqrt(curvature)


def _reflect_to_origin(point: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Equation (5): the involutive circle inversion taking anchor to zero.

    Arguments are coordinates in the unit disk.  This is an actual hyperbolic
    reflection, rather than an Euclidean translation of the disk points.
    """
    anchor2 = float(np.dot(anchor, anchor))
    if anchor2 == 0:
        return np.array(point, dtype=np.float64, copy=True)
    u = anchor / anchor2
    difference = np.asarray(point, dtype=np.float64) - u
    denominator = np.sum(difference * difference, axis=-1, keepdims=True)
    return u + (np.dot(u, u) - 1) * difference / denominator


def _sarkar_embedding(parents: np.ndarray, tau: float, curvature: float) -> np.ndarray:
    """Algorithm 2 for a forest with one implicit virtual root at zero.

    Node numbering must be topological. The virtual root is excluded from the
    returned array and therefore can never be selected by the robot decoder.
    """
    count = len(parents)
    children = [[] for _ in range(count)]
    roots = []
    for node, parent in enumerate(parents):
        if parent == -1:
            roots.append(node)
        elif 0 <= parent < node:
            children[parent].append(node)
        else:
            raise ValueError("parents must be topological, using -1 for virtual-root edges")
    radius = np.tanh(np.sqrt(curvature) * tau / 2)
    points = np.zeros((count, 2), dtype=np.float64)
    for number, node in enumerate(roots):
        angle = 2 * np.pi * number / len(roots)
        points[node] = radius * np.array([np.cos(angle), np.sin(angle)])
    for node in range(count):
        if not children[node]:
            continue
        parent = parents[node]
        parent_point = points[parent] if parent >= 0 else np.zeros(2)
        reflected_parent = _reflect_to_origin(parent_point, points[node])
        theta = math.atan2(reflected_parent[1], reflected_parent[0])
        degree = len(children[node]) + 1
        for number, child in enumerate(children[node], start=1):
            angle = theta + 2 * np.pi * number / degree
            local = radius * np.array([np.cos(angle), np.sin(angle)])
            points[child] = _reflect_to_origin(local, points[node])
    if not np.isfinite(points).all() or np.any(np.linalg.norm(points, axis=1) >= 1):
        raise FloatingPointError("Sarkar embedding reached the unit-disk boundary; decrease depth/tau")
    return points / np.sqrt(curvature)


def _kmeans(points: np.ndarray, k: int, rng: np.random.Generator,
            n_init: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic k-means++/Lloyd, with explicit equal point weights."""
    best = None
    for _ in range(n_init):
        centers = [points[int(rng.integers(len(points)))].copy()]
        while len(centers) < k:
            distance2 = np.min(np.sum((points[:, None] - np.array(centers)) ** 2, axis=2), axis=1)
            centers.append(points[int(rng.choice(len(points), p=distance2 / distance2.sum()))].copy())
        centers = np.asarray(centers)
        previous = None
        for _ in range(100):
            distance2 = np.sum((points[:, None] - centers[None]) ** 2, axis=2)
            labels = np.argmin(distance2, axis=1)
            # Deterministic empty-cluster repair; move a far point from a group
            # with more than one member so all requested groups are nonempty.
            counts = np.bincount(labels, minlength=k)
            for empty in np.flatnonzero(counts == 0):
                eligible = counts[labels] > 1
                distances = distance2[np.arange(len(points)), labels].copy()
                distances[~eligible] = -1
                farthest = int(np.argmax(distances))
                counts[labels[farthest]] -= 1
                labels[farthest] = empty
                counts[empty] += 1
            centers = np.array([points[labels == cluster].mean(axis=0) for cluster in range(k)])
            if previous is not None and np.array_equal(previous, labels):
                break
            previous = labels.copy()
        inertia = float(np.sum((points - centers[labels]) ** 2))
        if best is None or inertia < best[0]:
            best = (inertia, labels.copy(), centers.copy())
    return best[1], best[2]


def _nested_partitions(levels: Sequence[int], seed: int) -> dict[int, np.ndarray]:
    # Each previous centroid is one equally weighted point at the next pass;
    # do not refit every level independently on the original 25 cells.
    rng = np.random.default_rng(seed)
    rows, columns = np.indices(GRID_SHAPE)
    points = np.column_stack((rows.ravel(), columns.ravel())).astype(np.float64)
    cell_labels = np.arange(25, dtype=np.int64)
    maps = {25: cell_labels.reshape(GRID_SHAPE).copy()}
    for k in reversed(levels):
        if k == 25:
            continue
        assignment, points = _kmeans(points, k, rng)
        cell_labels = assignment[cell_labels]
        maps[k] = cell_labels.reshape(GRID_SHAPE).copy()
    return maps


class RobotHierarchy:
    """Finite valid design hierarchy and exact Poincare nearest-node decoder."""

    def __init__(self, size: int = 20_000, seed: int = 0, curvature: float = 1.0,
                 tau: float = 1.2, branch_factor: int = 16,
                 levels: Sequence[int] = (1, 2, 4, 8, 16),
                 cache_path: Path | None = None):
        if int(size) != size or size < 1 or int(branch_factor) != branch_factor or branch_factor < 1:
            raise ValueError("size and branch_factor must be positive integers")
        self.size, self.seed = int(size), int(seed)
        self.curvature = _curvature(curvature)
        self.tau, self.branch_factor = float(tau), int(branch_factor)
        self.level_group_counts = tuple(int(x) for x in levels)
        if (not self.level_group_counts or self.level_group_counts[0] != 1
                or self.level_group_counts[-1] > 25
                or any(a >= b for a, b in zip(self.level_group_counts, self.level_group_counts[1:]))):
            raise ValueError("levels must increase strictly from 1, with all counts <=25")
        if not math.isfinite(self.tau) or self.tau <= 0:
            raise ValueError("tau must be finite and positive")
        self.metadata = {
            "cache_version": CACHE_VERSION, "requested_size": self.size,
            "seed": self.seed, "curvature": self.curvature, "tau": self.tau,
            "branch_factor": self.branch_factor, "level_group_counts": list(self.level_group_counts),
            "clustering": "numpy kmeans++, n_init=10, max_iter=100, equal previous-centroid weights",
            "tree": "valid uniform 3/4 roots; one finer group changes material per edge; globally deduplicated (body,groups)",
            "virtual_root_is_decodable": False,
            "cem_level_gating": False,
        }
        cache_path = Path(cache_path) if cache_path is not None else None
        loaded = False
        if cache_path is not None and cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as archive:
                if json.loads(str(archive["metadata"].item())) == self.metadata:
                    self.bodies = archive["bodies"].copy()
                    self.group_maps = archive["group_maps"].copy()
                    self.parents = archive["parents"].copy()
                    self.levels = archive["levels"].copy()
                    self.embeddings = archive["embeddings"].copy()
                    self.partitions = {k: archive[f"partition_{k}"].copy() for k in self.level_group_counts}
                    loaded = True
        if not loaded:
            self.partitions = _nested_partitions(self.level_group_counts, self.seed)
            self._generate()
            self.embeddings = _sarkar_embedding(self.parents, self.tau, self.curvature)
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache_path.with_name(cache_path.name + f".{os.getpid()}.tmp")
                with temporary.open("wb") as handle:
                    np.savez_compressed(handle, metadata=json.dumps(self.metadata),
                                        bodies=self.bodies, group_maps=self.group_maps,
                                        parents=self.parents, levels=self.levels, embeddings=self.embeddings,
                                        **{f"partition_{k}": v for k, v in self.partitions.items()})
                temporary.replace(cache_path)
        self.actual_size = len(self.bodies)
        self._embedding_norm2 = np.sum(self.embeddings ** 2, axis=1)
        if self.actual_size != self.size:
            raise RuntimeError(f"hierarchy requested {self.size} nodes but contains {self.actual_size}")

    def _generate(self) -> None:
        rng = np.random.default_rng(self.seed + 1)
        bodies, groups, parents, levels = [], [], [], []
        seen = set()
        pending = deque()
        spare = deque()

        def append(body: np.ndarray, group_map: np.ndarray, parent: int, level: int) -> bool:
            identity = (body.tobytes(), group_map.tobytes())
            if identity in seen or not valid_body(body):
                return False
            seen.add(identity)
            node = len(bodies)
            bodies.append(body.copy())
            groups.append(group_map.copy())
            parents.append(parent)
            levels.append(level)
            pending.append(node)
            return True

        for material in (3, 4):
            if len(bodies) < self.size:
                append(np.full(GRID_SHAPE, material, dtype=np.int64), self.partitions[1], -1, 0)
        while len(bodies) < self.size:
            if pending:
                parent = pending.popleft()
                level = levels[parent] + 1
                if level == len(self.level_group_counts):
                    continue
                fine = self.partitions[self.level_group_counts[level]]
                proposals = [(int(group), material) for group in np.unique(fine) for material in range(5)]
                rng.shuffle(proposals)
                accepted = 0
                leftovers = []
                for group, material in proposals:
                    mask = fine == group
                    if np.all(bodies[parent][mask] == material):
                        continue
                    child = bodies[parent].copy()
                    child[mask] = material
                    if accepted < self.branch_factor:
                        if append(child, fine, parent, level):
                            accepted += 1
                            if len(bodies) == self.size:
                                break
                    else:
                        leftovers.append((child, fine, parent, level))
                spare.extend(leftovers)
            elif spare:
                # If initial branching/deduplication exhausted the frontier,
                # allow more children with exactly the same one-group mechanism.
                append(*spare.popleft())
            else:
                coverage = dict(Counter(levels))
                raise RuntimeError(f"hierarchy exhausted at {len(bodies)}/{self.size} valid unique nodes; level coverage={coverage}")
        self.bodies = np.asarray(bodies, dtype=np.int64)
        self.group_maps = np.asarray(groups, dtype=np.int64)
        self.parents = np.asarray(parents, dtype=np.int64)
        self.levels = np.asarray(levels, dtype=np.int64)

    def design(self, node_id: int) -> Design:
        node_id = int(node_id)
        if not 0 <= node_id < self.actual_size:
            raise IndexError(node_id)
        return Design(self.bodies[node_id], self.group_maps[node_id], node_id, int(self.levels[node_id]))

    def decode_many(self, v: np.ndarray) -> list[Design]:
        samples = np.asarray(v, dtype=np.float64)
        if samples.ndim != 2 or samples.shape[1] != 2:
            raise ValueError("HERD tangent samples must have shape (population, 2)")
        points = expmap0(samples, self.curvature)
        # Bound memory even for geometry diagnostics with thousands of samples.
        # Every block still searches every valid node, without hidden depth gating.
        decoded = []
        for start in range(0, len(points), 64):
            distances = hyperbolic_distance(points[start:start + 64, None, :],
                                            self.embeddings[None, :, :], self.curvature)
            decoded.extend(self.design(int(node)) for node in np.argmin(distances, axis=1))
        return decoded

    def decode(self, v: np.ndarray) -> Design:
        sample = np.asarray(v, dtype=np.float64)
        if sample.shape != (2,):
            raise ValueError("HERD tangent sample must have shape (2,)")
        return self.decode_many(sample[None])[0]

    def diagnostics(self) -> dict:
        radius = np.sqrt(self.curvature * self._embedding_norm2)
        parent_points = np.zeros_like(self.embeddings)
        has_parent = self.parents >= 0
        parent_points[has_parent] = self.embeddings[self.parents[has_parent]]
        edges = hyperbolic_distance(self.embeddings, parent_points, self.curvature)
        inward = radius[has_parent] < radius[self.parents[has_parent]]
        return {
            "requested_size": self.size, "actual_size": self.actual_size,
            "level_coverage": {str(self.level_group_counts[int(level)]): int(count)
                               for level, count in sorted(Counter(self.levels).items())},
            "normalized_radius_by_group_count": {
                str(k): {"min": float(radius[self.levels == i].min()),
                         "mean": float(radius[self.levels == i].mean()),
                         "max": float(radius[self.levels == i].max())}
                for i, k in enumerate(self.level_group_counts) if np.any(self.levels == i)},
            "edge_distance_min": float(edges.min()), "edge_distance_max": float(edges.max()),
            "target_edge_distance": self.tau,
            "radially_inward_edge_fraction": float(inward.mean()) if len(inward) else 0.0,
            "radial_caution": "Exact Sarkar edges need not all point outward for small tau and high branching.",
            "metadata": self.metadata,
        }


def decode_flat(v: np.ndarray) -> Design:
    """Algorithm 4: (5,25) type-score matrix, columnwise argmax, no repairs.

    Invalid disconnected/actuator-free designs remain invalid so the caller can
    apply and count an explicit rejection/resampling policy for both methods.
    """
    scores = np.asarray(v, dtype=np.float64)
    if scores.size != 125 or scores.ndim not in (1, 2):
        raise ValueError("HERD w/o C2F requires 125 scores, viewed as (5 types, 25 cells)")
    if scores.ndim == 2 and scores.shape != (5, 25):
        raise ValueError("2D scores must have shape (5,25), type axis first")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    body = np.argmax(scores.reshape(5, 25), axis=0).reshape(GRID_SHAPE)
    return Design(body, np.arange(25, dtype=np.int64).reshape(GRID_SHAPE))


class CEM:
    """Paper Algorithms 1/4 iid sampling and elite mean update.

    Each coordinate's sigma is a standard deviation (not a fitted covariance).
    There are total_iterations scheduled asks, including both endpoint sigmas
    when total_iterations > 1. Only tell advances the schedule; repeated asks
    for explicit invalid-body rejection do not consume an optimization step.
    """

    def __init__(self, dim: int, population: int = 10, elite_fraction: float = .5,
                 sigma_start: float = .2, sigma_end: float = .01,
                 total_iterations: int = 1000, seed: int = 0):
        if int(dim) != dim or dim < 1 or int(population) != population or population < 1:
            raise ValueError("dim and population must be positive integers")
        if int(total_iterations) != total_iterations or total_iterations < 1:
            raise ValueError("total_iterations must be positive")
        if not 0 < elite_fraction <= 1:
            raise ValueError("elite_fraction must be in (0,1]")
        if (not np.isfinite([sigma_start, sigma_end]).all()
                or sigma_start <= 0 or sigma_end <= 0):
            raise ValueError("standard deviations must be finite and positive")
        self.dim, self.population = int(dim), int(population)
        self.elite_fraction = float(elite_fraction)
        self.elite_count = max(1, math.ceil(self.population * self.elite_fraction))
        self.sigma_start, self.sigma_end = float(sigma_start), float(sigma_end)
        self.total_iterations = int(total_iterations)
        self.iteration = 0
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    @property
    def sigma(self) -> float:
        fraction = min(self.iteration / max(1, self.total_iterations - 1), 1.0)
        return self.sigma_start + fraction * (self.sigma_end - self.sigma_start)

    def ask(self) -> np.ndarray:
        if self.iteration >= self.total_iterations:
            raise RuntimeError("CEM has completed its configured iterations")
        return self.rng.normal(self.mean, self.sigma, size=(self.population, self.dim))

    def tell(self, samples: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        if self.iteration >= self.total_iterations:
            raise RuntimeError("CEM has completed its configured iterations")
        samples = np.asarray(samples, dtype=np.float64)
        fitness = np.asarray(fitness, dtype=np.float64)
        if samples.shape != (self.population, self.dim) or fitness.shape != (self.population,):
            raise ValueError("samples/fitness shapes do not match this CEM population")
        if not np.isfinite(samples).all() or np.isnan(fitness).any() or np.isposinf(fitness).any():
            raise ValueError("finite samples and finite (or -inf invalid) fitness required")
        eligible = np.flatnonzero(np.isfinite(fitness))
        if not len(eligible):
            raise ValueError("at least one candidate must have finite fitness")
        ranking = eligible[np.argsort(-fitness[eligible], kind="stable")]
        elites = ranking[:self.elite_count]
        self.mean = samples[elites].mean(axis=0)
        self.iteration += 1
        return elites
