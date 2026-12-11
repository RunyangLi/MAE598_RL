"""Nontrivial invariants for the geometry and the two different design searches."""
import pathlib
import importlib.util
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from herd.design import (CEM, Design, RobotHierarchy, decode_flat, expmap0,
                         hyperbolic_distance, logmap0, valid_body)


class GeometryTests(unittest.TestCase):
    def test_origin_maps_and_curvature_roundtrip(self):
        vectors = np.array([[0., 0.], [.1, -.2], [1.2, -.7]])
        for curvature in (1., 1.2, .5):
            embedded = expmap0(vectors, curvature)
            np.testing.assert_allclose(logmap0(embedded, curvature), vectors, atol=1e-12)
            np.testing.assert_allclose(hyperbolic_distance(embedded, np.zeros(2), curvature),
                                       2 * np.linalg.norm(vectors, axis=1), atol=1e-12)
        self.assertLess(np.linalg.norm(expmap0(np.array([1000., 0.]))), 1.)

    def test_distance_symmetry_and_boundary_rejection(self):
        z, w = np.array([.1, .2]), np.array([-.4, .1])
        self.assertAlmostEqual(float(hyperbolic_distance(z, w)), float(hyperbolic_distance(w, z)))
        self.assertEqual(float(hyperbolic_distance(z, z)), 0.)
        with self.assertRaises(ValueError):
            hyperbolic_distance([1., 0.], w)


class HierarchyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hierarchy = RobotHierarchy(size=256, seed=7)

    def test_partitions_are_nested_and_have_requested_counts(self):
        hierarchy = self.hierarchy
        for coarse, fine in zip(hierarchy.level_group_counts, hierarchy.level_group_counts[1:]):
            a, b = hierarchy.partitions[coarse], hierarchy.partitions[fine]
            self.assertEqual(np.unique(a).size, coarse)
            self.assertEqual(np.unique(b).size, fine)
            for group in np.unique(b):
                self.assertEqual(np.unique(a[b == group]).size, 1)

    def test_all_designs_valid_and_each_edge_changes_one_fine_group(self):
        hierarchy = self.hierarchy
        identities = set()
        for node in range(hierarchy.actual_size):
            design = hierarchy.design(node)
            self.assertTrue(valid_body(design.body))
            identity = (design.body.tobytes(), design.groups.tobytes())
            self.assertNotIn(identity, identities)
            identities.add(identity)
            parent = hierarchy.parents[node]
            if parent >= 0:
                changed = design.body != hierarchy.bodies[parent]
                self.assertTrue(changed.any())
                changed_groups = np.unique(design.groups[changed])
                self.assertEqual(len(changed_groups), 1)
                np.testing.assert_array_equal(changed, design.groups == changed_groups[0])
                self.assertEqual(design.level, hierarchy.levels[parent] + 1)

    def test_sarkar_reflection_edges_have_actual_geodesic_length(self):
        for hierarchy in (self.hierarchy, RobotHierarchy(size=40, seed=3, curvature=1.2, tau=.7)):
            for node, parent in enumerate(hierarchy.parents):
                parent_embedding = hierarchy.embeddings[parent] if parent >= 0 else np.zeros(2)
                edge = float(hyperbolic_distance(hierarchy.embeddings[node], parent_embedding,
                                                 hierarchy.curvature))
                self.assertAlmostEqual(edge, hierarchy.tau, places=10)
            self.assertTrue(np.all(hierarchy.curvature * np.sum(hierarchy.embeddings ** 2, axis=1) < 1))

    def test_sarkar_matches_released_reference_up_to_global_rotation(self):
        import networkx as nx

        source = pathlib.Path(__file__).resolve().parents[1] / "vendor/HERD/examples/hyperbolic/sarkar.py"
        if not source.is_file():
            self.skipTest("released HERD source is not available")
        spec = importlib.util.spec_from_file_location("released_reference_sarkar", source)
        reference = importlib.util.module_from_spec(spec)
        # SciPy is used only by the unrelated dim>2 branch of the source.
        # Load its original 2D functions unchanged without installing that extra.
        try:
            import scipy  # noqa: F401
        except ModuleNotFoundError:
            with mock.patch.dict(sys.modules, {"scipy": types.ModuleType("scipy")}):
                spec.loader.exec_module(reference)
        else:
            spec.loader.exec_module(reference)
        hierarchy = self.hierarchy
        tree = nx.Graph()
        tree.add_nodes_from(range(hierarchy.actual_size + 1))
        tree.add_edges_from((int(parent) + 1, node + 1)
                            for node, parent in enumerate(hierarchy.parents))
        expected = reference.sarkar(tree, root=0, tau=hierarchy.tau, dim=2)[1:]
        # Reference places the first root child at pi, ours at zero.
        np.testing.assert_allclose(hierarchy.embeddings, -expected, rtol=0, atol=2e-14)
        actual_distances = hyperbolic_distance(hierarchy.embeddings[:, None],
                                               hierarchy.embeddings[None, :])
        expected_distances = hyperbolic_distance(expected[:, None], expected[None, :])
        np.testing.assert_allclose(actual_distances, expected_distances, rtol=0, atol=2e-12)

    def test_decoder_matches_brute_force_hyperbolic_nearest(self):
        hierarchy = self.hierarchy
        vectors = np.array([[0., 0.], [.1, -.4], [1.2, .8]])
        decoded = hierarchy.decode_many(vectors)
        for v, design in zip(vectors, decoded):
            expected = int(np.argmin(hyperbolic_distance(expmap0(v), hierarchy.embeddings)))
            self.assertEqual(design.node_id, expected)
            self.assertTrue(valid_body(design.body))
        for node in (0, 1, 35, 127, 255):
            self.assertEqual(hierarchy.decode(logmap0(hierarchy.embeddings[node])).node_id, node)

    def test_cache_preserves_arrays_and_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = pathlib.Path(temporary) / "hierarchy.npz"
            first = RobotHierarchy(size=40, seed=4, cache_path=cache)
            second = RobotHierarchy(size=40, seed=4, cache_path=cache)
            for field in ("bodies", "group_maps", "parents", "levels", "embeddings"):
                np.testing.assert_array_equal(getattr(first, field), getattr(second, field))
            changed = RobotHierarchy(size=40, seed=5, cache_path=cache)
            self.assertEqual(changed.metadata["seed"], 5)


class SearchTests(unittest.TestCase):
    def test_cem_elite_update_zero_mean_and_std_schedule(self):
        cem = CEM(dim=2, population=4, elite_fraction=.5, total_iterations=3, seed=11)
        np.testing.assert_array_equal(cem.mean, [0., 0.])
        self.assertEqual(cem.sigma, .2)
        samples = np.array([[1., 2.], [10., 20.], [-1., -2.], [3., 4.]])
        elites = cem.tell(samples, np.array([1., 4., -3., 2.]))
        np.testing.assert_array_equal(elites, [1, 3])
        np.testing.assert_allclose(cem.mean, [6.5, 12.])
        self.assertAlmostEqual(cem.sigma, .105)
        self.assertEqual(cem.iteration, 1)
        cem.ask()
        cem.ask()
        self.assertEqual(cem.iteration, 1)
        cem.tell(samples, np.array([1., 4., -3., 2.]))
        self.assertAlmostEqual(cem.sigma, .01)

    def test_cem_asks_iid_not_replayed_elites(self):
        cem = CEM(dim=2, population=10000, total_iterations=2, seed=1)
        samples = cem.ask()
        self.assertLess(abs(samples.mean()), .005)
        self.assertAlmostEqual(float(samples.std()), .2, delta=.005)
        self.assertFalse(np.array_equal(cem.ask(), samples))

    def test_algorithm4_type_axis_and_invalid_designs_are_unrepaired(self):
        target = np.arange(25).reshape(5, 5) % 5
        scores = np.zeros((5, 25))
        scores[target.ravel(), np.arange(25)] = 2.
        design = decode_flat(scores.ravel())
        np.testing.assert_array_equal(design.body, target)
        self.assertEqual(design.stats()["group_count"], 25)
        empty = decode_flat(np.zeros(125))
        self.assertFalse(valid_body(empty.body))
        self.assertEqual(empty.stats()["occupied_voxels"], 0)
        with self.assertRaises(ValueError):
            decode_flat(np.zeros(2))

    def test_physical_components_are_distinct_from_design_groups(self):
        body = np.zeros((5, 5), dtype=np.int64)
        body[0, 0] = body[-1, -1] = 3
        design = Design(body, np.arange(25).reshape(5, 5))
        stats = design.stats()
        self.assertEqual(stats["physical_connected_components"], 2)
        self.assertEqual(stats["group_count"], 25)
        self.assertEqual(stats["active_group_count"], 2)
        self.assertEqual(stats["actuator_group_count"], 2)
        self.assertFalse(valid_body(body))
        body[0, 1:] = 3
        body[1:, -1] = 3
        self.assertTrue(valid_body(body))


if __name__ == "__main__":
    unittest.main()
