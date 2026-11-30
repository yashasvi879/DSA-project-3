"""
Unit Tests for Link Prediction Project
======================================
Verifies graph loading (adjacency list representation), Jaccard's coefficient,
BFS path counting, Katz's score, and output file generation on hand-calculated graphs.

Run with:
    python -m unittest test_link_prediction.py -v
"""

import os
import tempfile
import unittest

from link_prediction import (
    bfs_path_counts_from_source,
    compute_jaccard_scores,
    compute_katz_scores,
    count_edges,
    load_graph_adjacency_list,
    write_results_file,
)


class TestLinkPrediction(unittest.TestCase):
    def _load_from_text(self, content: str):
        """Helper to write temporary edge list text and load it as an adjacency list."""
        tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
        try:
            tmp.write(content)
            tmp.close()
            return load_graph_adjacency_list(tmp.name)
        finally:
            os.remove(tmp.name)

    def test_adjacency_list_ignores_weights_duplicates_and_self_loops(self):
        # Edges: (1, 2), (2, 3), duplicate (2, 1), self-loop (1, 1)
        data = """
        # Sample edge list
        1 2 15
        2 1 3
        1 1 99
        2 3 7
        """
        vertices, adj = self._load_from_text(data)
        self.assertEqual(vertices, [1, 2, 3])
        self.assertEqual(count_edges(adj), 2)
        self.assertEqual(adj[1], [2])
        self.assertEqual(adj[2], [1, 3])
        self.assertEqual(adj[3], [2])

    def test_jaccard_on_diamond_graph(self):
        # Diamond graph on vertices 1, 2, 3, 4:
        # Edges: (1,2), (1,3), (2,3), (2,4), (3,4)
        # Only nonexistent edge is <1, 4>.
        # Gamma(1) = {2, 3}, Gamma(4) = {2, 3} -> JC(1, 4) = 2 / 2 = 1.0
        data = """
        1 2 1
        1 3 1
        2 3 1
        2 4 1
        3 4 1
        """
        vertices, adj = self._load_from_text(data)
        jc_scores = compute_jaccard_scores(vertices, adj)
        self.assertEqual(len(jc_scores), 1)
        u, v, score = jc_scores[0]
        self.assertEqual((u, v), (1, 4))
        self.assertAlmostEqual(score, 1.0, places=9)

    def test_jaccard_on_asymmetric_graph(self):
        # Edges: (1,2), (1,3), (2,3), (2,4)
        # Nonexistent edges: <1, 4> and <3, 4>
        # Gamma(1) = {2, 3}, Gamma(4) = {2} -> |int|=1, |union|=2 -> JC(1,4) = 0.5
        # Gamma(3) = {1, 2}, Gamma(4) = {2} -> |int|=1, |union|=2 -> JC(3,4) = 0.5
        data = """
        1 2 4
        1 3 2
        2 3 8
        2 4 5
        """
        vertices, adj = self._load_from_text(data)
        jc_scores = compute_jaccard_scores(vertices, adj)
        self.assertEqual(len(jc_scores), 2)
        self.assertAlmostEqual(jc_scores[0][2], 0.5, places=9)
        self.assertAlmostEqual(jc_scores[1][2], 0.5, places=9)

    def test_bfs_path_counts_and_katz_on_cycle_c4(self):
        # 4-cycle: 1 - 2 - 3 - 4 - 1
        # Nonexistent edges: <1, 3> and <2, 4>
        # Between 1 and 3 in C4:
        #   l=2: 1-2-3 and 1-4-3 -> 2 paths
        #   l=3: 0 paths (bipartite!)
        #   l=4: 2^3 = 8 paths (at each step from 1: 2 choices -> 4 choices -> 8)
        #   l=5: 0 paths
        #   l=6: 32 paths
        # KS_0.1(1, 3) = 2*(0.1^2) + 8*(0.1^4) + 32*(0.1^6)
        #              = 0.02 + 0.0008 + 0.000032 = 0.020832
        data = """
        1 2 1
        2 3 1
        3 4 1
        4 1 1
        """
        vertices, adj = self._load_from_text(data)
        counts = bfs_path_counts_from_source(1, adj, max_length=6)
        self.assertEqual(counts[2].get(3, 0), 2)
        self.assertEqual(counts[3].get(3, 0), 0)
        self.assertEqual(counts[4].get(3, 0), 8)
        self.assertEqual(counts[5].get(3, 0), 0)
        self.assertEqual(counts[6].get(3, 0), 32)

        katz_scores = compute_katz_scores(vertices, adj, beta=0.1, max_length=6)
        self.assertEqual(len(katz_scores), 2)
        expected = 2 * (0.1 ** 2) + 8 * (0.1 ** 4) + 32 * (0.1 ** 6)
        self.assertAlmostEqual(katz_scores[0][2], expected, places=10)
        self.assertAlmostEqual(katz_scores[1][2], expected, places=10)

    def test_disconnected_components_included_with_zero_score(self):
        # Component A: 1-2, Component B: 3-4
        # Nonexistent edges: <1,3>, <1,4>, <2,3>, <2,4> -> all score 0.0
        data = """
        1 2 1
        3 4 1
        """
        vertices, adj = self._load_from_text(data)
        jc = compute_jaccard_scores(vertices, adj)
        ks = compute_katz_scores(vertices, adj, beta=0.1, max_length=6)
        self.assertEqual(len(jc), 4)
        self.assertEqual(len(ks), 4)
        self.assertTrue(all(score == 0.0 for _, _, score in jc))
        self.assertTrue(all(score == 0.0 for _, _, score in ks))

    def test_write_results_file_format(self):
        sample = [(1, 4, 0.75), (2, 5, 0.5), (3, 6, 0.25)]
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = os.path.join(tmpdir, "Jaccard.txt")
            write_results_file(out_file, "Jaccard Coefficient", sample, k=2)
            with open(out_file, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]
            # 2 header lines + 2 data lines
            self.assertEqual(len(lines), 4)
            self.assertTrue(lines[2].startswith("1\t1\t4\t0.7500000000"))
            self.assertTrue(lines[3].startswith("2\t2\t5\t0.5000000000"))


if __name__ == "__main__":
    unittest.main()
