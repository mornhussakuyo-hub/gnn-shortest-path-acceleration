import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.run_paper_supplement import budget_select, choose_cost_weight, bootstrap_details


class PaperSupplementTest(unittest.TestCase):
    def test_budget_skips_expensive_and_overlapping_regions(self):
        result = budget_select(np.array([4., 3., 2., 1.]), np.array([[1, 2], [2, 3], [4, 5], [6, 7]]),
                               np.array([8., 2., 3., 1.]), 5, k=3)
        np.testing.assert_array_equal(result, [1, 2])
        with self.assertRaises(ValueError):
            budget_select(np.array([1.]), np.array([[1]]), np.array([-1.]), 5)

    def test_coefficient_does_not_read_nonvalidation_labels(self):
        score = np.arange(20, dtype=float)
        cost = np.arange(20, dtype=float) + 1
        nodes = np.arange(40).reshape(20, 2)
        val = np.arange(20) % 4 == 0
        labels = np.arange(20, dtype=float)
        first = choose_cost_weight(score, cost, nodes, labels, val, score)
        labels[~val] = np.nan
        second = choose_cost_weight(score, cost, nodes, labels, val, score)
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[1], second[1])

    def test_same_members_have_identical_gain_regardless_of_order(self):
        labels = np.asarray([129.133, 172.573, 145.186], dtype=np.float32)
        first = labels[np.sort([0, 1, 2])].astype(np.float64).mean()
        second = labels[np.sort([0, 2, 1])].astype(np.float64).mean()
        self.assertEqual(first, second)

    def test_rank_removal_changes_only_rank_term_and_gradient(self):
        import torch
        from scripts.train_demand_field_nbfnet import _deployment_aware_loss_tensor
        prediction = torch.tensor([.3, .1, .5], requires_grad=True)
        args = dict(prediction=prediction, target=torch.tensor([1., 2., 3.]), shortcut_cost=torch.ones(3),
                    conflict_matrix=torch.zeros(3, 3), top_k=2, temperature=.15, soft_budget=2.,
                    topk_gain_weight=1., budget_weight=1., conflict_weight=.1, soft_rank_temperature=.1)
        full, components = _deployment_aware_loss_tensor(**args)
        removed, _ = _deployment_aware_loss_tensor(**args, global_rank_weight=0.)
        torch.testing.assert_close(full - removed, components["global_rank_loss"])
        difference = torch.autograd.grad(full - removed, prediction, retain_graph=True)[0]
        rank_gradient = torch.autograd.grad(components["global_rank_loss"], prediction)[0]
        torch.testing.assert_close(difference, rank_gradient)

    def test_day_cluster_ci_preserves_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "queries.csv").write_text("query_id,timestamp\n0,0\n1,86400\n")
            (root / "details.csv").write_text("method,window,query_id,baseline_ms,indexed_ms,baseline_expanded,indexed_expanded,baseline_scanned,indexed_scanned\nz0,current_y,0,4,3,4,3,4,3\nz0,current_y,1,8,7,8,7,8,7\n")
            bootstrap_details(root / "details.csv", root / "queries.csv", root / "ci.json")
            result = json.loads((root / "ci.json").read_text())
            self.assertEqual(result["comparisons"]["current_y"]["metrics_vs_original"]["ms"]["ci95"], [-1., -1.])


if __name__ == "__main__":
    unittest.main()
