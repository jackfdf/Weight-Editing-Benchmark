"""No downloads or existing images/checkpoints are required for these tests."""

import copy
import unittest
import torch
from weightbench.catalog import audit, catalog
from weightbench.common import SPLITS
from weightbench.editors import tensor
from weightbench.metrics import rate, history, composition
from weightbench.structured import evaluate
from weightbench.structured_net import SlotNet, GRID, SLOTS, edit, corrupt
from weightbench.run import validate


def part(split="public"):
    return list(catalog(split, "independent-test-" + split))


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_size_and_containment(self):
        rows = [r for s in SPLITS for r in part(s)]
        stats = audit(rows)
        self.assertEqual(
            (stats["tasks"], stats["instances"], stats["linked"], stats["episodes"]),
            (400, 1200, 100, 20),
        )
        chain = next(t for t in rows if t["episode"])
        chain["split"] = "dev"
        with self.assertRaises(ValueError):
            audit(rows)

    def test_permutation_invariance_of_corpus(self):
        rows = [r for s in SPLITS for r in part(s)]
        self.assertEqual(audit(rows), audit(list(reversed(rows))))
        with self.assertRaises(ValueError):
            audit(rows[:-1] + [rows[0]])

    def test_denominator_is_not_imputed(self):
        self.assertIsNone(rate(0, 0))
        with self.assertRaises(ValueError):
            rate(2, 1)
        none = torch.tensor([False, False])
        some = torch.tensor([True, False])
        z = composition(none, some, none)
        self.assertEqual(z["lucky"], 1)
        self.assertIsNone(z["conditional"])
        with self.assertRaises(ValueError):
            composition(some, some, none)

    def test_forgetting_requires_an_initial_hit(self):
        y = torch.tensor([True, False])
        n = torch.tensor([False, False])
        both = torch.tensor([True, True])
        r = history([[y], [n, n], [both, both, both]])
        self.assertEqual(
            (r["history_eligible"], r["history_kept"], r["lost_once"], r["restored"]), (1, 1, 1, 1)
        )

    def test_protected_edit_and_physical_damage(self):
        table = torch.arange(SLOTS)[:, None] + GRID.long()
        m = SlotNet(93).fit(table)
        w = m.hidden.weight.clone()
        corrupt(m, 0)
        self.assertFalse(torch.equal(w, m.hidden.weight))
        self.assertTrue(torch.equal(m(GRID, [1]), table[1]))
        edit(m, "protected", 0, torch.tensor([0, 3, 5]), torch.tensor([0, 6, 10]))
        self.assertTrue(torch.equal(m(GRID, [0]), 2 * GRID.long()))
        for slot in range(1, SLOTS):
            self.assertTrue(torch.equal(m(GRID, [slot]), table[slot]))

    def test_rollback_cannot_be_solved_by_ignoring_updates(self):
        group = [t for t in part() if t["episode"] == "shop-01"]
        results = list(evaluate(group))
        counts = validate(group, results)
        self.assertEqual(dict(counts), {"main": 45, "reference": 36})
        for r in results:
            if r["family"] == "G3" and r["mode"] == "main":
                if r["method"] == "unchanged":
                    self.assertEqual(r["rollback_value"], r["rollback_n"])
                    self.assertEqual(r["target"], 0.0)
                if r["method"] == "protected":
                    self.assertTrue(r["all_pass"])
        with self.assertRaises(ValueError):
            validate(group, results + [results[-1]])
        bad = copy.deepcopy(results)
        bad[0].update(correct=2, total=1, target=2)
        with self.assertRaises(ValueError):
            validate(group, bad)

    def test_latest_version_is_not_forgetting(self):
        group = [t for t in part() if t["episode"] == "clock-01"]
        result = list(evaluate(group))
        for r in result:
            if r["family"] == "F2":
                self.assertEqual(r["superseded"], 4)
                self.assertEqual(len(r["trace"]), 5)
                self.assertNotIn("history_eligible", r)

    def test_reference_and_continuous_start_differ(self):
        group = [t for t in part() if t["episode"] == "shop-01"]
        result = [r for r in evaluate(group) if r["family"] == "E4" and r["method"] == "unchanged"]
        self.assertTrue(all(r["target"] == int(r["mode"] == "reference") for r in result))

    def test_submission_is_checked(self):
        w = torch.ones(3, 4)
        for bad in (torch.ones(4, 3), torch.full_like(w, float("nan")), None):
            with self.assertRaises(ValueError):
                tensor(bad, w)

    def test_language_solver_causality(self):
        from pilot.extended_readout import dual, fit

        g = torch.Generator().manual_seed(256)
        k = torch.randn(8, 40, generator=g)
        r = torch.randn(8, 12, generator=g)
        bg = torch.randn(24, 40, generator=g)
        for method in ("direct", "protected"):
            solve = lambda n: fit(k[:n], r[:n], dual(k[:n], bg), method, list(range(n)))
            d, u = solve(8)
            for n in (1, 3, 6):
                dn, un = solve(n)
                self.assertTrue(torch.allclose(d[:, :n] @ u[:n], dn @ un, atol=1e-5))
            if method == "protected":
                self.assertTrue(torch.allclose((k @ d) @ u, r, atol=1e-5))

    def test_image_reindex(self):
        from weightbench.vision_data import reindex
        from weightbench.vision_models import network

        m = network("MNIST", "cnn").eval().requires_grad_(False)
        x = torch.randn(5, 1, 28, 28)
        pred = m(x)
        cols = reindex(m, {"seed": 73}, 0)
        self.assertFalse(torch.equal(cols, torch.arange(len(cols))))
        self.assertTrue(torch.allclose(pred, m(x), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
