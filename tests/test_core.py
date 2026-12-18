import unittest
from collections import defaultdict

from retree_lab.core import (Policy, World, build_tree, count_nodes,
                             evaluate, run_episode, run_round)


class TestTree(unittest.TestCase):
    def test_budget_respected(self):
        world = World(seed=0)
        for budget in (1, 4, 16, 64):
            root = build_tree(world, (0, 8), budget)
            self.assertEqual(count_nodes(root), budget)

    def test_children_are_top_draft(self):
        world = World(seed=1, sigma=0.5)
        root = build_tree(world, (3, 5), 16)
        top = set(world.q_rank((3, 5))[:8])
        self.assertTrue(set(root.children) <= top)

    def test_deterministic(self):
        a = evaluate(policy=Policy(recover=True, tau=0.5, min_freq=1))
        b = evaluate(policy=Policy(recover=True, tau=0.5, min_freq=1))
        self.assertEqual(a, b)


class TestBaselineExact(unittest.TestCase):
    def test_baseline_equals_greedy_oracle(self):
        world = World(seed=2, sigma=1.5)
        ep = run_episode(world, (0, 8), 16, Policy(), max_tokens=200)
        oracle = world.greedy_rollout((0, 8), 200)
        self.assertEqual(ep["tokens"], oracle)
        self.assertEqual(ep["token_match"], 1.0)

    def test_perfect_draft_long_acceptance(self):
        # sigma=0: draft = target (khác nhiệt độ), cây chứa đường greedy.
        world = World(seed=0, sigma=0.0)
        ep = run_episode(world, (0, 8), 64, Policy(), max_tokens=128)
        self.assertGreaterEqual(ep["accepted_per_round"], 3.5)
        self.assertEqual(ep["token_match"], 1.0)


class TestRecoveryGuards(unittest.TestCase):
    def test_tau_at_least_one_never_recovers(self):
        # p(s) < p(t*) luôn đúng tại mismatch nên tau>=1 tắt hẳn recovery.
        r = evaluate(policy=Policy(recover=True, tau=1.0, min_freq=0))
        b = evaluate(policy=Policy())
        self.assertEqual(r["recoveries"], 0.0)
        self.assertAlmostEqual(r["accepted_per_round"],
                               b["accepted_per_round"])

    def test_huge_min_freq_never_recovers(self):
        r = evaluate(policy=Policy(recover=True, tau=0.0, min_freq=10 ** 9))
        self.assertEqual(r["recoveries"], 0.0)

    def test_recovery_increases_length_and_breaks_exactness(self):
        r = evaluate(policy=Policy(recover=True, tau=0.3, min_freq=0))
        b = evaluate(policy=Policy())
        self.assertGreater(r["accepted_per_round"], b["accepted_per_round"])
        self.assertLess(r["token_match"], 1.0)
        self.assertGreater(r["recoveries"], 0.0)

    def test_stats_recorded_at_mismatch(self):
        world = World(seed=0, sigma=2.0)
        stats = defaultdict(int)
        run_round(world, (0, 8), 16, Policy(), stats)
        self.assertTrue(len(stats) > 0)
        self.assertTrue(all(v >= 1 for v in stats.values()))

    def test_max_recoveries_cap(self):
        world = World(seed=0, sigma=1.5)
        stats = defaultdict(int)
        _, info = run_round(world, (0, 8), 64,
                            Policy(recover=True, tau=0.0, min_freq=0,
                                   max_recoveries=1), stats)
        self.assertLessEqual(info["recoveries"], 1)

    def test_oracle_cluster_preserves_cluster_match_better(self):
        full = evaluate(policy=Policy(recover=True, tau=0.3, min_freq=0))
        oracle = evaluate(policy=Policy(recover=True, tau=0.3, min_freq=0,
                                        oracle_cluster=True))
        self.assertGreaterEqual(oracle["cluster_match"],
                                full["cluster_match"])


class TestStopGuard(unittest.TestCase):
    def test_guard_terminates(self):
        r = evaluate(policy=Policy(recover=True, tau=0.0, min_freq=0,
                                   guard=True),
                     stop=True, max_tokens=512)
        self.assertGreater(r["stop_rate"], 0.5)

    def test_no_guard_overruns_more(self):
        guarded = evaluate(policy=Policy(recover=True, tau=0.0, min_freq=0,
                                         guard=True),
                           stop=True, max_tokens=512)
        unguarded = evaluate(policy=Policy(recover=True, tau=0.0, min_freq=0,
                                           guard=False),
                             stop=True, max_tokens=512)
        self.assertGreater(unguarded["length"], guarded["length"] * 1.3)


class TestSweeps(unittest.TestCase):
    def test_larger_budget_longer_acceptance(self):
        small = evaluate(budget=4, policy=Policy())
        large = evaluate(budget=64, policy=Policy())
        self.assertGreater(large["accepted_per_round"],
                           small["accepted_per_round"])

    def test_worse_draft_shorter_acceptance(self):
        good = evaluate(sigma=0.5, policy=Policy())
        bad = evaluate(sigma=3.0, policy=Policy())
        self.assertGreater(good["accepted_per_round"],
                           bad["accepted_per_round"])

    def test_higher_tau_fewer_recoveries(self):
        loose = evaluate(policy=Policy(recover=True, tau=0.1, min_freq=0))
        strict = evaluate(policy=Policy(recover=True, tau=0.9, min_freq=0))
        self.assertGreater(loose["recoveries"], strict["recoveries"])


if __name__ == "__main__":
    unittest.main()
