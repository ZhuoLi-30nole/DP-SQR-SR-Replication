"""Focused regression checks for the new design and budget adapters."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.special import ndtri

from simulation_redesign.design import EXPERIMENTS, scenarios, sample, truth
from simulation_redesign.fit import metrics, screening_scores
from simulation_redesign.runner import run_batch
from simulation_redesign.run_simulations import (can_skip, checkpoint, reuse_main,
                                                 run_tasks, save_result, scenario_id)


CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


class RedesignTests(unittest.TestCase):
    def test_grids_and_truth(self):
        self.assertEqual([len(scenarios(e, CONFIG)) for e in EXPERIMENTS],
                         [24, 18, 6, 3, 2, 18, 8, 15, 8, 6, 4, 4])
        for tau in (.25, .5, .75):
            s = dict(scenarios("main", CONFIG)[0], tau=tau, p=10)
            self.assertEqual(len(np.flatnonzero(truth(s)[1:])), 5)
            X, y = sample(s, 200, 42)
            q = ndtri(tau)
            scale = 1 + (.25*X[:, 1]+.5*X[:, 5])/np.sqrt(3)
            location = 1+X[:, 1:5].sum(axis=1)+.8*X[:, 5]
            np.testing.assert_allclose(X @ truth(s), location+q*scale)
            self.assertTrue(np.all((scale >= .25) & (scale <= 1.75)))
            self.assertTrue(np.all(X[:, 0] == 1))
            self.assertEqual(X.shape, (200, 10))
            self.assertFalse(np.array_equal(sample(s, 200, 43)[0], X))
            self.assertTrue(np.isfinite(y).all())
            weak = truth(dict(s, dgp="weak"))
            self.assertEqual(weak[5] == 0., tau == .5)
        self.assertEqual(np.count_nonzero(truth(scenarios("suppressor", CONFIG)[0])), 1)

    def test_squared_score_ties_and_one_replacement(self):
        original = np.random.default_rng(6)
        X = original.integers(-3, 4, size=(19, 12)).astype(float)
        y = original.integers(-4, 5, 19).astype(float)
        for tau in (.25, .5, .75):
            w = np.full(len(y), tau)
            w[np.argsort(y, kind="stable")[:int(np.ceil(len(y)*tau))-1]] -= 1
            expected = np.mean([[(w[X[:, j] < level].sum()/len(y))**2 for level in X[:, j]]
                                for j in range(X.shape[1])], axis=1)
            np.testing.assert_allclose(screening_scores("integrated", X, y, tau)[0], expected)
            for _ in range(10):
                X2, y2 = X.copy(), y.copy()
                i = original.integers(len(y))
                X2[i], y2[i] = original.integers(-3, 4, 12), original.integers(-4, 5)
                for kind in ("rank", "integrated", "product"):
                    a, cap = screening_scores(kind, X, y, tau)
                    b, _ = screening_scores(kind, X2, y2, tau)
                    self.assertLessEqual(np.max(np.abs(a-b)), cap+1e-13)

    def test_stable_loss_and_decomposition(self):
        X = np.ones((2, 3))
        y = np.array([1e100, 1e100])
        beta, true = np.array([0., 1., 0.]), np.array([0., 0., 2.])
        row = metrics(beta, np.array([0, 1]), np.array([0, 1]), true, X, y, .5, 1)
        self.assertEqual(row["excess_ql"], .5)
        self.assertEqual(row["squared_error"], 5)
        self.assertEqual(row["selected_sq_error"], 1)
        self.assertEqual(row["omission_sq_error"], 4)

    def test_paired_branches_and_accounting(self):
        for name in ("main", "screening", "support_a", "support_b"):
            cells = scenarios(name, CONFIG)
            chosen = next(s for s in cells if s["rho"] == .3 and s["tau"] == .5
                          and s["epsilon"] == 1. and s["n"] == 10000)
            task = dict(config=CONFIG, experiment=name, mode="smoke", rep=0,
                        scenario=dict(chosen, n=60, p=24, test_n=30, _smoke_steps=4),
                        scenario_id="test", config_hash="test", code_version="test", attempt=1)
            rows = run_batch(task)["rows"]
            self.assertEqual(len({r["train_seed"] for r in rows}), 1)
            self.assertEqual(len({r["test_seed"] for r in rows}), 1)
            self.assertNotEqual(rows[0]["train_seed"], rows[0]["test_seed"])
            for row in rows:
                self.assertEqual(row["status"], "ok", row.get("error"))
                self.assertIn(0, row["selected"])
                self.assertLessEqual(row["privacy"]["actual_epsilon"], row["epsilon"]+1e-12)
                self.assertLessEqual(row["privacy"]["actual_delta"], row["delta"]+1e-12)
            if name.startswith("support_"):
                self.assertTrue(all(r["trajectory"][0] == rows[0]["trajectory"][0] for r in rows))
                self.assertEqual({r["initializer_seed"] for r in rows}, {rows[0]["initializer_seed"]})
            if name == "support_b":
                for row, expected in zip(rows, (0, 1, 3, 4)):
                    stages = row["privacy"]["stages"]
                    self.assertEqual(len(stages[-1]["scheduled_steps"]), expected)
                    self.assertEqual(stages[-1]["signed_value_calls"], 4*task["scenario"]["s"])


    def test_all_checkpoints_complete(self):
        run_tasks([], 0, self.fail)

    def test_checkpoint_retry_and_main_reuse(self):
        original = next(s for s in scenarios("main", CONFIG)
                        if s["rho"] == .3 and s["tau"] == .5 and s["epsilon"] == 1.)
        original.update(n=60, p=24, test_n=30, _smoke_steps=4)
        task = dict(experiment="main", mode="smoke", config=CONFIG, scenario=original,
                    config_hash="main", code_version="test",
                    scenario_id=scenario_id(original), rep=0, attempt=1)
        payload = run_batch(task)
        alias_scenario = dict(original, noise="gaussian", reuse_main=True)
        alias = dict(task, experiment="tails", scenario=alias_scenario, config_hash="tails",
                     scenario_id=scenario_id(alias_scenario))
        with TemporaryDirectory() as temp:
            out = Path(temp)
            artificial = dict(payload, rows=[row.copy() for row in payload["rows"]])
            artificial["rows"][0].update(status="execution_error", error="test injection")
            save_result(out, task, artificial)
            self.assertFalse(can_skip(json.loads(checkpoint(out, task).read_text())))
            self.assertIsNone(reuse_main(alias, out))
            save_result(out, dict(task, attempt=2), payload)
            self.assertTrue(can_skip(json.loads(checkpoint(out, task).read_text())))
            self.assertTrue(checkpoint(out, task).with_suffix(".attempt-1.json").exists())
            replay = reuse_main(alias, out)
            self.assertEqual(len(replay["rows"]), 4)
            self.assertTrue(all(r["experiment_id"] == "tails" for r in replay["rows"]))
            self.assertTrue(all(r["reused_config_hash"] == "main" for r in replay["rows"]))
            self.assertEqual(replay["rows"][0]["coefficients_on_support"],
                             payload["rows"][0]["coefficients_on_support"])


if __name__ == "__main__":
    unittest.main()
