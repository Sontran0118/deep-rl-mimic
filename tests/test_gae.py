import unittest

import numpy as np

from deepmimic.rl.gae import compute_gae, normalize_advantages


def col(*xs):
    return np.array(xs, dtype=np.float64)[:, None]


class GAETests(unittest.TestCase):
    def test_hand_built_five_step_episode_with_lambda_one(self):
        # With lam = 1 and V = 0 the targets are plain discounted returns.
        r = col(1, 2, 3, 4, 5)
        zeros = np.zeros_like(r)
        term = col(0, 0, 0, 0, 1).astype(bool)
        adv, ret = compute_gae(r, zeros, zeros, term, ~np.ones_like(term), gamma=0.5, lam=1.0)
        expected = col(1 + 0.5 * 2 + 0.25 * 3 + 0.125 * 4 + 0.0625 * 5,
                       2 + 0.5 * 3 + 0.25 * 4 + 0.125 * 5,
                       3 + 0.5 * 4 + 0.25 * 5,
                       4 + 0.5 * 5,
                       5)
        np.testing.assert_allclose(ret, expected)
        np.testing.assert_allclose(adv, expected)

    def test_hand_built_episode_with_values_and_lambda(self):
        gamma, lam = 0.9, 0.8
        r, v = col(1, 0, 2, 1, 3), col(0.5, 1.0, 1.5, 2.0, 2.5)
        nv = col(1.0, 1.5, 2.0, 2.5, 9.0)  # last next-value is ignored (terminated)
        term = col(0, 0, 0, 0, 1).astype(bool)
        adv, ret = compute_gae(r, v, nv, term, np.zeros_like(term), gamma, lam)
        deltas = [r[t, 0] + gamma * nv[t, 0] - v[t, 0] for t in range(4)] + [r[4, 0] - v[4, 0]]
        expected, running = [], 0.0
        for d in reversed(deltas):
            running = d + gamma * lam * running
            expected.append(running)
        np.testing.assert_allclose(adv[:, 0], expected[::-1])
        np.testing.assert_allclose(ret, adv + v)

    def test_truncation_bootstraps_but_termination_does_not(self):
        r, v, nv = col(1.0), col(0.0), col(10.0)
        _, ret_trunc = compute_gae(r, v, nv, col(0).astype(bool), col(1).astype(bool), 0.9, 0.95)
        _, ret_term = compute_gae(r, v, nv, col(1).astype(bool), col(0).astype(bool), 0.9, 0.95)
        self.assertAlmostEqual(ret_trunc[0, 0], 1.0 + 0.9 * 10.0)
        self.assertAlmostEqual(ret_term[0, 0], 1.0)

    def test_recursion_stops_at_episode_boundary(self):
        # Two episodes back to back in one env: the second must not leak into the first.
        r = col(1, 1, 100, 100)
        zeros = np.zeros_like(r)
        trunc = col(0, 1, 0, 0).astype(bool)
        adv, _ = compute_gae(r, zeros, zeros, np.zeros_like(trunc), trunc, 0.9, 0.9)
        self.assertAlmostEqual(adv[0, 0], 1 + 0.9 * 0.9 * 1)
        self.assertAlmostEqual(adv[1, 0], 1.0)

    def test_parallel_envs_are_independent(self):
        rng = np.random.default_rng(0)
        r, v, nv = (rng.normal(size=(6, 3)) for _ in range(3))
        term = rng.random((6, 3)) < 0.2
        trunc = (rng.random((6, 3)) < 0.2) & ~term
        adv, _ = compute_gae(r, v, nv, term, trunc)
        for n in range(3):
            single, _ = compute_gae(r[:, n:n + 1], v[:, n:n + 1], nv[:, n:n + 1],
                                    term[:, n:n + 1], trunc[:, n:n + 1])
            np.testing.assert_allclose(adv[:, n:n + 1], single)

    def test_normalize(self):
        out = normalize_advantages(np.array([[1.0, 2.0], [3.0, 6.0]]))
        self.assertAlmostEqual(out.mean(), 0.0)
        self.assertAlmostEqual(out.std(), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
