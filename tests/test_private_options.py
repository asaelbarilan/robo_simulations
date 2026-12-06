import unittest
import numpy as np
from uavsim.private_options import target, train
from uavsim.persistent_facility import Config, rollout


class PrivateOptionsTests(unittest.TestCase):
    def test_duration_discount(self):
        self.assertAlmostEqual(target([-.4, 0, 4], .5, 8), -.4+1+1)

    def test_private_training_accounting_and_reproducibility(self):
        cfg = Config()
        a, ca = train(cfg, 17, 600)
        b, cb = train(cfg, 17, 600)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(ca, cb)
        for row in ca:
            np.testing.assert_allclose(row['material'], 4*np.array(row['jobs'])-.4*np.array(row['cleans']))
        w = rollout(cfg, a, 88, 100)
        np.testing.assert_allclose(w.total, 4*w.jobs-.4*w.cleans)

    def test_no_social_reward_parameter(self):
        import inspect
        self.assertNotIn('alpha', inspect.signature(train).parameters)


if __name__ == '__main__':
    unittest.main()
