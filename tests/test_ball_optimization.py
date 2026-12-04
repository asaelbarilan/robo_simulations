import unittest
import numpy as np
from uavsim.ball_learning import train as original
from uavsim.ball_optimization import train, AdamAscent
from uavsim.ball_relay import BallConfig


class OptimizerTests(unittest.TestCase):
    def test_sgd_matches_original_exactly(self):
        a=original(BallConfig(),.5,42,episodes=8)
        b=train(BallConfig(),.5,42,episodes=8,optimizer='sgd')
        np.testing.assert_array_equal(a[0],b[0])
        np.testing.assert_array_equal(a[1],b[1])
        self.assertEqual(a[2],b[2])

    def test_adam_bias_correction_constant_gradient(self):
        opt=AdamAscent()
        g=np.array([2.,-.001,0.])
        expected=g/(np.abs(g)+1e-8)
        for _ in range(10):np.testing.assert_allclose(opt.step(g),expected)

    def test_adam_finite_reproducible(self):
        a=train(BallConfig(),0,42,episodes=8,optimizer='adam')
        b=train(BallConfig(),0,42,episodes=8,optimizer='adam')
        self.assertTrue(np.isfinite(a[0]).all())
        np.testing.assert_array_equal(a[0],b[0])
        self.assertEqual(a[2],b[2])
