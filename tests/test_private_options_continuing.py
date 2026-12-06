import unittest
import numpy as np
from uavsim.persistent_facility import Config
from uavsim.private_options import train as original
from uavsim.private_options_continuing import train


class ContinuingOptionsTests(unittest.TestCase):
    def test_delayed_personal_reward_updates_start_decision_only(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        class DelayedWorld:
            def __init__(self,cfg,seed):
                self.phase=np.array([0]);self.t=0
            def observations(self,show_activity):
                return np.array([0 if self.t==0 else 2 if self.t==3 else 1])
            def step(self,actions):
                reward=[-.4,0,4][self.t];self.t+=1
                self.phase[:]=0 if self.t==3 else 1
                return np.array([reward])
        with patch('uavsim.private_options_continuing.World',DelayedWorld):
            q,_,_=train(SimpleNamespace(agents=1),27,steps=3,gamma=.5,checkpoint_steps=())
        self.assertAlmostEqual(q.sum(),.08*(-.4+.5**2*4))
        self.assertEqual(np.count_nonzero(q),1)
        self.assertEqual(np.count_nonzero(q[0,1:]),0)

    def test_checkpoint_preserves_trajectory(self):
        cfg=Config(agents=3)
        expected,_=original(cfg,27,steps=600)
        q,curve,checkpoints=train(cfg,27,steps=900,exploration_steps=600,checkpoint_steps=(600,900))
        np.testing.assert_array_equal(expected,checkpoints[600])
        np.testing.assert_array_equal(q,checkpoints[900])
        self.assertFalse(np.shares_memory(q,checkpoints[900]))


if __name__=='__main__':unittest.main()
