import unittest
import numpy as np
from uavsim.persistent_facility import Config,STATES
from uavsim.private_local_history import train as reference
from uavsim.private_history_adaptation import train


class HistoryAdaptationTests(unittest.TestCase):
    def test_identical_all_learning_path(self):
        cfg=Config()
        for history in (False,True):
            q=np.zeros((3,STATES*(12 if history else 1),3))
            actual,_=train(cfg,18,q,[True]*3,history,steps=600)
            expected,_,_=reference(cfg,18,history,steps=600)
            np.testing.assert_array_equal(actual,expected)
            self.assertEqual(np.count_nonzero(q),0)

    def test_frozen_partners_keep_all_values(self):
        q=np.random.default_rng(2).normal(size=(3,STATES*12,3))
        result,_=train(Config(),18,q,[True,False,False],True,steps=600)
        np.testing.assert_array_equal(result[1:],q[1:])


if __name__=='__main__':unittest.main()
