import unittest
import numpy as np
from uavsim.persistent_facility import Config,STATES
from uavsim.private_partner_adaptation import train


class AdaptationTests(unittest.TestCase):
    def test_frozen_partners_and_input_are_immutable(self):
        q=np.zeros((3,STATES,3));q[1:,:,0]=.1
        saved=q.copy()
        result,_=train(Config(),7,q,[True,False,False],steps=600)
        np.testing.assert_array_equal(q,saved)
        np.testing.assert_array_equal(result[1:],q[1:])
        self.assertGreater(np.count_nonzero(result[0]),0)

    def test_no_learning_when_all_frozen(self):
        q=np.random.default_rng(4).normal(size=(3,STATES,3))
        result,_=train(Config(),7,q,[False]*3,steps=100)
        np.testing.assert_array_equal(result,q)

    def test_exploration_control_preserves_frozen_values(self):
        from uavsim.private_partner_exploration import train as control
        q=np.zeros((3,STATES,3));q[1:,:,0]=.1
        a,_=train(Config(),7,q,[True,False,False],steps=200)
        b,_=control(Config(),7,q,[True,False,False],steps=200)
        np.testing.assert_array_equal(a,b)
        c,_=control(Config(),7,q,[True,False,False],steps=200,exploration_mask=[True]*3)
        np.testing.assert_array_equal(c[1:],q[1:])


if __name__=='__main__':unittest.main()
