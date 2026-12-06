import unittest
import numpy as np
from uavsim.directed_schedule import train
from uavsim.directed_adaptation import train as legacy


class ScheduleTests(unittest.TestCase):
    def test_legacy_equivalence(self):
        for method in ['random','learned']:
            q=np.zeros((3,7,3,4,2,3))
            a,c=train(q,[True]*3,51,method,1000)
            b,d=legacy(q,[True]*3,51,method,1000)
            np.testing.assert_array_equal(a,b);self.assertEqual(c,d)

    def test_constant_schedule_reproducible_and_masked(self):
        q=np.zeros((3,7,3,4,2,3));q[1:]=.4
        a,c=train(q,[True,False,False],52,'learned',1000,epsilon=.05)
        b,d=train(q,[True,False,False],52,'learned',1000,epsilon=.05)
        np.testing.assert_array_equal(a,b);self.assertEqual(c,d)
        np.testing.assert_array_equal(q[1:],a[1:])
        self.assertTrue(np.any(a[0]!=q[0]))
        m=c[-1];np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']),atol=1e-8)


if __name__=='__main__':unittest.main()
