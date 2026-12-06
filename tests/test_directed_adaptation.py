import unittest
import numpy as np
from uavsim.directed_adaptation import train
from uavsim.directed_facility import train as original


class AdaptationTests(unittest.TestCase):
    def test_mask_preserves_frozen_and_input(self):
        q=np.zeros((3,7,3,4,2,3));q[1:]=.2
        before=q.copy();out,curve=train(q,[True,False,False],42,'learned',500)
        np.testing.assert_array_equal(q,before)
        np.testing.assert_array_equal(out[1:],before[1:])
        self.assertTrue(np.any(out[0]!=q[0]))
        m=curve[-1];np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']))

    def test_matches_original_full_schedule(self):
        # Full 30k budget gives the same exploration decay as the pilot.
        for method in ['random','learned']:
            q,c=original(2,99,False,method)
            a,b=train(np.zeros_like(q),[True,True],99,method)
            np.testing.assert_array_equal(q,a);self.assertEqual(c,b)


if __name__=='__main__':unittest.main()
