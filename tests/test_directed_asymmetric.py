import unittest
import numpy as np
from uavsim.directed_asymmetric import train
from uavsim.directed_schedule import train as scalar


class AsymmetricTests(unittest.TestCase):
    def test_uniform_masks_match_scalar_schedules(self):
        for method in ['random','learned']:
            for high in [False,True]:
                q=np.zeros((3,7,3,4,2,3))
                a,c=train(q,[True]*3,54,method,[high]*3,1000)
                b,d=scalar(q,[True]*3,54,method,1000,epsilon=None if high else .05)
                np.testing.assert_array_equal(a,b);self.assertEqual(c,d)

    def test_mixed_mask_reproducibility(self):
        q=np.zeros((3,7,3,4,2,3))
        a,c=train(q,[True]*3,55,'learned',[True,False,False],1000)
        b,d=train(q,[True]*3,55,'learned',[True,False,False],1000)
        np.testing.assert_array_equal(a,b);self.assertEqual(c,d)
        with self.assertRaises(ValueError):train(q,[True]*3,55,'learned',[True],1)


if __name__=='__main__':unittest.main()
