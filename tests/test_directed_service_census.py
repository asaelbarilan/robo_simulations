import unittest
import numpy as np
from uavsim.directed_service_census import census


class CensusTests(unittest.TestCase):
    def test_detects_possible_service_and_counts_choices(self):
        q=np.zeros((3,7,3,4,2,3));q[0,...,2]=10;q[1:,...,0]=10
        r=census(q,5,'learned',0,steps=100,horizons=(1,100))
        self.assertTrue(r['focal_feasible_event']);self.assertLess(r['initial']['dirt'][0],6)
        c=np.array(r['counts']);np.testing.assert_array_equal(c[:,0],c[:,2]+c[:,4]+c[:,6]);np.testing.assert_array_equal(c[:,1],c[:,3]+c[:,5]+c[:,7])
        self.assertEqual(c[:,2:4].sum(),len(r['events']))
        work=r['arms']['work'][0]['metrics'];self.assertEqual(work['blocked'][0],r['initial']['blocked'][0])
        self.assertAlmostEqual(work['dirt'][0],r['initial']['dirt'][0]+1)

    def test_no_service_is_not_forced(self):
        q=np.zeros((3,7,3,4,2,3));q[...,0]=10
        r=census(q,5,'learned',0,steps=100,horizons=(1,100))
        self.assertFalse(r['focal_feasible_event']);self.assertEqual(r['events'],[])


if __name__=='__main__':unittest.main()
