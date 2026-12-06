import unittest
import numpy as np
from uavsim.directed_action_probe import first_service,probe


class ActionProbeTests(unittest.TestCase):
    def test_no_event_is_reported(self):
        q=np.zeros((3,7,3,4,2,3));q[...,0]=10
        self.assertIsNone(first_service(q,1,'learned',0,100))

    def test_immediate_cost_and_branch_accounting(self):
        q=np.zeros((3,7,3,4,2,3));q[0,...,2]=10;q[1:,...,0]=10
        before=q.copy();p=probe(q,2,'learned',0,horizons=(1,100))
        self.assertTrue(p['found']);self.assertEqual(p['time'],0)
        for d in p['differences']:
            if d['horizon']==1:
                self.assertAlmostEqual(d['increment']['own'],-.4)
                self.assertAlmostEqual(d['increment']['others'],0)
                self.assertEqual(d['increment'],d['discounted'])
        for rows in p['arms'].values():
            for row in rows:
                m=row['metrics'];np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']),atol=1e-8)
        np.testing.assert_array_equal(q,before)
        self.assertEqual(p,probe(q,2,'learned',0,horizons=(1,100)))


if __name__=='__main__':unittest.main()
