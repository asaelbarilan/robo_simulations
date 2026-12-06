import unittest
import numpy as np
from uavsim.persistent_facility import Config,STATES,CLEAN,WORK
from uavsim.partner_response_audit import branch


class ResponseAuditTests(unittest.TestCase):
    def test_intervention_cost_and_frozen_values(self):
        q=np.zeros((3,STATES*12,3))
        out,yes=branch(Config(),q,10,0,CLEAN,False,steps=30)
        _,no=branch(Config(),q,10,0,WORK,False,steps=30)
        self.assertAlmostEqual(yes['initial_reward'][0]-no['initial_reward'][0],-.4)
        np.testing.assert_array_equal(out,q)

    def test_only_partners_update_and_reproducible(self):
        q=np.zeros((3,STATES*12,3))
        a,ra=branch(Config(),q,10,0,CLEAN,True,steps=100)
        b,rb=branch(Config(),q,10,0,CLEAN,True,steps=100)
        np.testing.assert_array_equal(a[0],q[0]);np.testing.assert_array_equal(a,b)
        self.assertEqual(ra,rb);self.assertGreater(np.count_nonzero(a[1:]),0)
        self.assertEqual(np.count_nonzero(q),0)


if __name__=='__main__':unittest.main()
