import unittest
import numpy as np
from uavsim.directed_facility import DirectedWorld,train,rollout,WAIT,WORK
from uavsim.persistent_facility import IDLE


class DirectedFacilityTests(unittest.TestCase):
    def test_service_only_changes_recipient_and_requires_travel(self):
        w=DirectedWorld(3,1);w.dirt[:]=6;w.step([3,WAIT,WAIT])
        np.testing.assert_array_equal(w.dirt,[6,6,6])
        for _ in range(20):w.step([WAIT]*3)
        self.assertEqual(w.dirt[0],6);self.assertLess(w.dirt[1],6);self.assertEqual(w.dirt[2],6)
        self.assertGreater(w.transfers[0,1],0);self.assertEqual(np.count_nonzero(w.transfers),1)

    def test_self_eligibility(self):
        with self.assertRaises(ValueError):DirectedWorld(3,1).step([2,WAIT,WAIT])
        w=DirectedWorld(3,1,True);w.step([2,WAIT,WAIT]);self.assertEqual(w.cleans[0],1)

    def test_native_speed_and_accounting(self):
        w=DirectedWorld(6,4)
        for _ in range(500):
            old=w.pos.copy();a=np.full(6,WAIT)
            for i in np.flatnonzero(w.phase==IDLE):a[i]=2+(i+1)%6 if w.dirt[(i+1)%6]>=4 else WORK
            w.step(a);self.assertLessEqual(np.linalg.norm(w.pos-old,axis=1).max(),1.50001)
        np.testing.assert_allclose(w.total,4*w.jobs-.4*w.cleans)
        self.assertGreater(w.jobs.sum(),20);self.assertGreater(w.transfers.sum(),0)

    def test_learning_reproducibility(self):
        for selection in ('learned','random'):
            a,ca=train(3,10,False,selection,steps=500)
            b,cb=train(3,10,False,selection,steps=500)
            np.testing.assert_array_equal(a,b);self.assertEqual(ca,cb)
            w=rollout(a,30,False,selection,seconds=100)
            np.testing.assert_allclose(w.total,4*w.jobs-.4*w.cleans)


if __name__=='__main__':unittest.main()
