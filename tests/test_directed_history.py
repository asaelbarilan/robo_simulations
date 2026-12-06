import unittest
import numpy as np
from uavsim.directed_history import Memory,train,rollout
from uavsim.directed_facility import DirectedWorld
from uavsim.directed_schedule import train as original


class HistoryTests(unittest.TestCase):
    def test_memory_only_uses_own_observed_load_and_action(self):
        w=DirectedWorld(3,1);m=Memory(3,True);self.assertEqual(m.context(w,0),10)
        w.dirt[0]=4;m.start(w,0,4);w.dirt[0]=2
        self.assertEqual(m.context(w,0),6)
        w.dirt[1:]=6;self.assertEqual(m.context(w,0),6)
        w.dirt[0]=5;self.assertEqual(m.context(w,0),8)

    def test_no_history_matches_pinned_learner(self):
        for method in ['random','learned']:
            q,c,_=train(3,61,method,False,1000)
            a,b=original(np.zeros((3,7,3,4,2,3)),[True]*3,61,method,1000)
            np.testing.assert_array_equal(q[:,0],a);self.assertEqual(c,b)

    def test_history_reproducible_and_accounted(self):
        q,c,_=train(3,62,'learned',True,1000)
        a,b,_=train(3,62,'learned',True,1000)
        np.testing.assert_array_equal(q,a);self.assertEqual(c,b)
        r=rollout(q,63,'learned',True,100);m=r['metrics'];n=np.array(r['counts'])
        np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']),atol=1e-8)
        np.testing.assert_array_equal(n[:,2:4].sum(axis=1),m['cleans'])


if __name__=='__main__':unittest.main()
