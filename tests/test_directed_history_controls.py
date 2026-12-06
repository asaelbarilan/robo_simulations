import unittest
import numpy as np
from uavsim.directed_history_controls import train,rollout
from uavsim.directed_history import train as original,rollout as original_rollout


class HistoryControlTests(unittest.TestCase):
    def test_equivalent_when_capability_unchanged(self):
        for method in ['random','learned']:
            q,c,_=train(3,71,method,True,1000)
            a,b,_=original(3,71,method,True,1000)
            np.testing.assert_array_equal(q,a);self.assertEqual(c,b)
            r=rollout(q,72,method,True,100)
            self.assertEqual(r['metrics'],original_rollout(q,72,method,True,100)['metrics'])

    def test_self_service_is_separately_recorded(self):
        q=np.zeros((3,12,7,3,4,2,3));q[:,:,:,:,:,1,2]=10
        r=rollout(q,73,'learned',True,100,allow_self=True)
        self.assertTrue(r['events']);self.assertTrue(all(e['self_service'] for e in r['events']))
        m=r['metrics'];np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']),atol=1e-8)


if __name__=='__main__':unittest.main()
