import unittest
import numpy as np
from uavsim.directed_history_probe import search,probe
from uavsim.directed_history import rollout


class MemoryProbeTests(unittest.TestCase):
    def test_search_matches_natural_rollout(self):
        q=np.zeros((3,12,7,3,4,2,3));q[0,...,2]=10;q[1:,...,0]=10
        found,metrics=search(q,9,'learned',100)
        self.assertEqual(metrics,rollout(q,9,'learned',True,100)['metrics'])
        self.assertIn(0,found)

    def test_actual_forced_action_updates_memory(self):
        q=np.zeros((3,12,7,3,4,2,3));q[0,...,2]=10;q[1:,...,0]=10
        p=probe(q,9,'learned',100,1,(1,100));c=p['cases'][0]
        self.assertLess(c['initial']['dirt'][0],6)
        arms=c['runs'][0]['arms']
        self.assertEqual(arms['service'][0]['memory_last'][0],2)
        self.assertEqual(arms['work'][0]['memory_last'][0],0)
        self.assertEqual(arms['wait'][0]['memory_last'][0],1)
        self.assertEqual(c['memory_last'][0],3)
        self.assertAlmostEqual(arms['work'][0]['metrics']['dirt'][0],c['initial']['dirt'][0]+1)
        self.assertEqual(p,probe(q,9,'learned',100,1,(1,100)))

    def test_ties_not_counted_as_preference(self):
        q=np.zeros((3,12,7,3,4,2,3));found,_=search(q,10,'random',100)
        self.assertEqual(found,{})


if __name__=='__main__':unittest.main()
