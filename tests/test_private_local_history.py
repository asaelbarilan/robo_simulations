import unittest
import numpy as np
from uavsim.private_local_history import History,train,rollout
from uavsim.private_options import train as reference
from uavsim.persistent_facility import Config,rollout as reference_rollout


class HistoryTests(unittest.TestCase):
    def test_local_trend_and_action_encoding(self):
        h=History(2,True);obs=np.array([12,30])
        np.testing.assert_array_equal(h.encode(obs),obs*12+10)
        h.start(np.array([True,False]),obs,np.array([1,0]))
        ns=np.array([6,36])
        np.testing.assert_array_equal(h.encode(ns),ns*12+[3,10])

    def test_no_history_matches_original_learning_and_evaluation(self):
        cfg=Config()
        a,_,_=train(cfg,17,False,steps=30000)
        b,_=reference(cfg,17,steps=30000,show_activity=False)
        np.testing.assert_array_equal(a,b)
        w=rollout(cfg,a,90,False,seconds=120)
        v=reference_rollout(cfg,b,90,120,show_activity=False)
        self.assertEqual(w.metrics(),v.metrics())


if __name__=='__main__':unittest.main()
