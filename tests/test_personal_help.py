import unittest
import numpy as np
from uavsim.personal_help import Config,payoff,route,train,rollout,intervention
from uavsim import personal_help_continuing as continuing

class PersonalHelpTests(unittest.TestCase):
    def test_immediate_help_cost(self):
        for task in ('passage','mapping'):
            c=Config(task=task)
            for i in (0,1):
                d=payoff(c,i,1)-payoff(c,i,0)
                self.assertAlmostEqual(d[i],-1.2);self.assertGreater(d[1-i],0)
    def test_independent_control(self):
        c=Config(condition='independent')
        for i in (0,1):self.assertEqual((payoff(c,i,1)-payoff(c,i,0))[1-i],0)
    def test_single_no_future_return(self):
        c=Config(condition='single');q=np.zeros((2,3,2))
        for r in intervention(c,q,range(20)):self.assertAlmostEqual(r['own_change'],-1.2)
    def test_accounting_and_native_paths(self):
        for task in ('passage','mapping'):
            c=Config(task=task);q=np.zeros((2,36,2));total,tr=rollout(c,q,10)
            np.testing.assert_allclose(total,np.sum([x['reward'] for x in tr],axis=0))
            self.assertEqual(len(route(task,'repeated',0,1)),41)
    def test_determinism(self):
        c=Config();a,_=train(c,1,10);b,_=train(c,1,10)
        np.testing.assert_array_equal(a,b)
    def test_private_single_learns_not_to_help(self):
        c=Config(condition='single');q,_=train(c,23,400)
        self.assertTrue((q[:,2,0]>q[:,2,1]).all())
    def test_continuation_horizon_independent_of_actions(self):
        cfg=Config();q=np.zeros((2,3,2))
        for seed in range(30):
            _,a=continuing.rollout(cfg,q,seed,force=(0,0))
            _,b=continuing.rollout(cfg,q,seed,force=(0,1))
            self.assertEqual(len(a),len(b))
            self.assertTrue(all(x['state']<3 for x in a))
    def test_no_response_cannot_repay_helper(self):
        cfg=Config();q=np.zeros((2,3,2))
        rows=continuing.intervention(cfg,q,range(30),partner='never')
        for r in rows:
            if r['actor']==0:self.assertAlmostEqual(r['own_change'],-1.2)

if __name__=='__main__':unittest.main()
