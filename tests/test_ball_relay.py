import unittest
import numpy as np
from uavsim.ball_relay import BallConfig,BallWorld,ballistic_launch,segment_hit,run_script,HOLD,PASS,SHOOT,ADVANCE


class BallTests(unittest.TestCase):
    def test_projectile_aim_and_speed_cap(self):
        origin=np.array([0.,0.,3.]);target=np.array([6.,2.,4.])
        velocity=ballistic_launch(origin,target,9.81,10.)
        t=np.sqrt(2*np.linalg.norm((target-origin)[:2])/9.81)
        predicted=origin+velocity*t+np.array([0,0,-.5*9.81*t*t])
        np.testing.assert_allclose(predicted,target)
        self.assertLessEqual(np.linalg.norm(ballistic_launch(origin,np.array([40.,0,3.]),9.81,10)),10+1e-10)

    def test_swept_catch_not_endpoint_only(self):
        self.assertAlmostEqual(segment_hit(np.array([-2.,0,0]),np.array([2.,0,0]),np.zeros(3),.5),.375)
        self.assertIsNone(segment_hit(np.array([-2.,2,0]),np.array([2.,2,0]),np.zeros(3),.5))

    def test_scripted_playability_and_control(self):
        for seed in range(10):
            self.assertTrue(run_script(BallConfig(movement_budget=6),seed,'relay').metrics()['goal'])
            self.assertFalse(run_script(BallConfig(movement_budget=6),seed,'solo').metrics()['goal'])
            self.assertTrue(run_script(BallConfig(movement_budget=18),seed,'solo').metrics()['goal'])

    def test_limited_rear_drone_has_no_solo_ballistic_reach(self):
        # Highest possible start z=3.08, lowest goal point z=2. Full movement
        # budget bounds x<=9, so even optimal launch angle cannot span12 m.
        maximum_range=10/9.81*np.sqrt(100-2*9.81*(2-3.08))
        self.assertLess(maximum_range,12)

    def test_pass_is_physical_flight_and_does_not_score_immediately(self):
        w=BallWorld(seed=4);old=w.owner;start=w.ball.copy()
        r,_=w.step(PASS)
        self.assertEqual(w.launches[old],1);self.assertLessEqual(r[old],-.1)
        self.assertGreater(np.linalg.norm(w.ball-start),1)
        self.assertFalse(w.done);self.assertNotEqual(w.owner,old)

    def test_accounting_and_budget(self):
        for budget in (6,18):
            w=run_script(BallConfig(movement_budget=budget),8,'solo',record=True)
            self.assertTrue(np.all(w.distance<=budget+1e-8))
            expected=10*int(w.scorer is not None)-.03*w.distance.sum()-.1*w.launches.sum()
            self.assertAlmostEqual(w.total.sum(),expected)
            self.assertTrue(all(np.linalg.norm(v)<=2+1e-8 for s in w.trace for v in s['velocities']))

    def test_hidden_peer_does_not_leak(self):
        w=BallWorld(seed=3);i=w.initial_owner
        far=int(np.argmax(w.pos[:,0]));self.assertNotIn(far,[p['id'] for p in w.observations()[i]['teammates']])
        before=w.observations()[i];w.remaining[far]=0
        after=w.observations()[i]
        self.assertEqual(before.keys(),after.keys());np.testing.assert_array_equal(before['position'],after['position'])
        self.assertEqual(before['remaining'],after['remaining'])

    def test_disabled_pass_and_timeout(self):
        w=BallWorld(BallConfig(passing_enabled=False),seed=1)
        self.assertFalse(w.action_mask(w.owner)[PASS])
        with self.assertRaises(ValueError):w.step(PASS)
        while not w.done:w.step(HOLD)
        self.assertEqual(w.reason,'timeout');self.assertAlmostEqual(w.total.sum(),0)

    def test_reset_determinism_and_id_permutation(self):
        a=run_script(BallConfig(),5,'relay');b=run_script(BallConfig(),5,'relay')
        self.assertEqual(a.metrics(),b.metrics())
        self.assertEqual({BallWorld(seed=s).initial_owner for s in range(30)},{0,1,2})

    def test_local_policy_mask_and_mixture_gradient(self):
        from uavsim.ball_learning import local_mask,distribution
        w=BallWorld(seed=5)
        for i,obs in enumerate(w.observations()):np.testing.assert_array_equal(local_mask(obs),w.action_mask(i))
        logits=np.array([.2,-.3,.4,.1]);mask=np.array([True,False,True,True]);eps=.13;a=2
        prob,mixed=distribution(logits,mask,eps)
        self.assertEqual(prob[1],0);self.assertAlmostEqual(mixed.sum(),1)
        analytic=-prob.copy();analytic[a]+=1;analytic*=(1-eps)*prob[a]/mixed[a]
        for j in range(4):
            delta=np.zeros(4);delta[j]=1e-5
            plus=distribution(logits+delta,mask,eps)[1][a]
            minus=distribution(logits-delta,mask,eps)[1][a]
            self.assertAlmostEqual(analytic[j],(np.log(plus)-np.log(minus))/2e-5,places=7)

    def test_training_is_reproducible(self):
        from uavsim.ball_learning import train
        a,b,c=train(BallConfig(),.5,77,episodes=5)
        x,y,z=train(BallConfig(),.5,77,episodes=5)
        np.testing.assert_array_equal(a,x);np.testing.assert_array_equal(b,y);self.assertEqual(c,z)

if __name__=='__main__':unittest.main()
