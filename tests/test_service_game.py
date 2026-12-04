import unittest
import numpy as np
from uavsim.core.kinematics import integrate, integrate_fleet
from uavsim.service_game import ServiceConfig, ServiceWorld, social_reward, train, rollout


class ServiceTests(unittest.TestCase):
    def test_batch_matches_original_dynamics(self):
        rng=np.random.default_rng(5)
        p,v,a=(rng.normal(size=(10,3)) for _ in range(3))
        x,y=integrate_fleet(p,v,a,.2,.35,1.4)
        for i in range(10):
            xx,yy,_=integrate(p[i],v[i],0,a[i],0,.2,.35,1.4)
            np.testing.assert_allclose(x[i],xx);np.testing.assert_allclose(y[i],yy)

    def test_public_service_has_cost_and_recipient_benefit(self):
        c=ServiceConfig(agents=3,rounds=1)
        w=ServiceWorld(c);r,_=w.step([1,0,0])
        np.testing.assert_allclose(r,[-.8,4,4])
        base=ServiceWorld(c);rr,_=base.step([0,0,0])
        np.testing.assert_allclose(rr,[0,0,0])

    def test_private_service_has_delayed_self_benefit(self):
        w=ServiceWorld(ServiceConfig(agents=3,task='private',rounds=2))
        r,_=w.step([1,0,0]);rr,_=w.step([0,0,0])
        np.testing.assert_allclose(r,[-.8,0,0]);np.testing.assert_allclose(rr,[4,0,0])

    def test_disabled_service_does_not_restore_stations(self):
        w=ServiceWorld(ServiceConfig(agents=3,service_enabled=False,rounds=1))
        r,_=w.step([1,0,0]);np.testing.assert_allclose(r,[-.8,0,0])

    def test_failure_absorbs_movement_work_and_cost(self):
        w=ServiceWorld(ServiceConfig(agents=3,loss_round=0,loss_agent=0,rounds=2))
        start=w.pos[0].copy();r,_=w.step([1,0,0]);rr,_=w.step([0,0,0])
        np.testing.assert_array_equal(w.pos[0],start)
        self.assertFalse(w.alive[0]);self.assertEqual(r[0],0);self.assertEqual(rr[0],0)
        self.assertEqual(w.services[0],0);self.assertEqual(w.jobs[0],0)

    def test_no_externality_control(self):
        w=ServiceWorld(ServiceConfig(agents=3,task='unnecessary',rounds=1))
        r,_=w.step([1,0,0]);np.testing.assert_allclose(r,[-.8,4,4])
        b=ServiceWorld(ServiceConfig(agents=3,task='unnecessary',rounds=1))
        rr,_=b.step([0,0,0]);np.testing.assert_allclose(rr,[4,4,4])

    def test_reward_and_observation_contract(self):
        r=np.array([1.,-2.,4.])
        np.testing.assert_allclose(social_reward(r,0),r)
        np.testing.assert_allclose(social_reward(r,1),np.full(3,r.mean()))
        w=ServiceWorld(ServiceConfig(agents=3));o=w.observations().copy()
        w.total[:]=100;w.alive[2]=False
        np.testing.assert_array_equal(o,w.observations())

    def test_repeatability_and_accounting(self):
        c=ServiceConfig(agents=3,rounds=3)
        q,curve=train(c,.5,31,episodes=8)
        qq,cc=train(c,.5,31,episodes=8)
        np.testing.assert_array_equal(q,qq);self.assertEqual(curve,cc)
        w,_=rollout(c,q,9000)
        self.assertAlmostEqual(w.total.sum(),c.job_value*w.jobs.sum()-c.service_cost*w.services.sum())
        self.assertTrue(np.all(w.power>=0))

    def test_exact_reference_reproduces_in_native_dynamics(self):
        from uavsim.service_reference import execute
        for task in ('public','private','neighbor','unnecessary'):
            for n in (3,6,10):
                result=execute(ServiceConfig(agents=n,task=task))
                self.assertAlmostEqual(result['optimal_macro_return'],result['native_rollout']['team_return'])

    def test_one_round_reference_by_exhaustive_native_actions(self):
        from uavsim.service_reference import solve
        for task in ('public','private','neighbor','unnecessary'):
            cfg=ServiceConfig(agents=3,rounds=1,task=task)
            best=-1e9
            for mask in range(8):
                w=ServiceWorld(cfg);w.step([(mask>>i)&1 for i in range(3)])
                best=max(best,w.total.sum())
            self.assertAlmostEqual(best,solve(cfg)[1])

if __name__=='__main__': unittest.main()
