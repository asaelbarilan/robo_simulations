import unittest
import numpy as np
from uavsim.charging_game import ChargingConfig,ChargingWorld,rollout_script,CHARGE,WORK,WAIT,STAGED,DOCKED


class ChargingTests(unittest.TestCase):
    def test_energy_and_reward_accounting(self):
        for ports in (1,3):
            w=rollout_script(ChargingConfig(ports=ports),101)
            np.testing.assert_allclose(w.initial_battery+w.received-w.consumed,w.battery,atol=1e-8)
            np.testing.assert_allclose(w.deliveries*w.values-w.cfg.energy_price*w.consumed-w.cfg.depletion_penalty*(~w.alive),w.total)
            self.assertTrue((w.battery>=0).all());self.assertTrue((w.battery<=w.cfg.capacity).all())

    def test_one_reservation_and_no_remote_charging(self):
        w=ChargingWorld(ChargingConfig(decision_seconds=.2),3)
        w.step([CHARGE]*3)
        self.assertEqual(np.sum(w.port_owner>=0),1)
        self.assertEqual(w.received.sum(),0)
        for _ in range(60):
            w.step([CHARGE]*3)
            self.assertLessEqual(np.count_nonzero(w.phase==DOCKED),1)

    def test_free_capacity_removes_admission_competition(self):
        w=ChargingWorld(ChargingConfig(ports=3),2)
        w.step([CHARGE]*3)
        self.assertEqual(set(w.port_owner),{0,1,2})
        self.assertEqual(w.blocked_time.sum(),0)
        np.testing.assert_array_equal(w.port_owner,np.arange(3))

    def test_dedicated_ports_remove_peer_timing_effect(self):
        cfg=ChargingConfig(ports=3)
        a=ChargingWorld(cfg,16);b=ChargingWorld(cfg,16)
        from uavsim.charging_game import threshold_actions
        while not a.done:
            aa=threshold_actions(a,.4);bb=threshold_actions(b,.4)
            aa[0]=threshold_actions(a,.9)[0];bb[0]=threshold_actions(b,.25)[0]
            a.step(aa);b.step(bb)
        np.testing.assert_allclose(a.total[1:],b.total[1:])
        np.testing.assert_allclose(a.pos[1:],b.pos[1:])

    def test_battery_privacy_and_observation_copy(self):
        w=ChargingWorld(ChargingConfig(peer_lamps=False),1)
        before=w.observations()[0]
        w.battery[1]=.1;w.values[1]=1234
        after=w.observations()[0]
        self.assertEqual(before['peers'][0]['low_battery'],after['peers'][0]['low_battery'])
        self.assertNotIn('job_value',after['peers'][0])
        before['position'][:]=999
        self.assertFalse(np.any(w.pos==999))

    def test_waiting_never_delivers_or_charges(self):
        w=ChargingWorld(seed=3)
        while not w.done:w.step([WAIT]*3)
        self.assertEqual(w.deliveries.sum(),0);self.assertEqual(w.received.sum(),0)

    def test_depletion_absorbs_motion_and_cost(self):
        w=ChargingWorld(seed=5);w.battery[:]=.0001
        w.step([WORK]*3)
        self.assertFalse(w.alive.any());self.assertTrue(w.done)
        self.assertEqual(w.deliveries.sum(),0)
        self.assertEqual(len([e for e in w.events if e['event']=='depleted']),3)

    def test_scripted_playability_and_determinism(self):
        a=rollout_script(ChargingConfig(),14);b=rollout_script(ChargingConfig(),14)
        self.assertGreater(a.deliveries.sum(),0)
        self.assertEqual(a.metrics(),b.metrics())
        for n in (6,10):
            w=rollout_script(ChargingConfig(agents=n),14)
            self.assertGreater(w.deliveries.sum(),0)

    def test_native_motion_speed_bound(self):
        w=ChargingWorld(record=True)
        for _ in range(8):w.step([WORK]*3)
        for a,b in zip(w.trace,w.trace[1:]):
            moved=np.linalg.norm(np.array(a['positions'])-np.array(b['positions']),axis=1)
            self.assertTrue((moved<=2*w.cfg.dt+1e-8).all())

    def test_learning_reproducibility_and_state_bounds(self):
        from uavsim.charging_learning import train,encode,STATES
        cfg=ChargingConfig(duration=12.)
        a=train(cfg,.5,44,episodes=4);b=train(cfg,.5,44,episodes=4)
        np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(a[2],b[2])
        w=ChargingWorld(cfg,8)
        while not w.done:
            for o in w.observations():self.assertTrue(0<=encode(o)<STATES)
            w.step([CHARGE]*3)


if __name__=='__main__':unittest.main()
