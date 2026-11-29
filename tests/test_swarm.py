import unittest
import numpy as np
from uavsim.swarm import Config,World,swept_distance,rollout
from uavsim.policies import LocalRescuer


class SwarmTests(unittest.TestCase):
    def test_hidden_task_not_in_observation(self):
        w=World(Config(sensor_range=.1,loss_agent=-1))
        self.assertEqual(w.observations()[0]['tasks'],{})

    def test_rescue_requires_coalition_and_dwell(self):
        w=World(Config(agents=2,tasks=1,loss_agent=-1,dwell=.4))
        w.pos[:]=[[10,10,3],[20,20,3]]
        w.tasks[0]['position']=[10.5,10,3]
        w.step({}); self.assertFalse(w.tasks[0]['done'])
        w.pos[1]=[11,10,3]
        w.step({}); self.assertFalse(w.tasks[0]['done'])
        w.step({}); self.assertTrue(w.tasks[0]['done'])
        credit=w.credit.sum();w.step({});self.assertEqual(w.credit.sum(),credit)

    def test_medic_required(self):
        w=World(Config(agents=3,tasks=1,heterogeneous=True,loss_agent=-1,dwell=.2))
        w.tasks[0]['position']=[10,10,3]
        w.pos[:]=[[20,20,3],[10,9.5,3],[10,10.5,3]]
        w.step({});self.assertFalse(w.tasks[0]['done'])

    def test_disabled_agent_cannot_move_or_rescue(self):
        w=World(Config(agents=2,tasks=1,loss_agent=0,loss_time=0))
        before=w.pos[0].copy();w.step({0:dict(velocity=[2,0,0])})
        np.testing.assert_array_equal(w.pos[0],before)
        self.assertNotIn(0,w.observations())

    def test_radio_delay_and_no_same_tick_multihop(self):
        w=World(Config(agents=3,tasks=1,sensor_range=.5,radio_range=6,radio_delay=.6,packet_loss=0,loss_agent=-1))
        w.pos[:]=[[5,5,3],[10,5,3],[15,5,3]];w.tasks[0]['position']=[5,5,3]
        w.observations();w.step({})
        self.assertEqual(w.observations()[1]['tasks'],{})
        w.step({});w.step({});obs=w.observations()
        self.assertIn(0,obs[1]['tasks']);self.assertEqual(obs[2]['tasks'],{})

    def test_crossing_sweep(self):
        self.assertAlmostEqual(swept_distance(np.array([-1.,0,0]),np.array([1.,0,0]),np.array([0,-1.,0]),np.array([0,1.,0])),0)

    def test_determinism_and_action_order(self):
        a=rollout(Config(duration=2),LocalRescuer,True);b=rollout(Config(duration=2),LocalRescuer,True)
        self.assertEqual(a.trace,b.trace)
        x=World(Config());y=World(Config())
        actions={i:dict(velocity=[1,0,0]) for i in range(6)}
        x.step(actions);y.step(dict(reversed(list(actions.items()))))
        np.testing.assert_array_equal(x.pos,y.pos)


if __name__=='__main__':unittest.main()
