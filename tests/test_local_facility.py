import copy
import unittest
import numpy as np

from uavsim.directed_facility import DirectedWorld
from uavsim.facility_observation import observe
from uavsim.local_facility import LocalLearner, train, frozen_population, rollout


class LocalLearningTests(unittest.TestCase):
    def test_hidden_world_changes_do_not_change_action_or_keys(self):
        a = DirectedWorld(6, 12, False)
        b = copy.deepcopy(a)
        b.dirt[5] = 100
        b.total[5] = -999
        b.recipient[5] = 0
        pa, pb = observe(a, 0, 5), observe(b, 0, 5)
        self.assertEqual(pa, pb)
        la, lb = LocalLearner(0, 6, 44), LocalLearner(0, 6, 44)
        self.assertEqual(la.decision(pa, .5), lb.decision(pb, .5))
        self.assertEqual(la.candidates(pa), lb.candidates(pb))
        # Unknown remote need is not silently treated as a clear station.
        remote = dict(la.candidates(pa))[7]
        self.assertEqual(remote[2:4], (-1, -1))

    def test_personal_option_return_has_no_social_term(self):
        world = DirectedWorld(3, 5, False)
        learner = LocalLearner(0, 3, 8, gamma=.5, rate=1.)
        learner.decision(observe(world, 0))
        key = learner.pending
        learner.reward(-.4)
        learner.reward(4.)
        world.time += 2
        learner.decision(observe(world, 0))
        self.assertAlmostEqual(learner.q[key], 1.6)
        self.assertEqual(learner.updates, 1)
        with self.assertRaises(ValueError):
            learner.reward(np.ones(3))

    def test_frozen_decision_does_not_update_q(self):
        world = DirectedWorld(3, 5, False)
        learner = LocalLearner(0, 3, 8)
        learner.decision(observe(world, 0), learning=False)
        learner.reward(4.)
        world.time += 1
        learner.decision(observe(world, 0), learning=False)
        self.assertEqual(learner.q, {})
        self.assertEqual(learner.updates, 0)

    def test_native_training_uses_all_independent_learners(self):
        learners, world = train(agents=6, seed=19, steps=200, radius=5, max_age=10)
        self.assertEqual(world.time, 200)
        self.assertEqual(len({id(a.q) for a in learners}), 6)
        self.assertTrue(all(a.updates > 0 for a in learners))
        self.assertTrue(all(np.isfinite(list(a.q.values())).all() for a in learners))
        self.assertTrue(np.allclose(world.total, 4*world.jobs-.4*world.cleans))

    def test_evaluation_discards_training_history_and_preserves_source(self):
        trained, _ = train(3, 21, steps=100, max_age=10)
        source = copy.deepcopy(trained)
        first = rollout(trained, 7001, steps=100, record=True)
        for a, b in zip(trained, source):
            self.assertEqual(a.q, b.q)
            self.assertEqual(a.memory.__dict__, b.memory.__dict__)
            self.assertEqual(a.rng.bit_generator.state, b.rng.bit_generator.state)
            self.assertEqual(a.pending, b.pending)
            self.assertEqual(a.accumulated, b.accumulated)
        # Destroy the old trajectories while preserving only the Q tables.
        for agent in trained:
            agent.memory.gauges = [(999999, 100.)] * 3
            agent.memory.time = 999999
            agent.accumulated = 999999
            agent.rng.random(50)
        second = rollout(trained, 7001, steps=100, record=True)
        self.assertEqual(first.trace, second.trace)
        self.assertEqual(first.events, second.events)
        self.assertEqual(len(first.trace), 101)
        self.assertTrue(np.allclose(np.sum([e['reward'] for e in first.events], axis=0), first.total))

    def test_frozen_population_rejects_wrong_identity_and_invalid_values(self):
        agents = [LocalLearner(i, 3, i) for i in range(3)]
        with self.assertRaises(ValueError):
            frozen_population(agents[::-1], 1)
        agents[0].q[(0,)] = float('nan')
        with self.assertRaises(ValueError):
            frozen_population(agents, 1)


if __name__ == '__main__':
    unittest.main()
