import unittest
from uavsim.reward_design import learn_weight


class RewardDesignTests(unittest.TestCase):
    def test_flat_fitness_does_not_invent_preference_change(self):
        a,history=learn_weight(lambda x,k:(3.,{}))
        self.assertEqual(a,.5);self.assertTrue(all(h['gradient']==0 for h in history))

    def test_learns_direction_from_explicit_external_objective(self):
        a,history=learn_weight(lambda x,k:(-(x-.8)**2,{}))
        self.assertGreater(a,.7);self.assertLess(a,.9)
        self.assertEqual(len(history),4)

    def test_boundary_uses_actual_perturbation_distance(self):
        a,h=learn_weight(lambda x,k:(-x,{}),initial=0.)
        self.assertEqual(a,0.)
        self.assertTrue(all(abs(x['gradient']+1)<1e-12 for x in h))

    def test_invalid_fitness_rejected(self):
        with self.assertRaises(ValueError):learn_weight(lambda x,k:(float('nan'),{}))
