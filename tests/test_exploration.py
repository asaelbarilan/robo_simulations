import unittest
import numpy as np
from uavsim.exploration import ExplorationConfig, ExplorationModel


class ExplorationChecks(unittest.TestCase):
    def test_independent_scalar_reference(self):
        model = ExplorationModel(ExplorationConfig(values=(2.,3.), grid_size=5, horizon=2))
        plans = np.array([[[0.,0.],[.1,0.]], [[.2,0.],[.3,.1]]])
        history = np.array([[-.1,0.]])
        c = model.components(plans,history)
        def k(x,y): return np.exp(-np.sum((x-y)**2)/(.02))
        for i in range(2):
            info = 0.
            for q in model.grid:
                other = sum(k(q,x) for x in history)+sum(k(q,x) for j in range(2) if j!=i for x in plans[j])
                info += (1-other)*np.exp(-other)*sum(k(q,x) for x in plans[i])*model.cell_area
            redundancy = sum(k(x,y) for x in plans[i] for plan in plans for y in plan)
            self.assertAlmostEqual(c['information'][i],info)
            self.assertAlmostEqual(c['redundancy'][i],redundancy)
        _,social,potential=model.utilities(plans,history)
        np.testing.assert_allclose(social,potential/model.values)

    def test_candidate_feasibility_and_equivalence(self):
        model=ExplorationModel(ExplorationConfig(grid_size=8))
        candidates=model.candidates(np.array([1.49,.99]),.123)
        self.assertTrue(np.all(np.linalg.norm(np.diff(candidates,axis=1),axis=2)<=.2+1e-12))
        a=model.rollout('social',1061,3)
        b=model.rollout('welfare',1061,3)
        self.assertEqual(a['choices'],b['choices'])
        np.testing.assert_array_equal(a['paths'],b['paths'])


if __name__=='__main__': unittest.main()
