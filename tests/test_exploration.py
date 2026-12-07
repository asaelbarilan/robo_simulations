import unittest
import numpy as np
from uavsim.exploration import ExplorationConfig, ExplorationModel


class ExplorationChecks(unittest.TestCase):
    def test_projection_fourth_failure_with_certified_repair(self):
        from uavsim.projection import project_with_certificate, _solve
        raw=np.array([[-1.299999999986053,1.],[-1.544007403461092,.999787339395162],
                      [-1.4758931201459786,1.0455365266283092],[-1.5960375540692837,.9930999690875518]])
        with self.assertRaisesRegex(RuntimeError,'Projection infeasible'):
            _solve(raw,raw[0])
        result,certificate=project_with_certificate(raw,raw[0])
        self.assertTrue(certificate['feasibility_repaired'])
        self.assertLessEqual(abs(certificate['gap']),1e-10)
        self.assertLessEqual(np.linalg.norm(np.diff(result,axis=0),axis=1).max(),.2+1e-10)
        self.assertTrue(np.all(result<=[1.5,1.]))
        self.assertTrue(np.all(result>=[-1.5,-1.]))
        np.testing.assert_array_equal(result[0],raw[0])
        self.assertAlmostEqual(.5*np.square(result-raw).sum(),.006616723400085762,places=12)

    def test_certified_projection_third_failure(self):
        from uavsim.projection import project_with_certificate
        raw=np.array([[-1.4996878005232004,.8000002437540719],
                      [-1.5249142236636284,1.027687365642604],
                      [-1.2963772343379447,.9767645567897449],
                      [-1.0792683638817615,1.0068653053596064]])
        result,certificate=project_with_certificate(raw,raw[0])
        self.assertLessEqual(abs(certificate['gap']),1e-10)
        self.assertAlmostEqual(.5*np.square(result-raw).sum(),.000989675973554653,places=10)
        np.testing.assert_array_equal(result[0],raw[0])
        # Exercise the actual exhausted-Dykstra fallback, not only the helper.
        np.testing.assert_array_equal(ExplorationModel().project(raw,raw[0],max_iterations=0),result)

    def test_projection_second_boundary_failure(self):
        model=ExplorationModel()
        raw=np.array([[-1.4996878005232004,.8000002437540719],
                      [-1.524354477709409,1.0285013726100076],
                      [-1.2962143812706324,.9695185977768517],
                      [-1.080664964247638,1.0076699734820216]])
        projected=model.project(raw,raw[0])
        np.testing.assert_array_equal(projected[0],raw[0])
        self.assertTrue(np.all(projected>=model.low-1e-10))
        self.assertTrue(np.all(projected<=model.high+1e-10))
        self.assertLessEqual(np.linalg.norm(np.diff(projected,axis=0),axis=1).max(),.2+1e-10)
        self.assertAlmostEqual(.5*np.square(projected-raw).sum(),.0010119636136502342,places=10)

    def test_projection_boundary_failure_regression(self):
        # Actual profile [1,1,1,1], seed1703 input; the former2000 cap fails.
        model=ExplorationModel()
        raw=np.array([[-1.4845069117840495,-.999399007759539],
                      [-1.5168944803359352,-.7300380869234477],
                      [-1.4980298533935825,-1.0323920605462589],
                      [-1.5325434192760543,-1.032890276543962]])
        projected=model.project(raw,raw[0])
        self.assertTrue(np.all(projected>=model.low-1e-10))
        self.assertTrue(np.all(projected<=model.high+1e-10))
        self.assertLessEqual(np.linalg.norm(np.diff(projected,axis=0),axis=1).max(),.2+1e-10)
        np.testing.assert_array_equal(projected[0],raw[0])
        # Objective independently checked with constrained SLSQP, not just feasibility.
        self.assertAlmostEqual(.5*np.square(projected-raw).sum(),.0041853619294614005,places=10)

    def test_projection_known_two_waypoint_solution(self):
        model=ExplorationModel(ExplorationConfig(horizon=2))
        position=np.array([0.,0.])
        projected=model.project(np.array([[.3,.2],[1.,0.]]),position)
        np.testing.assert_allclose(projected,[[0.,0.],[.2,0.]],atol=1e-9)
        np.testing.assert_allclose(model.project(projected,position),projected,atol=1e-9)

    def test_projected_ascent_matches_scaled_welfare(self):
        model=ExplorationModel(ExplorationConfig(grid_size=10))
        pos=np.array([[-1.,0.],[1.,0.],[0.,.5],[0.,-.5]])
        a,checks=model.projected_round(pos,[],'social',np.arange(4),iterations=2)
        b,_=model.projected_round(pos,[],'welfare',np.arange(4),iterations=2)
        np.testing.assert_allclose(a,b,atol=1e-7)
        self.assertTrue(all(r['final_score']>=r['initial_score']-1e-9 for r in checks))
        self.assertTrue(np.all(np.linalg.norm(np.diff(a,axis=1),axis=2)<=.2+1e-9))
        np.testing.assert_allclose(a[:,0],pos,atol=1e-9)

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
