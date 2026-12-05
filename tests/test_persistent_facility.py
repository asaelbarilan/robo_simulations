import unittest
import numpy as np
from uavsim.persistent_facility import Config,World,scripted,WORK,CLEAN

class PersistentFacilityTests(unittest.TestCase):
    def test_accounting(self):
        for coupling in ('shared','private','clear'):
            w=scripted(Config(coupling=coupling),12,300)
            np.testing.assert_allclose(w.total,4*w.jobs-.4*w.cleans)
            self.assertTrue((w.dirt>=0).all())
    def test_collapse_without_maintenance(self):
        w=scripted(Config(),4,300,'never_clean')
        self.assertLessEqual(w.jobs.sum(),6);self.assertGreater(w.blocked.sum(),100)
    def test_feasible_persistent_service(self):
        w=scripted(Config(),4,300,'threshold')
        self.assertGreater(w.jobs.sum(),15);self.assertGreater(w.cleans.sum(),0)
    def test_no_teleport_on_job_completion(self):
        w=World(Config(coupling='clear'));last=w.pos.copy()
        for _ in range(100):
            w.step([WORK]*3);self.assertLessEqual(np.linalg.norm(w.pos-last,axis=1).max(),1.50001);last=w.pos.copy()
        self.assertGreater(w.jobs.sum(),6)
    def test_private_resource_externality_removed(self):
        a=World(Config(coupling='private'),3);b=World(Config(coupling='private'),3)
        for _ in range(30):a.step([CLEAN,WORK,WORK]);b.step([WORK,WORK,WORK])
        np.testing.assert_array_equal(a.jobs[1:],b.jobs[1:]);np.testing.assert_array_equal(a.dirt[1:],b.dirt[1:])
    def test_clear_resource(self):
        w=scripted(Config(coupling='clear'),4,100,'never_clean')
        self.assertEqual(w.dirt.sum(),0);self.assertGreater(w.jobs.sum(),10)

if __name__=='__main__':unittest.main()
