"""Native smoke checks; no task-success or policy-performance claim."""
import asyncio
import unittest
import numpy as np
from uavsim.native import catalogue,make
from uavsim.core.frame_store import global_store
from uavsim.core.kinematics import integrate


class NativeTests(unittest.TestCase):
    def test_catalogue_resets_and_renders(self):
        async def check():
            names=catalogue();self.assertEqual(len(names),36)
            for name in names:
                with self.subTest(scene=name):
                    env,mission=make(name)
                    await env.reset(mission,1061)
                    observation=await env.observe()
                    self.assertIsNone(observation.privileged)
                    self.assertFalse(observation.semantic_hits)
                    self.assertEqual(global_store().get(observation.rgb.uri).size,(224,224))
                    await env.close()
        asyncio.run(check())

    def test_original_first_order_equation(self):
        p=np.array([1.,2.,3.]);v=np.array([.1,.2,.3]);target=np.array([4.,3.,0.])
        q,w,yaw=integrate(p,v,0,target,0,.05,.35,2.)
        expected=v+(target/5*2-v)*(.05/.35)
        np.testing.assert_allclose(w,expected);np.testing.assert_allclose(q,p+expected*.05)


if __name__=='__main__':unittest.main()
