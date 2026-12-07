import copy
import unittest
from uavsim.directed_facility import DirectedWorld
from uavsim.facility_observation import observe
from uavsim.local_partner import PartnerLearner
from uavsim.persistent_facility import SERVICE


class LocalPartnerTests(unittest.TestCase):
    def test_hidden_activity_cannot_enter_history(self):
        w=DirectedWorld(6,1,False);v=copy.deepcopy(w)
        v.phase[5]=SERVICE;v.pos[5]=v.stations[5];v.recipient[5]=0;v.total[5]=999
        a,b=PartnerLearner(0,6,10),PartnerLearner(0,6,10)
        self.assertEqual(a.decision(observe(w,0)),b.decision(observe(v,0)))
        self.assertEqual(a.last_service,b.last_service)
        self.assertEqual(a.pending,b.pending)

    def test_observed_service_expires_without_becoming_defection(self):
        w=DirectedWorld(3,1,False);w.phase[1]=SERVICE;w.pos[1]=w.stations[0]
        a=PartnerLearner(0,3,10,max_age=2)
        a.decision(observe(w,0),learning=False)
        self.assertEqual(a.pending[-2],1)
        w.time=3;w.pos[1]=[100,100,.6]
        a.decision(observe(w,0),learning=False)
        self.assertEqual(a.pending[-2],-1)
        self.assertEqual(a.q,{})

    def test_private_reward_accounting(self):
        w=DirectedWorld(3,1,False);a=PartnerLearner(0,3,10,gamma=.5,rate=1)
        a.decision(observe(w,0));key=a.pending
        a.reward(-.4);a.reward(4);w.time=2
        a.decision(observe(w,0))
        self.assertAlmostEqual(a.q[key],1.6)


if __name__=='__main__':unittest.main()
