import copy
import unittest
import numpy as np

from uavsim.directed_facility import DirectedWorld
from uavsim.facility_observation import observe, ObservationMemory
from uavsim.persistent_facility import SERVICE


class LocalObservationTests(unittest.TestCase):
    def test_unseen_state_cannot_change_percept(self):
        left = DirectedWorld(6, 1701, False)
        right = copy.deepcopy(left)
        right.dirt[5] = left.dirt[5] + 20
        right.phase[5] = SERVICE
        right.recipient[5] = 0
        right.total[:] = 1234
        self.assertEqual(observe(left, 0), observe(right, 0))
        self.assertIsNone(observe(left, 0).station_loads[5])

    def test_visible_gauge_is_distinct_from_unknown(self):
        world = DirectedWorld(6, 1, False)
        world.dirt[5] = 0
        self.assertIsNone(observe(world, 0).station_loads[5])
        world.pos[0] = world.stations[5].copy()
        self.assertEqual(observe(world, 0).station_loads[5], 0.)

    def test_service_attribution_uses_visible_geometry(self):
        world = DirectedWorld(6, 1, False)
        world.pos[1] = world.stations[0].copy()
        world.phase[1] = SERVICE
        world.recipient[1] = 5  # Inconsistent private intent must not leak.
        self.assertEqual(observe(world, 0).peers[1].service_station, 0)
        world.pos[1] = world.home[1].copy()  # Traveling is not completed service.
        self.assertIsNone(observe(world, 0).peers[1].service_station)

    def test_absence_keeps_old_timestamp_then_expires(self):
        world = DirectedWorld(6, 1, False)
        world.pos[1] = world.stations[0].copy()
        world.phase[1] = SERVICE
        memory = ObservationMemory(6)
        memory.update(observe(world, 0))
        world.pos[1] = np.array([100., 100., .6])
        world.time = 3
        memory.update(observe(world, 0))
        age, prior = memory.recall('peers', 1, 3, 4)
        self.assertEqual(age, 3)
        self.assertEqual(prior.service_station, 0)
        self.assertIsNone(memory.recall('peers', 1, 5, 4))
        self.assertIsNone(memory.recall('peers', 5, 3, 4))

    def test_memory_does_not_mix_observers_or_reuse_time(self):
        world = DirectedWorld(6, 1, False)
        memory = ObservationMemory(6)
        memory.update(observe(world, 0))
        with self.assertRaises(ValueError):
            memory.update(observe(world, 0))
        world.time = 1
        with self.assertRaises(ValueError):
            memory.update(observe(world, 1))

    def test_invalid_sensor_range(self):
        world = DirectedWorld(6, 1, False)
        for radius in [-1., float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                observe(world, 0, radius)


if __name__ == '__main__':
    unittest.main()
