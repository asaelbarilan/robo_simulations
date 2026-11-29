"""Inspectable local heuristics. No training and no claim of altruism."""
import math
import numpy as np
from .swarm import segment_box
from .adapters.gym.deterministic_env import Obstacle


class LocalRescuer:
    def __init__(self, agent_id, coordinate=True, social_weight=1.):
        self.id = agent_id
        self.coordinate = coordinate
        self.social_weight = social_weight
        self.goal = None
        self.goal_since = 0.
        self.waypoint = 0
        self.visited = set()

    def act(self, obs):
        p = obs['position']
        peers = {i: q for i, q in obs['peers'].items() if obs['time']-q['seen'] < 4.}
        candidates = []
        for tid, task in obs['tasks'].items():
            if task['done']: continue
            claimants = [(i, q) for i, q in peers.items() if q['intent'] == tid]
            # Local reservation: established peers with lower IDs retain slots.
            # Reserve one slot for a medic on heterogeneous tasks.
            priority = lambda i, skill: (0 if task['medic'] and skill == 'medic' else 1, i)
            rank = priority(self.id, obs['skill'])
            ahead = sum(priority(i, q['skill']) < rank for i, q in claimants)
            if self.coordinate and ahead >= task['required']: continue
            if self.coordinate and task['medic'] and obs['skill'] != 'medic':
                carriers_ahead = sum(q['skill'] != 'medic' and i < self.id for i, q in claimants)
                if carriers_ahead >= task['required']-1: continue
            distance = np.linalg.norm(np.array(task['position'])-p)
            score = (1+self.social_weight*min(len(claimants), task['required']-1))/(2+distance)
            if tid == self.goal: score += .12
            candidates.append((score, -tid, task))
        if candidates:
            task = max(candidates, key=lambda x:x[:2])[2]
            if self.goal != task['id']: self.goal_since = obs['time']
            self.goal = task['id']
            # Distinct stable hover positions; no central allocator involved.
            angle = 2*math.pi*self.id/obs['agents']
            goal = np.array(task['position'])+np.array([1.15*math.cos(angle), 1.15*math.sin(angle), 0])
        else:
            self.goal = None
            # Public lawnmower lattice, cyclically offset between agents. The
            # route has no access to undiscovered rescue locations.
            grid = [np.array([x, y, 3.]) for x in np.linspace(5, obs['size']-3, 5) for y in np.linspace(3, obs['size']-3, 5)]
            k = (self.waypoint+self.id*4) % len(grid)
            goal = grid[k]
            if np.linalg.norm(goal-p) < 1.4:
                self.waypoint += 1
                goal = grid[(self.waypoint+self.id*4) % len(grid)]
        delta = goal-p
        distance = np.linalg.norm(delta)
        desired = delta/max(distance, 1e-9)*min(obs['speed'], distance*1.3)
        # Local reciprocal separation and box avoidance are heuristic, not a
        # formal safety guarantee. The world independently detects collisions.
        repel = np.zeros(3)
        for neighbor in obs['neighbors']:
            d = p-np.array(neighbor['position'])
            r = np.linalg.norm(d)
            if r < 2.: repel += d/max(r, .01)*max(0., 2.-r)*1.2
        desired += repel
        boxes = [Obstacle(np.array(o['center']), np.array(o['half'])) for o in obs['obstacles']]
        speeds = [desired]
        for angle in np.linspace(-math.pi, math.pi, 25):
            speeds.append(np.array([math.cos(angle), math.sin(angle), 0])*min(obs['speed'], max(.4, distance)))
        speeds.append(np.zeros(3))
        best, cost = np.zeros(3), float('inf')
        for velocity in speeds:
            norm = np.linalg.norm(velocity)
            if norm > obs['speed']: velocity = velocity/norm*obs['speed']
            endpoint = p+velocity*.8
            if np.any(endpoint[:2] < .6) or np.any(endpoint[:2] > obs['size']-.6): continue
            if any(segment_box(p, endpoint, box, .6) for box in boxes): continue
            value = np.linalg.norm(velocity-desired)**2
            for n in obs['neighbors']:
                r = np.linalg.norm(endpoint-(np.array(n['position'])+np.array(n['velocity'])*.8))
                value += max(0., 1.-r)**2*20
            if value < cost: best, cost = velocity, value
        return dict(velocity=best, intent=self.goal)
