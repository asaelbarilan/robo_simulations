"""Private option-Q learning with locally witnessed partner activity.

This transfers partner-conditioned decisions, not Graph-IPD weights or results.
History is an engineered observation feature, never a reward or reciprocity rule.
"""
from .local_facility import LocalLearner


class PartnerLearner(LocalLearner):
    def __init__(self, identity, agents, seed, max_age=120, gamma=.99, rate=.08):
        super().__init__(identity, agents, seed, max_age, gamma, rate)
        self.last_service = [None] * agents

    def decision(self, percept, epsilon=0., learning=True):
        for peer in percept.peers:
            if peer is not None and peer.service_station is not None:
                self.last_service[peer.identity] = (percept.time, peer.service_station)
        return super().decision(percept, epsilon, learning)

    def candidates(self, percept):
        def history(j):
            item = self.last_service[j]
            if item is None or percept.time-item[0] > self.max_age:
                return -1  # unknown/expired, NOT a defector
            return int(item[1] == self.identity)  # witnessed other-service / own-service
        # Include locally seen partner history for every option so it can affect
        # whether to work, wait or travel, rather than only recipient ranking.
        context = tuple(history(j) for j in range(self.agents) if j != self.identity)
        return [(action, key+context) for action, key in super().candidates(percept)]
