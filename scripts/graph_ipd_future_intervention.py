"""Fork stochastic continuations after a fixed intervention round, not before."""
import hashlib
import json
import random
import numpy as np
import torch
from graph_ipd_action_intervention import ActionIntervention


class FutureIntervention(ActionIntervention):
    def __init__(self, actors, agent, round_number, action, environment_rng, future_seed):
        super().__init__(actors, agent, round_number, action)
        self.environment_rng = environment_rng
        self.future_seed = future_seed
        self.fork = None

    def loop(self, values):
        for step in super().loop(values):
            if step == self.at:  # Round at+1: round at fully executed and recorded.
                assert self.event is not None and len(self.rewards) == self.at
                before = [{k:v.hexdigest() for k,v in a.trace_hashes.items()} for a in self.actors]
                hashes = []
                if self.future_seed >= 0:
                    # Fresh SeedSequence streams, identically assigned to C/D branches.
                    streams = np.random.SeedSequence([712081, self.future_seed]).spawn(len(self.actors)+1)
                    self.environment_rng.bit_generator.state = np.random.default_rng(streams[0]).bit_generator.state
                    for actor, stream in zip(self.actors, streams[1:]):
                        assert isinstance(actor.obj.rng, np.random.Generator)
                        obj_stream, wrapper_stream = stream.spawn(2)
                        actor.obj.rng = np.random.default_rng(obj_stream)
                        seed = int(wrapper_stream.generate_state(1, dtype=np.uint32)[0])
                        tg = torch.Generator(device='cpu'); tg.manual_seed(seed)
                        actor.rng = (tg.get_state(), np.random.RandomState(seed).get_state(), random.Random(seed).getstate())
                        digest = hashlib.sha256(actor.rng[0].numpy().tobytes())
                        digest.update(json.dumps(actor.obj.rng.bit_generator.state, sort_keys=True).encode())
                        hashes.append(digest.hexdigest())
                self.fork = dict(future_seed=self.future_seed, before_round=step+1,
                    decision_hashes_through_intervention=before, actor_rng_hashes=hashes,
                    scope='Conditional on the whole intervention round; no parameter updates; -1 preserves original RNG')
            yield step

    def result(self):
        result = super().result()
        assert self.fork is not None, 'Evaluation must continue beyond intervention round'
        result['future_control'] = self.fork
        return result
