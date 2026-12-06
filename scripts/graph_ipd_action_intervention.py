"""One-action frozen-policy intervention with original RNG consumption retained."""
import types
import numpy as np
import torch


class ActionIntervention:
    def __init__(self,actors,agent,round_number,action):
        self.actors=actors;self.agent=agent;self.at=round_number;self.action=action
        self.round=0;self.event=None;self.rewards=[];self.prefix_hashes=None
        target=actors[2*agent].obj;original_act=target.act

        def act(obj,state,is_me=False):
            sampled=original_act(state,is_me)
            if is_me and self.round==self.at:
                assert self.event is None
                with torch.no_grad():q=obj(state).reshape(-1).numpy().tolist()
                played=sampled if action=='sampled' else int(action)
                assert obj.train_buffer['actions'][-1]==sampled
                obj.train_buffer['actions'][-1]=played
                self.event=dict(round=self.round,agent=agent,partner=actors[2*agent+1].trace['select_partner'][-1],
                    sampled_action=int(sampled),played_action=int(played),q_values=q,
                    greedy_C_margin=float(q[1]-q[0]),opponent_state=np.asarray(state).tolist())
                return played
            return sampled
        target.act=types.MethodType(act,target)

    def loop(self,values):
        for step in values:
            self.round=step+1
            if self.round==self.at:
                self.prefix_hashes=[{k:v.hexdigest() for k,v in a.trace_hashes.items()} for a in self.actors]
            yield step
            # Frozen evaluator clears all buffers at the start of every round.
            reward=[float(sum(a.obj.train_buffer['rewards'])) for a in self.actors[::2]]
            assert sum(len(a.obj.train_buffer['rewards']) for a in self.actors[::2])==64
            self.rewards.append(reward)

    def result(self):
        assert self.event is not None,'Intervention round was not reached'
        return dict(event=self.event,prefix_decision_hashes=self.prefix_hashes,rewards_by_round_and_player=self.rewards,
            scope='Single forced initiator action in frozen population; no social reward or learning. Subsequent policies remain responsive. Retains original action sampling draws before override; finite-horizon conditional comparison, not motive inference.')
