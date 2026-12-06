"""Paired finite-continuation material effects; no inference of motives."""
import numpy as np


def paired_action_metrics(defect,cooperate,horizons=(1,10,100,1000),discounts=(1.,.99)):
    a=defect['event'];b=cooperate['event']
    assert a['played_action']==0 and b['played_action']==1
    assert {k:v for k,v in a.items() if k!='played_action'}=={k:v for k,v in b.items() if k!='played_action'}
    assert defect['prefix_decision_hashes']==cooperate['prefix_decision_hashes']
    assert len(defect['prefix_decision_hashes'])==64
    d=np.asarray(defect['rewards_by_round_and_player'],dtype=float)
    c=np.asarray(cooperate['rewards_by_round_and_player'],dtype=float)
    assert d.shape==c.shape and d.ndim==2 and d.shape[1]==32
    assert np.isfinite(d).all() and np.isfinite(c).all()
    start=a['round']-1;actor=a['agent'];recipient=a['partner']
    assert 0<=actor<32 and 0<=recipient<32 and actor!=recipient and start>=0
    assert np.array_equal(d[:start],c[:start])
    diff=c[start:]-d[start:]
    immediate=np.zeros(32);immediate[actor]=-.1;immediate[recipient]=.5
    assert np.allclose(diff[0],immediate,atol=1e-8,rtol=0)
    rows=[]
    for horizon in horizons:
        assert 1<=horizon<=len(diff)
        for gamma in discounts:
            assert 0<gamma<=1
            vector=(diff[:horizon]*gamma**np.arange(horizon)[:,None]).sum(axis=0)
            own=float(vector[actor]);others=float(vector.sum()-own)
            category='costly_to_actor_beneficial_to_others_total' if own< -1e-8 and others>1e-8 else 'actor_and_others_total_positive' if own>1e-8 and others>1e-8 else 'other_or_neutral'
            rows.append(dict(horizon=horizon,gamma=gamma,actor_delta=own,recipient_delta=float(vector[recipient]),
                others_total_delta=others,all_player_deltas=vector.tolist(),category=category))
    return dict(event=a,policy_selected_help=bool(a['sampled_action']==1 and a['greedy_C_margin']>1e-6),effects=rows,
        interpretation='One realized C-minus-D continuation from one state. Others-total gain need not benefit every other player. Not expected-value optimality or intrinsic altruism.')
