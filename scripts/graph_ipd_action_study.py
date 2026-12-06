"""Run declared identities/branches in one process, retaining all outcomes."""
from pathlib import Path
import argparse,json,runpy,sys,time,gc,hashlib
p=argparse.ArgumentParser();p.add_argument('--condition',choices=['original','corrected'],required=True)
args=p.parse_args();ROOT=Path(__file__).resolve().parents[1]
protocol_path=ROOT/'docs/graph_ipd_action_study20k_protocol.json'
protocol=json.loads(protocol_path.read_text())
checkpoint=ROOT/f'examples/graph_ipd_long_{args.condition}_v1/policy_rep0_round20000.pt'
OUT=ROOT/f'examples/graph_ipd_action_study20k_{args.condition}_v1'
assert not OUT.exists(),'Fresh batch output required';assert checkpoint.exists()
OUT.mkdir();records=[]
(OUT/'protocol.json').write_text(json.dumps(dict(**protocol,condition=args.condition,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()),indent=2))
started=time.time()
for agent in protocol['agent_ids']:
    for action in protocol['forced_actions']:
        name=f'graph_ipd_action20k_{args.condition}_a{agent}_{action}_v1'
        sys.argv=[str(ROOT/'scripts/graph_ipd_checkpoint_eval.py'),'--checkpoint',str(checkpoint),'--mode','self',
            '--steps',str(protocol['total_rounds']),'--seeds',','.join(map(str,protocol['evaluation_worlds'])),
            '--intervene-agent',str(agent),'--intervene-round',str(protocol['intervention_round']),
            '--intervene-action',str(action),'--out',name]
        # runpy reinitializes evaluator globals; its finally restores source hooks.
        runpy.run_path(sys.argv[0],run_name='__main__');gc.collect()
        result=json.loads((ROOT/'examples'/name/'result.json').read_text())
        assert len(result['worlds'])==4 and all(w['policy_unchanged'] for w in result['worlds'])
        records.append(dict(agent=agent,action=action,output=name))
        progress=dict(status='running',completed_cases=records,elapsed_seconds=time.time()-started)
        tmp=OUT/'progress.tmp';tmp.write_text(json.dumps(progress,indent=2));tmp.replace(OUT/'progress.json')
        print(f'Completed {len(records)}/16 cases in {args.condition}',flush=True)
assert len(records)==16
(OUT/'result.json').write_text(json.dumps(dict(status='completed all declared cases',cases=records,elapsed_seconds=time.time()-started),indent=2))
