"""Version-guarded isolated extension; original frozen evaluator remains intact."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
source_path = ROOT/'scripts/graph_ipd_checkpoint_eval.py'
assert '--future-seed' in sys.argv
index = sys.argv.index('--future-seed')
future_seed = int(sys.argv[index+1]); assert future_seed >= -1
del sys.argv[index:index+2]
assert '--intervene-agent' in sys.argv and '--intervene-action' in sys.argv
source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
assert source_sha == '5f2283edbd5dc7971bc1f04cb631239ba91e43d53ca389fe080e3a4f2fa1c5d1'
source = source_path.read_text()
old = 'from graph_ipd_action_intervention import ActionIntervention'
assert source.count(old) == 1
source = source.replace(old, 'from graph_ipd_future_intervention import FutureIntervention')
old = 'intervention_tracker=ActionIntervention(h.Actor.all,args.intervene_agent,args.intervene_round,args.intervene_action)'
assert source.count(old) == 1
new = '''assert config.agentnet.name=='complete' and not config.agentnet.growing and config.freq_rewire<0
        assert config.select_partner and not config.select_partner2 and not config.selected_history
        intervention_tracker=FutureIntervention(h.Actor.all,args.intervene_agent,args.intervene_round,args.intervene_action,rng,FUTURE_SEED)'''
source = source.replace(old, new)
old = "(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))"
assert source.count(old) == 3
new = "protocol['future_control']=dict(future_seed=FUTURE_SEED,fork_after_round=args.intervene_round,base_evaluator_sha256=BASE_SHA)\n" + old
source = source.replace(old, new, 1)
namespace = dict(__file__=str(source_path), __name__='__main__', FUTURE_SEED=future_seed, BASE_SHA=source_sha)
exec(compile(source, str(source_path)+'[future-control]', 'exec'), namespace)
out = namespace['OUT']
(out/'instrumented_evaluator.py.txt').write_text(source)
(out/'future_instrumentation.json').write_text(json.dumps(dict(
    future_seed=future_seed, base_evaluator_sha256=source_sha,
    instrumented_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
    future_module_sha256=hashlib.sha256((ROOT/'scripts/graph_ipd_future_intervention.py').read_bytes()).hexdigest(),
    limits=['Static complete graph only; selected_history disabled; no learning',
            'Global histories remain; not a robotics implementation',
            'Plumbing validation required before scientific repeated-future study']), indent=2))
