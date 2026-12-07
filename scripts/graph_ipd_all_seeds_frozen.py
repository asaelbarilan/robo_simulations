"""Fixed final-checkpoint evaluation of all declared populations; no training edits."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from graph_ipd_all_seeds_audit import CONDITIONS

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'docs/graph_ipd_all_seeds_frozen_protocol.json'
OUT = ROOT / 'examples/graph_ipd_all_seeds_frozen_v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ready():
    pending = []
    for label, folder in CONDITIONS.items():
        source = ROOT / 'examples' / folder
        progress = json.loads((source / 'progress.json').read_text())
        if progress.get('status') != 'completed' or not (source / 'result.json').exists():
            pending.append(label)
            continue
        assert progress['repetitions'] == 3 and progress['rounds_per_repetition'] == 200000
        cfg = json.loads((source / 'effective_config.json').read_text())
        assert cfg['repeat_experiment'] == 3 and cfg['num_steps'] == 200000
        for rep in range(3):
            assert (source / f'policy_rep{rep}_round200000.pt').is_file()
    return pending


def cases():
    for label, folder in CONDITIONS.items():
        for rep in range(3):
            for mode in (['random'] if label.startswith('random_') else ['self', 'random']):
                yield label, rep, mode, ROOT / 'examples' / folder / f'policy_rep{rep}_round200000.pt'


def verify_case(path, checkpoint, mode, protocol):
    saved = json.loads((path / 'protocol.json').read_text())
    result = json.loads((path / 'result.json').read_text())
    assert saved['checkpoint_sha256'] == digest(checkpoint)
    assert saved['donor_sha256'] == saved['checkpoint_sha256']
    assert saved['mode'] == mode and not saved['learning'] and not saved['plumbing_only']
    assert saved['steps'] == protocol['rounds_per_world']
    assert saved['seeds'] == protocol['evaluation_world_seeds']
    assert not result['plumbing_only']
    assert [w['seed'] for w in result['worlds']] == saved['seeds']
    assert all(w['policy_unchanged'] and len(w['actors']) == 64 for w in result['worlds'])
    return saved['checkpoint_sha256']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Readiness only; no outcomes or output writes')
    args = parser.parse_args()
    pending = ready()
    if pending:
        raise SystemExit('Waiting for complete training; no evaluation started: ' + ', '.join(pending))
    if args.check:
        print('All six training batches ready; evaluation not started')
        return
    protocol = json.loads(PROTOCOL.read_text())
    planned = list(cases())
    assert len(planned) == protocol['case_count'] == 30
    # Record local adapters and upstream Python sources; never mix versions on resume.
    sources = {p.name: digest(p) for p in sorted((ROOT / 'scripts').glob('graph_ipd_*.py'))}
    upstream = ROOT.parent / 'research/external/graph_ipd'
    upstream_sources = {str(p.relative_to(upstream)): digest(p) for p in sorted(upstream.rglob('*.py'))}
    assert upstream_sources, 'Upstream implementation missing'
    configs = {label: {name: digest(ROOT / 'examples' / folder / name)
        for name in ['effective_config.json', 'provenance.json']} for label, folder in CONDITIONS.items()}
    provenance = dict(protocol_sha256=digest(PROTOCOL), sources=sources,
        upstream_sources=upstream_sources, training_metadata=configs,
        checkpoints={f'{label}_rep{rep}_{mode}': digest(cp) for label, rep, mode, cp in planned})
    if OUT.exists():
        assert json.loads((OUT / 'provenance.json').read_text()) == provenance
    else:
        OUT.mkdir()
        (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    completed = []
    for label, rep, mode, checkpoint in planned:
        name = f'graph_ipd_allseed_final_{label}_rep{rep}_{mode}_v1'
        destination = ROOT / 'examples' / name
        if not destination.exists():
            subprocess.run([sys.executable, str(ROOT / 'scripts/graph_ipd_checkpoint_eval.py'),
                '--checkpoint', str(checkpoint), '--mode', mode, '--steps', str(protocol['rounds_per_world']),
                '--seeds', ','.join(map(str, protocol['evaluation_world_seeds'])), '--out', name],
                cwd=ROOT, check=True)
        # Incomplete existing cases fail visibly; never overwrite or silently skip them.
        sha = verify_case(destination, checkpoint, mode, protocol)
        completed.append(dict(condition=label, repetition=rep, mode=mode, folder=name, checkpoint_sha256=sha))
        (OUT / 'progress.json').write_text(json.dumps(dict(completed=len(completed), total=len(planned))))
        print(f'Verified frozen case {len(completed)}/{len(planned)}', flush=True)
    (OUT / 'result.json').write_text(json.dumps(dict(status='completed', cases=completed,
        note='Policy integrity only here; raw payoff verification and population-level analysis remain required'), indent=2))


if __name__ == '__main__':
    main()
