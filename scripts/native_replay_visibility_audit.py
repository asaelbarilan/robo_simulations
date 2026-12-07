"""Offline sensing coverage of every existing directed-service showcase trace.

No retraining, policy intervention or estimate of performance under local input.
Counts are observer/frame opportunities, not independent trials or help events.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from uavsim.directed_facility import DirectedWorld
from uavsim.facility_observation import observe
from uavsim.persistent_facility import SERVICE

SOURCES = [
    'examples/directed_facility_v1/replay_random/trace.json',
    'examples/directed_facility_v1/replay_learned/trace.json',
    'examples/directed_history_probe_v1/replay_comparison/trace.json',
]


def main():
    out = ROOT / 'examples/native_replay_visibility_v1'
    if out.exists():
        raise SystemExit('Preserve existing audit.')
    results = []
    for source in SOURCES:
        raw = (ROOT / source).read_bytes()
        data = json.loads(raw)
        branches = data['branches'] if 'branches' in data else [data]
        for branch_index, branch in enumerate(branches):
            metrics = branch['metrics']
            n = metrics['config']['agents']
            geometry = DirectedWorld(n, metrics['seed'], metrics['allow_self'])
            frames = branch['frames']
            assert len({f['time'] for f in frames}) == len(frames)
            rows = []
            for radius in [1., 3., 5., 10.]:
                visible_gauges = visible_peers = visible_service = service_opportunities = 0
                for frame in frames:
                    world = SimpleNamespace(cfg=geometry.cfg, stations=geometry.stations,
                        pos=np.array(frame['positions']), phase=np.array(frame['phase']),
                        dirt=np.array(frame['dirt']), time=frame['time'])
                    distance = np.linalg.norm(world.pos[:, None, :] - world.stations[None, :, :], axis=2)
                    # Geometrically attributable activity, not actual material transfer.
                    active = (world.phase == SERVICE) & ((distance < .35).sum(axis=1) == 1)
                    service_opportunities += int(active.sum()) * (n - 1)
                    for observer in range(n):
                        sensed = observe(world, observer, radius)
                        visible_gauges += sum(value is not None for j, value in enumerate(sensed.station_loads) if j != observer)
                        visible_peers += sum(peer is not None for peer in sensed.peers)
                        visible_service += sum(peer is not None and peer.service_station is not None for peer in sensed.peers)
                opportunities = len(frames) * n * (n - 1)
                assert 0 <= visible_gauges <= opportunities and 0 <= visible_peers <= opportunities
                assert 0 <= visible_service <= service_opportunities
                rows.append(dict(radius_m=radius, gauge_observer_frame_opportunities=opportunities,
                    visible_other_gauges=visible_gauges, visible_peer_frames=visible_peers,
                    gauge_coverage=visible_gauges/opportunities, peer_coverage=visible_peers/opportunities,
                    service_observer_frame_opportunities=service_opportunities,
                    visible_service_frames=visible_service,
                    service_coverage=visible_service/service_opportunities if service_opportunities else None))
            for key in ['visible_other_gauges', 'visible_peer_frames', 'visible_service_frames']:
                assert all(a[key] <= b[key] for a, b in zip(rows, rows[1:]))
            results.append(dict(source=source, source_sha256=hashlib.sha256(raw).hexdigest(),
                branch=branch_index, frames=len(frames), first_time=frames[0]['time'], last_time=frames[-1]['time'],
                agents=n, radii=rows))
    out.mkdir()
    payload = dict(results=results, observation_source_sha256=hashlib.sha256((ROOT/'src/uavsim/facility_observation.py').read_bytes()).hexdigest(),
        limitations=['Existing showcase traces, not representative or independent training samples.',
            'Policies acted with their original information. Offline visibility does not predict retrained behavior.',
            'Counts weight repeated frames, not distinct service episodes, benefit or altruism.',
            'Ideal omnidirectional range, readable gauges and recognizable identity; no occlusion or camera errors.',
            'A zero denominator is reported as null, not zero service coverage.',
            'Service activity inferred at saved frames may omit the final dwell frame after phase transition.'])
    (out/'result.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps([dict(source=r['source'], branch=r['branch'], frames=r['frames'],
        radius5=next(x for x in r['radii'] if x['radius_m']==5)) for r in results]))


if __name__ == '__main__':
    main()
