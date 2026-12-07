"""Counterfactual policy-input audit, not a learned-policy or sensor benchmark.

The 5m range below is an explicit proposed observation boundary. No claim is
made that the existing facility already implements this sensor.
"""
from pathlib import Path
import copy
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from uavsim.directed_facility import DirectedWorld, keys_and_values
from uavsim.directed_history import Memory


def candidate_observation(w, observer, radius):
    distances = np.linalg.norm(w.stations - w.pos[observer], axis=1)
    return dict(own_position=w.pos[observer].tolist(), own_phase=int(w.phase[observer]),
                own_load=float(w.dirt[observer]),
                gauges=[dict(station=j, load=float(w.dirt[j])) for j in range(w.cfg.agents)
                        if distances[j] <= radius])


def main():
    out = ROOT / 'examples/native_information_boundary_probe_v1'
    if out.exists():
        raise SystemExit('Preserve existing probe; use its recorded result.')
    left = DirectedWorld(6, 1701, False)
    observer, changed, radius = 0, 5, 5.0
    left.dirt[changed] = 0.
    right = copy.deepcopy(left)
    right.dirt[changed] = 5.
    assert np.array_equal(left.pos, right.pos)
    assert np.array_equal(left.phase, right.phase)
    observation = candidate_observation(left, observer, radius)
    assert observation == candidate_observation(right, observer, radius)
    q = np.zeros((6, 7, 3, 4, 2, 3))
    before, _, actions = keys_and_values(q, left, observer)
    after, _, actions_after = keys_and_values(q, right, observer)
    assert np.array_equal(actions, actions_after)
    differences = [int(actions[i]) for i in range(len(actions)) if before[i] != after[i]]
    assert differences == [changed + 2]
    memory = Memory(6, True)
    assert memory.context(left, observer) == memory.context(right, observer)
    distance = float(np.linalg.norm(left.stations[changed] - left.pos[observer]))
    assert distance > radius
    index = list(actions).index(changed + 2)
    sources = {name: hashlib.sha256((ROOT / 'src/uavsim' / name).read_bytes()).hexdigest()
               for name in ['directed_facility.py', 'directed_history.py', 'persistent_facility.py']}
    result = dict(
        kind='Deterministic counterfactual input-dependence audit; no training',
        agents=6, observer=observer, changed_station=changed,
        candidate_sensor_radius_m=radius, changed_station_distance_m=distance,
        local_observation_equal=True, own_memory_context_equal=True,
        policy_service_input_before=before[index], policy_service_input_after=after[index],
        changed_loads=[0., 5.], action_ids_with_changed_inputs=differences,
        sources_sha256=sources,
        conclusion='Current service policy inputs depend on a gauge outside the proposed local range.',
        limitations=[
            'Five-meter sensing is a proposed boundary, not an existing sensor or calibrated camera.',
            'No occlusion, identity detection, visual perception or noisy measurements tested.',
            'This detects input dependence, not an action difference in a trained policy.',
            'A local sensing adapter and information-matched training remain unimplemented.',
            'No communication messages does not imply local-only information.'
        ])
    out.mkdir()
    (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
