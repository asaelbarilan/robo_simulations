"""Load an actual author paper configuration through the unchanged runtime adapter.

Do not edit the shared adapter while existing trainers run. Source provenance is
replaced before the first population is initialized; all effective settings saved.
"""
from pathlib import Path
import json
import hashlib
import traceback
import graph_ipd_original_loop_smoke as h

assert h.LONG_RUN and not h.FROZEN and not h.REPLAY
name = h.arg_value('--paper-config', '')
allowed = {f'ps_len{length}_{identity}' for length in [1,5,10] for identity in ['noid','binary']}
assert name in allowed, name
source = h.SOURCE / 'configs/paper' / f'{name}.yaml'
assert source.is_file()
prepare_original = h.prepare_config
population_original = h.runner.set_population


def prepare(prefix, ignored):
    assert prefix == 'paper/'
    config = prepare_original(prefix, h.OmegaConf.load(source))
    reference = prepare_original(prefix, h.OmegaConf.load(h.SOURCE/'configs/paper/ps_len5_noid.yaml'))
    actual = h.OmegaConf.to_container(config, resolve=True)
    expected = h.OmegaConf.to_container(reference, resolve=True)
    expected['state']['len_history'] = int(name.split('_')[1][3:])
    expected['state']['agent_id'] = 'none' if name.endswith('noid') else 'binary'
    assert actual == expected, 'Unexpected differences beyond declared history/identity settings'
    return config


def populate(config, rep, rng, game, stm):
    path = h.OUT/'provenance.json'
    provenance = json.loads(path.read_text())
    provenance.update(source_config=f'configs/paper/{name}.yaml',
                      source_config_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      configuration_wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      state_dimension=int(stm.dim_state),
                      configuration_scope='Actual author configuration; only history length and explicit identity differ from length5/noidentity')
    path.write_text(json.dumps(provenance, indent=2))
    expected_dim = 2*config.state.len_history + (5 if config.state.agent_id == 'binary' else 0)
    assert stm.dim_state == expected_dim
    return population_original(config, rep, rng, game, stm)


h.prepare_config = prepare
h.runner.set_population = populate
try:
    h.main()
except Exception:
    if h.OUT.exists():
        (h.OUT/'configuration_failure.txt').write_text(traceback.format_exc())
    raise
finally:
    h.prepare_config = prepare_original
    h.runner.set_population = population_original
