"""Inspect author numpy-only checkpoint payloads without arbitrary pickle globals."""
from pathlib import Path
import pickle,json,hashlib,io
import numpy as np

class ArrayUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('numpy','ndarray'):return np.ndarray
        if (module,name)==('numpy','dtype'):return np.dtype
        if module in ('numpy.core.multiarray','numpy._core.multiarray') and name=='_reconstruct':
            return np.core.multiarray._reconstruct
        raise pickle.UnpicklingError(f'Non-array global rejected: {module}.{name}')

def load_arrays(path):
    return ArrayUnpickler(io.BytesIO(Path(path).read_bytes())).load()

def main():
    root=Path(__file__).resolve().parents[1]
    source=root.parent/'research/external/SocialJax_v1_1_0/checkpoints'
    rows=[]
    for task,file in [('cleanup','clean_up_seed30_reward_individual.pkl'),('harvest_open','harvest_common_open_seed30_reward_individual.pkl')]:
        p=source/file;data=load_arrays(p);shapes={}
        def walk(x,key=''):
            if isinstance(x,dict):
                for k,v in x.items():walk(v,key+'/'+str(k))
            else:
                assert isinstance(x,np.ndarray) and np.isfinite(x).all()
                shapes[key]=dict(shape=list(x.shape),dtype=str(x.dtype))
        walk(data)
        rows.append(dict(task=task,file=file,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            size=p.stat().st_size,arrays=shapes,
            provenance='Present in pinned release; latest checkpoint change is fix transfer; reward-exchange runner writes this filename',
            evidence_use='Excluded from strict individual-training emergence evidence; historical training log unavailable',
            training_budget='not established from checkpoint',sharing='single parameter tree; evaluate as shared policy'))
    out=root/'examples/socialjax_author_checkpoints_v1';out.mkdir(exist_ok=True)
    (out/'inventory.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(json.dumps([{k:r[k] for k in ['task','sha256','size','sharing']} for r in rows]))

if __name__=='__main__':main()
