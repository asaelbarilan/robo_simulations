import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from .swarm import Config, rollout
from .policies import LocalRescuer


def main():
    p=argparse.ArgumentParser(description='Rendered UAV simulation and shared-world SAR')
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('list',help='List retained native single-drone tasks')
    native=sub.add_parser('native',help='Render a retained single-drone task at reset')
    native.add_argument('--scenario',default='turn_search')
    native.add_argument('--seed',type=int,default=1061)
    native.add_argument('--out',default='outputs/native')
    demo=sub.add_parser('demo',help='Run and render a multi-drone SAR episode')
    demo.add_argument('--agents',type=int,default=6)
    demo.add_argument('--seed',type=int,default=1061)
    demo.add_argument('--duration',type=float,default=75)
    demo.add_argument('--scene',choices=['open','clutter'],default='open')
    demo.add_argument('--no-radio',action='store_true')
    demo.add_argument('--no-loss',action='store_true')
    demo.add_argument('--heterogeneous',action='store_true')
    demo.add_argument('--out',default='outputs/demo')
    experiment=sub.add_parser('experiment',help='Paired-seed SAR factor comparison')
    experiment.add_argument('--seeds',type=int,default=10)
    experiment.add_argument('--out',default='outputs/experiments')
    a=p.parse_args()
    if a.command=='list':
        from .native import catalogue
        print('\n'.join(catalogue())); return
    if a.command=='demo':
        c=Config(agents=a.agents,seed=a.seed,duration=a.duration,scene=a.scene,communication=not a.no_radio,
                 loss_agent=-1 if a.no_loss else 0,heterogeneous=a.heterogeneous)
        w=rollout(c,LocalRescuer,record=True)
        print(json.dumps(w.metrics()),flush=True)
        from .replay import export
        print(export(w,a.out).resolve()); return
    if a.command=='native':
        import asyncio
        from .native import make
        from .core.frame_store import global_store
        async def render():
            env,mission=make(a.scenario)
            await env.reset(mission,a.seed)
            observation=await env.observe()
            out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
            global_store().get(observation.rgb.uri).save(out/'rgb.png')
            import numpy as np
            np.save(out/'depth.npy',global_store().get(observation.depth.uri))
            await env.close()
            print(out.resolve())
        asyncio.run(render());return
    from .experiments import run
    run(a.seeds,Path(a.out))


if __name__=='__main__': main()
