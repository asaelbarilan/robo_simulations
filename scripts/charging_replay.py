import argparse,json
from pathlib import Path
from uavsim.charging_game import ChargingConfig
from uavsim.charging_replay import export

p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
p.add_argument('--agents',type=int,default=6);p.add_argument('--ports',type=int,default=1)
p.add_argument('--model',type=Path);a=p.parse_args()
print(json.dumps(export(a.out,ChargingConfig(agents=a.agents,ports=a.ports),model=a.model)))
