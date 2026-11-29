"""Actual rollout replay: native pinhole rasterizer + map + onboard camera."""
import html
import json
import math
from types import SimpleNamespace
from dataclasses import asdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .adapters.gym.render import render_frame
from .adapters.gym.deterministic_env import Landmark
from .core.camera import Camera

COLORS = [(43,210,235),(245,178,53),(175,134,255),(250,104,126),(111,220,133),(100,158,255)]

def frame(world, state):
    c = world.cfg
    image = Image.new('RGB', (1100, 690), (14,22,35))
    draw = ImageDraw.Draw(image)
    marks = [SimpleNamespace(position=np.array(t['position'])-np.array([0,0,2.7]), label='R'+str(t['id']), render_size=.3, color=(80,220,140) if t['done'] else (255,170,55)) for t in state['tasks']]
    drones = [dict(id=i, position=p if state['alive'][i] else [p[0],p[1],.2], yaw=state['yaw'][i], color=COLORS[i%6] if state['alive'][i] else (115,115,120)) for i,p in enumerate(state['positions'])]
    overview = render_frame(np.array([15.,-10.,25.]), math.pi/2, world.obstacles, marks, '', Camera(730, 450, 70, -.65), drones=drones, ground_grid=c.size)
    image.paste(overview, (10, 70))
    draw.text((18,14), 'ROBO SIMULATIONS  |  SHARED-WORLD SEARCH & RESCUE', fill='white', font=ImageFont.load_default(size=22))
    completed = sum(t['done'] for t in state['tasks'])
    draw.text((18,43), f"t={state['time']:5.1f}s   |   active {sum(state['alive'])}/{c.agents}   |   rescued {completed}/{c.tasks}   |   packets received {state['delivered']}", fill=(160,195,220), font=ImageFont.load_default(size=16))
    draw.text((24,80), '3D OBSERVER CAMERA', fill='white')
    ox, oy, scale = 770, 100, 9.
    draw.rectangle((ox,oy,ox+c.size*scale,oy+c.size*scale), fill=(24,37,51), outline=(80,100,120))
    point = lambda p: (ox+p[0]*scale, oy+(c.size-p[1])*scale)
    for o in world.obstacles:
        a,b=point(o.center-o.half),point(o.center+o.half)
        draw.rectangle((a[0],b[1],b[0],a[1]), fill=(85,90,100))
    for t in state['tasks']:
        x,y=point(t['position']); color=(80,220,140) if t['done'] else (255,170,55)
        draw.rectangle((x-5,y-5,x+5,y+5), fill=color)
        draw.text((x+6,y-8), str(t['id']), fill=color)
    if c.communication:
        for i,p in enumerate(state['positions']):
            for j,q in enumerate(state['positions'][:i]):
                if state['alive'][i] and state['alive'][j] and np.linalg.norm(np.array(p)-q) <= c.radio_range:
                    draw.line((point(p),point(q)), fill=(40,66,85))
    for i,p in enumerate(state['positions']):
        x,y=point(p); color=COLORS[i%6] if state['alive'][i] else (120,120,120)
        draw.line((x-5,y-5,x+5,y+5), fill=color, width=2)
        draw.line((x-5,y+5,x+5,y-5), fill=color, width=2)
        draw.text((x+6,y), str(i), fill=color)
    draw.text((770,78), 'MAP / RADIO RANGE LINKS', fill='white')
    active = next((i for i,a in enumerate(state['alive']) if a), 0)
    onboard = render_frame(np.array(state['positions'][active]), state['yaw'][active], world.obstacles, marks, '', Camera(270,190,100,-.4), drones=[d for d in drones if d['id'] != active])
    image.paste(onboard, (770,415))
    draw.text((770,394), f'ONBOARD CAMERA / DRONE {active}', fill='white')
    latest = [e for e in world.events if e['time'] <= state['time']][-4:]
    for k,e in enumerate(latest):
        label = f"{e['time']:5.1f}s  " + (f"RESCUE {e['task']} by drones {e['agents']}" if e['kind']=='rescue' else f"DRONE {e['agent']} OFFLINE: {e['reason']}")
        draw.text((20,540+k*24), label, fill=(170,220,190) if e['kind']=='rescue' else (250,150,140), font=ImageFont.load_default(size=15))
    draw.text((20,658), 'Local heuristic | ideal beacon sensor | first-order dynamics | observer view includes ground truth', fill=(140,160,185))
    return image


def export(world, directory):
    out = Path(directory); out.mkdir(parents=True, exist_ok=True)
    data = dict(config=asdict(world.cfg), metrics=world.metrics(), events=world.events, frames=world.trace)
    (out/'trace.json').write_text(json.dumps(data, indent=2), encoding='utf8')
    frames = [frame(world,s) for s in world.trace[::2]]
    if not frames: raise ValueError('Rollout must be recorded')
    frames[0].save(out/'start.png')
    frames[len(frames)//3].save(out/'preview.png')
    frames[-1].save(out/'final.png')
    frames[0].save(out/'swarm.gif', save_all=True, append_images=frames[1:], duration=100, loop=0)
    # Portable interactive playback: no server/CDN/framework required.
    import base64, io
    encoded=[]
    for f in frames:
        b=io.BytesIO(); f.save(b,format='JPEG',quality=80); encoded.append(base64.b64encode(b.getvalue()).decode())
    page='''<!doctype html><meta charset="utf-8"><title>Swarm replay</title>
<style>body{background:#0e1623;color:#dbeafe;font:18px system-ui;margin:24px}img{width:min(1100px,100%);display:block}input{width:70%}button{padding:10px}a{color:#6dd8ec}</style>
<h1>Shared-world search & rescue</h1><p>Recorded simulation. Play/pause or scrub the timeline. Each rescue requires simultaneous nearby agents.</p>
<img id="view"><button id="play">Pause</button> <input id="slider" type="range" min="0" value="0"><span id="time"></span>
<p><a href="trace.json">Full state, configuration and event log</a> · <a href="swarm.gif">Animated GIF</a></p>
<p>Heuristic control; ideal range/line-of-sight beacon sensing. Not a trained visual policy or an aerodynamic simulator. Lines show available radio links, not successful packet delivery.</p>
<script>const frames=FRAMES;const slider=document.getElementById('slider'),view=document.getElementById('view');let playing=true;slider.max=frames.length-1;
function show(){view.src='data:image/jpeg;base64,'+frames[+slider.value];document.getElementById('time').textContent=(+slider.value*.8).toFixed(1)+' s';}slider.oninput=show;
document.getElementById('play').onclick=()=>{playing=!playing;document.getElementById('play').textContent=playing?'Pause':'Play';};setInterval(()=>{if(playing){slider.value=(+slider.value+1)%frames.length;show();}},100);show();</script>'''
    (out/'index.html').write_text(page.replace('FRAMES', json.dumps(encoded)), encoding='utf8')
    return out
