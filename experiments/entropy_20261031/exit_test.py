import os,sys,time,yaml
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]))
root=str(__import__('pathlib').Path(__file__).resolve().parents[2]); S=sys.argv[1]; os.chdir(S+'/entropy')
from developmental_ai.environments.vizdoom_env import ViZDoomEnvAdapter
cfg=yaml.safe_load(open(root+'/configs/games/doom.yaml'))['game']
for rt in (False,True):
    c=dict(cfg,rom=root+'/'+cfg['rom'],realtime=rt,checkpoint={'enabled':False},stuck={'enabled':False},maps=['MAP01','MAP02'])
    e=ViZDoomEnvAdapter(c,image_size=128,seed=1)
    e.reset()
    for _ in range(10): e.step(1); time.sleep(.05 if rt else 0)
    print('realtime',rt,'start: exits',e.exits,'deaths',e.deaths,flush=True)
    e._g.send_game_command('changemap MAP02')
    fin=None;mapseen=set()
    for k in range(60):
        o,r,t,tr,i=e.step(1)
        ev=i.get('evaluator') or {}
        if ev.get('map'): mapseen.add(ev['map'])
        if t or tr:
            fin=k
            if not rt: e.reset()
        time.sleep(.05 if rt else 0)
    print('  after changemap: exits',e.exits,'deaths',e.deaths,'terminated at step',fin,'adapter map',e.maps[e._map_i],'evaluator maps',mapseen,flush=True)
    e.close()
