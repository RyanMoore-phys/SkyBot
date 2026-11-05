"""IMP-07 local probe: does KILLCOUNT credit deaths the player did not cause? Real ViZDoom, synchronous, no learner. Not evidence for a decision."""
import json, sys, time, random
import vizdoom as vzd
WAD = "roms/doom/freedoom2.wad"
BUTTONS = ["MOVE_FORWARD","MOVE_BACKWARD","MOVE_LEFT","MOVE_RIGHT","ATTACK","USE","TURN_LEFT_RIGHT_DELTA"]
ACT = [{},{"MOVE_FORWARD":1},{"MOVE_BACKWARD":1},{"TURN_LEFT_RIGHT_DELTA":-4},{"TURN_LEFT_RIGHT_DELTA":4},{"ATTACK":1},{"MOVE_FORWARD":1,"ATTACK":1},{"USE":1},{"MOVE_LEFT":1},{"MOVE_RIGHT":1},
       {"MOVE_FORWARD":1,"TURN_LEFT_RIGHT_DELTA":-4},{"MOVE_FORWARD":1,"TURN_LEFT_RIGHT_DELTA":4},{"MOVE_FORWARD":1},{},{},{"MOVE_FORWARD":1,"USE":1}]
FIRE = {5,6}
def run(mp, fire, tics, seed):
    g = vzd.DoomGame(); g.set_doom_game_path(WAD); g.set_doom_map(mp); g.set_window_visible(False); g.set_sound_enabled(False)
    g.set_screen_resolution(vzd.ScreenResolution.RES_160X120); g.set_episode_timeout(0); g.set_seed(seed); g.set_doom_skill(3)
    g.set_available_buttons([getattr(vzd.Button,b) for b in BUTTONS]); g.set_available_game_variables([vzd.GameVariable.KILLCOUNT, vzd.GameVariable.ITEMCOUNT])
    g.set_mode(vzd.Mode.PLAYER); g.init(); r = random.Random(seed)
    vec = [[a.get(b,0) for b in BUTTONS] for a in ACT]
    allowed = [i for i in range(16) if fire or i not in FIRE]
    k=i=d=0; pk=pi=0; t=0; lives=[]; t0=0
    while t < tics:
        if g.is_episode_finished():
            if g.is_player_dead(): d+=1
            lives.append(t-t0); t0=t; g.new_episode(); pk=pi=0
        a = r.choice(allowed); g.make_action(vec[a], 6); t+=6
        if g.is_episode_finished(): continue
        v = g.get_state().game_variables
        kk,ii = float(v[0]),float(v[1])
        k += max(0.0,kk-pk); i += max(0.0,ii-pi); pk,pi=kk,ii
    g.close()
    return dict(map=mp, fire=fire, seed=seed, game_minutes=round(tics/35/60,1), kills=k, items=i, deaths=d, mean_life_s=round(sum(lives)/max(1,len(lives))/35,1))
out=[]
t=time.time()
for mp in ("MAP32","MAP01","MAP29"):
    for seed in (1,2,3):
        for fire in (True,False):
            res=run(mp,fire,35*60*20,seed); out.append(res); print(json.dumps(res),flush=True)
print("wall",round(time.time()-t,1))
