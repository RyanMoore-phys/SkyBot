"""IMP-07 local probe 2: which engine counters credit only the player? Fire on and off, three maps. No learner. Not evidence for a decision."""
import json, random, sys
import vizdoom as vzd
WAD = "roms/doom/freedoom2.wad"
BUTTONS = ["MOVE_FORWARD","MOVE_BACKWARD","MOVE_LEFT","MOVE_RIGHT","ATTACK","USE","TURN_LEFT_RIGHT_DELTA"]
ACT = [{},{"MOVE_FORWARD":1},{"MOVE_BACKWARD":1},{"TURN_LEFT_RIGHT_DELTA":-4},{"TURN_LEFT_RIGHT_DELTA":4},{"ATTACK":1},{"MOVE_FORWARD":1,"ATTACK":1},{"USE":1},{"MOVE_LEFT":1},{"MOVE_RIGHT":1},
       {"MOVE_FORWARD":1,"TURN_LEFT_RIGHT_DELTA":-4},{"MOVE_FORWARD":1,"TURN_LEFT_RIGHT_DELTA":4},{"MOVE_FORWARD":1},{},{},{"MOVE_FORWARD":1,"USE":1}]
VARS = ["KILLCOUNT","ITEMCOUNT","HITCOUNT","HITS_TAKEN","DAMAGECOUNT","DAMAGE_TAKEN","FRAGCOUNT"]
def run(mp, fire, tics, seed):
    g = vzd.DoomGame(); g.set_doom_game_path(WAD); g.set_doom_map(mp); g.set_window_visible(False); g.set_sound_enabled(False)
    g.set_screen_resolution(vzd.ScreenResolution.RES_160X120); g.set_episode_timeout(0); g.set_seed(seed); g.set_doom_skill(3)
    g.set_available_buttons([getattr(vzd.Button,b) for b in BUTTONS]); g.set_available_game_variables([getattr(vzd.GameVariable,v) for v in VARS])
    g.set_mode(vzd.Mode.PLAYER); g.init(); r = random.Random(seed)
    vec = [[a.get(b,0) for b in BUTTONS] for a in ACT]; allowed = [i for i in range(16) if fire or i not in (5,6)]
    tot = {v:0.0 for v in VARS}; prev = {v:0.0 for v in VARS}; t=d=0
    while t < tics:
        if g.is_episode_finished():
            d += int(g.is_player_dead()); g.new_episode(); prev = {v:0.0 for v in VARS}
        g.make_action(vec[r.choice(allowed)], 6); t += 6
        if g.is_episode_finished(): continue
        for v,x in zip(VARS, g.get_state().game_variables):
            x=float(x); tot[v]+=max(0.0,x-prev[v]); prev[v]=x
    g.close(); return dict(map=mp, fire=fire, seed=seed, deaths=d, **{k.lower():round(v) for k,v in tot.items()})
for mp in ("MAP32","MAP01","MAP29"):
    for seed in (1,2):
        for fire in (True,False):
            print(json.dumps(run(mp,fire,35*60*15,seed)),flush=True)
