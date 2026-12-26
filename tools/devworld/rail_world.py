"""An UNRELATED world with the same two controls and the same senses as the reach world (GOV-038 3.12): what a brain has lived that owes nothing to arms, tables or balls.

Two discs run on two upright rails on a dark wall. Each control sets where one disc wants to be; it follows with a lag, as a joint does. The body feels each disc's place
as a joint is felt (cos, sin, speed), and the skin says 1 while the two stand at the same height. Lawful, first person, drawn by hand (no MuJoCo). The interface is ReachWorld's.
"""
import numpy as np

T, SIZE = 50, 64
RANGE = np.array([2.0, 2.4])                                     # the same numbers the arm's joints feel (rad)
LAG, X, R, MEET = 0.25, (20, 44), 6, 4                           # share of the way a moment; the rails; a disc's radius; heights this close "meet" (pixels)


class _State:
    def __init__(self):
        self.qpos, self.qvel = np.zeros(2), np.zeros(2)


class RailWorld:
    action_dim, forearm = 2, 0.2

    def __init__(self, seed: int = 0, size: int = SIZE, action_mode: str = "target"):
        if size != SIZE or action_mode != "target":
            raise ValueError("the rail world is 64 x 64 and its controls are targets")
        self.rng, self.data, self.t, self.renderer = np.random.default_rng(seed), _State(), 0, None
        self.yy, self.xx = np.mgrid[:SIZE, :SIZE]

    def heights(self):
        return SIZE / 2 - self.data.qpos / RANGE * (SIZE / 2 - R - 1)

    def distance(self) -> float:                                 # the evaluator's number, in metres' stead: how far apart the discs are, 0 to 1
        h = self.heights()
        return float(abs(h[0] - h[1]) / SIZE)

    def touching(self) -> bool:
        h = self.heights()
        return bool(abs(h[0] - h[1]) <= MEET)

    def target(self):
        return np.array([0.0, 0.25])

    def _obs(self):
        f = np.full((SIZE, SIZE, 3), (28, 34, 60), np.uint8)
        for x, y, c in zip(X, self.heights(), ((120, 230, 140), (240, 200, 70))):
            f[:, x - 1:x + 1] = (70, 76, 100)
            f[(self.xx - x) ** 2 + (self.yy - y) ** 2 <= R * R] = c
        return f

    def _info(self):
        return {"dist": self.distance(), "reached": self.touching(), "t": self.t}

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.data.qpos, self.data.qvel, self.t = self.rng.uniform(-0.5, 0.5, 2) * RANGE, np.zeros(2), 0
        return self._obs(), self._info()

    def step(self, action):
        d = LAG * (np.clip(np.asarray(action, float).reshape(2), -1, 1) * RANGE - self.data.qpos)
        self.data.qpos, self.data.qvel, self.t = self.data.qpos + d, d / 0.05, self.t + 1
        return self._obs(), -self.distance(), False, self.t >= T, self._info()

    def close(self):
        pass
