"""Evaluator-only geometry of one Doom map: where its exits are and how far a player is from one (RES-015 IMP-46; owner, 2026-11-04).

NEVER A MODEL INPUT (ADR-002). It reads the map from the game file and the player's engine position, so it lives beside the Doom adapter
and only ever reaches the evaluator's `doom life:` line. Per-game code is allowed here because, like a checkpoint detector, it is part of
the game interface's evaluation side; no learning component reads it (`tests/environments/_doom_exit_track_smoke.py` asserts that).

What it measures, for a point (x, y) and a view angle:
  straight  the distance in map units to the nearest exit line (a switch, a walk-over line or a shootable exit);
  walk      the length of the shortest walk to a place an exit can be used from, on a grid of `grid` units, with every door, lift and
            floor that a line can move counted as open and every teleporter usable. A step up of more than 24 units, a gap under 56
            units of headroom, a one-sided or impassable line blocks; a drop down does not. None when the point is off the grid or no
            walk reaches an exit, which is itself worth knowing;
  usable    whether the player's USE would reach an exit switch now: a ray of 64 units along the view crosses the switch from its front.
The walk ignores keys (a locked door counts as open), monsters, crushers and timing, so it is a lower bound on what a player must do.
"""
from __future__ import annotations

import math
import struct
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

EXIT_SWITCH = {11, 51}                 # S1 exit / S1 secret exit: USE facing the line
EXIT_WALK = {52, 124}                  # W1 exit / W1 secret exit: walk over the line
EXIT_SHOOT = {197, 198}                # G1 exits: shoot the line
EXITS = EXIT_SWITCH | EXIT_WALK | EXIT_SHOOT
MANUAL_DOORS = {1, 26, 27, 28, 31, 32, 33, 34, 117, 118}   # the line's back sector is the door
TELEPORTS = {39, 97}                   # W1 / WR player teleporters
TELEPORT_DEST = 14
STEP_UP, HEADROOM, USE_RANGE = 24.0, 56.0, 64.0
MAP_LUMPS = {"THINGS", "LINEDEFS", "SIDEDEFS", "VERTEXES", "SEGS", "SSECTORS", "NODES", "SECTORS", "REJECT", "BLOCKMAP", "BEHAVIOR"}


def _lumps(data: bytes, map_name: str) -> Dict[str, bytes]:
    """The lumps that follow the map's marker in the WAD directory."""
    _, n, off = struct.unpack("<4sii", data[:12])
    ents = [struct.unpack("<ii8s", data[off + 16 * i: off + 16 * i + 16]) for i in range(n)]
    names = [e[2].rstrip(b"\0").decode("latin-1") for e in ents]
    i0 = names.index(map_name)
    out: Dict[str, bytes] = {}
    j = i0 + 1
    while j < n and names[j] in MAP_LUMPS and names[j] not in out:
        out[names[j]] = data[ents[j][0]: ents[j][0] + ents[j][1]]
        j += 1
    return out


def _rows(blob: bytes, fmt: str) -> List[tuple]:
    s = struct.calcsize(fmt)
    return [struct.unpack(fmt, blob[k:k + s]) for k in range(0, len(blob) - s + 1, s)]


def _seg_dist(px, py, x1, y1, x2, y2):
    """Distance from points to segments, numpy-broadcast."""
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    t = np.clip(((px - x1) * dx + (py - y1) * dy) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0)
    return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _cross(p, q, a, b):
    """Proper intersection of segments p->q and a->b, numpy-broadcast over p and q, for one line a->b."""
    def orient(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    o1 = orient(p[0], p[1], q[0], q[1], a[0], a[1])
    o2 = orient(p[0], p[1], q[0], q[1], b[0], b[1])
    o3 = orient(a[0], a[1], b[0], b[1], p[0], p[1])
    o4 = orient(a[0], a[1], b[0], b[1], q[0], q[1])
    return (o1 * o2 < 0) & (o3 * o4 < 0)


def _front(x1, y1, x2, y2, px, py):
    """Doom's front side is to the right of v1 -> v2; with y pointing north the cross product is negative there."""
    return ((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)) < 0


class DoomMapGeometry:
    def __init__(self, data: bytes, map_name: str, grid: float = 32.0):
        lm = _lumps(data, map_name)
        self.map = map_name
        V = np.asarray(_rows(lm["VERTEXES"], "<hh"), dtype=np.float64)
        L = _rows(lm["LINEDEFS"], "<HHHHHHH")
        SD = _rows(lm["SIDEDEFS"], "<hh8s8s8sH")
        SE = _rows(lm["SECTORS"], "<hh8s8shHH")
        T = _rows(lm["THINGS"], "<hhHHH")
        self.floor = np.asarray([s[0] for s in SE], dtype=np.float64)
        self.ceil = np.asarray([s[1] for s in SE], dtype=np.float64)
        tags = np.asarray([s[6] for s in SE])
        n_lines = len(L)
        x1 = np.asarray([V[l[0], 0] for l in L]); y1 = np.asarray([V[l[0], 1] for l in L])
        x2 = np.asarray([V[l[1], 0] for l in L]); y2 = np.asarray([V[l[1], 1] for l in L])
        front = np.asarray([SD[l[5]][5] if l[5] != 0xFFFF else -1 for l in L])
        back = np.asarray([SD[l[6]][5] if l[6] != 0xFFFF else -1 for l in L])
        special = np.asarray([l[3] for l in L]); ltag = np.asarray([l[4] for l in L]); flags = np.asarray([l[2] for l in L])
        # Sectors a line can move: the back of a manual door, and every sector tagged by a line with any other special.
        self.movable = np.zeros(len(SE), dtype=bool)
        for k in range(n_lines):
            if special[k] in MANUAL_DOORS and back[k] >= 0:
                self.movable[back[k]] = True
            if special[k] and ltag[k] and special[k] not in TELEPORTS and special[k] not in EXITS:
                self.movable[tags == ltag[k]] = True
        self.exits = [(float(x1[k]), float(y1[k]), float(x2[k]), float(y2[k]), int(special[k])) for k in range(n_lines) if special[k] in EXITS]
        self.start = next(((float(t[0]), float(t[1])) for t in T if t[3] == 1), None)
        g = float(grid)
        self.grid = g
        self.x0, self.y0 = float(V[:, 0].min()), float(V[:, 1].min())
        nx = int(math.ceil((V[:, 0].max() - self.x0) / g)) + 1
        ny = int(math.ceil((V[:, 1].max() - self.y0) / g)) + 1
        self.nx, self.ny = nx, ny
        CX, CY = np.meshgrid(self.x0 + g * (np.arange(nx) + 0.5), self.y0 + g * (np.arange(ny) + 0.5))   # (ny, nx)
        one = back < 0
        # Which sector each point is in: a ray to the east crosses an odd number of the sector's boundary lines (a pillar's lines are
        # part of the room's boundary, so a point inside the pillar is the pillar's). The player is a 32-unit square, and the engine
        # puts it on the HIGHEST floor and under the LOWEST ceiling its square touches, so a strip narrower than the player is walked
        # over, not fallen into: each cell takes the floor and ceiling of the sectors under its centre and four points 15 units out.
        nsec = len(SE)
        bound = [np.nonzero((front == s) != (back == s))[0] for s in range(nsec)]
        offs = [(0.0, 0.0), (15.0, 15.0), (15.0, -15.0), (-15.0, 15.0), (-15.0, -15.0)]
        sids = []
        for ox, oy in offs:
            PX, PY = CX + ox, CY + oy
            sid = np.full(CX.shape, -1, dtype=np.int64)
            for s in range(nsec):
                par = np.zeros(CX.shape, dtype=bool)
                for k in bound[s]:
                    dy = (y2[k] - y1[k]) if y2[k] != y1[k] else 1e-9
                    par ^= ((y1[k] > PY) != (y2[k] > PY)) & (PX < x1[k] + (PY - y1[k]) * (x2[k] - x1[k]) / dy)
                sid[par] = s
            sids.append(sid)
        self.inside = sids[0] >= 0
        fl = np.stack([np.where(s >= 0, self.floor[np.maximum(s, 0)], -np.inf) for s in sids])
        ce = np.stack([np.where(s >= 0, self.ceil[np.maximum(s, 0)], np.inf) for s in sids])
        mv = np.stack([np.where(s >= 0, self.movable[np.maximum(s, 0)], False) for s in sids])
        self.cell_floor, self.cell_ceil, self.cell_moves = fl.max(0), ce.min(0), mv.any(0)

        def moves(dx, dy):
            """Moves to the neighbour at (+dx, +dy) and back. A one-sided or impassable line blocks both; otherwise a move is allowed
            into a cell whose floor is at most 24 units higher with 56 units of headroom, or when either cell can be moved by a line."""
            P, Q = (CX, CY), (CX + dx, CY + dy)
            wall = np.zeros(CX.shape, dtype=bool)
            for k in range(n_lines):
                if one[k] or (flags[k] & 1):
                    wall |= _cross(P, Q, (x1[k], y1[k]), (x2[k], y2[k]))
            sx, sy = int(round(dx / g)), int(round(dy / g))
            fA, cA, mA = self.cell_floor, self.cell_ceil, self.cell_moves
            fB = np.full(CX.shape, -np.inf); cB = np.full(CX.shape, -np.inf); mB = np.zeros(CX.shape, dtype=bool)
            if sx:
                fB[:, :-1], cB[:, :-1], mB[:, :-1] = fA[:, 1:], cA[:, 1:], mA[:, 1:]
            else:
                fB[:-1, :], cB[:-1, :], mB[:-1, :] = fA[1:, :], cA[1:, :], mA[1:, :]
            moved = mA | mB
            with np.errstate(invalid="ignore"):                # a cell off the map has -inf floors; its moves are False anyway
                head = np.minimum(cA, cB) - np.maximum(fA, fB)
                fwd = ~wall & (moved | ((fB - fA <= STEP_UP) & (cB - fB >= HEADROOM) & (head >= HEADROOM)))
                rev = ~wall & (moved | ((fA - fB <= STEP_UP) & (cA - fA >= HEADROOM) & (head >= HEADROOM)))
            return fwd, rev
        self.e_east, self.e_back_east = moves(g, 0.0)        # (j, i) -> (j, i+1), and (j, i+1) -> (j, i)
        self.e_north, self.e_back_north = moves(0.0, g)      # (j, i) -> (j+1, i), and back
        # Teleporters: a cell next to the line, on its front side, leads to the destination's cell.
        self.tele: List[Tuple[int, int]] = []
        dests = [(float(t[0]), float(t[1])) for t in T if t[3] == TELEPORT_DEST]
        for k in range(n_lines):
            if special[k] not in TELEPORTS or not ltag[k]:
                continue
            tsecs = [s for s in range(len(SE)) if tags[s] == ltag[k]]
            dst = next((d for d in dests if any(self._in_sector(d, s, x1, y1, x2, y2, front, back) for s in tsecs)), None)
            dc = self.cell(*dst) if dst else None
            if dc is None:
                continue
            near = (_seg_dist(CX, CY, x1[k], y1[k], x2[k], y2[k]) <= g * 1.5) & self.inside & _front(x1[k], y1[k], x2[k], y2[k], CX, CY)
            for j, i in zip(*np.nonzero(near)):
                self.tele.append((int(j * nx + i), int(dc)))
        # Where an exit can be used from: within USE range of a switch's front, or on a walk-over or shootable exit line.
        target = np.zeros(CX.shape, dtype=bool)
        for (a, b, c2, d, sp) in self.exits:
            dist = _seg_dist(CX, CY, a, b, c2, d)
            target |= ((dist <= USE_RANGE) & _front(a, b, c2, d, CX, CY)) if sp in EXIT_SWITCH else (dist <= g)
        self.target = target & self.inside
        self.walk_steps = self._bfs(self.target)
        self.start_walk = self.walk(*self.start) if self.start else None
        self.start_straight = self.straight(*self.start) if self.start else None

    def _bfs(self, target: np.ndarray) -> np.ndarray:
        """Steps from each cell to the nearest target, walking the directed moves backwards from the targets."""
        nx, ny = self.nx, self.ny
        dist = np.full(ny * nx, -1, dtype=np.int64)
        q: deque = deque()
        for idx in np.nonzero(target.reshape(-1))[0]:
            dist[idx] = 0
            q.append(int(idx))
        inside = self.inside.reshape(-1)
        E, BE = self.e_east.reshape(-1), self.e_back_east.reshape(-1)
        N, BN = self.e_north.reshape(-1), self.e_back_north.reshape(-1)
        into: Dict[int, List[int]] = {}
        for src, dst in self.tele:
            into.setdefault(dst, []).append(src)
        while q:
            u = q.popleft()
            j, i = divmod(u, nx)
            cand = []
            if i > 0 and E[u - 1]:
                cand.append(u - 1)                  # the west neighbour moves east into u
            if i < nx - 1 and BE[u]:
                cand.append(u + 1)                  # the east neighbour moves west into u
            if j > 0 and N[u - nx]:
                cand.append(u - nx)
            if j < ny - 1 and BN[u]:
                cand.append(u + nx)
            cand += into.get(u, [])
            for v in cand:
                if dist[v] < 0 and inside[v]:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    @staticmethod
    def _in_sector(pt, s, x1, y1, x2, y2, front, back) -> bool:
        px, py = pt
        par = False
        for k in range(len(x1)):
            if (front[k] == s) == (back[k] == s):
                continue
            dy = (y2[k] - y1[k]) or 1e-9
            if (y1[k] > py) != (y2[k] > py) and px < x1[k] + (py - y1[k]) * (x2[k] - x1[k]) / dy:
                par = not par
        return par

    # ------------------------------------------------------------------ per decision
    def cell(self, x: float, y: float) -> Optional[int]:
        i, j = int((x - self.x0) // self.grid), int((y - self.y0) // self.grid)
        if 0 <= i < self.nx and 0 <= j < self.ny:
            return j * self.nx + i
        return None

    def straight(self, x: float, y: float) -> Optional[float]:
        if not self.exits:
            return None
        e = np.asarray([r[:4] for r in self.exits], dtype=np.float64)
        return float(_seg_dist(x, y, e[:, 0], e[:, 1], e[:, 2], e[:, 3]).min())

    def walk(self, x: float, y: float) -> Optional[float]:
        c = self.cell(x, y)
        if c is None or self.walk_steps[c] < 0:
            return None
        return float(self.walk_steps[c]) * self.grid

    def usable(self, x: float, y: float, angle_deg: float) -> bool:
        """USE reaches an exit switch: the 64-unit ray along the view crosses the switch line from its front."""
        a = math.radians(angle_deg)
        qx, qy = x + USE_RANGE * math.cos(a), y + USE_RANGE * math.sin(a)
        for (x1, y1, x2, y2, sp) in self.exits:
            if sp in EXIT_SWITCH and _front(x1, y1, x2, y2, x, y) and bool(_cross((x, y), (qx, qy), (x1, y1), (x2, y2))):
                return True
        return False


_CACHE: Dict[Tuple[str, str], Optional[DoomMapGeometry]] = {}


def geometry(wad_path: str, map_name: str) -> Optional[DoomMapGeometry]:
    """The map's geometry, built once per process and cached; None if the game file cannot be read (the line then omits the fields)."""
    key = (str(wad_path), str(map_name))
    if key not in _CACHE:
        try:
            with open(wad_path, "rb") as f:
                _CACHE[key] = DoomMapGeometry(f.read(), map_name)
        except Exception:
            _CACHE[key] = None
    return _CACHE[key]
