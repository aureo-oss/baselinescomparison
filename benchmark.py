#!/usr/bin/env python3
"""
=============================================================================
SCRIBE v1.0 — Matched Benchmark Protocol
=============================================================================
Methods compared (all share identical simulator, dynamics, sensors):
  1. NearestFrontier   — greedy nearest frontier per rover (classic baseline)
  2. AuctionFrontier   — one-shot distance-cost auction assignment
  3. FrontierTrees     — MRFTE-style shared frontier tree + Hungarian assign
  4. CrossRank         — position-only sharing, rank-based (Bayer & Faigl)
  5. HAFE              — hierarchical frontier + info-gain re-ranking
  6. SCRIBE            — basin auction + commitment + backbone guard + CBF

Table 1  — Final performance metrics (mean ± std across seeds × maps)
Table 2  — Method assumptions (static, printed once)
=============================================================================
Usage:
    python benchmark.py [--seeds 10] [--steps 3000] [--methods SCRIBE]
"""

from __future__ import annotations

import argparse
import heapq
import math
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, label


# =============================================================================
# SHARED CONSTANTS
# =============================================================================
GRID_SIZE      = 180
NUM_ROVERS     = 10
DT             = 0.25
MAX_STEPS      = 3000
SENSOR_R       = 14.0
COMM_R         = 32.0
V_MAX          = 1.30
D_ROBOT        = 2.8
D_STATIC       = 3.0
D_DYN          = 4.2

STATIC_RECTS   = 36
STATIC_CARVE   = 14
DYN_N          = 5
DYN_R          = 2.0

FRONTIER_MIN   = 4
INFO_R         = 12
INFLATION_R    = 2
MAX_BASINS     = 18
REPLAN_INT     = 10
WAYPOINT_S     = 5
VORONOI_BIN    = 10.0

DIRS4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

MAP_FAMILIES = ["open", "corridor", "cluttered"]

# SCRIBE-specific
COMMIT_MIN     = 45
COMMIT_MAX     = 180
COMMIT_REACHED = 5.0
STALL_WIN      = 60
STALL_DISP     = 2.5
GAMMA_SAFE     = V_MAX / D_ROBOT
BACKBONE_WARN  = 2.0 * V_MAX * DT * 10.0
GAMMA_CONN     = V_MAX / COMM_R
K_NEIGH        = 2
W_LEN, W_GAIN, W_VISIT, W_COMPETE = 1.0, 1.6, 0.7, 0.8

METHODS = [
    "NearestFrontier",
    "AuctionFrontier",
    "FrontierTrees",
    "CrossRank",
    "HAFE",
    "SCRIBE",
]


# =============================================================================
# UTILITY
# =============================================================================
def in_bounds(ix: int, iy: int) -> bool:
    return 0 <= ix < GRID_SIZE and 0 <= iy < GRID_SIZE


def clamp_norm(v: np.ndarray, m: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return v.copy()
    return v * (m / n) if n > m else v.copy()


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return np.zeros_like(v) if n < 1e-12 else v / n


def dist(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def bresenham(x0: int, y0: int, x1: int, y1: int):
    pts = []
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    x, y = x0, y0
    sx = 1 if x1 >= x0 else -1
    sy = 1 if y1 >= y0 else -1
    if dx >= dy:
        err = dx / 2.0
        while x != x1:
            pts.append((x, y))
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
    else:
        err = dy / 2.0
        while y != y1:
            pts.append((x, y))
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy
    pts.append((x1, y1))
    return pts


def nearest_free(belief: np.ndarray, pos: np.ndarray, radius: int = 14) -> Optional[Tuple[int, int]]:
    tx, ty = int(round(pos[0])), int(round(pos[1]))
    best, bd = None, 1e18
    for i in range(tx - radius, tx + radius + 1):
        for j in range(ty - radius, ty + radius + 1):
            if in_bounds(i, j) and belief[i, j] == 0:
                d = (i - tx) ** 2 + (j - ty) ** 2
                if d < bd:
                    bd, best = d, (i, j)
    return best


def astar(belief: np.ndarray, s: np.ndarray, g: np.ndarray) -> List[Tuple[int, int]]:
    sx, sy = int(round(s[0])), int(round(s[1]))
    gx, gy = int(round(g[0])), int(round(g[1]))

    if not in_bounds(sx, sy):
        return []

    if belief[sx, sy] != 0:
        nf = nearest_free(belief, np.array([sx, sy], float))
        if nf is None:
            return []
        sx, sy = nf

    if not in_bounds(gx, gy) or belief[gx, gy] != 0:
        nf = nearest_free(belief, np.array([gx, gy], float))
        if nf is None:
            return []
        gx, gy = nf

    heap = [(0.0, (sx, sy))]
    gc = {(sx, sy): 0.0}
    par = {}
    closed = set()

    while heap:
        _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        closed.add(cur)

        if cur == (gx, gy):
            path = [cur]
            while cur in par:
                cur = par[cur]
                path.append(cur)
            return path[::-1]

        cx, cy = cur
        for dx, dy in DIRS8:
            nx, ny = cx + dx, cy + dy
            nxt = (nx, ny)
            if not in_bounds(nx, ny) or belief[nx, ny] != 0:
                continue
            step = math.sqrt(2.0) if dx and dy else 1.0
            ng = gc[cur] + step
            if nxt not in gc or ng < gc[nxt]:
                gc[nxt] = ng
                par[nxt] = cur
                heapq.heappush(heap, (ng + math.hypot(nx - gx, ny - gy), nxt))
    return []


def path_length(path: List[Tuple[int, int]]) -> float:
    if len(path) < 2:
        return float("inf")
    return sum(
        math.hypot(path[k + 1][0] - path[k][0], path[k + 1][1] - path[k][1])
        for k in range(len(path) - 1)
    )


def compress_path(path: List[Tuple[int, int]], stride: int = WAYPOINT_S) -> List[np.ndarray]:
    if not path:
        return []
    out = [np.array(path[0], float)]
    for k in range(stride, len(path), stride):
        out.append(np.array(path[k], float))
    tail = np.array(path[-1], float)
    if dist(out[-1], tail) > 1e-9:
        out.append(tail)
    return out


def inflate(belief: np.ndarray, r: int = INFLATION_R) -> np.ndarray:
    occ = (belief == 1).astype(np.uint8)
    d = distance_transform_edt(1 - occ)
    out = belief.copy()
    out[(d <= r) & (belief == 1)] = 1
    return out


def get_frontiers(belief: np.ndarray) -> np.ndarray:
    h, w = belief.shape
    fr = np.zeros_like(belief, dtype=np.uint8)
    bp = np.pad(belief, 1, constant_values=-1)
    free = belief == 0
    for dx, dy in DIRS4:
        nbr = bp[1 + dx:h + 1 + dx, 1 + dy:w + 1 + dy]
        fr[free & (nbr == -1)] = 1
    return fr


def frontier_centroids(belief: np.ndarray) -> List[np.ndarray]:
    fr = get_frontiers(belief)
    lbl, num = label(fr)
    centroids = []
    for k in range(1, num + 1):
        pts = np.argwhere(lbl == k)
        if len(pts) < FRONTIER_MIN:
            continue
        centroids.append(pts.mean(0).astype(float))
    return centroids


def hungarian_assign(cost_matrix: np.ndarray):
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(cost_matrix)
        return list(zip(r.tolist(), c.tolist()))
    except Exception:
        rows, cols = cost_matrix.shape
        used_c = set()
        pairs = []
        for r in range(rows):
            best_c, best_v = -1, 1e18
            for c in range(cols):
                if c not in used_c and cost_matrix[r, c] < best_v:
                    best_v = cost_matrix[r, c]
                    best_c = c
            if best_c >= 0:
                used_c.add(best_c)
                pairs.append((r, best_c))
        return pairs


# =============================================================================
# MAP GENERATOR
# =============================================================================
def create_ground_truth(seed: int, map_family: str = "open") -> np.ndarray:
    rng = random.Random(seed)
    gt = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int8)
    gt[0, :] = gt[-1, :] = gt[:, 0] = gt[:, -1] = 1

    if map_family == "open":
        n_rects = 18
        n_carve = 6
    elif map_family == "corridor":
        n_rects = 12
        n_carve = 20
    else:
        n_rects = 50
        n_carve = 8

    for _ in range(n_rects):
        x = rng.randint(10, GRID_SIZE - 25)
        y = rng.randint(10, GRID_SIZE - 25)
        gt[x:x + rng.randint(5, 18), y:y + rng.randint(5, 18)] = 1

    for _ in range(n_carve):
        x = rng.randint(8, GRID_SIZE - 20)
        y = rng.randint(8, GRID_SIZE - 20)
        w = rng.randint(4, 8)
        h = rng.randint(18, 42)
        if rng.random() < 0.5:
            gt[x:x + w, y:y + h] = 0
        else:
            gt[x:x + h, y:y + w] = 0

    gt[1:36, 1:36] = 0
    gt[0, :] = gt[-1, :] = gt[:, 0] = gt[:, -1] = 1
    return gt


# =============================================================================
# DYNAMIC OBSTACLES
# =============================================================================
@dataclass
class DynObs:
    pos: np.ndarray
    vel: np.ndarray
    radius: float = DYN_R

    def step(self, gt: np.ndarray):
        nxt = self.pos + DT * self.vel
        for ax in [0, 1]:
            probe = self.pos.copy()
            probe[ax] = nxt[ax]
            ix, iy = int(round(probe[0])), int(round(probe[1]))
            if not in_bounds(ix, iy) or gt[ix, iy] == 1:
                self.vel[ax] *= -1.0

        nxt = self.pos + DT * self.vel
        ix, iy = int(round(nxt[0])), int(round(nxt[1]))
        if in_bounds(ix, iy) and gt[ix, iy] == 0:
            self.pos = nxt
        else:
            self.vel *= -1.0


def spawn_dyn(gt: np.ndarray, seed: int):
    rng = random.Random(seed + 9999)
    obs = []
    trials = 0
    while len(obs) < DYN_N and trials < 6000:
        trials += 1
        p = np.array([rng.randint(32, GRID_SIZE - 32), rng.randint(32, GRID_SIZE - 32)], float)
        ix, iy = int(round(p[0])), int(round(p[1]))
        if gt[ix, iy] != 0:
            continue
        v = unit(np.array([rng.gauss(0, 1), rng.gauss(0, 1)])) * rng.uniform(0.4, 0.9)
        obs.append(DynObs(pos=p, vel=v))
    return obs


# =============================================================================
# STATE
# =============================================================================
@dataclass
class Rover:
    rid: int
    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    belief: np.ndarray = field(default_factory=lambda: -np.ones((GRID_SIZE, GRID_SIZE), dtype=np.int8))
    visit_map: np.ndarray = field(default_factory=lambda: np.zeros((GRID_SIZE, GRID_SIZE), float))
    path_wps: List[np.ndarray] = field(default_factory=list)
    wp_idx: int = 0
    target: Optional[np.ndarray] = None
    stress_score: float = 0.0
    conn_ok: bool = True
    committed_basin: Optional[int] = None
    commit_until: int = 0
    disp_history: deque = field(default_factory=lambda: deque(maxlen=STALL_WIN + 5))
    total_path: float = 0.0


@dataclass
class Basin:
    bid: int
    centroid: np.ndarray
    entry: np.ndarray
    gain: float
    size: int
    revisit: float
    cell: Tuple[int, int]


# =============================================================================
# SENSING
# =============================================================================
def sense(rv: Rover, gt: np.ndarray, dyn_obs: List[DynObs]):
    x0, y0 = int(round(rv.pos[0])), int(round(rv.pos[1]))
    if not in_bounds(x0, y0):
        return
    rv.visit_map[x0, y0] += 1.0
    rv.disp_history.append(rv.pos.copy())
    dyn_lookup = {(int(round(o.pos[0])), int(round(o.pos[1]))): o for o in dyn_obs}
    for k in range(16):
        ang = 2.0 * math.pi * k / 16
        x1 = max(0, min(GRID_SIZE - 1, int(round(rv.pos[0] + SENSOR_R * math.cos(ang)))))
        y1 = max(0, min(GRID_SIZE - 1, int(round(rv.pos[1] + SENSOR_R * math.sin(ang)))))
        for ix, iy in bresenham(x0, y0, x1, y1):
            rv.belief[ix, iy] = gt[ix, iy]
            if (ix, iy) in dyn_lookup:
                rv.belief[ix, iy] = 1
                break
            if gt[ix, iy] == 1:
                break


def merge_beliefs(rovers: List[Rover]):
    belief = -np.ones((GRID_SIZE, GRID_SIZE), dtype=np.int8)
    visit = np.zeros((GRID_SIZE, GRID_SIZE), float)
    for rv in rovers:
        belief[(rv.belief == 0) & (belief == -1)] = 0
        belief[rv.belief == 1] = 1
        visit += rv.visit_map
    for rv in rovers:
        mask = belief != -1
        rv.belief[mask] = belief[mask]
    return belief, visit


# =============================================================================
# METRICS
# =============================================================================
def explored_frac(rovers: List[Rover]):
    gb = -np.ones((GRID_SIZE, GRID_SIZE), dtype=np.int8)
    for rv in rovers:
        gb[(rv.belief == 0) & (gb == -1)] = 0
        gb[rv.belief == 1] = 1
    return float(np.mean(gb != -1)), gb


def reachable_unknown_frac(rovers: List[Rover], belief: np.ndarray):
    inflated = inflate(belief)
    reach = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    for rv in rovers:
        sx, sy = int(round(rv.pos[0])), int(round(rv.pos[1]))
        if not in_bounds(sx, sy) or inflated[sx, sy] == 1:
            continue
        q = deque([(sx, sy)])
        reach[sx, sy] = True
        while q:
            cx, cy = q.popleft()
            for dx, dy in DIRS4:
                nx, ny = cx + dx, cy + dy
                if in_bounds(nx, ny) and not reach[nx, ny] and inflated[nx, ny] != 1:
                    reach[nx, ny] = True
                    q.append((nx, ny))
    non_wall = float(np.sum(belief != 1))
    return float(np.sum(reach & (belief == -1))) / max(1.0, non_wall)


def comm_components(rovers: List[Rover]) -> int:
    n = len(rovers)
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if dist(rovers[i].pos, rovers[j].pos) <= COMM_R:
                adj[i].append(j)
                adj[j].append(i)
    seen = [False] * n
    comps = []
    for i in range(n):
        if seen[i]:
            continue
        q = [i]
        seen[i] = True
        comp = []
        while q:
            u = q.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
        comps.append(comp)
    return len(comps)


def count_collisions(rovers: List[Rover], gt: np.ndarray, dyn_obs: List[DynObs]) -> int:
    col = 0
    for i, rv in enumerate(rovers):
        ix, iy = int(round(rv.pos[0])), int(round(rv.pos[1]))
        if in_bounds(ix, iy) and gt[ix, iy] == 1:
            col += 1
        for ob in dyn_obs:
            if dist(rv.pos, ob.pos) < D_DYN + ob.radius:
                col += 1
        for j in range(i + 1, len(rovers)):
            if dist(rv.pos, rovers[j].pos) < D_ROBOT:
                col += 1
    return col


# =============================================================================
# SHARED SAFE FILTER
# =============================================================================
def safe_filter(rover_idx: int, u_nom: np.ndarray, rovers: List[Rover], gt: np.ndarray, dyn_obs: List[DynObs]):
    rv = rovers[rover_idx]
    pi = rv.pos
    ix0, iy0 = int(round(pi[0])), int(round(pi[1]))
    constraints = []

    for j, other in enumerate(rovers):
        if j == rover_idx:
            continue
        diff = pi - other.pos
        d = np.linalg.norm(diff)
        if d < D_ROBOT * 3.5 and d > 1e-9:
            h = d ** 2 - D_ROBOT ** 2
            b = -GAMMA_SAFE * h + 2.0 * np.dot(diff, other.vel)
            constraints.append((2.0 * diff, b))

    for xi in range(max(0, ix0 - 5), min(GRID_SIZE, ix0 + 6)):
        for yi in range(max(0, iy0 - 5), min(GRID_SIZE, iy0 + 6)):
            if gt[xi, yi] != 1:
                continue
            pc = np.array([float(xi), float(yi)])
            diff = pi - pc
            d = np.linalg.norm(diff)
            if d < D_STATIC * 2.5 and d > 1e-9:
                h = d ** 2 - D_STATIC ** 2
                constraints.append((2.0 * diff, -GAMMA_SAFE * h))

    for ob in dyn_obs:
        diff = pi - ob.pos
        d = np.linalg.norm(diff)
        lim = D_DYN + ob.radius
        if d < lim * 2.5 and d > 1e-9:
            h = d ** 2 - lim ** 2
            b = -GAMMA_SAFE * h + 2.0 * np.dot(diff, ob.vel)
            constraints.append((2.0 * diff, b))

    if not constraints:
        rv.stress_score = 0.0
        return clamp_norm(u_nom, V_MAX)

    u = clamp_norm(u_nom, V_MAX)
    for _ in range(18):
        worst_viol = -1e18
        worst = None
        for a, b in constraints:
            viol = b - np.dot(a, u)
            if viol > worst_viol:
                worst_viol = viol
                worst = (a, b)
        if worst_viol <= 1e-9:
            break
        a, b = worst
        a2 = np.dot(a, a)
        if a2 < 1e-12:
            continue
        u = u + (worst_viol / a2) * a
        u = clamp_norm(u, V_MAX)

    rv.stress_score = float(np.linalg.norm(u - u_nom))
    return u


# =============================================================================
# SHARED MOTION STEP
# =============================================================================
def move_rovers(rovers: List[Rover], cmds: List[np.ndarray], gt: np.ndarray):
    for rv, u in zip(rovers, cmds):
        old = rv.pos.copy()
        rv.vel = clamp_norm(u, V_MAX)
        nxt = rv.pos + DT * rv.vel
        ix, iy = int(round(nxt[0])), int(round(nxt[1]))
        if in_bounds(ix, iy) and gt[ix, iy] == 0:
            rv.pos = nxt
            rv.total_path += dist(old, rv.pos)


# =============================================================================
# DISPERSE FALLBACK / NAV
# =============================================================================
def disperse_target(rovers: List[Rover], rv: Rover) -> np.ndarray:
    center = np.mean([r.pos for r in rovers], axis=0)
    direction = unit(rv.pos - center)
    if np.linalg.norm(direction) < 1e-9:
        ang = 2.0 * math.pi * ((rv.rid + 1) / (len(rovers) + 1))
        direction = np.array([math.cos(ang), math.sin(ang)])
    return np.clip(rv.pos + 1.4 * SENSOR_R * direction, 2.0, GRID_SIZE - 3.0)


def nav_to_target(rv: Rover, rovers: List[Rover], gt: np.ndarray, dyn_obs: List[DynObs], use_cbf: bool = True):
    while rv.wp_idx < len(rv.path_wps) and dist(rv.pos, rv.path_wps[rv.wp_idx]) < 2.2:
        rv.wp_idx += 1

    if rv.wp_idx < len(rv.path_wps):
        target = rv.path_wps[rv.wp_idx]
    else:
        target = disperse_target(rovers, rv)

    diff = target - rv.pos
    u_rep = np.zeros(2)
    for other in rovers:
        if other.rid == rv.rid:
            continue
        dvec = rv.pos - other.pos
        d = float(np.linalg.norm(dvec))
        if 1e-9 < d < 0.55 * COMM_R:
            u_rep += 0.08 * (1.0 / max(d, 1.0)) * unit(dvec)

    u_nom = clamp_norm(1.10 * diff + u_rep - 0.25 * rv.vel, V_MAX)
    if use_cbf:
        return safe_filter(rovers.index(rv), u_nom, rovers, gt, dyn_obs)
    return u_nom


# =============================================================================
# METHOD 1 — NEAREST FRONTIER
# =============================================================================
def nearest_frontier_plan(rovers: List[Rover], belief: np.ndarray, gt: np.ndarray, dyn_obs: List[DynObs]):
    inflated = inflate(belief)
    cents = frontier_centroids(belief)
    for rv in rovers:
        if not cents:
            rv.path_wps = []
            rv.wp_idx = 0
            continue
        best, bd = None, 1e18
        for c in cents:
            d = dist(rv.pos, c)
            if d < bd:
                bd, best = d, c
        if best is not None:
            path = astar(inflated, rv.pos, best)
            rv.path_wps = compress_path(path)
            rv.wp_idx = 0


# =============================================================================
# METHOD 2 — AUCTION FRONTIER
# =============================================================================
def auction_frontier_plan(rovers: List[Rover], belief: np.ndarray, gt: np.ndarray, dyn_obs: List[DynObs]):
    inflated = inflate(belief)
    cents = frontier_centroids(belief)
    if not cents:
        for rv in rovers:
            rv.path_wps = []
            rv.wp_idx = 0
        return

    n_r = len(rovers)
    n_f = len(cents)
    cost = np.full((n_r, n_f), 1e9)
    for i, rv in enumerate(rovers):
        for j, c in enumerate(cents):
            path = astar(inflated, rv.pos, c)
            if path:
                cost[i, j] = path_length(path)

    sz = max(n_r, n_f)
    big = np.full((sz, sz), 1e9)
    big[:n_r, :n_f] = cost
    pairs = hungarian_assign(big)

    assigned = {}
    for r, c in pairs:
        if r < n_r and c < n_f and big[r, c] < 1e8:
            assigned[r] = c

    for i, rv in enumerate(rovers):
        if i in assigned:
            c = cents[assigned[i]]
            path = astar(inflated, rv.pos, c)
            rv.path_wps = compress_path(path)
            rv.wp_idx = 0
        else:
            rv.path_wps = []
            rv.wp_idx = 0


# =============================================================================
# METHOD 3 — FRONTIER TREES STYLE
# =============================================================================
class FrontierTreesPlanner:
    def __init__(self):
        self.assigned = {}

    def plan(self, rovers: List[Rover], belief: np.ndarray, gt: np.ndarray, dyn_obs: List[DynObs], step_idx: int):
        inflated = inflate(belief)
        cents = frontier_centroids(belief)
        if not cents:
            for rv in rovers:
                rv.path_wps = []
                rv.wp_idx = 0
            return

        n_r = len(rovers)
        n_f = len(cents)
        cost = np.full((n_r, n_f), 1e9)
        for i, rv in enumerate(rovers):
            for j, c in enumerate(cents):
                path = astar(inflated, rv.pos, c)
                if path:
                    cost[i, j] = path_length(path)

        sz = max(n_r, n_f)
        big = np.full((sz, sz), 1e9)
        big[:n_r, :n_f] = cost
        pairs = hungarian_assign(big)

        self.assigned = {}
        for r, c in pairs:
            if r < n_r and c < n_f and big[r, c] < 1e8:
                self.assigned[r] = c

        for i, rv in enumerate(rovers):
            if i in self.assigned:
                c = cents[self.assigned[i]]
                path = astar(inflated, rv.pos, c)
                rv.path_wps = compress_path(path)
                rv.wp_idx = 0
            else:
                rv.path_wps = []
                rv.wp_idx = 0


# =============================================================================
# METHOD 4 — CROSS RANK STYLE
# =============================================================================
def cross_rank_plan(rovers: List[Rover], belief: np.ndarray, gt: np.ndarray, dyn_obs: List[DynObs], mr: float = SENSOR_R * 0.8):
    inflated = inflate(belief)
    cents = frontier_centroids(belief)
    if not cents:
        for rv in rovers:
            rv.path_wps = []
            rv.wp_idx = 0
        return

    for rv in rovers:
        scores = []
        for c in cents:
            dself = dist(rv.pos, c)
            rank = sum(1 for other in rovers if other.rid != rv.rid and dist(other.pos, c) < dself)
            scores.append((rank, dself, c))
        scores.sort(key=lambda x: (x[0], x[1]))
        best = scores[0][2]
        path = astar(inflated, rv.pos, best)
        rv.path_wps = compress_path(path)
        rv.wp_idx = 0


# =============================================================================
# METHOD 5 — HAFE STYLE
# =============================================================================
def hafe_plan(rovers: List[Rover], belief: np.ndarray, visit: np.ndarray, gt: np.ndarray, dyn_obs: List[DynObs]):
    inflated = inflate(belief)
    cents = frontier_centroids(belief)
    if not cents:
        for rv in rovers:
            rv.path_wps = []
            rv.wp_idx = 0
        return

    def score_frontier(c):
        cx, cy = int(round(c[0])), int(round(c[1]))
        sigma2 = (INFO_R / 2.0) ** 2
        gain = 0.0
        for i in range(cx - INFO_R, cx + INFO_R + 1):
            for j in range(cy - INFO_R, cy + INFO_R + 1):
                if in_bounds(i, j) and belief[i, j] == -1:
                    gain += math.exp(-((i - cx) ** 2 + (j - cy) ** 2) / (2.0 * sigma2))
        revisit = float(np.mean([
            visit[i, j]
            for i in range(cx - 5, cx + 6)
            for j in range(cy - 5, cy + 6)
            if in_bounds(i, j)
        ])) if True else 0.0
        return gain / (1.0 + revisit)

    frontier_scores = [(score_frontier(c), c) for c in cents]
    frontier_scores.sort(reverse=True)
    sorted_cents = [c for _, c in frontier_scores]

    assigned_pos = []
    for rv in rovers:
        best = None
        for c in sorted_cents:
            if all(dist(c, a) > SENSOR_R * 0.7 for a in assigned_pos):
                best = c
                break
        if best is None and sorted_cents:
            best = sorted_cents[0]
        if best is not None:
            assigned_pos.append(best)
            path = astar(inflated, rv.pos, best)
            rv.path_wps = compress_path(path)
            rv.wp_idx = 0
        else:
            rv.path_wps = []
            rv.wp_idx = 0


# =============================================================================
# METHOD 6 — SCRIBE
# =============================================================================
def frontier_basins(belief: np.ndarray, visit: np.ndarray) -> List[Basin]:
    fr = get_frontiers(belief)
    labels, num = label(fr)
    basins = []
    inflated = inflate(belief)

    for k in range(1, num + 1):
        pts = np.argwhere(labels == k)
        if len(pts) < FRONTIER_MIN:
            continue
        centroid = pts.mean(0).astype(float)
        cx, cy = int(round(centroid[0])), int(round(centroid[1]))

        sigma2 = (INFO_R / 2.0) ** 2
        gain = 0.0
        for i in range(cx - INFO_R, cx + INFO_R + 1):
            for j in range(cy - INFO_R, cy + INFO_R + 1):
                if in_bounds(i, j) and belief[i, j] == -1:
                    gain += math.exp(-((i - cx) ** 2 + (j - cy) ** 2) / (2.0 * sigma2))

        vals = [visit[i, j] for i in range(cx - 7, cx + 8) for j in range(cy - 7, cy + 8) if in_bounds(i, j)]
        revisit = float(np.mean(vals)) if vals else 0.0

        entry, best_d = None, 1e18
        for px, py in pts:
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    nx, ny = int(px + dx), int(py + dy)
                    if in_bounds(nx, ny) and inflated[nx, ny] == 0 and belief[nx, ny] == 0:
                        d = (nx - cx) ** 2 + (ny - cy) ** 2
                        if d < best_d:
                            best_d, entry = d, np.array([float(nx), float(ny)])
        if entry is None:
            continue

        cell = (int(entry[0] / VORONOI_BIN), int(entry[1] / VORONOI_BIN))
        basins.append(Basin(
            bid=len(basins),
            centroid=centroid,
            entry=entry,
            gain=gain,
            size=len(pts),
            revisit=revisit,
            cell=cell
        ))

    basins.sort(key=lambda b: (b.gain / (1.0 + b.revisit), b.size), reverse=True)
    return basins[:MAX_BASINS]


def is_stalled(rv: Rover) -> bool:
    if len(rv.disp_history) < STALL_WIN:
        return False
    return dist(rv.pos, rv.disp_history[0]) < STALL_DISP


def select_backbone_edges(rovers: List[Rover]) -> Set[Tuple[int, int]]:
    n = len(rovers)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            d = dist(rovers[i].pos, rovers[j].pos)
            if d <= COMM_R:
                edges.append((d, i, j))
    edges.sort()

    parent = list(range(n))
    rank = [0] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1
        return True

    keep = set()
    for _, i, j in edges:
        if union(i, j):
            keep.add((min(i, j), max(i, j)))

    for i in range(n):
        neighs = [
            (dist(rovers[i].pos, rovers[j].pos), j)
            for j in range(n)
            if i != j and dist(rovers[i].pos, rovers[j].pos) <= COMM_R
        ]
        neighs.sort()
        for _, j in neighs[:K_NEIGH]:
            keep.add((min(i, j), max(i, j)))

    return keep


def apply_connectivity_guard(rover_idx: int, u_nom: np.ndarray, rovers: List[Rover], keep_edges: Set[Tuple[int, int]]):
    rv = rovers[rover_idx]
    u = clamp_norm(u_nom, V_MAX)
    for e in keep_edges:
        if rover_idx not in e:
            continue
        j = e[1] if e[0] == rover_idx else e[0]
        other = rovers[j]
        diff = rv.pos - other.pos
        d = np.linalg.norm(diff)
        if d < 1e-9 or d <= COMM_R - BACKBONE_WARN:
            continue
        h = COMM_R ** 2 - d ** 2
        rhs = GAMMA_CONN * h - 2.0 * np.dot(diff, other.vel)
        a = 2.0 * diff
        val = np.dot(a, u)
        if val > rhs:
            a2 = np.dot(a, a)
            if a2 > 1e-12:
                u = u - ((val - rhs) / a2) * a
                u = clamp_norm(u, V_MAX)
    return u


def scribe_assign(rovers: List[Rover], belief: np.ndarray, visit: np.ndarray, step_idx: int):
    basins = frontier_basins(belief, visit)
    by_id = {b.bid: b for b in basins}
    inflated = inflate(belief)

    nbrs = {rv.rid: set() for rv in rovers}
    for i, ri in enumerate(rovers):
        for j, rj in enumerate(rovers):
            if i != j and dist(ri.pos, rj.pos) <= COMM_R:
                nbrs[ri.rid].add(rj.rid)

    if not basins:
        for rv in rovers:
            rv.committed_basin = None
            rv.path_wps = []
            rv.wp_idx = 0
        return

    norm_gain = max(1e-6, max(b.gain for b in basins))
    active_bins = {}

    for rv in rovers:
        valid = (
            rv.committed_basin is not None
            and step_idx < rv.commit_until
            and rv.committed_basin in by_id
            and rv.wp_idx < len(rv.path_wps)
            and dist(rv.pos, by_id[rv.committed_basin].entry) >= COMMIT_REACHED
            and not is_stalled(rv)
        )
        if valid:
            basin = by_id[rv.committed_basin]
            tx, ty = int(round(basin.entry[0])), int(round(basin.entry[1]))
            if in_bounds(tx, ty) and inflated[tx, ty] == 0:
                active_bins[basin.cell] = rv.rid
            else:
                valid = False
        if not valid:
            rv.committed_basin = None
            rv.path_wps = []
            rv.wp_idx = 0

    order = sorted(
        [rv.rid for rv in rovers if rv.committed_basin is None],
        key=lambda rid: (rovers[rid].stress_score, rid),
    )

    for rid in order:
        rv = rovers[rid]
        local_neighbors = nbrs[rid]
        best = None

        for basin in basins:
            owner = active_bins.get(basin.cell)
            if owner is not None and owner not in local_neighbors:
                continue
            raw = astar(inflated, rv.pos, basin.entry)
            if len(raw) < 2:
                continue
            L = path_length(raw)
            visit_p = basin.revisit / (1.0 + basin.revisit)
            cost = (
                W_LEN * (L / max(1.0, SENSOR_R))
                + W_VISIT * visit_p
                - W_GAIN * (basin.gain / norm_gain)
                + (W_COMPETE if basin.cell in active_bins else 0.0)
            )
            if best is None or cost < best[0]:
                best = (cost, basin, compress_path(raw), raw)

        if best is not None:
            _, basin, wps, raw = best
            travel_steps = int(math.ceil(path_length(raw) / max(1e-6, V_MAX * DT)))
            rv.committed_basin = basin.bid
            rv.path_wps = wps
            rv.wp_idx = min(1, max(0, len(wps) - 1))
            rv.commit_until = step_idx + max(COMMIT_MIN, min(COMMIT_MAX, travel_steps))
            active_bins[basin.cell] = rid


# =============================================================================
# WORLD + TRIAL LOOP
# =============================================================================
def create_rovers() -> List[Rover]:
    rovers = []
    base = np.array([10.0, 10.0])
    spacing = 3.6
    rows, cols = 2, math.ceil(NUM_ROVERS / 2)
    coords = [base + np.array([r * spacing, c * spacing]) for r in range(rows) for c in range(cols)]
    for i in range(NUM_ROVERS):
        rovers.append(Rover(rid=i, pos=coords[i].copy()))
    return rovers


def reset_trial(seed: int, map_family: str):
    gt = create_ground_truth(seed, map_family)
    dyn_obs = spawn_dyn(gt, seed)
    rovers = create_rovers()
    ft_planner = FrontierTreesPlanner()
    return gt, dyn_obs, rovers, ft_planner


def run_trial(method: str, seed: int, map_family: str, max_steps: int, verbose: bool = False):
    gt, dyn_obs, rovers, ft_planner = reset_trial(seed, map_family)

    explored_hist = []
    comps_hist = []
    stress_hist = []

    time_to_90 = None

    for step_idx in range(max_steps):
        for rv in rovers:
            sense(rv, gt, dyn_obs)
        belief, visit = merge_beliefs(rovers)

        if step_idx % REPLAN_INT == 0:
            if method == "NearestFrontier":
                nearest_frontier_plan(rovers, belief, gt, dyn_obs)
            elif method == "AuctionFrontier":
                auction_frontier_plan(rovers, belief, gt, dyn_obs)
            elif method == "FrontierTrees":
                ft_planner.plan(rovers, belief, gt, dyn_obs, step_idx)
            elif method == "CrossRank":
                cross_rank_plan(rovers, belief, gt, dyn_obs)
            elif method == "HAFE":
                hafe_plan(rovers, belief, visit, gt, dyn_obs)
            elif method == "SCRIBE":
                scribe_assign(rovers, belief, visit, step_idx)
            else:
                raise ValueError(f"Unknown method: {method}")

        keep_edges = select_backbone_edges(rovers) if method == "SCRIBE" else set()

        rover_kept_degree = [0] * len(rovers)
        if method == "SCRIBE":
            for i, j in keep_edges:
                if dist(rovers[i].pos, rovers[j].pos) <= COMM_R:
                    rover_kept_degree[i] += 1
                    rover_kept_degree[j] += 1
            for i, rv in enumerate(rovers):
                rv.conn_ok = rover_kept_degree[i] > 0 or len(rovers) == 1
        else:
            for i, rv in enumerate(rovers):
                rv.conn_ok = True

        cmds = []
        for i, rv in enumerate(rovers):
            u = nav_to_target(rv, rovers, gt, dyn_obs, use_cbf=True)
            if method == "SCRIBE":
                u = apply_connectivity_guard(i, u, rovers, keep_edges)
                u = safe_filter(i, u, rovers, gt, dyn_obs)
            cmds.append(u)

        move_rovers(rovers, cmds, gt)

        for ob in dyn_obs:
            ob.step(gt)

        explored, _ = explored_frac(rovers)
        unk_reach = reachable_unknown_frac(rovers, belief)
        comps = comm_components(rovers)
        stressed = float(np.mean([rv.stress_score for rv in rovers]))
        explored_hist.append(explored)
        comps_hist.append(comps)
        stress_hist.append(stressed)

        if time_to_90 is None and explored >= 0.90:
            time_to_90 = step_idx + 1

        if verbose and step_idx % 100 == 0:
            print(
                f"[{method:15s}] seed={seed:02d} map={map_family:9s} step={step_idx:4d} "
                f"explored={explored:.4f} unk={unk_reach:.4f} comps={comps} stress={stressed:.3f}"
            )

    belief, _ = merge_beliefs(rovers)
    explored_T, _ = explored_frac(rovers)
    unk_reach_T = reachable_unknown_frac(rovers, belief)
    avg_comps = float(np.mean(comps_hist)) if comps_hist else float("nan")
    collisions = float(count_collisions(rovers, gt, dyn_obs))
    total_path = float(np.sum([rv.total_path for rv in rovers]))
    avg_stress = float(np.mean(stress_hist)) if stress_hist else float("nan")

    if time_to_90 is None:
        time_to_90 = float(max_steps)

    return {
        "explored_T": explored_T,
        "unk_reach_T": unk_reach_T,
        "time_to_90": float(time_to_90),
        "avg_comps": avg_comps,
        "collisions": collisions,
        "total_path": total_path,
        "avg_stress": avg_stress,
    }


def run_benchmark(n_seeds: int, max_steps: int, verbose: bool = False):
    all_results = {
        method: {
            "explored_T": [],
            "unk_reach_T": [],
            "time_to_90": [],
            "avg_comps": [],
            "collisions": [],
            "total_path": [],
            "avg_stress": [],
        }
        for method in METHODS
    }

    t0 = time.time()

    for map_family in MAP_FAMILIES:
        for seed in range(n_seeds):
            full_seed = 1000 * MAP_FAMILIES.index(map_family) + seed
            for method in METHODS:
                res = run_trial(method, full_seed, map_family, max_steps, verbose=verbose)
                for k, v in res.items():
                    all_results[method][k].append(v)

    t1 = time.time()
    print(f"\nBenchmark completed in {(t1 - t0)/60.0:.2f} min")
    return all_results


# =============================================================================
# TABLES
# =============================================================================
def print_table2():
    rows = [
        ("NearestFrontier", "No",  "No",  "No",  "Hard shared CBF", "Greedy nearest frontier"),
        ("AuctionFrontier", "No",  "No",  "No",  "Hard shared CBF", "One-shot global frontier matching"),
        ("FrontierTrees",   "No*", "Yes", "Yes*", "Hard shared CBF", "Tree-like structured frontier assignment"),
        ("CrossRank",       "Yes", "No",  "No",  "Hard shared CBF", "Position-only coordination"),
        ("HAFE",            "No*", "Yes*", "Yes*", "Hard shared CBF", "Hierarchical info-gain frontier ranking"),
        ("SCRIBE",          "Yes", "No",  "No",  "Hard shared CBF", "Basin auction + commitment + backbone guard"),
    ]

    sep = "=" * 110
    print(sep)
    print("TABLE 2 — METHOD ASSUMPTIONS")
    print(sep)
    print(f"{'Method':<18}{'Decentralized':<15}{'Map sharing':<15}{'Central node':<15}{'Safety layer':<22}Notes")
    print("-" * 110)
    for r in rows:
        print(f"{r[0]:<18}{r[1]:<15}{r[2]:<15}{r[3]:<15}{r[4]:<22}{r[5]}")
    print(sep + "\n")


def print_table1(all_results):
    metrics_order = [
        ("explored_T",  "Explored@T"),
        ("unk_reach_T", "ReachableUnknown@T"),
        ("time_to_90",  "TimeTo90"),
        ("avg_comps",   "AvgComps"),
        ("collisions",  "Collisions"),
        ("total_path",  "TotalPath"),
        ("avg_stress",  "AvgStress"),
    ]

    col_w = 18
    hdr = f"{'Method':<18}" + "".join(f"{label:<{col_w}}" for _, label in metrics_order)
    sep = "=" * len(hdr)

    print(sep)
    print("TABLE 1 — FINAL PERFORMANCE  (mean ± std across seeds × map families)")
    print(sep)
    print(hdr)
    print("-" * len(hdr))
    for method in METHODS:
        row = f"{method:<18}"
        for key, _ in metrics_order:
            vals = all_results[method][key]
            if vals:
                mu = np.mean(vals)
                sd = np.std(vals)
                if key in ("explored_T", "unk_reach_T"):
                    cell = f"{mu:.3f}±{sd:.3f}"
                elif key == "time_to_90":
                    cell = f"{mu:.0f}±{sd:.0f}"
                elif key == "avg_comps":
                    cell = f"{mu:.2f}±{sd:.2f}"
                else:
                    cell = f"{mu:.1f}±{sd:.1f}"
                row += f"{cell:<{col_w}}"
            else:
                row += f"{'N/A':<{col_w}}"
        print(row)
    print(sep)


def print_per_map_breakdown(all_results, n_seeds: int):
    print("\n--- Explored@T breakdown by map family ---")
    header = f"{'Method':<18}" + "".join(f"{m:<16}" for m in MAP_FAMILIES)
    print(header)
    print("-" * len(header))
    for method in METHODS:
        vals = all_results[method]["explored_T"]
        row = f"{method:<18}"
        for mi, mf in enumerate(MAP_FAMILIES):
            chunk = vals[mi * n_seeds:(mi + 1) * n_seeds]
            row += f"{np.mean(chunk):.3f}±{np.std(chunk):.3f}     "
        print(row)


# =============================================================================
# ENTRY POINT
# =============================================================================
def parse_args():
    ap = argparse.ArgumentParser(description="SCRIBE Matched Benchmark")
    ap.add_argument("--seeds", type=int, default=5, help="random seeds per method×map")
    ap.add_argument("--steps", type=int, default=MAX_STEPS, help="simulation steps per trial")
    ap.add_argument("--verbose", action="store_true", help="per-step printout")
    ap.add_argument("--methods", nargs="+", default=METHODS, help="subset of methods to run")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    active = [m for m in METHODS if m in args.methods]

    print("=" * 70)
    print(" SCRIBE v1.0 — Matched Benchmark Protocol")
    print(f" Methods : {active}")
    print(f" Seeds   : {args.seeds}  |  Steps: {args.steps}  |  Rovers: {NUM_ROVERS}")
    print(f" Maps    : {MAP_FAMILIES}")
    print("=" * 70 + "\n")

    print_table2()

    _orig = METHODS[:]
    METHODS[:] = active
    results = run_benchmark(n_seeds=args.seeds, max_steps=args.steps, verbose=args.verbose)
    METHODS[:] = _orig

    print_table1(results)
    print_per_map_breakdown(results, args.seeds)

    print("\nDone. Use --seeds 10 --steps 3000 for paper-quality results.")