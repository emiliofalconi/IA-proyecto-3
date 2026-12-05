"""
Museum floor definitions, geometry raycasting, and BFS geodesic distance fields
for HEIST RL — Escape del Museo Láser.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

WORLD_W = 900.0
WORLD_H = 560.0
GRID_CELL = 20.0
GRID_COLS = int(WORLD_W // GRID_CELL)  # 45
GRID_ROWS = int(WORLD_H // GRID_CELL)  # 28
WALL_MARGIN = 18.0


@dataclass
class RectObstacle:
    id: str
    x: float
    y: float
    w: float
    h: float
    kind: str = "pillar"  # "pillar" | "wall" | "display"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "kind": self.kind,
        }


@dataclass
class LaserSpec:
    id: str
    x1: float
    y1: float
    x2: float
    y2: float
    on_steps: int = 45
    off_steps: int = 45
    warn_steps: int = 12
    phase_offset: int = 0

    def state_at(self, step: int) -> Tuple[bool, bool, float]:
        """Returns (is_active, is_warning, normalized_phase_to_toggle).
        normalized_phase_to_toggle: in [0, 1], approaches 1 right before switching.
        """
        period = self.on_steps + self.off_steps
        if period <= 0:
            return True, False, 0.0
        t = (step + self.phase_offset) % period
        if t < self.on_steps:
            # Active lethal beam
            progress = t / max(1, self.on_steps)
            return True, False, progress
        else:
            # Off (safe), with warning near the end of off window
            off_t = t - self.on_steps
            remaining = self.off_steps - off_t
            is_warning = remaining <= self.warn_steps
            progress = off_t / max(1, self.off_steps)
            return False, is_warning, progress

    def to_dict(self, step: int = 0) -> Dict[str, Any]:
        active, warning, phase = self.state_at(step)
        return {
            "id": self.id,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "on_steps": self.on_steps,
            "off_steps": self.off_steps,
            "warn_steps": self.warn_steps,
            "phase_offset": self.phase_offset,
            "active": active,
            "warning": warning,
            "phase": round(phase, 3),
        }


@dataclass
class GuardSpec:
    id: str
    waypoints: List[Tuple[float, float]]
    speed: float = 2.6
    fov_deg: float = 52.0
    view_range: float = 165.0
    pause_steps: int = 12


@dataclass
class CameraSpec:
    id: str
    x: float
    y: float
    base_angle_deg: float
    sweep_deg: float = 55.0
    sweep_speed: float = 0.028  # radians per step
    fov_deg: float = 42.0
    view_range: float = 185.0
    phase_offset: float = 0.0


@dataclass
class MuseumMap:
    level_id: int
    name: str
    subtitle: str
    difficulty: str
    spawn: Tuple[float, float]
    diamond: Tuple[float, float]
    exit_pos: Tuple[float, float]
    obstacles: List[RectObstacle] = field(default_factory=list)
    lasers: List[LaserSpec] = field(default_factory=list)
    guards: List[GuardSpec] = field(default_factory=list)
    cameras: List[CameraSpec] = field(default_factory=list)
    width: float = WORLD_W
    height: float = WORLD_H

    def clone(self) -> "MuseumMap":
        return MuseumMap(
            level_id=self.level_id,
            name=self.name,
            subtitle=self.subtitle,
            difficulty=self.difficulty,
            spawn=self.spawn,
            diamond=self.diamond,
            exit_pos=self.exit_pos,
            obstacles=[RectObstacle(**o.__dict__) for o in self.obstacles],
            lasers=[LaserSpec(**l.__dict__) for l in self.lasers],
            guards=[
                GuardSpec(
                    id=g.id,
                    waypoints=list(g.waypoints),
                    speed=g.speed,
                    fov_deg=g.fov_deg,
                    view_range=g.view_range,
                    pause_steps=g.pause_steps,
                )
                for g in self.guards
            ],
            cameras=[CameraSpec(**c.__dict__) for c in self.cameras],
            width=self.width,
            height=self.height,
        )


def build_level(level_id: int) -> MuseumMap:
    """Create one of the 3 curated museum heist levels."""
    if level_id == 1:
        # Level 1: Galería de Cristal — crisp, readable, converges quickly in live demos
        return MuseumMap(
            level_id=1,
            name="Galería de Cristal",
            subtitle="Entrenamiento táctico: 3 barreras láser, 1 guardia y 1 cámara",
            difficulty="Nivel 1 · Clásico",
            spawn=(85.0, 280.0),
            diamond=(785.0, 280.0),
            exit_pos=(85.0, 100.0),
            obstacles=[
                # Two cover display pillars framing central stealth lane
                RectObstacle("p1", 250.0, 120.0, 56.0, 110.0, "display"),
                RectObstacle("p2", 250.0, 330.0, 56.0, 110.0, "display"),
                RectObstacle("p3", 535.0, 210.0, 60.0, 140.0, "pillar"),
                # Partial divider near exit so return path feels rewarding
                RectObstacle("p4", 150.0, 185.0, 48.0, 42.0, "pillar"),
            ],
            lasers=[
                # Gate across central corridor between pillars p1 & p2
                LaserSpec("l1", 278.0, 230.0, 278.0, 330.0, on_steps=42, off_steps=50, warn_steps=12, phase_offset=0),
                # Upper flank laser near vault
                LaserSpec("l2", 565.0, 18.0, 565.0, 210.0, on_steps=44, off_steps=48, warn_steps=12, phase_offset=38),
                # Lower flank laser near vault
                LaserSpec("l3", 565.0, 350.0, 565.0, 542.0, on_steps=44, off_steps=48, warn_steps=12, phase_offset=8),
            ],
            guards=[
                GuardSpec(
                    id="g1",
                    waypoints=[(418.0, 105.0), (418.0, 455.0)],
                    speed=2.4,
                    fov_deg=48.0,
                    view_range=155.0,
                    pause_steps=10,
                )
            ],
            cameras=[
                CameraSpec(
                    id="c1",
                    x=730.0,
                    y=30.0,
                    base_angle_deg=118.0,
                    sweep_deg=42.0,
                    sweep_speed=0.024,
                    fov_deg=38.0,
                    view_range=175.0,
                    phase_offset=0.5,
                )
            ],
        )

    if level_id == 2:
        # Level 2: La Bóveda Real — double guards, staggered laser web, 2 cameras
        return MuseumMap(
            level_id=2,
            name="La Bóveda Real",
            subtitle="Doble patrulla cruzada, red láser alterna y cámaras de vigilancia",
            difficulty="Nivel 2 · Intermedio",
            spawn=(82.0, 465.0),
            diamond=(795.0, 280.0),
            exit_pos=(82.0, 95.0),
            obstacles=[
                RectObstacle("p1", 215.0, 140.0, 54.0, 115.0, "display"),
                RectObstacle("p2", 215.0, 330.0, 54.0, 115.0, "display"),
                RectObstacle("p3", 435.0, 220.0, 62.0, 120.0, "pillar"),
                RectObstacle("p4", 635.0, 110.0, 52.0, 105.0, "display"),
                RectObstacle("p5", 635.0, 345.0, 52.0, 105.0, "display"),
            ],
            lasers=[
                LaserSpec("l1", 242.0, 255.0, 242.0, 330.0, on_steps=40, off_steps=46, warn_steps=12, phase_offset=0),
                LaserSpec("l2", 466.0, 18.0, 466.0, 220.0, on_steps=42, off_steps=46, warn_steps=12, phase_offset=20),
                LaserSpec("l3", 466.0, 340.0, 466.0, 542.0, on_steps=42, off_steps=46, warn_steps=12, phase_offset=60),
                LaserSpec("l4", 661.0, 215.0, 661.0, 345.0, on_steps=38, off_steps=48, warn_steps=12, phase_offset=35),
            ],
            guards=[
                GuardSpec(
                    id="g1",
                    waypoints=[(350.0, 90.0), (350.0, 470.0)],
                    speed=2.6,
                    fov_deg=50.0,
                    view_range=160.0,
                    pause_steps=8,
                ),
                GuardSpec(
                    id="g2",
                    waypoints=[(560.0, 465.0), (560.0, 95.0)],
                    speed=2.7,
                    fov_deg=50.0,
                    view_range=158.0,
                    pause_steps=8,
                ),
            ],
            cameras=[
                CameraSpec(
                    id="c1",
                    x=760.0,
                    y=28.0,
                    base_angle_deg=110.0,
                    sweep_deg=44.0,
                    sweep_speed=0.026,
                    fov_deg=38.0,
                    view_range=180.0,
                    phase_offset=0.0,
                ),
                CameraSpec(
                    id="c2",
                    x=760.0,
                    y=532.0,
                    base_angle_deg=-110.0,
                    sweep_deg=44.0,
                    sweep_speed=0.026,
                    fov_deg=38.0,
                    view_range=180.0,
                    phase_offset=2.5,
                ),
            ],
        )

    # Level 3: El Ala de Alta Seguridad — challenging multi-corridor heist
    return MuseumMap(
        level_id=3,
        name="Ala de Alta Seguridad",
        subtitle="Máxima seguridad: pasillos con láseres sincronizados, 3 guardias y 3 cámaras",
        difficulty="Nivel 3 · Experto",
        spawn=(78.0, 280.0),
        diamond=(815.0, 280.0),
        exit_pos=(78.0, 82.0),
        obstacles=[
            RectObstacle("w1", 210.0, 18.0, 42.0, 175.0, "wall"),
            RectObstacle("w2", 210.0, 355.0, 42.0, 187.0, "wall"),
            RectObstacle("p1", 390.0, 130.0, 56.0, 90.0, "display"),
            RectObstacle("p2", 390.0, 340.0, 56.0, 90.0, "display"),
            RectObstacle("w3", 580.0, 165.0, 44.0, 230.0, "wall"),
            RectObstacle("p3", 715.0, 115.0, 44.0, 72.0, "pillar"),
            RectObstacle("p4", 715.0, 375.0, 44.0, 72.0, "pillar"),
        ],
        lasers=[
            LaserSpec("l1", 231.0, 193.0, 231.0, 355.0, on_steps=38, off_steps=44, warn_steps=12, phase_offset=0),
            LaserSpec("l2", 418.0, 220.0, 418.0, 340.0, on_steps=38, off_steps=44, warn_steps=12, phase_offset=35),
            LaserSpec("l3", 602.0, 18.0, 602.0, 165.0, on_steps=40, off_steps=44, warn_steps=12, phase_offset=18),
            LaserSpec("l4", 602.0, 395.0, 602.0, 542.0, on_steps=40, off_steps=44, warn_steps=12, phase_offset=56),
        ],
        guards=[
            GuardSpec(
                id="g1",
                waypoints=[(318.0, 80.0), (318.0, 480.0)],
                speed=2.8,
                fov_deg=50.0,
                view_range=160.0,
                pause_steps=6,
            ),
            GuardSpec(
                id="g2",
                waypoints=[(508.0, 475.0), (508.0, 85.0)],
                speed=2.9,
                fov_deg=48.0,
                view_range=155.0,
                pause_steps=6,
            ),
            GuardSpec(
                id="g3",
                waypoints=[(670.0, 240.0), (670.0, 320.0), (775.0, 320.0), (775.0, 240.0)],
                speed=2.4,
                fov_deg=46.0,
                view_range=145.0,
                pause_steps=6,
            ),
        ],
        cameras=[
            CameraSpec(
                id="c1",
                x=418.0,
                y=26.0,
                base_angle_deg=90.0,
                sweep_deg=48.0,
                sweep_speed=0.028,
                fov_deg=36.0,
                view_range=165.0,
                phase_offset=0.0,
            ),
            CameraSpec(
                id="c2",
                x=418.0,
                y=534.0,
                base_angle_deg=-90.0,
                sweep_deg=48.0,
                sweep_speed=0.028,
                fov_deg=36.0,
                view_range=165.0,
                phase_offset=2.2,
            ),
            CameraSpec(
                id="c3",
                x=870.0,
                y=28.0,
                base_angle_deg=135.0,
                sweep_deg=36.0,
                sweep_speed=0.025,
                fov_deg=36.0,
                view_range=175.0,
                phase_offset=1.1,
            ),
        ],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Geometry & Raycasting Primitives
# ─────────────────────────────────────────────────────────────────────────────


def point_in_rect(px: float, py: float, r: RectObstacle, pad: float = 0.0) -> bool:
    return (r.x - pad) <= px <= (r.x + r.w + pad) and (r.y - pad) <= py <= (r.y + r.h + pad)


def circle_hits_rect(cx: float, cy: float, radius: float, r: RectObstacle) -> bool:
    nearest_x = max(r.x, min(cx, r.x + r.w))
    nearest_y = max(r.y, min(cy, r.y + r.h))
    dx = cx - nearest_x
    dy = cy - nearest_y
    return (dx * dx + dy * dy) < (radius * radius)


def dist_point_to_segment(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> Tuple[float, float, float]:
    """Returns (distance, closest_x, closest_y)."""
    vx = x2 - x1
    vy = y2 - y1
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq < 1e-8:
        return math.hypot(px - x1, py - y1), x1, y1
    t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / seg_len_sq))
    cx = x1 + t * vx
    cy = y1 + t * vy
    return math.hypot(px - cx, py - cy), cx, cy


def ray_rect_distance(
    ox: float, oy: float, dx: float, dy: float, r: RectObstacle, max_dist: float
) -> float:
    """Slab method ray-AABB intersection distance in [0, max_dist], or max_dist if no hit."""
    tmin = 0.0
    tmax = max_dist

    if abs(dx) < 1e-8:
        if ox < r.x or ox > r.x + r.w:
            return max_dist
    else:
        inv_d = 1.0 / dx
        t1 = (r.x - ox) * inv_d
        t2 = (r.x + r.w - ox) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return max_dist

    if abs(dy) < 1e-8:
        if oy < r.y or oy > r.y + r.h:
            return max_dist
    else:
        inv_d = 1.0 / dy
        t1 = (r.y - oy) * inv_d
        t2 = (r.y + r.h - oy) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return max_dist

    return tmin if 0.0 <= tmin <= max_dist else max_dist


def ray_segment_distance(
    ox: float, oy: float, dx: float, dy: float, x1: float, y1: float, x2: float, y2: float, max_dist: float
) -> float:
    """Ray (ox, oy) + t*(dx, dy) vs segment (x1,y1)-(x2,y2). Returns t in [0, max_dist] or max_dist."""
    sx = x2 - x1
    sy = y2 - y1
    denom = dx * sy - dy * sx
    if abs(denom) < 1e-8:
        return max_dist
    qpx = x1 - ox
    qpy = y1 - oy
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * dy - qpy * dx) / denom
    if 0.0 <= t <= max_dist and 0.0 <= u <= 1.0:
        return t
    return max_dist


def raycast_walls(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    obstacles: List[RectObstacle],
    max_dist: float,
    world_w: float = WORLD_W,
    world_h: float = WORLD_H,
) -> float:
    """Cast a ray against outer museum boundary walls and interior obstacles."""
    best = max_dist
    # Outer walls (padded by WALL_MARGIN)
    left = WALL_MARGIN
    right = world_w - WALL_MARGIN
    top = WALL_MARGIN
    bottom = world_h - WALL_MARGIN

    if dx > 1e-8:
        t = (right - ox) / dx
        if 0.0 <= t < best:
            best = t
    elif dx < -1e-8:
        t = (left - ox) / dx
        if 0.0 <= t < best:
            best = t

    if dy > 1e-8:
        t = (bottom - oy) / dy
        if 0.0 <= t < best:
            best = t
    elif dy < -1e-8:
        t = (top - oy) / dy
        if 0.0 <= t < best:
            best = t

    for obs in obstacles:
        t = ray_rect_distance(ox, oy, dx, dy, obs, best)
        if t < best:
            best = t

    return best


def has_line_of_sight(
    x1: float, y1: float, x2: float, y2: float, obstacles: List[RectObstacle]
) -> bool:
    """Returns True if no obstacle blocks the segment from (x1, y1) to (x2, y2)."""
    dx = x2 - x1
    dy = y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return True
    ndx = dx / dist
    ndy = dy / dist
    for obs in obstacles:
        hit = ray_rect_distance(x1, y1, ndx, ndy, obs, dist)
        if hit < dist - 1e-3:
            return False
    return True


def build_vision_polygon(
    ox: float,
    oy: float,
    facing_rad: float,
    fov_rad: float,
    view_range: float,
    obstacles: List[RectObstacle],
    num_rays: int = 18,
) -> List[List[float]]:
    """Compute a raycasted 2D vision cone polygon for clean occlusion rendering."""
    half = fov_rad * 0.5
    pts: List[List[float]] = [[round(ox, 1), round(oy, 1)]]
    for i in range(num_rays + 1):
        ang = facing_rad - half + (fov_rad * i / num_rays)
        dx = math.cos(ang)
        dy = math.sin(ang)
        d = raycast_walls(ox, oy, dx, dy, obstacles, view_range)
        pts.append([round(ox + dx * d, 1), round(oy + dy * d, 1)])
    return pts


# ─────────────────────────────────────────────────────────────────────────────
# Geodesic Distance Field (BFS over 20px navigation grid)
# ─────────────────────────────────────────────────────────────────────────────


class GeodesicField:
    """Precomputed shortest wall-respecting distance field to a goal point."""

    def __init__(self, target: Tuple[float, float], obstacles: List[RectObstacle], agent_pad: float = 11.0):
        self.cols = GRID_COLS
        self.rows = GRID_ROWS
        self.cell = GRID_CELL
        self.dist = [[9999.0] * self.cols for _ in range(self.rows)]
        self.blocked = [[False] * self.cols for _ in range(self.rows)]

        for r in range(self.rows):
            cy = (r + 0.5) * self.cell
            for c in range(self.cols):
                cx = (c + 0.5) * self.cell
                if (
                    cx < WALL_MARGIN
                    or cx > WORLD_W - WALL_MARGIN
                    or cy < WALL_MARGIN
                    or cy > WORLD_H - WALL_MARGIN
                ):
                    self.blocked[r][c] = True
                    continue
                for obs in obstacles:
                    if point_in_rect(cx, cy, obs, pad=agent_pad * 0.65):
                        self.blocked[r][c] = True
                        break

        tc = max(0, min(self.cols - 1, int(target[0] // self.cell)))
        tr = max(0, min(self.rows - 1, int(target[1] // self.cell)))
        self.blocked[tr][tc] = False
        self.dist[tr][tc] = 0.0

        # 8-connected Dijkstra-like BFS with exact Euclidean edge weights (1.0 and sqrt(2))
        q: deque[Tuple[int, int]] = deque([(tr, tc)])
        neighbors = [
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, 1.4142),
            (-1, 1, 1.4142),
            (1, -1, 1.4142),
            (1, 1, 1.4142),
        ]
        while q:
            r, c = q.popleft()
            base_d = self.dist[r][c]
            for dr, dc, cost in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols and not self.blocked[nr][nc]:
                    nd = base_d + cost
                    if nd + 1e-5 < self.dist[nr][nc]:
                        self.dist[nr][nc] = nd
                        q.append((nr, nc))

        self.max_finite = max(
            (d for row in self.dist for d in row if d < 9000.0),
            default=1.0,
        )

    def query(self, x: float, y: float) -> float:
        """Bilinearly interpolated geodesic distance in pixels."""
        gx = x / self.cell - 0.5
        gy = y / self.cell - 0.5
        c0 = max(0, min(self.cols - 1, int(math.floor(gx))))
        r0 = max(0, min(self.rows - 1, int(math.floor(gy))))
        c1 = min(self.cols - 1, c0 + 1)
        r1 = min(self.rows - 1, r0 + 1)
        tx = max(0.0, min(1.0, gx - c0))
        ty = max(0.0, min(1.0, gy - r0))

        def sample(r: int, c: int) -> float:
            v = self.dist[r][c]
            return v if v < 9000.0 else self.max_finite

        d00 = sample(r0, c0)
        d10 = sample(r0, c1)
        d01 = sample(r1, c0)
        d11 = sample(r1, c1)
        top = d00 * (1.0 - tx) + d10 * tx
        bot = d01 * (1.0 - tx) + d11 * tx
        return (top * (1.0 - ty) + bot * ty) * self.cell

    def flow_vector(self, x: float, y: float) -> Tuple[float, float]:
        """Unit direction vector pointing downhill along the geodesic field."""
        eps = 14.0
        dx = self.query(x - eps, y) - self.query(x + eps, y)
        dy = self.query(x, y - eps) - self.query(x, y + eps)
        norm = math.hypot(dx, dy)
        if norm < 1e-5:
            return 0.0, 0.0
        return dx / norm, dy / norm
