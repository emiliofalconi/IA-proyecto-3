"""
Museum floor definitions, geometry raycasting, and BFS geodesic distance fields
for HEIST RL — Escape del Museo Láser.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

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
    seed: Optional[int] = None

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
            seed=self.seed,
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
    """Precomputed shortest wall- and hazard-aware distance field to a goal point."""

    def __init__(
        self,
        target: Tuple[float, float],
        obstacles: List[RectObstacle],
        agent_pad: float = 11.0,
        lasers: Optional[List[LaserSpec]] = None,
        guards: Optional[List[GuardSpec]] = None,
        cameras: Optional[List[CameraSpec]] = None,
    ):
        self.target = target
        self.obstacles = obstacles
        self.cols = GRID_COLS
        self.rows = GRID_ROWS
        self.cell = GRID_CELL
        self.dist = [[9999.0] * self.cols for _ in range(self.rows)]
        self.blocked = [[False] * self.cols for _ in range(self.rows)]
        self.hazard = [[0.0] * self.cols for _ in range(self.rows)]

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
                if self.blocked[r][c]:
                    continue

                # Soft hazard costs encourage routing around guards, cameras, and bypassable lasers
                # while keeping every valid corridor passable when no detour exists.
                pen = 0.0
                if lasers:
                    for ls in lasers:
                        d_l, _, _ = dist_point_to_segment(cx, cy, ls.x1, ls.y1, ls.x2, ls.y2)
                        if d_l <= 18.0:
                            pen = max(pen, 0.35)
                            break

                if guards:
                    guard_pen = 0.0
                    for g in guards:
                        wps = g.waypoints
                        if not wps:
                            continue
                        best_d = 1e9
                        best_px, best_py = wps[0]
                        seg_count = len(wps) if len(wps) > 2 else max(0, len(wps) - 1)
                        if seg_count == 0:
                            best_d = math.hypot(cx - wps[0][0], cy - wps[0][1])
                        else:
                            for idx in range(seg_count):
                                p_a = wps[idx]
                                p_b = wps[(idx + 1) % len(wps)]
                                d_g, px, py = dist_point_to_segment(cx, cy, p_a[0], p_a[1], p_b[0], p_b[1])
                                if d_g < best_d:
                                    best_d = d_g
                                    best_px, best_py = px, py
                        if best_d <= 56.0 and has_line_of_sight(best_px, best_py, cx, cy, obstacles):
                            guard_pen = max(guard_pen, 0.65)
                    pen += guard_pen

                if cameras:
                    cam_pen = 0.0
                    for cam in cameras:
                        dc = math.hypot(cx - cam.x, cy - cam.y)
                        if dc <= cam.view_range + 4.0:
                            ang = math.degrees(math.atan2(cy - cam.y, cx - cam.x))
                            diff = abs((ang - cam.base_angle_deg + 180.0) % 360.0 - 180.0)
                            if diff <= cam.sweep_deg + cam.fov_deg * 0.5:
                                if has_line_of_sight(cam.x, cam.y, cx, cy, obstacles):
                                    cam_pen = max(cam_pen, 0.45)
                    pen += cam_pen

                self.hazard[r][c] = min(1.2, pen)

        tc = max(0, min(self.cols - 1, int(target[0] // self.cell)))
        tr = max(0, min(self.rows - 1, int(target[1] // self.cell)))
        self.blocked[tr][tc] = False
        self.dist[tr][tc] = 0.0

        # 8-connected Dijkstra with Euclidean edge weights + soft hazard costs
        pq: List[Tuple[float, int, int]] = [(0.0, tr, tc)]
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
        while pq:
            base_d, r, c = heapq.heappop(pq)
            if base_d > self.dist[r][c] + 1e-6:
                continue
            h_cur = self.hazard[r][c]
            for dr, dc, cost in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols and not self.blocked[nr][nc]:
                    step_cost = cost * (1.0 + 0.5 * (h_cur + self.hazard[nr][nc]))
                    nd = base_d + step_cost
                    if nd + 1e-5 < self.dist[nr][nc]:
                        self.dist[nr][nc] = nd
                        heapq.heappush(pq, (nd, nr, nc))

        self.max_finite = max(
            (d for row in self.dist for d in row if d < 9000.0),
            default=1.0,
        )

    def _grid_query(self, x: float, y: float) -> float:
        """Bilinearly interpolated geodesic distance in pixels without wall-cliff artifacts."""
        gx = x / self.cell - 0.5
        gy = y / self.cell - 0.5
        c0 = max(0, min(self.cols - 1, int(math.floor(gx))))
        r0 = max(0, min(self.rows - 1, int(math.floor(gy))))
        c1 = min(self.cols - 1, c0 + 1)
        r1 = min(self.rows - 1, r0 + 1)
        tx = max(0.0, min(1.0, gx - c0))
        ty = max(0.0, min(1.0, gy - r0))

        corners = (
            (self.dist[r0][c0], (1.0 - tx) * (1.0 - ty)),
            (self.dist[r0][c1], tx * (1.0 - ty)),
            (self.dist[r1][c0], (1.0 - tx) * ty),
            (self.dist[r1][c1], tx * ty),
        )
        valid_sum = 0.0
        weight_sum = 0.0
        for val, w in corners:
            if val < 9000.0:
                valid_sum += val * w
                weight_sum += w

        if weight_sum > 1e-6:
            return (valid_sum / weight_sum) * self.cell
        return self.max_finite * self.cell

    def query(self, x: float, y: float) -> float:
        """Smooth geodesic distance in pixels, exact toward target when in clear line of sight."""
        grid_d = self._grid_query(x, y)
        tx, ty = self.target
        d_euclid = math.hypot(tx - x, ty - y)
        if d_euclid < 95.0 and has_line_of_sight(x, y, tx, ty, self.obstacles):
            # Smoothly transition to exact Euclidean distance at the target so
            # the minimum is at exact target coordinates instead of a grid-cell center.
            alpha = 1.0 - (d_euclid / 95.0)
            return alpha * d_euclid + (1.0 - alpha) * grid_d
        return grid_d

    def flow_vector(self, x: float, y: float) -> Tuple[float, float]:
        """Unit direction vector pointing downhill toward the target."""
        tx, ty = self.target
        d_euclid = math.hypot(tx - x, ty - y)
        if d_euclid <= 1e-4:
            return 0.0, 0.0
        if d_euclid < 95.0 and has_line_of_sight(x, y, tx, ty, self.obstacles):
            ex, ey = (tx - x) / d_euclid, (ty - y) / d_euclid
            if d_euclid <= 65.0:
                return ex, ey
            eps = 14.0
            gx = self._grid_query(x - eps, y) - self._grid_query(x + eps, y)
            gy = self._grid_query(x, y - eps) - self._grid_query(x, y + eps)
            gnorm = math.hypot(gx, gy)
            if gnorm < 1e-5:
                return ex, ey
            alpha = 1.0 - ((d_euclid - 65.0) / 30.0)
            bx = alpha * ex + (1.0 - alpha) * (gx / gnorm)
            by = alpha * ey + (1.0 - alpha) * (gy / gnorm)
            bnorm = math.hypot(bx, by)
            return (bx / bnorm, by / bnorm) if bnorm > 1e-5 else (ex, ey)

        eps = 14.0
        dx = self.query(x - eps, y) - self.query(x + eps, y)
        dy = self.query(x, y - eps) - self.query(x, y + eps)
        norm = math.hypot(dx, dy)
        if norm < 1e-5:
            return 0.0, 0.0
        return dx / norm, dy / norm


# ─────────────────────────────────────────────────────────────────────────────
# Procedural Museum Map Generator (Seed-based)
# ─────────────────────────────────────────────────────────────────────────────


def _rects_too_close(a: RectObstacle, b: RectObstacle, min_gap: float) -> bool:
    """Return True if two rectangles overlap or leave less than min_gap clearance."""
    return not (
        a.x + a.w + min_gap <= b.x
        or b.x + b.w + min_gap <= a.x
        or a.y + a.h + min_gap <= b.y
        or b.y + b.h + min_gap <= a.y
    )


def _point_clear(px: float, py: float, obstacles: List[RectObstacle], pad: float) -> bool:
    """Return True if point is inside playable museum margins and outside padded obstacles."""
    if (
        px < WALL_MARGIN + pad
        or px > WORLD_W - WALL_MARGIN - pad
        or py < WALL_MARGIN + pad
        or py > WORLD_H - WALL_MARGIN - pad
    ):
        return False
    return not any(point_in_rect(px, py, obs, pad=pad) for obs in obstacles)


def _segment_clear(
    x1: float, y1: float, x2: float, y2: float, obstacles: List[RectObstacle], pad: float
) -> bool:
    """Return True if every sampled point along segment (x1,y1)-(x2,y2) has pad clearance."""
    length = math.hypot(x2 - x1, y2 - y1)
    steps = max(2, int(math.ceil(length / 12.0)))
    for i in range(steps + 1):
        t = i / steps
        if not _point_clear(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, obstacles, pad):
            return False
    return True


def _is_layout_navigable(
    spawn: Tuple[float, float],
    diamond: Tuple[float, float],
    exit_pos: Tuple[float, float],
    obstacles: List[RectObstacle],
) -> bool:
    """Verify via BFS geodesic fields that spawn->diamond and diamond->exit are solvable."""
    d_field = GeodesicField(diamond, obstacles, agent_pad=11.0)
    e_field = GeodesicField(exit_pos, obstacles, agent_pad=11.0)

    if d_field.query(*spawn) > 1900.0 or e_field.query(*diamond) > 1900.0:
        return False

    # Ensure the spawn area isn't trapped in a tight dead-end pocket
    reachable_neighbors = 0
    for dx in (-20.0, 0.0, 20.0):
        for dy in (-20.0, 0.0, 20.0):
            nx, ny = spawn[0] + dx, spawn[1] + dy
            if _point_clear(nx, ny, obstacles, pad=11.0) and d_field.query(nx, ny) < 1900.0:
                reachable_neighbors += 1
    return reachable_neighbors >= 5


def _choose_anchor_points(
    rng: random.Random,
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """Pick varied spawn, diamond, and extraction coordinates with safe spacing."""
    left_x = (WALL_MARGIN + 52.0, WALL_MARGIN + 125.0)
    right_x = (WORLD_W - WALL_MARGIN - 125.0, WORLD_W - WALL_MARGIN - 52.0)
    mid_x = (WORLD_W * 0.42, WORLD_W * 0.62)
    top_y = (WALL_MARGIN + 52.0, WALL_MARGIN + 135.0)
    mid_y = (WORLD_H * 0.36, WORLD_H * 0.64)
    bot_y = (WORLD_H - WALL_MARGIN - 135.0, WORLD_H - WALL_MARGIN - 52.0)

    archetypes = [
        # Classic left-to-right heist, exit opposite corner on left
        (left_x, mid_y, right_x, mid_y, left_x, top_y),
        # Right-to-left reverse heist
        (right_x, mid_y, left_x, mid_y, right_x, bot_y),
        # Diagonal bottom-left to top-right
        (left_x, bot_y, right_x, top_y, left_x, top_y),
        # Diagonal top-left to bottom-right
        (left_x, top_y, right_x, bot_y, right_x, top_y),
        # Central vault heist: enter left, steal from deep right-center, escape bottom-left
        (left_x, top_y, right_x, mid_y, left_x, bot_y),
        # South-to-north cross-gallery heist
        (mid_x, bot_y, mid_x, top_y, left_x, bot_y),
    ]
    sx_r, sy_r, dx_r, dy_r, ex_r, ey_r = rng.choice(archetypes)

    for _ in range(40):
        spawn = (round(rng.uniform(*sx_r), 1), round(rng.uniform(*sy_r), 1))
        diamond = (round(rng.uniform(*dx_r), 1), round(rng.uniform(*dy_r), 1))
        exit_pos = (round(rng.uniform(*ex_r), 1), round(rng.uniform(*ey_r), 1))
        if (
            math.hypot(diamond[0] - spawn[0], diamond[1] - spawn[1]) >= 340.0
            and math.hypot(diamond[0] - exit_pos[0], diamond[1] - exit_pos[1]) >= 250.0
            and math.hypot(spawn[0] - exit_pos[0], spawn[1] - exit_pos[1]) >= 145.0
        ):
            return spawn, diamond, exit_pos

    return (85.0, 280.0), (785.0, 280.0), (85.0, 100.0)


def _generate_obstacles(
    rng: random.Random,
    spawn: Tuple[float, float],
    diamond: Tuple[float, float],
    exit_pos: Tuple[float, float],
) -> List[RectObstacle]:
    """Generate varied museum walls, display cases, and pillars while preserving solvability."""
    target_count = rng.randint(3, 9)
    obstacles: List[RectObstacle] = []
    anchors = (spawn, diamond, exit_pos)

    for _ in range(140):
        if len(obstacles) >= target_count:
            break

        kind = rng.choices(["display", "pillar", "wall"], weights=[0.42, 0.35, 0.23])[0]
        if kind == "pillar":
            w = round(rng.uniform(42.0, 66.0), 1)
            h = round(rng.uniform(42.0, 66.0), 1)
        elif kind == "display":
            if rng.random() < 0.55:
                w = round(rng.uniform(48.0, 70.0), 1)
                h = round(rng.uniform(80.0, 130.0), 1)
            else:
                w = round(rng.uniform(80.0, 130.0), 1)
                h = round(rng.uniform(48.0, 70.0), 1)
        else:
            if rng.random() < 0.55:
                w = round(rng.uniform(36.0, 48.0), 1)
                h = round(rng.uniform(120.0, 200.0), 1)
            else:
                w = round(rng.uniform(120.0, 200.0), 1)
                h = round(rng.uniform(36.0, 48.0), 1)

        # Optionally anchor walls to the outer museum perimeter for clean corridors
        if kind == "wall" and rng.random() < 0.45:
            edge = rng.choice(["top", "bottom", "left", "right"])
            if edge == "top":
                x = round(rng.uniform(WALL_MARGIN + 70.0, WORLD_W - WALL_MARGIN - w - 70.0), 1)
                y = WALL_MARGIN
            elif edge == "bottom":
                x = round(rng.uniform(WALL_MARGIN + 70.0, WORLD_W - WALL_MARGIN - w - 70.0), 1)
                y = round(WORLD_H - WALL_MARGIN - h, 1)
            elif edge == "left":
                x = WALL_MARGIN
                y = round(rng.uniform(WALL_MARGIN + 70.0, WORLD_H - WALL_MARGIN - h - 70.0), 1)
            else:
                x = round(WORLD_W - WALL_MARGIN - w, 1)
                y = round(rng.uniform(WALL_MARGIN + 70.0, WORLD_H - WALL_MARGIN - h - 70.0), 1)
        else:
            min_x = WALL_MARGIN + 46.0
            max_x = WORLD_W - WALL_MARGIN - w - 46.0
            min_y = WALL_MARGIN + 46.0
            max_y = WORLD_H - WALL_MARGIN - h - 46.0
            if min_x >= max_x or min_y >= max_y:
                continue
            x = round(rng.uniform(min_x, max_x), 1)
            y = round(rng.uniform(min_y, max_y), 1)

        cand = RectObstacle(f"po{len(obstacles) + 1}", x, y, w, h, kind)

        # Keep generous clearance around spawn, diamond, and exit
        if any(point_in_rect(px, py, cand, pad=54.0) for px, py in anchors):
            continue

        # Leave navigable corridors between interior blocks
        if any(_rects_too_close(cand, existing, min_gap=44.0) for existing in obstacles):
            continue

        trial = obstacles + [cand]
        if _is_layout_navigable(spawn, diamond, exit_pos, trial):
            obstacles.append(cand)

    return obstacles


def _generate_lasers(
    rng: random.Random,
    target_count: int,
    spawn: Tuple[float, float],
    diamond: Tuple[float, float],
    exit_pos: Tuple[float, float],
    obstacles: List[RectObstacle],
) -> List[LaserSpec]:
    """Generate timed laser barriers anchored cleanly between walls/obstacles or across halls."""
    lasers: List[LaserSpec] = []
    anchors = (spawn, diamond, exit_pos)

    def _valid_laser(x1: float, y1: float, x2: float, y2: float) -> bool:
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 60.0 or length > 220.0:
            return False
        for px, py in anchors:
            d, _, _ = dist_point_to_segment(px, py, x1, y1, x2, y2)
            if d < 54.0:
                return False
        # Interior of beam (excluding emitter endpoints) must not cut inside an obstacle
        for i in range(1, 8):
            t = i / 8.0
            bx = x1 + (x2 - x1) * t
            by = y1 + (y2 - y1) * t
            if any(point_in_rect(bx, by, obs, pad=4.0) for obs in obstacles):
                return False
        mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        for existing in lasers:
            emx, emy = (existing.x1 + existing.x2) * 0.5, (existing.y1 + existing.y2) * 0.5
            if math.hypot(mx - emx, my - emy) < 62.0:
                return False
        return True

    # Collect natural gap candidates from obstacles to outer walls or neighboring obstacles
    candidates: List[Tuple[float, float, float, float]] = []
    for obs in obstacles:
        cx = round(obs.x + obs.w * 0.5, 1)
        cy = round(obs.y + obs.h * 0.5, 1)
        candidates.append((cx, WALL_MARGIN, cx, obs.y))
        candidates.append((cx, obs.y + obs.h, cx, WORLD_H - WALL_MARGIN))
        candidates.append((WALL_MARGIN, cy, obs.x, cy))
        candidates.append((obs.x + obs.w, cy, WORLD_W - WALL_MARGIN, cy))

    for i, a in enumerate(obstacles):
        for b in obstacles[i + 1 :]:
            # Vertical gap between horizontally overlapping obstacles
            ox1 = max(a.x, b.x)
            ox2 = min(a.x + a.w, b.x + b.w)
            if ox2 - ox1 >= 18.0:
                mx = round((ox1 + ox2) * 0.5, 1)
                if a.y + a.h < b.y:
                    candidates.append((mx, a.y + a.h, mx, b.y))
                elif b.y + b.h < a.y:
                    candidates.append((mx, b.y + b.h, mx, a.y))
            # Horizontal gap between vertically overlapping obstacles
            oy1 = max(a.y, b.y)
            oy2 = min(a.y + a.h, b.y + b.h)
            if oy2 - oy1 >= 18.0:
                my = round((oy1 + oy2) * 0.5, 1)
                if a.x + a.w < b.x:
                    candidates.append((a.x + a.w, my, b.x, my))
                elif b.x + b.w < a.x:
                    candidates.append((b.x + b.w, my, a.x, my))

    rng.shuffle(candidates)
    for x1, y1, x2, y2 in candidates:
        if len(lasers) >= target_count:
            break
        if _valid_laser(x1, y1, x2, y2):
            on_s = rng.randint(36, 46)
            off_s = rng.randint(44, 56)
            lasers.append(
                LaserSpec(
                    id=f"pl{len(lasers) + 1}",
                    x1=round(x1, 1),
                    y1=round(y1, 1),
                    x2=round(x2, 1),
                    y2=round(y2, 1),
                    on_steps=on_s,
                    off_steps=off_s,
                    warn_steps=12,
                    phase_offset=rng.randint(0, on_s + off_s - 1),
                )
            )

    # Top up with open-corridor lasers if needed
    for _ in range(80):
        if len(lasers) >= target_count:
            break
        span = rng.uniform(80.0, 175.0)
        if rng.random() < 0.55:
            x = round(rng.uniform(WALL_MARGIN + 95.0, WORLD_W - WALL_MARGIN - 95.0), 1)
            y1 = round(rng.uniform(WALL_MARGIN + 20.0, WORLD_H - WALL_MARGIN - span - 20.0), 1)
            x1, x2, y2 = x, x, round(y1 + span, 1)
        else:
            y = round(rng.uniform(WALL_MARGIN + 65.0, WORLD_H - WALL_MARGIN - 65.0), 1)
            x1 = round(rng.uniform(WALL_MARGIN + 40.0, WORLD_W - WALL_MARGIN - span - 40.0), 1)
            y1, y2, x2 = y, y, round(x1 + span, 1)

        if _valid_laser(x1, y1, x2, y2):
            on_s = rng.randint(36, 46)
            off_s = rng.randint(44, 56)
            lasers.append(
                LaserSpec(
                    id=f"pl{len(lasers) + 1}",
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    on_steps=on_s,
                    off_steps=off_s,
                    warn_steps=12,
                    phase_offset=rng.randint(0, on_s + off_s - 1),
                )
            )

    return lasers


def _generate_guards(
    rng: random.Random,
    target_count: int,
    spawn: Tuple[float, float],
    diamond: Tuple[float, float],
    exit_pos: Tuple[float, float],
    obstacles: List[RectObstacle],
) -> List[GuardSpec]:
    """Generate 0..N patrolling guards whose waypoint loops avoid obstacles and anchor pads."""
    guards: List[GuardSpec] = []
    if target_count <= 0:
        return guards

    guard_pad = 18.0
    for _ in range(180):
        if len(guards) >= target_count:
            break

        x0 = round(rng.uniform(WALL_MARGIN + 55.0, WORLD_W - WALL_MARGIN - 55.0), 1)
        y0 = round(rng.uniform(WALL_MARGIN + 45.0, WORLD_H - WALL_MARGIN - 45.0), 1)
        if not _point_clear(x0, y0, obstacles, guard_pad):
            continue

        # Keep guards away from spawn, diamond, and extraction pad
        if math.hypot(x0 - spawn[0], y0 - spawn[1]) < 120.0:
            continue
        if math.hypot(x0 - exit_pos[0], y0 - exit_pos[1]) < 75.0:
            continue
        if math.hypot(x0 - diamond[0], y0 - diamond[1]) < 65.0:
            continue

        if any(math.hypot(x0 - g.waypoints[0][0], y0 - g.waypoints[0][1]) < 75.0 for g in guards):
            continue

        patrol_mode = rng.choice(["vertical", "horizontal", "box"])
        if patrol_mode == "vertical":
            dy = rng.choice([-1.0, 1.0]) * rng.uniform(110.0, 260.0)
            y1 = round(max(WALL_MARGIN + 38.0, min(WORLD_H - WALL_MARGIN - 38.0, y0 + dy)), 1)
            waypoints = [(x0, y0), (x0, y1)]
        elif patrol_mode == "horizontal":
            dx = rng.choice([-1.0, 1.0]) * rng.uniform(110.0, 260.0)
            x1 = round(max(WALL_MARGIN + 45.0, min(WORLD_W - WALL_MARGIN - 45.0, x0 + dx)), 1)
            waypoints = [(x0, y0), (x1, y0)]
        else:
            w = rng.uniform(85.0, 165.0) * rng.choice([-1.0, 1.0])
            h = rng.uniform(75.0, 150.0) * rng.choice([-1.0, 1.0])
            x1 = round(max(WALL_MARGIN + 45.0, min(WORLD_W - WALL_MARGIN - 45.0, x0 + w)), 1)
            y1 = round(max(WALL_MARGIN + 38.0, min(WORLD_H - WALL_MARGIN - 38.0, y0 + h)), 1)
            waypoints = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

        # Validate minimum span and clear line-of-movement along every patrol edge
        valid = True
        for idx in range(len(waypoints)):
            p_a = waypoints[idx]
            p_b = waypoints[(idx + 1) % len(waypoints)]
            if math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]) < 75.0:
                valid = False
                break
            d_spawn, _, _ = dist_point_to_segment(spawn[0], spawn[1], p_a[0], p_a[1], p_b[0], p_b[1])
            d_exit, _, _ = dist_point_to_segment(exit_pos[0], exit_pos[1], p_a[0], p_a[1], p_b[0], p_b[1])
            d_dia, _, _ = dist_point_to_segment(diamond[0], diamond[1], p_a[0], p_a[1], p_b[0], p_b[1])
            if d_spawn < 105.0 or d_exit < 65.0 or d_dia < 55.0:
                valid = False
                break
            if not _segment_clear(p_a[0], p_a[1], p_b[0], p_b[1], obstacles, guard_pad):
                valid = False
                break

        if not valid:
            continue

        guards.append(
            GuardSpec(
                id=f"pg{len(guards) + 1}",
                waypoints=waypoints,
                speed=round(rng.uniform(2.1, 3.0), 2),
                fov_deg=round(rng.uniform(42.0, 56.0), 1),
                view_range=round(rng.uniform(140.0, 178.0), 1),
                pause_steps=rng.randint(6, 14),
            )
        )

    return guards


def _generate_cameras(
    rng: random.Random,
    target_count: int,
    spawn: Tuple[float, float],
    exit_pos: Tuple[float, float],
    obstacles: List[RectObstacle],
) -> List[CameraSpec]:
    """Generate 0..N sweeping wall/pillar-mounted security cameras."""
    cameras: List[CameraSpec] = []
    if target_count <= 0:
        return cameras

    for _ in range(140):
        if len(cameras) >= target_count:
            break

        wall = rng.choice(["top", "bottom", "left", "right"])
        if wall == "top":
            cx = round(rng.uniform(WALL_MARGIN + 55.0, WORLD_W - WALL_MARGIN - 55.0), 1)
            cy = WALL_MARGIN + 10.0
            base_ang = 90.0 + rng.uniform(-32.0, 32.0)
        elif wall == "bottom":
            cx = round(rng.uniform(WALL_MARGIN + 55.0, WORLD_W - WALL_MARGIN - 55.0), 1)
            cy = WORLD_H - WALL_MARGIN - 10.0
            base_ang = -90.0 + rng.uniform(-32.0, 32.0)
        elif wall == "left":
            cx = WALL_MARGIN + 10.0
            cy = round(rng.uniform(WALL_MARGIN + 55.0, WORLD_H - WALL_MARGIN - 55.0), 1)
            base_ang = rng.uniform(-32.0, 32.0)
        else:
            cx = WORLD_W - WALL_MARGIN - 10.0
            cy = round(rng.uniform(WALL_MARGIN + 55.0, WORLD_H - WALL_MARGIN - 55.0), 1)
            base_ang = 180.0 + rng.uniform(-32.0, 32.0)

        if any(point_in_rect(cx, cy, obs, pad=10.0) for obs in obstacles):
            continue
        if any(math.hypot(cx - c.x, cy - c.y) < 105.0 for c in cameras):
            continue

        view_range = round(rng.uniform(155.0, 192.0), 1)
        # Never spawn-camp the entrance or point-blank lock the extraction pad
        if math.hypot(cx - spawn[0], cy - spawn[1]) < view_range + 22.0:
            if has_line_of_sight(cx, cy, spawn[0], spawn[1], obstacles):
                continue
        if math.hypot(cx - exit_pos[0], cy - exit_pos[1]) < 95.0:
            if has_line_of_sight(cx, cy, exit_pos[0], exit_pos[1], obstacles):
                continue

        cameras.append(
            CameraSpec(
                id=f"pc{len(cameras) + 1}",
                x=cx,
                y=cy,
                base_angle_deg=round(base_ang, 1),
                sweep_deg=round(rng.uniform(32.0, 52.0), 1),
                sweep_speed=round(rng.uniform(0.021, 0.032), 4),
                fov_deg=round(rng.uniform(34.0, 44.0), 1),
                view_range=view_range,
                phase_offset=round(rng.uniform(0.0, math.tau), 2),
            )
        )

    return cameras


def build_procedural_level(seed: int) -> MuseumMap:
    """Deterministically generate a playable museum heist map from a numeric seed."""
    from .playable import is_playable  # here because playable.py needs env.py, which imports this module

    seed_int = int(seed)
    rng = random.Random(seed_int)
    for _ in range(20):
        museum = _generate_museum(seed_int, rng)
        if is_playable(museum):
            break
    return museum


def _generate_museum(seed_int: int, rng: random.Random) -> MuseumMap:
    """Draw one candidate map; it may leave no safe route."""
    spawn, diamond, exit_pos = _choose_anchor_points(rng)
    obstacles = _generate_obstacles(rng, spawn, diamond, exit_pos)

    # Allow 0, 1, 2, 3, or more guards and cameras (plus lasers)
    num_guards = rng.randint(0, 4)
    num_cameras = rng.randint(0, 4)
    num_lasers = rng.randint(0, 5)
    if num_guards == 0 and num_cameras == 0 and num_lasers == 0:
        num_lasers = rng.randint(2, 4)

    lasers = _generate_lasers(rng, num_lasers, spawn, diamond, exit_pos, obstacles)
    guards = _generate_guards(rng, num_guards, spawn, diamond, exit_pos, obstacles)
    cameras = _generate_cameras(rng, num_cameras, spawn, exit_pos, obstacles)

    def _plural(n: int, singular: str, plural: str) -> str:
        return f"{n} {singular if n == 1 else plural}"

    subtitle = " · ".join(
        [
            _plural(len(obstacles), "bloque", "bloques"),
            _plural(len(lasers), "láser", "láseres"),
            _plural(len(guards), "guardia", "guardias"),
            _plural(len(cameras), "cámara", "cámaras"),
        ]
    )

    return MuseumMap(
        level_id=0,
        name=f"Semilla #{seed_int}",
        subtitle=subtitle,
        difficulty=f"Procedural · Semilla {seed_int}",
        spawn=spawn,
        diamond=diamond,
        exit_pos=exit_pos,
        obstacles=obstacles,
        lasers=lasers,
        guards=guards,
        cameras=cameras,
        seed=seed_int,
    )
