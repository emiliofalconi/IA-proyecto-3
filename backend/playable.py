"""
Checks that a museum can really be completed: searches every position the thief can reach at
each moment while guards, cameras, and lasers move exactly as they do in the game.
"""

from __future__ import annotations

import math
from typing import List

import numpy as np

from .env import (
    AGENT_RADIUS,
    AGENT_SPEED,
    DIAMOND_RADIUS,
    EXIT_RADIUS,
    GUARD_RADIUS,
    MAX_STEPS,
    CameraRuntime,
    GuardRuntime,
)
from .maps import WALL_MARGIN, MuseumMap, RectObstacle

TICKS = 2  # game steps per search step; coarse cells keep this near 20 ms per map
SAFETY_MARGIN = 24.0  # pixels kept from every threat, so the route does not need perfect timing


def _angle_gap(angles: np.ndarray, facing: float) -> np.ndarray:
    return np.abs((angles - facing + math.pi) % (2 * math.pi) - math.pi)


def _visible(wx: float, wy: float, xs: np.ndarray, ys: np.ndarray, obstacles: List[RectObstacle]) -> np.ndarray:
    """Vectorized line of sight from a watcher to many points (slab method)."""
    dx, dy = xs - wx, ys - wy
    dx = np.where(np.abs(dx) < 1e-9, 1e-9, dx)
    dy = np.where(np.abs(dy) < 1e-9, 1e-9, dy)
    seen = np.ones(xs.shape, dtype=np.bool_)
    for o in obstacles:
        tx1, tx2 = (o.x - wx) / dx, (o.x + o.w - wx) / dx
        ty1, ty2 = (o.y - wy) / dy, (o.y + o.h - wy) / dy
        enter = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
        leave = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
        seen &= ~((leave >= np.maximum(enter, 0.0)) & (enter < 1.0))
    return seen


def _spread(reach: np.ndarray) -> np.ndarray:
    """Positions reachable by waiting or moving one cell in the four straight directions."""
    out = reach.copy()
    out[1:] |= reach[:-1]
    out[:-1] |= reach[1:]
    out[:, 1:] |= reach[:, :-1]
    out[:, :-1] |= reach[:, 1:]
    return out


def is_playable(museum: MuseumMap, margin: float = SAFETY_MARGIN, max_steps: int = MAX_STEPS) -> bool:
    """True if the diamond can be stolen and carried out while staying `margin` away from threats."""
    cell = AGENT_SPEED * TICKS
    low = WALL_MARGIN + AGENT_RADIUS
    sx, sy = museum.spawn
    col0, row0 = int((sx - low) / cell), int((sy - low) / cell)
    xs = np.arange(sx - cell * col0, museum.width - low, cell)
    ys = np.arange(sy - cell * row0, museum.height - low, cell)
    gx, gy = np.meshgrid(xs, ys)

    free = np.ones(gx.shape, dtype=np.bool_)
    for o in museum.obstacles:
        free &= np.hypot(gx - np.clip(gx, o.x, o.x + o.w), gy - np.clip(gy, o.y, o.y + o.h)) >= AGENT_RADIUS

    beams = []
    for ls in museum.lasers:
        vx, vy = ls.x2 - ls.x1, ls.y2 - ls.y1
        t = np.clip(((gx - ls.x1) * vx + (gy - ls.y1) * vy) / max(1e-9, vx * vx + vy * vy), 0.0, 1.0)
        beams.append((ls, np.hypot(gx - ls.x1 - t * vx, gy - ls.y1 - t * vy) < AGENT_RADIUS + 2.5 + margin))

    cone_pad = margin / 90.0  # same margin in pixels at mid cone range
    cams = []
    for spec in museum.cameras:
        near = np.hypot(gx - spec.x, gy - spec.y) <= spec.view_range + margin
        angles = np.arctan2(gy - spec.y, gx - spec.x)
        cams.append((CameraRuntime(spec=spec), angles, near & _visible(spec.x, spec.y, gx, gy, museum.obstacles)))

    guards = [GuardRuntime(spec=gs, x=0.0, y=0.0, facing=0.0) for gs in museum.guards]
    for g in guards:
        g.reset()

    at_diamond = np.hypot(gx - museum.diamond[0], gy - museum.diamond[1]) < AGENT_RADIUS + DIAMOND_RADIUS
    at_exit = np.hypot(gx - museum.exit_pos[0], gy - museum.exit_pos[1]) < AGENT_RADIUS + EXIT_RADIUS
    empty_handed = np.zeros(gx.shape, dtype=np.bool_)
    empty_handed[row0, col0] = True
    carrying = np.zeros(gx.shape, dtype=np.bool_)

    for step in range(TICKS, max_steps + 1, TICKS):
        safe = free.copy()
        for g in guards:
            for _ in range(TICKS):
                g.step()
            dist = np.hypot(gx - g.x, gy - g.y)
            cone = dist <= g.spec.view_range + margin
            cone[cone] = _angle_gap(np.arctan2(gy[cone] - g.y, gx[cone] - g.x), g.facing) <= g.half_fov + cone_pad
            cone[cone] = _visible(g.x, g.y, gx[cone], gy[cone], museum.obstacles)
            safe &= ~(cone | (dist < AGENT_RADIUS + GUARD_RADIUS))
        for cam, angles, visible in cams:
            cam.update(step)
            safe &= ~(visible & (_angle_gap(angles, cam.facing) <= cam.half_fov + cone_pad))
        for ls, beam in beams:
            if ls.state_at(step)[0]:
                safe &= ~beam

        empty_handed = _spread(empty_handed) & safe
        carrying = (_spread(carrying) & safe) | (empty_handed & at_diamond)
        if (carrying & at_exit).any():
            return True
        if not (empty_handed.any() or carrying.any()):
            return False
    return False
