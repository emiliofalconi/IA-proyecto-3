"""
Vectorized Stealth RL Environment: HEIST RL — Escape del Museo Láser.
Runs N parallel thief agents (+ optional human player) sharing one museum floor,
with raycasted vision-cone occlusion, blinking lasers, patrolling guards,
rotating cameras, and elimination on detection/collision.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .maps import (
    CameraSpec,
    GeodesicField,
    GuardSpec,
    LaserSpec,
    MuseumMap,
    RectObstacle,
    WALL_MARGIN,
    WORLD_H,
    WORLD_W,
    build_level,
    build_procedural_level,
    build_vision_polygon,
    circle_hits_rect,
    dist_point_to_segment,
    has_line_of_sight,
    ray_segment_distance,
    raycast_walls,
)

STATE_DIM = 40
NUM_ACTIONS = 9
ACTION_NAMES = ["WAIT", "N", "NE", "E", "SE", "S", "SW", "W", "NW"]

INV_SQRT2 = 1.0 / math.sqrt(2.0)
ACTION_DIRS: List[Tuple[float, float]] = [
    (0.0, 0.0),            # 0: WAIT / HOLD
    (0.0, -1.0),           # 1: N
    (INV_SQRT2, -INV_SQRT2),  # 2: NE
    (1.0, 0.0),            # 3: E
    (INV_SQRT2, INV_SQRT2),   # 4: SE
    (0.0, 1.0),            # 5: S
    (-INV_SQRT2, INV_SQRT2),  # 6: SW
    (-1.0, 0.0),           # 7: W
    (-INV_SQRT2, -INV_SQRT2), # 8: NW
]

# 8 LIDAR ray unit vectors (N, NE, E, SE, S, SW, W, NW)
LIDAR_DIRS: List[Tuple[float, float]] = ACTION_DIRS[1:]
LIDAR_RANGE = 220.0

AGENT_RADIUS = 10.5
AGENT_SPEED = 6.2
GUARD_RADIUS = 12.0
DIAMOND_RADIUS = 18.0
EXIT_RADIUS = 30.0
MAX_STEPS = 420


@dataclass
class GuardRuntime:
    spec: GuardSpec
    x: float
    y: float
    facing: float
    wp_idx: int = 1
    pause_timer: int = 0
    alert_flash: int = 0
    half_fov: float = 0.45

    def reset(self, random_progress: float = 0.0) -> None:
        self.half_fov = math.radians(self.spec.fov_deg) * 0.5
        p0 = self.spec.waypoints[0]
        self.x, self.y = p0[0], p0[1]
        self.wp_idx = 1 if len(self.spec.waypoints) > 1 else 0
        p1 = self.spec.waypoints[self.wp_idx]
        self.facing = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        self.pause_timer = 0
        self.alert_flash = 0
        # Advance patrol by random ticks for Domain Randomization
        for _ in range(int(random_progress)):
            self.step()

    def step(self) -> None:
        if self.alert_flash > 0:
            self.alert_flash -= 1
        if len(self.spec.waypoints) < 2:
            return
        if self.pause_timer > 0:
            self.pause_timer -= 1
            return

        tx, ty = self.spec.waypoints[self.wp_idx]
        dx = tx - self.x
        dy = ty - self.y
        dist = math.hypot(dx, dy)
        if dist <= self.spec.speed:
            self.x, self.y = tx, ty
            self.wp_idx = (self.wp_idx + 1) % len(self.spec.waypoints)
            self.pause_timer = self.spec.pause_steps
            nx, ny = self.spec.waypoints[self.wp_idx]
            self.facing = math.atan2(ny - self.y, nx - self.x)
        else:
            self.x += (dx / dist) * self.spec.speed
            self.y += (dy / dist) * self.spec.speed
            self.facing = math.atan2(dy, dx)


@dataclass
class CameraRuntime:
    spec: CameraSpec
    facing: float = 0.0
    alert_flash: int = 0
    base_rad: float = 0.0
    sweep_rad: float = 0.7
    half_fov: float = 0.35

    def __post_init__(self) -> None:
        self.base_rad = math.radians(self.spec.base_angle_deg)
        self.sweep_rad = math.radians(self.spec.sweep_deg)
        self.half_fov = math.radians(self.spec.fov_deg) * 0.5

    def update(self, step_num: int) -> None:
        if self.alert_flash > 0:
            self.alert_flash -= 1
        self.facing = self.base_rad + math.sin(step_num * self.spec.sweep_speed + self.spec.phase_offset) * self.sweep_rad


@dataclass
class ThiefAgent:
    id: int
    x: float
    y: float
    facing: float = 0.0
    alive: bool = True
    extracted: bool = False
    has_diamond: bool = False
    eliminated_by: Optional[str] = None
    death_pos: Optional[Tuple[float, float]] = None
    total_reward: float = 0.0
    steps_lived: int = 0
    last_action: int = 0
    last_explore: bool = False
    is_human: bool = False
    trail: List[List[float]] = field(default_factory=list)
    prev_geo_dist: float = 0.0


class MuseumHeistEnv:
    """Parallel-agent Stealth Museum RL Environment."""

    def __init__(
        self,
        level_id: int = 1,
        num_agents: int = 12,
        second_threats: bool = True,
        progress_weight: float = 0.085,
        elim_penalty: float = 20.0,
    ):
        self.level_id = level_id
        self.seed: Optional[int] = None
        self.num_agents = max(1, min(24, num_agents))
        self.second_threats = bool(second_threats)
        self.progress_weight = float(progress_weight)
        self.elim_penalty = float(elim_penalty)
        self.base_map: MuseumMap = build_level(level_id)
        self.map: MuseumMap = self.base_map.clone()
        self.diamond_field: GeodesicField
        self.exit_field: GeodesicField
        self._rebuild_geodesic()

        self.guards: List[GuardRuntime] = []
        self.cameras: List[CameraRuntime] = []
        self.agents: List[ThiefAgent] = []
        self.human_agent: Optional[ThiefAgent] = None
        self.human_enabled: bool = False
        self.human_action: int = 0

        self.step_count: int = 0
        self.phase_shift: int = 0
        self.episode: int = 0
        self.events: List[Dict[str, Any]] = []
        self.last_focused_rays: List[Dict[str, Any]] = []
        self._custom_counter: int = 1

        self.reset()

    def _rebuild_geodesic(self) -> None:
        self.diamond_field = GeodesicField(
            self.map.diamond,
            self.map.obstacles,
            AGENT_RADIUS,
            lasers=self.map.lasers,
            guards=self.map.guards,
            cameras=self.map.cameras,
        )
        self.exit_field = GeodesicField(
            self.map.exit_pos,
            self.map.obstacles,
            AGENT_RADIUS,
            lasers=self.map.lasers,
            guards=self.map.guards,
            cameras=self.map.cameras,
        )

    def load_level(self, level_id: int) -> None:
        self.level_id = level_id
        self.seed = None
        self.base_map = build_level(level_id)
        self.map = self.base_map.clone()
        self._rebuild_geodesic()
        self.reset()

    def load_procedural(self, seed: int) -> None:
        """Load a deterministically generated procedural map for the given numeric seed."""
        self.level_id = 0
        self.seed = int(seed)
        self.base_map = build_procedural_level(self.seed)
        self.map = self.base_map.clone()
        self._rebuild_geodesic()
        self.reset()

    def load_random_map(
        self,
        rng: random.Random,
        levels: Tuple[int, ...] = (1, 2, 3),
        procedural_prob: float = 0.7,
        seed_range: Tuple[int, int] = (1, 100_000),
    ) -> None:
        """Load either a procedural map or a built-in level using the provided RNG."""
        if rng.random() < procedural_prob:
            self.load_procedural(rng.randint(*seed_range))
        else:
            self.load_level(rng.choice(levels))

    def set_num_agents(self, n: int) -> None:
        self.num_agents = max(1, min(24, int(n)))
        self.reset()

    def set_human_mode(self, enabled: bool) -> None:
        self.human_enabled = enabled
        if enabled:
            self.human_agent = self._spawn_agent(999, is_human=True)
        else:
            self.human_agent = None

    def _spawn_agent(self, agent_id: int, is_human: bool = False) -> ThiefAgent:
        sx, sy = self.map.spawn
        if not is_human:
            # Subtle jitter around spawn so squad members fan out organically
            for _ in range(12):
                jx = sx + random.uniform(-24.0, 24.0)
                jy = sy + random.uniform(-28.0, 28.0)
                if self._is_valid_pos(jx, jy):
                    sx, sy = jx, jy
                    break
        a = ThiefAgent(id=agent_id, x=sx, y=sy, facing=0.0, is_human=is_human)
        a.prev_geo_dist = self.diamond_field.query(a.x, a.y)
        a.trail.append([round(a.x, 1), round(a.y, 1)])
        return a

    def _is_valid_pos(self, x: float, y: float) -> bool:
        if (
            x < WALL_MARGIN + AGENT_RADIUS
            or x > self.map.width - WALL_MARGIN - AGENT_RADIUS
            or y < WALL_MARGIN + AGENT_RADIUS
            or y > self.map.height - WALL_MARGIN - AGENT_RADIUS
        ):
            return False
        for obs in self.map.obstacles:
            if circle_hits_rect(x, y, AGENT_RADIUS, obs):
                return False
        return True

    def reset(self) -> np.ndarray:
        """Reset episode wave with moderate phase jitter (Domain Randomization)."""
        self.step_count = 0
        self.phase_shift = random.randint(0, 26)
        self.events = []

        self.guards = []
        for gs in self.map.guards:
            gr = GuardRuntime(spec=gs, x=gs.waypoints[0][0], y=gs.waypoints[0][1], facing=0.0)
            gr.reset(random_progress=random.randint(0, 28))
            self.guards.append(gr)

        self.cameras = []
        for cs in self.map.cameras:
            cr = CameraRuntime(spec=cs)
            cr.update(self.phase_shift)
            self.cameras.append(cr)

        self.agents = [self._spawn_agent(i, is_human=False) for i in range(self.num_agents)]
        if self.human_enabled:
            self.human_agent = self._spawn_agent(999, is_human=True)
        else:
            self.human_agent = None

        obs = self.get_observations()
        return obs

    # ─────────────────────────────────────────────────────────────────────────
    # Live Map Editor Operations ("Modo Profesor")
    # ─────────────────────────────────────────────────────────────────────────

    def add_pillar(self, x: float, y: float) -> bool:
        w, h = 54.0, 54.0
        rx = max(WALL_MARGIN + 6, min(self.map.width - WALL_MARGIN - w - 6, x - w / 2))
        ry = max(WALL_MARGIN + 6, min(self.map.height - WALL_MARGIN - h - 6, y - h / 2))
        # Avoid covering spawn, diamond, or exit
        for px, py in (self.map.spawn, self.map.diamond, self.map.exit_pos):
            if rx - 32 <= px <= rx + w + 32 and ry - 32 <= py <= ry + h + 32:
                return False
        self._custom_counter += 1
        self.map.obstacles.append(RectObstacle(f"cp{self._custom_counter}", rx, ry, w, h, "pillar"))
        self._rebuild_geodesic()
        return True

    def add_laser(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        if math.hypot(x2 - x1, y2 - y1) < 28.0:
            return False
        # Clamp inside walls
        x1 = max(WALL_MARGIN, min(self.map.width - WALL_MARGIN, x1))
        y1 = max(WALL_MARGIN, min(self.map.height - WALL_MARGIN, y1))
        x2 = max(WALL_MARGIN, min(self.map.width - WALL_MARGIN, x2))
        y2 = max(WALL_MARGIN, min(self.map.height - WALL_MARGIN, y2))
        self._custom_counter += 1
        self.map.lasers.append(
            LaserSpec(
                id=f"cl{self._custom_counter}",
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                on_steps=42,
                off_steps=46,
                warn_steps=12,
                phase_offset=(self._custom_counter * 17) % 80,
            )
        )
        self._rebuild_geodesic()
        return True

    def add_camera(self, x: float, y: float) -> bool:
        cx = max(WALL_MARGIN + 8, min(self.map.width - WALL_MARGIN - 8, x))
        cy = max(WALL_MARGIN + 8, min(self.map.height - WALL_MARGIN - 8, y))
        # Aim toward museum center
        ang_deg = math.degrees(math.atan2(self.map.height / 2 - cy, self.map.width / 2 - cx))
        self._custom_counter += 1
        spec = CameraSpec(
            id=f"cc{self._custom_counter}",
            x=cx,
            y=cy,
            base_angle_deg=ang_deg,
            sweep_deg=42.0,
            sweep_speed=0.026,
            fov_deg=38.0,
            view_range=175.0,
            phase_offset=random.uniform(0.0, 3.14),
        )
        self.map.cameras.append(spec)
        cr = CameraRuntime(spec=spec)
        cr.update(self.step_count + self.phase_shift)
        self.cameras.append(cr)
        self._rebuild_geodesic()
        return True

    def remove_near(self, x: float, y: float) -> bool:
        # Remove closest obstacle, laser, or camera within 42px
        for i, obs in enumerate(self.map.obstacles):
            if obs.x - 10 <= x <= obs.x + obs.w + 10 and obs.y - 10 <= y <= obs.y + obs.h + 10:
                self.map.obstacles.pop(i)
                self._rebuild_geodesic()
                return True
        for i, ls in enumerate(self.map.lasers):
            d, _, _ = dist_point_to_segment(x, y, ls.x1, ls.y1, ls.x2, ls.y2)
            if d < 24.0:
                self.map.lasers.pop(i)
                self._rebuild_geodesic()
                return True
        for i, cs in enumerate(self.map.cameras):
            if math.hypot(x - cs.x, y - cs.y) < 28.0:
                self.map.cameras.pop(i)
                if i < len(self.cameras):
                    self.cameras.pop(i)
                self._rebuild_geodesic()
                return True
        return False

    def reset_map_edits(self) -> None:
        self.map = self.base_map.clone()
        self._rebuild_geodesic()
        self.reset()

    # ─────────────────────────────────────────────────────────────────────────
    # Perception / Vision Cone Checks
    # ─────────────────────────────────────────────────────────────────────────

    def _point_in_guard_cone(self, px: float, py: float, g: GuardRuntime, pad: float = 0.0) -> bool:
        dx = px - g.x
        dy = py - g.y
        max_r = g.spec.view_range + pad
        dist_sq = dx * dx + dy * dy
        if dist_sq > max_r * max_r:
            return False
        if dist_sq < (AGENT_RADIUS + GUARD_RADIUS - 1.5) ** 2:
            return True
        ang = math.atan2(dy, dx)
        diff = abs((ang - g.facing + math.pi) % (2 * math.pi) - math.pi)
        if diff > g.half_fov + (0.08 if pad > 0 else 0.0):
            return False
        return has_line_of_sight(g.x, g.y, px, py, self.map.obstacles)

    def _point_in_camera_cone(self, px: float, py: float, c: CameraRuntime, pad: float = 0.0) -> bool:
        dx = px - c.spec.x
        dy = py - c.spec.y
        max_r = c.spec.view_range + pad
        if dx * dx + dy * dy > max_r * max_r:
            return False
        ang = math.atan2(dy, dx)
        diff = abs((ang - c.facing + math.pi) % (2 * math.pi) - math.pi)
        if diff > c.half_fov + (0.08 if pad > 0 else 0.0):
            return False
        return has_line_of_sight(c.spec.x, c.spec.y, px, py, self.map.obstacles)

    def _point_in_any_vision_cone(self, px: float, py: float, pad: float = 0.0) -> bool:
        for g in self.guards:
            if self._point_in_guard_cone(px, py, g, pad=pad):
                return True
        for c in self.cameras:
            if self._point_in_camera_cone(px, py, c, pad=pad):
                return True
        return False

    # ─────────────────────────────────────────────────────────────────────────
    # Observation Builder (40-dim Markovian state per agent)
    # ─────────────────────────────────────────────────────────────────────────

    def _fill_threat_slots(
        self,
        obs: np.ndarray,
        cands: List[Tuple[float, float, float, float, float]],
        prox_idx: int,
        slot_bases: Tuple[int, ...],
        max_range: float,
        scale: float,
        out_of_range_v2: float = 0.0,
    ) -> None:
        cands.sort(key=lambda item: item[0])
        for rank, base in enumerate(slot_bases):
            if rank == 1 and not self.second_threats:
                break
            if rank < len(cands) and cands[rank][0] <= max_range:
                d, dx, dy, f2, f3 = cands[rank]
                if rank == 0:
                    obs[prox_idx] = min(1.0, d / scale)
                obs[base] = max(-1.0, min(1.0, dx / scale))
                obs[base + 1] = max(-1.0, min(1.0, dy / scale))
                obs[base + 2] = f2
                obs[base + 3] = f3
            else:
                if rank == 0:
                    obs[prox_idx] = 1.0
                if out_of_range_v2 != 0.0:
                    obs[base + 2] = out_of_range_v2

    def _observe_agent(self, a: ThiefAgent, laser_states: List[Tuple[LaserSpec, bool, bool, float]], record_rays: bool = False) -> np.ndarray:
        obs = np.zeros(STATE_DIM, dtype=np.float32)
        if not a.alive:
            return obs

        field_obj = self.exit_field if a.has_diamond else self.diamond_field
        flow_x, flow_y = field_obj.flow_vector(a.x, a.y)
        geo_dist = field_obj.query(a.x, a.y)

        obs[0] = flow_x
        obs[1] = flow_y
        obs[2] = min(1.5, geo_dist / 900.0)
        obs[3] = 1.0 if a.has_diamond else 0.0
        # Indices 4, 5 will hold normalized proximity to nearest laser and nearest watcher
        # (translation-invariant features so stealth generalizes across maps and live edits!)

        ray_viz: List[Dict[str, Any]] = []
        # 8-Direction LIDAR for walls + dynamic dangers (lasers, guard cones, camera cones)
        for i, (rx, ry) in enumerate(LIDAR_DIRS):
            w_dist = raycast_walls(a.x, a.y, rx, ry, self.map.obstacles, LIDAR_RANGE, self.map.width, self.map.height)
            obs[6 + i] = w_dist / LIDAR_RANGE

            danger = 0.0
            danger_dist = w_dist

            # Check laser intersections along this ray
            for ls, active, warning, _ in laser_states:
                t = ray_segment_distance(a.x, a.y, rx, ry, ls.x1, ls.y1, ls.x2, ls.y2, w_dist)
                if t < w_dist:
                    prox = 1.0 - (t / LIDAR_RANGE) * 0.72
                    if active:
                        val = prox
                    elif warning:
                        val = 0.65 * prox
                    else:
                        val = 0.12 * prox
                    if val > danger:
                        danger = val
                        danger_dist = min(danger_dist, t)

            # Sample 7 distances along the ray so narrow vision cones never slip between gaps
            for sd in (22.0, 46.0, 72.0, 100.0, 130.0, 162.0, 196.0):
                if sd >= w_dist:
                    break
                sx = a.x + rx * sd
                sy = a.y + ry * sd
                if self._point_in_any_vision_cone(sx, sy):
                    val = 1.0 - (sd / LIDAR_RANGE) * 0.72
                    if val > danger:
                        danger = val
                        danger_dist = min(danger_dist, sd)
                    break

            obs[14 + i] = danger
            if record_rays:
                hit_d = danger_dist if danger >= 0.35 else w_dist
                ray_viz.append(
                    {
                        "x2": round(a.x + rx * hit_d, 1),
                        "y2": round(a.y + ry * hit_d, 1),
                        "danger": round(float(danger), 2),
                    }
                )

        if record_rays:
            self.last_focused_rays = ray_viz

        # Nearest and second-nearest laser timing features (indices 4, 22..25, 32..35)
        laser_cands: List[Tuple[float, float, float, float, float]] = []
        in_danger_soon = 0.0

        for ls, active, warning, phase in laser_states:
            d, cx, cy = dist_point_to_segment(a.x, a.y, ls.x1, ls.y1, ls.x2, ls.y2)
            state = 1.0 if active else (0.5 if warning else -0.5)
            laser_cands.append((d, cx - a.x, cy - a.y, state, phase))
            if d < 28.0 and (active or warning):
                in_danger_soon = 1.0

        self._fill_threat_slots(obs, laser_cands, 4, (22, 32), 240.0, 220.0, out_of_range_v2=-0.5)

        # Nearest and second-nearest guard or camera features (indices 5, 26..29, 36..39)
        watcher_sources = (
            [(g.x, g.y, g.facing) for g in self.guards]
            + [(c.spec.x, c.spec.y, c.facing) for c in self.cameras]
        )
        watcher_cands: List[Tuple[float, float, float, float, float]] = []
        for wx, wy, wfacing in watcher_sources:
            dx = wx - a.x
            dy = wy - a.y
            watcher_cands.append((math.hypot(dx, dy), dx, dy, math.cos(wfacing), math.sin(wfacing)))

        self._fill_threat_slots(obs, watcher_cands, 5, (26, 36), 260.0, 250.0)

        if in_danger_soon < 0.5 and self._point_in_any_vision_cone(a.x, a.y, pad=26.0):
            in_danger_soon = 1.0

        obs[30] = in_danger_soon
        obs[31] = max(0.0, 1.0 - (self.step_count / MAX_STEPS))
        return obs

    def focused_agent_index(self) -> int:
        """Pick the most interesting alive agent (prioritizing diamond carrier & closest to goal)."""
        best_idx = 0
        best_score = -1e9
        for i, a in enumerate(self.agents):
            if not a.alive:
                continue
            score = a.total_reward + (200.0 if a.has_diamond else 0.0)
            if score > best_score:
                best_score = score
                best_idx = i
        return best_idx

    def get_observations(self, record_focused_rays: bool = False) -> np.ndarray:
        sim_clock = self.step_count + self.phase_shift
        laser_states = [(ls, *ls.state_at(sim_clock)) for ls in self.map.lasers]
        f_idx = self.focused_agent_index() if record_focused_rays else -1
        arr = np.zeros((self.num_agents, STATE_DIM), dtype=np.float32)
        for i, a in enumerate(self.agents):
            arr[i] = self._observe_agent(a, laser_states, record_rays=(i == f_idx))
        return arr

    # ─────────────────────────────────────────────────────────────────────────
    # Simulation Step
    # ─────────────────────────────────────────────────────────────────────────

    def _move_agent(self, a: ThiefAgent, action: int) -> Tuple[bool, float, float]:
        """Move agent with smooth axis-separated sliding. Returns (bumped_wall, prev_x, prev_y)."""
        prev_x, prev_y = a.x, a.y
        dx, dy = ACTION_DIRS[action]
        if action != 0:
            a.facing = math.atan2(dy, dx)

        nx = a.x + dx * AGENT_SPEED
        ny = a.y + dy * AGENT_SPEED
        bumped = False

        if self._is_valid_pos(nx, a.y):
            a.x = nx
        elif abs(dx) > 0:
            bumped = True

        if self._is_valid_pos(a.x, ny):
            a.y = ny
        elif abs(dy) > 0:
            bumped = True

        return bumped, prev_x, prev_y

    def _step_single_agent(
        self,
        a: ThiefAgent,
        action: int,
        laser_states: List[Tuple[LaserSpec, bool, bool, float]],
        record_events: bool,
    ) -> Tuple[float, bool]:
        """Advance one alive agent by 1 tick. Returns (reward, done)."""
        if not a.alive:
            return 0.0, True

        a.last_action = action
        a.steps_lived += 1
        bumped, prev_x, prev_y = self._move_agent(a, action)

        # Record visual breadcrumb trail
        if self.step_count % 3 == 0:
            a.trail.append([round(a.x, 1), round(a.y, 1)])
            if len(a.trail) > 34:
                a.trail.pop(0)

        reward = -0.025  # small step urgency
        if bumped:
            reward -= 0.08

        # Potential-based geodesic progress reward (symmetric so safe detours aren't over-penalized)
        field_obj = self.exit_field if a.has_diamond else self.diamond_field
        new_geo = field_obj.query(a.x, a.y)
        delta = a.prev_geo_dist - new_geo
        reward += delta * self.progress_weight
        a.prev_geo_dist = new_geo

        # 1. Check Active Laser Elimination (both endpoint proximity & sweep crossing)
        for ls, active, _, _ in laser_states:
            if not active:
                continue
            d, _, _ = dist_point_to_segment(a.x, a.y, ls.x1, ls.y1, ls.x2, ls.y2)
            # Also test segment crossing so fast movement can't tunnel through thin beam
            crossed = False
            if d >= AGENT_RADIUS + 2.5 and (abs(a.x - prev_x) > 0.1 or abs(a.y - prev_y) > 0.1):
                mv_d = math.hypot(a.x - prev_x, a.y - prev_y)
                t = ray_segment_distance(
                    prev_x, prev_y, (a.x - prev_x) / mv_d, (a.y - prev_y) / mv_d,
                    ls.x1, ls.y1, ls.x2, ls.y2, mv_d
                )
                crossed = t < mv_d
            if d < AGENT_RADIUS + 2.5 or crossed:
                a.alive = False
                a.eliminated_by = "laser"
                a.death_pos = (a.x, a.y)
                reward -= self.elim_penalty
                a.total_reward += reward
                if record_events:
                    self.events.append({"type": "elim", "cause": "laser", "x": round(a.x, 1), "y": round(a.y, 1), "agent_id": a.id, "human": a.is_human})
                return reward, True

        # 2. Check Guard Vision Cones
        for g in self.guards:
            if self._point_in_guard_cone(a.x, a.y, g):
                g.alert_flash = 16
                a.alive = False
                a.eliminated_by = "guard"
                a.death_pos = (a.x, a.y)
                reward -= self.elim_penalty
                a.total_reward += reward
                if record_events:
                    self.events.append({"type": "elim", "cause": "guard", "x": round(a.x, 1), "y": round(a.y, 1), "agent_id": a.id, "human": a.is_human})
                return reward, True

        # 3. Check Security Camera Vision Cones
        for c in self.cameras:
            if self._point_in_camera_cone(a.x, a.y, c):
                c.alert_flash = 16
                a.alive = False
                a.eliminated_by = "camera"
                a.death_pos = (a.x, a.y)
                reward -= self.elim_penalty
                a.total_reward += reward
                if record_events:
                    self.events.append({"type": "elim", "cause": "camera", "x": round(a.x, 1), "y": round(a.y, 1), "agent_id": a.id, "human": a.is_human})
                return reward, True

        # 3b. Gentle stealth buffer warning before instant elimination
        # (do not penalize stepping onto the extraction pad right at the finish)
        ed_now = (
            math.hypot(a.x - self.map.exit_pos[0], a.y - self.map.exit_pos[1])
            if a.has_diamond
            else 9999.0
        )
        if not (a.has_diamond and ed_now < AGENT_RADIUS + EXIT_RADIUS + 20.0):
            near_laser = any(
                (active or warning) and dist_point_to_segment(a.x, a.y, ls.x1, ls.y1, ls.x2, ls.y2)[0] < 24.0
                for ls, active, warning, _ in laser_states
            )
            near_cone = self._point_in_any_vision_cone(a.x, a.y, pad=22.0)
            if near_laser or near_cone:
                reward -= 0.02 if action == 0 else 0.08

        # 4. Check Diamond Pickup
        if not a.has_diamond:
            dd = math.hypot(a.x - self.map.diamond[0], a.y - self.map.diamond[1])
            if dd < AGENT_RADIUS + DIAMOND_RADIUS:
                a.has_diamond = True
                a.prev_geo_dist = self.exit_field.query(a.x, a.y)
                reward += 28.0
                if record_events:
                    self.events.append({"type": "diamond", "x": round(a.x, 1), "y": round(a.y, 1), "agent_id": a.id, "human": a.is_human})

        # 5. Check Extraction Gate (only after stealing diamond; check both endpoint & step segment)
        if a.has_diamond:
            ex, ey = self.map.exit_pos
            ed_seg, _, _ = dist_point_to_segment(ex, ey, prev_x, prev_y, a.x, a.y)
            if ed_seg < AGENT_RADIUS + EXIT_RADIUS:
                a.extracted = True
                a.alive = False
                reward += 55.0
                a.total_reward += reward
                if record_events:
                    self.events.append({"type": "escape", "x": round(a.x, 1), "y": round(a.y, 1), "agent_id": a.id, "human": a.is_human})
                return reward, True

        a.total_reward += reward
        return reward, False

    def step(
        self,
        actions: List[int],
        explores: Optional[List[bool]] = None,
        record_events: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, Dict[str, Any]]:
        """Step all guards, cameras, lasers, and parallel thief agents by one tick."""
        self.events = []
        self.step_count += 1

        # Advance security systems
        sim_clock = self.step_count + self.phase_shift
        for g in self.guards:
            g.step()
        for c in self.cameras:
            c.update(sim_clock)

        laser_states = [(ls, *ls.state_at(sim_clock)) for ls in self.map.lasers]

        rewards = np.zeros(self.num_agents, dtype=np.float32)
        dones = np.zeros(self.num_agents, dtype=np.bool_)

        for i, a in enumerate(self.agents):
            if not a.alive:
                dones[i] = True
                continue
            if explores is not None:
                a.last_explore = bool(explores[i])
            r, d = self._step_single_agent(a, int(actions[i]), laser_states, record_events)
            rewards[i] = r
            dones[i] = d

        # Optional human player in the same museum
        if self.human_enabled and self.human_agent is not None and self.human_agent.alive:
            self._step_single_agent(self.human_agent, self.human_action, laser_states, record_events)

        # Check wave completion
        any_ai_alive = any(a.alive for a in self.agents)
        human_still_playing = (
            self.human_enabled and self.human_agent is not None and self.human_agent.alive
        )
        time_up = self.step_count >= MAX_STEPS
        episode_done = time_up or (not any_ai_alive and not human_still_playing)

        if time_up:
            for i, a in enumerate(self.agents):
                if a.alive:
                    dones[i] = True

        next_obs = self.get_observations(record_focused_rays=record_events)

        info: Dict[str, Any] = {}
        if episode_done:
            self.episode += 1
            mean_r = float(np.mean([a.total_reward for a in self.agents]))
            best_r = float(np.max([a.total_reward for a in self.agents]))
            diamonds = sum(1 for a in self.agents if a.has_diamond)
            escapes = sum(1 for a in self.agents if a.extracted)
            elims = sum(1 for a in self.agents if a.eliminated_by is not None)
            info = {
                "episode": self.episode,
                "mean_reward": round(mean_r, 2),
                "best_reward": round(best_r, 2),
                "diamond_rate": round(100.0 * diamonds / self.num_agents, 1),
                "escape_rate": round(100.0 * escapes / self.num_agents, 1),
                "diamonds": diamonds,
                "escapes": escapes,
                "eliminations": elims,
                "steps": self.step_count,
            }

        return next_obs, rewards, dones, episode_done, info

    # ─────────────────────────────────────────────────────────────────────────
    # Full Render Snapshot for Frontend Canvas
    # ─────────────────────────────────────────────────────────────────────────

    def get_render_state(self) -> Dict[str, Any]:
        """Serialize complete visual state including raycasted vision cone polygons."""
        guards_out = []
        for g in self.guards:
            poly = build_vision_polygon(
                g.x, g.y, g.facing, math.radians(g.spec.fov_deg), g.spec.view_range, self.map.obstacles, num_rays=18
            )
            guards_out.append(
                {
                    "id": g.spec.id,
                    "x": round(g.x, 1),
                    "y": round(g.y, 1),
                    "facing": round(g.facing, 3),
                    "alert": g.alert_flash > 0,
                    "waypoints": g.spec.waypoints,
                    "cone": poly,
                }
            )

        cameras_out = []
        for c in self.cameras:
            poly = build_vision_polygon(
                c.spec.x,
                c.spec.y,
                c.facing,
                math.radians(c.spec.fov_deg),
                c.spec.view_range,
                self.map.obstacles,
                num_rays=16,
            )
            cameras_out.append(
                {
                    "id": c.spec.id,
                    "x": round(c.spec.x, 1),
                    "y": round(c.spec.y, 1),
                    "facing": round(c.facing, 3),
                    "alert": c.alert_flash > 0,
                    "cone": poly,
                }
            )

        f_idx = self.focused_agent_index()
        agents_out = []
        for i, a in enumerate(self.agents):
            agents_out.append(
                {
                    "id": a.id,
                    "x": round(a.x, 1),
                    "y": round(a.y, 1),
                    "facing": round(a.facing, 3),
                    "alive": a.alive,
                    "extracted": a.extracted,
                    "has_diamond": a.has_diamond,
                    "eliminated_by": a.eliminated_by,
                    "action": a.last_action,
                    "explore": a.last_explore,
                    "reward": round(a.total_reward, 1),
                    "focused": i == f_idx and a.alive,
                    "trail": a.trail,
                }
            )

        human_out = None
        if self.human_enabled and self.human_agent is not None:
            h = self.human_agent
            human_out = {
                "id": h.id,
                "x": round(h.x, 1),
                "y": round(h.y, 1),
                "facing": round(h.facing, 3),
                "alive": h.alive,
                "extracted": h.extracted,
                "has_diamond": h.has_diamond,
                "eliminated_by": h.eliminated_by,
                "reward": round(h.total_reward, 1),
                "trail": h.trail,
            }

        alive_count = sum(1 for a in self.agents if a.alive)
        extracted_count = sum(1 for a in self.agents if a.extracted)
        diamond_carriers = sum(1 for a in self.agents if a.has_diamond and (a.alive or a.extracted))

        return {
            "width": self.map.width,
            "height": self.map.height,
            "level_id": self.level_id,
            "seed": self.map.seed,
            "level_name": self.map.name,
            "level_subtitle": self.map.subtitle,
            "level_difficulty": self.map.difficulty,
            "step": self.step_count,
            "max_steps": MAX_STEPS,
            "episode": self.episode,
            "spawn": list(self.map.spawn),
            "diamond": list(self.map.diamond),
            "exit": list(self.map.exit_pos),
            "obstacles": [o.to_dict() for o in self.map.obstacles],
            "lasers": [l.to_dict(self.step_count + self.phase_shift) for l in self.map.lasers],
            "guards": guards_out,
            "cameras": cameras_out,
            "agents": agents_out,
            "human": human_out,
            "focused_rays": self.last_focused_rays,
            "alive_count": alive_count,
            "num_agents": self.num_agents,
            "extracted_count": extracted_count,
            "diamond_carriers": diamond_carriers,
            "events": self.events,
        }
