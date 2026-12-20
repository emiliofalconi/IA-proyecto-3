"""
Starlette + Uvicorn WebSocket server bridging the PyTorch Double Dueling DQN
Stealth Museum simulation with the interactive HTML5 Canvas frontend.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Deque, Dict, List, Optional, Set

import numpy as np
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from .dqn import DoubleDuelingDQNAgent
from .env import MAX_STEPS, MuseumHeistEnv
from .practice import MapPractice

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class SimulationController:
    """Owns the live MuseumHeistEnv + PyTorch DoubleDuelingDQNAgent + WebSocket clients."""

    def __init__(self) -> None:
        self.env = MuseumHeistEnv(level_id=1, num_agents=12)
        self.agent = DoubleDuelingDQNAgent()
        self.practice = MapPractice()
        self.obs: np.ndarray = self.env.get_observations(record_focused_rays=True)

        self.paused: bool = False
        self.speed: str = "1x"  # "1x" | "3x" | "10x" | "max"
        self.varied_maps: bool = False
        self._map_rng: random.Random = random.Random()
        self.history: List[Dict[str, Any]] = []
        self.clients: Set[WebSocket] = set()

        self._step_train_acc: int = 0
        self._pending_updates: int = 0
        self._burst_running: bool = False
        self._burst_target: int = 0
        self._burst_done: int = 0
        self._burst_was_eval: bool = False
        self._last_slice_steps: int = 0
        self._steps_per_sec: float = 0.0
        self._lock = asyncio.Lock()

        # Stats summary counters
        self.total_diamonds: int = 0
        self.total_escapes: int = 0
        self.total_eliminations: int = 0
        self.best_escape_rate: float = 0.0
        self._escape_window: Deque[float] = deque(maxlen=10)
        self.best_window: Optional[float] = None
        self._sync_map()

    def _reset_best_window(self) -> None:
        self._escape_window.clear()
        self.best_window = None

    def _sync_map(self, refresh_exploration: bool = True) -> None:
        """Tell the agent which map it trains on, so it files experiences per map."""
        key = "varied" if self.varied_maps else (self.env.level_id, self.env.seed)
        self.agent.on_map_changed(key, refresh_exploration)

    def _build_save_extra(self) -> Dict[str, Any]:
        return {
            "level_id": self.env.level_id,
            "seed": self.env.seed,
            "episode": self.env.episode,
            "history": self.history[-200:],
            "totals": {
                "diamonds": self.total_diamonds,
                "escapes": self.total_escapes,
                "eliminations": self.total_eliminations,
                "best_escape_rate": self.best_escape_rate,
            },
        }

    def list_models(self) -> List[Dict[str, Any]]:
        items = []
        for p in sorted(MODELS_DIR.glob("*.pt")):
            stat = p.stat()
            items.append(
                {
                    "name": p.name,
                    "size_kb": round(stat.st_size / 1024.0, 1),
                    "mtime": int(stat.st_mtime),
                }
            )
        return items

    def _run_one_sim_step(self, record_events: bool = True) -> Dict[str, Any] | None:
        """Advance environment + DQN by 1 step. Returns episode summary dict if wave finished."""
        alive_before = np.array([a.alive for a in self.env.agents], dtype=np.bool_)
        actions, explores = self.agent.select_actions(self.obs, alive_before)
        next_obs, rewards, dones, ep_done, info = self.env.step(
            actions, explores=explores, record_events=record_events
        )

        if not self.agent.eval_mode:
            self.agent.store_transitions(self.obs, actions, rewards, next_obs, dones, alive_before)
            self.practice.step(self.agent)
            self._step_train_acc += 1
            if self._step_train_acc >= 3:
                self._step_train_acc = 0
                self.agent.train_step(updates=1)
            if self._pending_updates > 0:
                self._pending_updates -= 1
                self.agent.train_step(updates=1)

        self.obs = next_obs

        if ep_done:
            if not self.agent.eval_mode:
                self.agent.decay_epsilon()
                # Spread consolidation updates across subsequent steps to avoid frame spikes
                self._pending_updates += 6

            self.total_diamonds += int(info.get("diamonds", 0))
            self.total_escapes += int(info.get("escapes", 0))
            self.total_eliminations += int(info.get("eliminations", 0))
            self.best_escape_rate = max(self.best_escape_rate, float(info.get("escape_rate", 0.0)))

            record = {
                **info,
                "epsilon": round(float(self.agent.epsilon), 4),
                "loss": round(float(self.agent.smooth_loss), 4),
            }
            self.history.append(record)
            if len(self.history) > 350:
                self.history.pop(0)

            if not self.agent.eval_mode:
                self._escape_window.append(float(info.get("escape_rate", 0.0)))
                if len(self._escape_window) == self._escape_window.maxlen:
                    win_mean = sum(self._escape_window) / len(self._escape_window)
                    if win_mean > 0.0 and (self.best_window is None or win_mean > self.best_window):
                        self.best_window = win_mean
                        self.agent.save(
                            str(MODELS_DIR / "mejor_sesion.pt"),
                            extra=self._build_save_extra(),
                        )

            step_events = list(self.env.events)
            if self.varied_maps:
                self.env.load_random_map(self._map_rng)
                self.obs = self.env.get_observations()
            else:
                self.obs = self.env.reset()
            self.env.events = step_events
            return record

        return None

    def build_frame_payload(
        self,
        new_episodes: List[Dict[str, Any]] | None = None,
        include_full_history: bool = False,
        toast: str | None = None,
        events: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        f_idx = self.env.focused_agent_index()
        telemetry = self.agent.inspect_state(self.obs[f_idx]) if len(self.obs) > f_idx else None
        render_state = self.env.get_render_state()
        # env.events still holds the last step's events; only the frame that produced them may send them
        render_state["events"] = events or []

        payload: Dict[str, Any] = {
            "type": "state",
            "render": render_state,
            "agent": self.agent.get_stats(),
            "telemetry": telemetry,
            "control": {
                "paused": self.paused,
                "speed": self.speed,
                "varied_maps": self.varied_maps,
                "human_enabled": self.env.human_enabled,
                "burst_running": self._burst_running,
                "burst_done": self._burst_done,
                "burst_target": self._burst_target,
                "steps_per_sec": 0 if (self.paused and not self._burst_running) else round(self._steps_per_sec),
            },
            "totals": {
                "diamonds": self.total_diamonds,
                "escapes": self.total_escapes,
                "eliminations": self.total_eliminations,
                "best_escape_rate": round(self.best_escape_rate, 1),
                "best_window": round(self.best_window, 1) if self.best_window is not None else None,
            },
            "models": self.list_models(),
        }
        if new_episodes:
            payload["new_episodes"] = new_episodes
        if include_full_history:
            payload["history"] = self.history
        if toast:
            payload["toast"] = toast
        return payload

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        if not self.clients:
            return
        msg = json.dumps(payload, separators=(",", ":"))
        dead: List[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def handle_command(self, ws: WebSocket, data: Dict[str, Any]) -> None:
        cmd = data.get("cmd")
        toast: str | None = None
        include_history = False

        async with self._lock:
            if cmd == "pause":
                self.paused = bool(data.get("value", not self.paused))
            elif cmd == "speed":
                val = str(data.get("value", "1x"))
                if val in ("1x", "3x", "10x", "max"):
                    self.speed = val
            elif cmd == "set_level":
                lvl = int(data.get("level", 1))
                self.varied_maps = False
                self._reset_best_window()
                self.agent.clear_pending()
                self.env.load_level(lvl)
                self._sync_map()
                self.obs = self.env.get_observations(record_focused_rays=True)
                toast = f"Nivel {lvl} cargado: {self.env.map.name}"
            elif cmd == "generate_world":
                raw_seed = data.get("seed")
                try:
                    seed_val = int(raw_seed)
                except (TypeError, ValueError):
                    toast = "Semilla inválida: ingresa un número entero"
                else:
                    self.varied_maps = False
                    self._reset_best_window()
                    self.agent.clear_pending()
                    self.env.load_procedural(seed_val)
                    self._sync_map()
                    self.obs = self.env.get_observations(record_focused_rays=True)
                    toast = f"Mapa procedural generado (Semilla: {seed_val})"
            elif cmd == "varied_maps":
                self.varied_maps = bool(data.get("value", not self.varied_maps))
                self._reset_best_window()
                self._sync_map(refresh_exploration=False)
                toast = (
                    "Modo Mapas variados activado (mapa aleatorio en cada ronda)"
                    if self.varied_maps
                    else "Modo Mapas variados desactivado"
                )
            elif cmd == "set_squad":
                n = int(data.get("count", 12))
                self.agent.clear_pending()
                self.env.set_num_agents(n)
                self.obs = self.env.get_observations(record_focused_rays=True)
                toast = f"Escuadrón ajustado a {self.env.num_agents} agentes"
            elif cmd == "set_max_steps":
                self.env.set_max_steps(data.get("value", MAX_STEPS))
                toast = f"Rondas de {self.env.max_steps} pasos como máximo"
            elif cmd == "eval_mode":
                self.agent.clear_pending()
                self.agent.eval_mode = bool(data.get("value", False))
                toast = (
                    "Modo Demostración (ε = 0, sin explorar)"
                    if self.agent.eval_mode
                    else "Modo Entrenamiento DQN reactivado"
                )
            elif cmd == "human_mode":
                enabled = bool(data.get("value", False))
                self.env.set_human_mode(enabled)
                if enabled and self.speed != "1x":
                    self.speed = "1x"
                toast = (
                    "Modo Humano vs IA activo — Usa WASD o Flechas"
                    if enabled
                    else "Modo Humano desactivado"
                )
            elif cmd == "human_input":
                self.env.human_action = max(0, min(8, int(data.get("action", 0))))
                return
            elif cmd == "reset_wave":
                self.agent.clear_pending()
                self.obs = self.env.reset()
            elif cmd == "reset_brain":
                self.agent.reset_brain()
                self.practice.reset()
                self._pending_updates = 0
                self.env.episode = 0
                self.history = []
                self.total_diamonds = 0
                self.total_escapes = 0
                self.total_eliminations = 0
                self.best_escape_rate = 0.0
                self._reset_best_window()
                self.obs = self.env.reset()
                include_history = True
                toast = "Red neuronal reiniciada desde cero"
            elif cmd == "editor_add_pillar":
                ok = self.env.add_pillar(float(data["x"]), float(data["y"]))
                if ok:
                    self._reset_best_window()
                toast = "Pilar táctico añadido (geodésico recalculado)" if ok else "No se puede bloquear entrada, diamante o salida"
            elif cmd == "editor_add_laser":
                ok = self.env.add_laser(
                    float(data["x1"]), float(data["y1"]), float(data["x2"]), float(data["y2"])
                )
                if ok:
                    self._reset_best_window()
                toast = "Barrera láser añadida en vivo" if ok else "Arrastra más lejos para trazar un láser"
            elif cmd == "editor_add_camera":
                self.env.add_camera(float(data["x"]), float(data["y"]))
                self._reset_best_window()
                toast = "Cámara de vigilancia instalada"
            elif cmd == "editor_remove":
                ok = self.env.remove_near(float(data["x"]), float(data["y"]))
                if ok:
                    self._reset_best_window()
                toast = "Elemento eliminado del plano" if ok else "Haz clic cerca de un pilar, láser o cámara"
            elif cmd == "editor_reset_map":
                self.agent.clear_pending()
                self._reset_best_window()
                self.env.reset_map_edits()
                self.obs = self.env.get_observations(record_focused_rays=True)
                toast = "Plano del museo restaurado"
            elif cmd == "save_model":
                raw_name = str(data.get("name", f"heist_lvl{self.env.level_id}_ep{self.env.episode}")).strip()
                safe = "".join(ch for ch in raw_name if ch.isalnum() or ch in ("-", "_")) or "heist_model"
                filename = safe if safe.endswith(".pt") else f"{safe}.pt"
                path = MODELS_DIR / filename
                self.agent.save(str(path), extra=self._build_save_extra())
                toast = f"Modelo guardado: {filename}"
            elif cmd == "load_model":
                filename = Path(str(data.get("name", ""))).name
                path = MODELS_DIR / filename
                if path.exists():
                    try:
                        extra = self.agent.load(str(path))
                    except (ValueError, RuntimeError, KeyError) as exc:
                        detail = str(exc) if isinstance(exc, ValueError) else "arquitectura o formato incompatible"
                        toast = f"No se pudo cargar {filename}: {detail}"
                    else:
                        self.practice.reset()
                        self.varied_maps = False
                        self._reset_best_window()
                        lvl = int(extra.get("level_id", self.env.level_id))
                        saved_seed = extra.get("seed")
                        if lvl == 0 and saved_seed is not None:
                            self.env.load_procedural(int(saved_seed))
                            lvl_label = f"Semilla #{int(saved_seed)}"
                        else:
                            if lvl != self.env.level_id:
                                self.env.load_level(lvl)
                            lvl_label = f"Nivel {lvl}"
                        self._sync_map(refresh_exploration=False)
                        self.env.episode = int(extra.get("episode", self.agent.episodes_trained))
                        if "history" in extra and isinstance(extra["history"], list):
                            self.history = list(extra["history"])
                        totals = extra.get("totals", {})
                        self.total_diamonds = int(totals.get("diamonds", self.total_diamonds))
                        self.total_escapes = int(totals.get("escapes", self.total_escapes))
                        self.total_eliminations = int(totals.get("eliminations", self.total_eliminations))
                        self.best_escape_rate = float(totals.get("best_escape_rate", self.best_escape_rate))
                        self.obs = self.env.reset()
                        include_history = True
                        toast = f"Modelo cargado: {filename} ({lvl_label})"
                else:
                    toast = f"No se encontró el archivo {filename}"
            elif cmd == "train_burst":
                if not self._burst_running:
                    episodes = max(5, min(200, int(data.get("episodes", 40))))
                    self.agent.clear_pending()
                    self._burst_running = True
                    self._burst_target = episodes
                    self._burst_done = 0
                    self._burst_was_eval = self.agent.eval_mode
                    self.agent.eval_mode = False
                    toast = f"Entrenamiento turbo iniciado (+{episodes} episodios)..."
            else:
                return

        payload = self.build_frame_payload(include_full_history=include_history, toast=toast)
        await self.broadcast(payload)

    def _run_slice(self) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Advance simulation within a per-frame time and step budget."""
        fast = self._burst_running or self.speed == "max"
        step_limit = None if fast else {"1x": 1, "3x": 3, "10x": 10}.get(self.speed, 1)
        budget = 0.042 if fast else 0.025
        t_start = time.perf_counter()

        new_episodes: List[Dict[str, Any]] = []
        events: List[Dict[str, Any]] = []
        steps = 0
        burst_completed = False

        while True:
            ep_rec = self._run_one_sim_step(record_events=not fast)
            steps += 1
            if not fast and self.env.events:
                events.extend(self.env.events)

            if ep_rec is not None:
                new_episodes.append(ep_rec)
                if self._burst_running:
                    self._burst_done += 1
                    if self._burst_done >= self._burst_target:
                        burst_completed = True
                        break

            if step_limit is not None and steps >= step_limit:
                break
            if time.perf_counter() - t_start >= budget:
                break

        self._last_slice_steps = steps

        if burst_completed:
            self._burst_running = False
            self.agent.eval_mode = self._burst_was_eval
            self.env.reset()
            self.obs = self.env.get_observations(record_focused_rays=True)
        elif fast:
            self.obs = self.env.get_observations(record_focused_rays=True)

        return new_episodes, events

    async def simulation_loop(self) -> None:
        """Continuous real-time simulation loop streaming frames to connected browsers."""
        next_frame = time.perf_counter()
        last_tick = next_frame
        while True:
            now = time.perf_counter()
            dt_real = max(1e-4, now - last_tick)
            last_tick = now

            fast = self._burst_running or self.speed == "max"
            dt = 1.0 / 20.0 if fast else 1.0 / 30.0

            if self._burst_running or (self.clients and not self.paused):
                was_burst = self._burst_running
                async with self._lock:
                    new_eps, events = self._run_slice()
                    inst_sps = self._last_slice_steps / dt_real
                    if self._steps_per_sec == 0.0:
                        self._steps_per_sec = inst_sps
                    else:
                        self._steps_per_sec = 0.8 * self._steps_per_sec + 0.2 * inst_sps
                    toast = (
                        f"Entrenamiento turbo completado (+{self._burst_done} episodios)"
                        if (was_burst and not self._burst_running)
                        else None
                    )
                    payload = self.build_frame_payload(
                        new_episodes=new_eps if new_eps else None,
                        toast=toast,
                        events=events,
                    )

                await self.broadcast(payload)
            else:
                self._steps_per_sec = 0.0

            next_frame += dt
            after = time.perf_counter()
            if after - next_frame > dt:
                next_frame = after
            remaining = next_frame - after
            if remaining > 0:
                # asyncio.sleep on Windows has 15.6 ms granularity; time.sleep is high-resolution since Python 3.11
                await asyncio.to_thread(time.sleep, remaining)
            else:
                await asyncio.sleep(0)


controller = SimulationController()


async def homepage(request: Any) -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))


async def health(request: Any) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "episode": controller.env.episode,
            "level": controller.env.level_id,
            "seed": controller.env.seed,
            "agent": controller.agent.get_stats(),
            "models": controller.list_models(),
        }
    )


async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    controller.clients.add(ws)
    try:
        # Send immediate initial state + complete reward history
        async with controller._lock:
            init_payload = controller.build_frame_payload(include_full_history=True)
        await ws.send_text(json.dumps(init_payload, separators=(",", ":")))

        while True:
            raw = await ws.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            await controller.handle_command(ws, data)
    except WebSocketDisconnect:
        pass
    finally:
        controller.clients.discard(ws)


@asynccontextmanager
async def lifespan(app: Starlette) -> AsyncIterator[None]:
    task = asyncio.create_task(controller.simulation_loop())
    try:
        yield
    finally:
        task.cancel()


routes = [
    Route("/", homepage),
    Route("/api/health", health),
    WebSocketRoute("/ws", websocket_endpoint),
    Mount("/static", app=StaticFiles(directory=str(FRONTEND_DIR)), name="static"),
]

app = Starlette(routes=routes, lifespan=lifespan)
