"""
Starlette + Uvicorn WebSocket server bridging the PyTorch Double Dueling DQN
Stealth Museum simulation with the interactive HTML5 Canvas frontend.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Set

import numpy as np
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from .dqn import DoubleDuelingDQNAgent
from .env import MuseumHeistEnv

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class SimulationController:
    """Owns the live MuseumHeistEnv + PyTorch DoubleDuelingDQNAgent + WebSocket clients."""

    def __init__(self) -> None:
        self.env = MuseumHeistEnv(level_id=1, num_agents=12)
        self.agent = DoubleDuelingDQNAgent()
        self.obs: np.ndarray = self.env.get_observations(record_focused_rays=True)

        self.paused: bool = False
        self.speed: str = "1x"  # "1x" | "3x" | "10x" | "max"
        self.history: List[Dict[str, Any]] = []
        self.clients: Set[WebSocket] = set()

        self._step_train_acc: int = 0
        self._burst_running: bool = False
        self._burst_target: int = 0
        self._burst_done: int = 0
        self._lock = asyncio.Lock()

        # Stats summary counters
        self.total_diamonds: int = 0
        self.total_escapes: int = 0
        self.total_eliminations: int = 0
        self.best_escape_rate: float = 0.0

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
            self._step_train_acc += 1
            if self._step_train_acc >= 3:
                self._step_train_acc = 0
                self.agent.train_step(updates=1)

        self.obs = next_obs

        if ep_done:
            if not self.agent.eval_mode:
                self.agent.decay_epsilon()
                # Extra consolidation updates between waves
                self.agent.train_step(updates=6)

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

            self.obs = self.env.reset()
            return record

        return None

    def build_frame_payload(
        self,
        new_episodes: List[Dict[str, Any]] | None = None,
        include_full_history: bool = False,
        toast: str | None = None,
    ) -> Dict[str, Any]:
        f_idx = self.env.focused_agent_index()
        telemetry = self.agent.inspect_state(self.obs[f_idx]) if len(self.obs) > f_idx else None

        payload: Dict[str, Any] = {
            "type": "state",
            "render": self.env.get_render_state(),
            "agent": self.agent.get_stats(),
            "telemetry": telemetry,
            "control": {
                "paused": self.paused,
                "speed": self.speed,
                "human_enabled": self.env.human_enabled,
                "burst_running": self._burst_running,
                "burst_done": self._burst_done,
                "burst_target": self._burst_target,
            },
            "totals": {
                "diamonds": self.total_diamonds,
                "escapes": self.total_escapes,
                "eliminations": self.total_eliminations,
                "best_escape_rate": round(self.best_escape_rate, 1),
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
                changed = (self.env.level_id != lvl) or (self.env.seed is not None)
                self.env.load_level(lvl)
                if changed and not self.agent.eval_mode:
                    self.agent.on_map_changed()
                self.obs = self.env.get_observations(record_focused_rays=True)
                toast = f"Nivel {lvl} cargado: {self.env.map.name}"
            elif cmd == "generate_world":
                raw_seed = data.get("seed")
                try:
                    seed_val = int(raw_seed)
                except (TypeError, ValueError):
                    toast = "Semilla inválida: ingresa un número entero"
                else:
                    changed = (self.env.level_id != 0) or (self.env.seed != seed_val)
                    self.env.load_procedural(seed_val)
                    if changed and not self.agent.eval_mode:
                        self.agent.on_map_changed()
                    self.obs = self.env.get_observations(record_focused_rays=True)
                    toast = f"Mapa procedural generado (Semilla: {seed_val})"
            elif cmd == "set_squad":
                n = int(data.get("count", 12))
                self.env.set_num_agents(n)
                self.obs = self.env.get_observations(record_focused_rays=True)
                toast = f"Escuadrón ajustado a {self.env.num_agents} agentes"
            elif cmd == "eval_mode":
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
                self.obs = self.env.reset()
            elif cmd == "reset_brain":
                self.agent.reset_brain()
                self.env.episode = 0
                self.history = []
                self.total_diamonds = 0
                self.total_escapes = 0
                self.total_eliminations = 0
                self.best_escape_rate = 0.0
                self.obs = self.env.reset()
                include_history = True
                toast = "Red neuronal reiniciada desde cero"
            elif cmd == "editor_add_pillar":
                ok = self.env.add_pillar(float(data["x"]), float(data["y"]))
                toast = "Pilar táctico añadido (geodésico recalculado)" if ok else "No se puede bloquear entrada, diamante o salida"
            elif cmd == "editor_add_laser":
                ok = self.env.add_laser(
                    float(data["x1"]), float(data["y1"]), float(data["x2"]), float(data["y2"])
                )
                toast = "Barrera láser añadida en vivo" if ok else "Arrastra más lejos para trazar un láser"
            elif cmd == "editor_add_camera":
                self.env.add_camera(float(data["x"]), float(data["y"]))
                toast = "Cámara de vigilancia instalada"
            elif cmd == "editor_remove":
                ok = self.env.remove_near(float(data["x"]), float(data["y"]))
                toast = "Elemento eliminado del plano" if ok else "Haz clic cerca de un pilar, láser o cámara"
            elif cmd == "editor_reset_map":
                self.env.reset_map_edits()
                self.obs = self.env.get_observations(record_focused_rays=True)
                toast = "Plano del museo restaurado"
            elif cmd == "save_model":
                raw_name = str(data.get("name", f"heist_lvl{self.env.level_id}_ep{self.env.episode}")).strip()
                safe = "".join(ch for ch in raw_name if ch.isalnum() or ch in ("-", "_")) or "heist_model"
                filename = safe if safe.endswith(".pt") else f"{safe}.pt"
                path = MODELS_DIR / filename
                self.agent.save(
                    str(path),
                    extra={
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
                    },
                )
                toast = f"Modelo guardado: {filename}"
            elif cmd == "load_model":
                filename = Path(str(data.get("name", ""))).name
                path = MODELS_DIR / filename
                if path.exists():
                    extra = self.agent.load(str(path))
                    lvl = int(extra.get("level_id", self.env.level_id))
                    saved_seed = extra.get("seed")
                    if lvl == 0 and saved_seed is not None:
                        self.env.load_procedural(int(saved_seed))
                        lvl_label = f"Semilla #{int(saved_seed)}"
                    else:
                        if lvl != self.env.level_id:
                            self.env.load_level(lvl)
                        lvl_label = f"Nivel {lvl}"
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
                    asyncio.create_task(self._run_burst_training(episodes))
                    toast = f"Entrenamiento turbo iniciado (+{episodes} episodios)..."
            else:
                return

        payload = self.build_frame_payload(include_full_history=include_history, toast=toast)
        await self.broadcast(payload)

    async def _run_burst_training(self, episodes: int) -> None:
        self._burst_running = True
        self._burst_target = episodes
        self._burst_done = 0
        was_eval = self.agent.eval_mode
        self.agent.eval_mode = False

        try:
            batch_eps: List[Dict[str, Any]] = []
            last_push = time.perf_counter()

            while self._burst_done < episodes:
                async with self._lock:
                    # Run up to 60 steps per slice so websocket stays alive
                    for _ in range(60):
                        ep_rec = self._run_one_sim_step(record_events=False)
                        if ep_rec is not None:
                            self._burst_done += 1
                            batch_eps.append(ep_rec)
                            if self._burst_done >= episodes:
                                break

                now = time.perf_counter()
                if batch_eps and (now - last_push > 0.16 or self._burst_done >= episodes):
                    # Refresh focused rays for visual preview
                    self.obs = self.env.get_observations(record_focused_rays=True)
                    payload = self.build_frame_payload(new_episodes=batch_eps)
                    batch_eps = []
                    last_push = now
                    await self.broadcast(payload)

                await asyncio.sleep(0.002)
        finally:
            self._burst_running = False
            self.agent.eval_mode = was_eval
            self.obs = self.env.reset()
            self.obs = self.env.get_observations(record_focused_rays=True)
            await self.broadcast(
                self.build_frame_payload(
                    toast=f"Entrenamiento turbo completado (+{self._burst_done} episodios)"
                )
            )

    async def simulation_loop(self) -> None:
        """Continuous real-time simulation loop streaming frames to connected browsers."""
        while True:
            t0 = time.perf_counter()
            if self.clients and not self.paused and not self._burst_running:
                steps_per_frame = {"1x": 1, "3x": 3, "10x": 10, "max": 32}.get(self.speed, 1)
                new_eps: List[Dict[str, Any]] = []

                async with self._lock:
                    for s_i in range(steps_per_frame):
                        is_last = s_i == steps_per_frame - 1
                        ep_rec = self._run_one_sim_step(record_events=(steps_per_frame <= 3 or is_last))
                        if ep_rec is not None:
                            new_eps.append(ep_rec)
                    if steps_per_frame > 3:
                        self.obs = self.env.get_observations(record_focused_rays=True)
                    payload = self.build_frame_payload(new_episodes=new_eps if new_eps else None)

                await self.broadcast(payload)

            elapsed = time.perf_counter() - t0
            target_dt = 1.0 / 30.0 if self.speed != "max" else 1.0 / 20.0
            await asyncio.sleep(max(0.004, target_dt - elapsed))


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
