# ◆ HEIST RL — Escape del Museo Láser

Proyecto de **Aprendizaje por Refuerzo Profundo (Deep Reinforcement Learning)** implementado con **PyTorch (Double Dueling DQN)** en el backend y una interfaz táctica interactiva en **HTML5 Canvas + WebSockets**.

Un escuadrón paralelo de agentes autónomos intenta infiltrarse en un museo de alta seguridad, **robar el diamante** y llegar a la **zona de extracción** evitando **barreras láser temporizadas**, **guardias en patrulla** y **cámaras rotativas** con conos de visión ocluidos por pilares. **Cada detección o choque con un láser elimina al agente en esa ronda.**

---

## Cómo ejecutarlo

### Opción 1: Doble clic (Windows)
Ejecuta **`iniciar.bat`** en esta carpeta. Abrirá el servidor Python y lanzará el navegador automáticamente en `http://127.0.0.1:8000`.

### Opción 2: Desde terminal
```powershell
python3 run.py
```
Opcionalmente puedes elegir otro puerto:
```powershell
python3 run.py --port 8080
```

### Entrenamiento rápido por consola (opcional)
```powershell
python3 -m backend.train_benchmark --level 1 --episodes 120
```

---

## Arquitectura del Proyecto

```text
├── run.py                      # Lanzador principal (Uvicorn + apertura de navegador)
├── iniciar.bat                 # Acceso directo de un clic para Windows
├── backend/
│   ├── maps.py                 # 3 niveles, raycasting 2D, oclusión y campo geodésico BFS
│   ├── env.py                  # Entorno paralelo de sigilo (estados, física, recompensas)
│   ├── dqn.py                  # Agente Double Dueling DQN en PyTorch + Replay Buffer
│   ├── server.py               # Servidor Starlette + WebSocket en tiempo real
│   └── train_benchmark.py      # Script CLI de entrenamiento y evaluación greedy
├── frontend/
│   ├── index.html              # Interfaz de centro de comando y guía de exposición
│   ├── styles.css              # Estilo táctico oscuro de planos de museo
│   ├── renderer.js             # Motor Canvas (láseres, conos ocluidos, LIDAR, partículas)
│   ├── charts.js               # Curva de recompensa/escape, brújula Q(s,a) y red neuronal
│   ├── audio.js                # Efectos de sonido sintetizados (Web Audio API)
│   └── app.js                  # Cliente WebSocket, modo Humano vs IA y editor de mapas
└── models/                     # Checkpoints entrenados (.pt)
```

---

## Diseño de Aprendizaje por Refuerzo (MDP)

### 1. Espacio de Estados ($S \in \mathbb{R}^{32}$)
Cada agente recibe un vector Markoviano normalizado de **32 características**:
- **Navegación hacia objetivo (6):** vector unitario de flujo geodésico hacia el Diamante (o hacia la Extracción tras robarlo), distancia normalizada, bandera `tiene_diamante` y proximidades normalizadas al láser y vigilante más cercanos (representación invariante a la traslación + *Domain Randomization* en fases iniciales para generalizar a cualquier mapa o edición en vivo).
- **Sensores LIDAR en 8 direcciones (16):** 8 distancias a paredes/pilares y 8 lecturas de intensidad de peligro (láser activo, fase de advertencia, conos de guardias y cámaras).
- **Temporización de amenazas (10):** posición relativa, estado (`activo / advertencia / apagado`) y fase del láser más cercano; posición relativa y orientación del guardia/cámara más cercano; bandera de peligro inminente y tiempo restante del episodio.

### 2. Espacio de Acciones ($A$, 9 discretas)
- `0`: **WAIT / ESPERAR** (clave para el sigilo: permite detenerse detrás de pilares o esperar a que un láser se apague).
- `1..8`: Movimiento en 8 direcciones (`N, NE, E, SE, S, SW, W, NW`).

### 3. Función de Recompensa ($R$)
| Evento | Recompensa |
|---|---:|
| Acercarse geodésicamente al objetivo actual | `+0.08 × Δdist` |
| Alejarse del objetivo actual | `-0.095 × |Δdist|` |
| Robar el Diamante ◆ | `+28.0` |
| Completar el escape en la Zona de Extracción ✓ | `+55.0` |
| Eliminado por láser, guardia o cámara ✕ | `-20.0` |
| Penalización por paso / roce con muro | `-0.025` / `-0.08` |

### 4. Algoritmo: Double Dueling DQN (PyTorch)
- **Arquitectura Dueling:** `Linear(32→128) → LayerNorm → ReLU → Linear(128→128) → LayerNorm → ReLU`, dividido en dos ramas: Valor del Estado $V(s)$ y Ventaja $A(s,a)$, combinados como:
  $$Q(s, a) = V(s) + \left(A(s, a) - \frac{1}{|A|}\sum_{a'} A(s, a')\right)$$
- **Double DQN:** la red online selecciona la mejor acción siguiente $a^* = \arg\max_{a'} Q_{\text{online}}(s', a')$ y la red objetivo evalúa $Q_{\text{target}}(s', a^*)$, reduciendo la sobreestimación de valores $Q$.
- **Exploración diversificada estilo Ape-X:** los agentes paralelos comparten la misma red y la misma memoria de repetición (75,000 transiciones), pero operan con distintos niveles de exploración $\varepsilon$ alrededor del valor global, acelerando el descubrimiento de rutas exitosas.
- **Actualizaciones suaves Polyak:** $\theta_{\text{target}} \leftarrow (1 - \tau)\theta_{\text{target}} + \tau \theta_{\text{online}}$ con $\tau = 0.008$, $\gamma = 0.985$ y pérdida Huber (`SmoothL1Loss`).

---

## Funciones Extra para la Exposición
- **Velocidades `1x`, `3x`, `10x`, `MAX`** y botón **⚡ Entrenar +40 Ep.** con barra de progreso en vivo.
- **Cerebro PyTorch en vivo:** brújula radial de los 9 valores $Q(s,a)$, valor de estado $V(s)$ y activaciones de la red neuronal en tiempo real.
- **Editor en vivo (Modo Profesor):** agrega pilares (que bloquean conos de visión y recalculan el mapa geodésico al instante), barreras láser o cámaras en plena demostración.
- **Modo Humano vs IA:** juega con `WASD` o flechas contra tu propia IA entrenada.
- **Guardar / Cargar modelos `.pt`** desde el panel derecho.
