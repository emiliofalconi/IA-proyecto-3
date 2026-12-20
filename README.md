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

### Entrenamiento y pruebas por consola (opcional)
```powershell
# Entrenar en un nivel fijo
python -m backend.train_benchmark --level 1 --episodes 120

# Entrenar con mapas variados (niveles 1-3 + procedurales)
python -m backend.train_benchmark --varied-maps --episodes 120

# Evaluar línea base aleatoria
python -m backend.train_benchmark --random-baseline
```
El script valida periódicamente cada `--eval-every` episodios (`15` por defecto, a partir del episodio `30`), guarda el mejor checkpoint en `models/` y evalúa al finalizar sobre los 3 niveles y mapas procedurales no vistos (semillas procedurales: `1–100000` entrenamiento, `800001–800008` validación, `900001–900020` prueba). Cada mapa generado se comprueba antes de usarlo: `playable.py` busca una ruta que robe el diamante y salga a tiempo manteniendo 24 px de margen con cada amenaza, y si no existe genera otro con la misma semilla (ocurre en un 5 % de los casos).

Suite de pruebas unitarias y de integración:
```powershell
python -m backend.test_dqn
python -m backend.test_env
python -m backend.test_slices
python -m backend.test_train
```

---

## Arquitectura del Proyecto

```text
├── run.py                      # Lanzador principal (Uvicorn + apertura de navegador)
├── iniciar.bat                 # Acceso directo de un clic para Windows
├── backend/
│   ├── __init__.py             # Inicialización del paquete backend
│   ├── playable.py             # Comprueba que cada mapa generado tenga una ruta segura
│   ├── maps.py                 # 3 niveles, mapas procedurales, raycasting 2D, oclusión y campo geodésico BFS
│   ├── env.py                  # Entorno paralelo de sigilo (32 características, física, recompensas)
│   ├── practice.py             # Repaso en segundo plano de los mapas anteriores
│   ├── dqn.py                  # Agente Double Dueling DQN en PyTorch + Replay Buffer priorizado
│   ├── server.py               # Servidor Starlette + WebSocket en tiempo real
│   ├── train_benchmark.py      # Script CLI de entrenamiento, validación y evaluación en mapas no vistos
│   ├── test_dqn.py             # Pruebas de ReplayBuffer y DoubleDuelingDQNAgent
│   ├── test_env.py             # Pruebas del entorno y observación de 32 características
│   ├── test_slices.py          # Pruebas de cortes de simulación con presupuesto de tiempo
│   └── test_train.py           # Pruebas del flujo CLI de entrenamiento y evaluación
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
- **Sensores LIDAR en 8 direcciones × 2 lecturas (16):** 8 distancias a paredes/pilares y 8 lecturas de intensidad de peligro (láser activo, fase de advertencia, conos de guardias y cámaras).
- **Amenazas más cercanas y tiempo (10):** posición relativa, estado (`activo / advertencia / apagado`) y fase del láser más cercano (4); posición relativa y orientación del guardia/cámara más cercano (4); bandera de peligro inminente y tiempo restante del episodio (2).

### 2. Espacio de Acciones ($A$, 9 discretas)
- `0`: **WAIT / ESPERAR** (clave para el sigilo: permite detenerse detrás de pilares o esperar a que un láser se apague).
- `1..8`: Movimiento en 8 direcciones (`N, NE, E, SE, S, SW, W, NW`).

### 3. Función de Recompensa ($R$)
| Evento | Recompensa |
|---|---:|
| Acercarse geodésicamente al objetivo actual | `+0.085 × Δdist` |
| Alejarse del objetivo actual (progreso simétrico) | `-0.085 × |Δdist|` |
| Proximidad a peligro (láser activo/advertencia o cono de visión) | `-0.02` (`WAIT`) / `-0.08` (movimiento) |
| Robar el Diamante ◆ | `+28.0` |
| Completar el escape en la Zona de Extracción ✓ | `+55.0` |
| Eliminado por láser, guardia o cámara ✕ | `-40.0` |
| Penalización por paso / roce con muro | `-0.025` / `-0.08` |

### 4. Algoritmo: Double Dueling DQN (PyTorch)
- **Arquitectura Dueling:** `Linear(32→128) → LayerNorm → ReLU → Linear(128→128) → LayerNorm → ReLU`, dividido en dos ramas: Valor del Estado $V(s)$ (`Linear(128→64) → ReLU → Linear(64→1)`) y Ventaja $A(s,a)$ (`Linear(128→64) → ReLU → Linear(64→9)`), combinados como:
  $$Q(s, a) = V(s) + \left(A(s, a) - \frac{1}{|A|}\sum_{a'} A(s, a')\right)$$
- **Double DQN + retornos $n$-step ($n = 3$):** la red online selecciona la mejor acción futura $a^* = \arg\max_{a'} Q_{\text{online}}(s_{t+n}, a')$ y la red objetivo evalúa el retorno descontado de 3 pasos:
  $$y_t = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n (1 - d)\, Q_{\text{target}}(s_{t+n}, a^*)$$
- **Replay Priorizado y exploración estilo Ape-X:** los agentes paralelos comparten la misma red y un *Prioritized Experience Replay* de **300,000** transiciones ($\alpha = 0.6$, $\beta$ de $0.4$ a $1.0$ en $30{,}000$ pasos), operando con distintos niveles de exploración alrededor de $\varepsilon$ global (decaimiento exponencial $\varepsilon \leftarrow \max(0.05,\, 0.972 \cdot \varepsilon)$ desde $0.95$).
- **Repaso entre mapas:** al cambiar de mapa se guarda una muestra de hasta 40.000 transiciones del anterior (los 8 más recientes) y la mitad de cada lote sale de esos mapas, para reducir el olvido catastrófico. Dura mientras la app esté abierta: los `.pt` guardan los pesos, no las experiencias.
- **Actualizaciones suaves Polyak:** $\theta_{\text{target}} \leftarrow (1 - \tau)\theta_{\text{target}} + \tau \theta_{\text{online}}$ con $\tau = 0.006$, $\gamma = 0.985$ y pérdida Huber (`SmoothL1Loss`) ponderada por importancia.

---

## Resultados
Porcentaje de escapes en la prueba final (15 rondas × 12 agentes por nivel; 20 mapas procedurales nunca vistos × 2 rondas), con el mejor modelo de cada entrenamiento. Media de 3 semillas por fila, 4 con mapas variados.

| Entrenamiento | Nivel 1 | Nivel 2 | Nivel 3 | Mapas nunca vistos |
|---|---:|---:|---:|---:|
| Acciones al azar | 0 % | 0 % | 0 % | 0 % |
| Versión anterior, en nivel 1 | 89 % | 10 % | 0 % | 9 % |
| Versión nueva, en nivel 1 | 98 % | 6 % | 0 % | 7 % |
| Versión nueva, en nivel 2 | 4 % | 86 % | 0 % | 2 % |
| Versión nueva, mapas variados | 81 % | 45 % | 12 % | 36 % |

Cada mejora por separado en el nivel 1 (160 episodios, 3 semillas): escape medio de validación en el último 40 % del entrenamiento.

| Configuración | Validación |
|---|---:|
| Versión anterior (75.000, 1 paso, uniforme) | 75,2 % |
| Solo memoria de 300.000 | 73,4 % |
| Solo retornos de 3 pasos | 83,9 % |
| Solo repetición priorizada | 84,3 % |
| Memoria + 3 pasos | 77,1 % |
| Memoria + 3 pasos + priorizada + segunda amenaza | 95,2 % |
| Lo anterior con penalización de 40 por eliminación | 97,9 % |
| **Versión final** (penalización de 40, sin segunda amenaza) | 89,6 % |

- La segunda amenaza (8 variables más) no mostró un efecto claro: algo mejor en niveles fijos y algo peor en mapas variados. Se descartó para mantener la red simple.
- Darle a la red la cuenta atrás del próximo giro de guardias y cámaras y del encendido de los láseres (5 variables más) tampoco dio una mejora clara con las mismas semillas: 99 % frente a 98 % en el nivel 1, 82 % frente a 86 % en el nivel 2 y 33 % frente a 36 % en mapas nunca vistos. Se descartó.
- Los entrenamientos oscilan y hay pocas semillas: las diferencias pequeñas no son concluyentes.
- El nivel 3 no está resuelto (0 % en 3 de los 4 entrenamientos con mapas variados).
- Comandos de los modelos incluidos (varias semillas con `--seed`, elegido el de mejor validación): nivel 1 `--level 1 --episodes 160 --eval-every 10`; nivel 2 `--level 2 --episodes 350 --eval-every 10 --eps-decay 0.985 --lr-anneal 25000`; variado `--varied-maps --episodes 900 --eval-every 50 --eps-decay 0.995 --lr-anneal 60000`.

### Olvido al cambiar de nivel
Secuencia nivel 1 (160 rondas), nivel 2 (240) y vuelta al nivel 1 (60), con 3 semillas. Media de escapes sin exploración, medida cada 20 rondas en el nivel 2 y cada 10 en la vuelta.

| Memoria al cambiar de nivel | Nivel 1 mientras entrena el 2 | Nivel 2 al volver al 1 | Nivel 1 al volver |
|---|---:|---:|---:|
| Borrarla (versión anterior) | 18 % | 20 % | 73 % |
| Conservarla sin repartir los lotes | 49 % | 38 % | 85 % |
| Repaso repartido | 45 % | 76 % | 81 % |

El repaso reduce el olvido, pero no lo elimina: el nivel 1 cae de 99 % a 45 % de media mientras se entrena el nivel 2, con mucha variación entre semillas (30–65 %). Se midió con la variante de 37 variables descartada arriba, igual para las tres filas.

Sobre ese repaso se probaron otros cambios, ya con la red actual de 32 variables y la misma secuencia:
- **Exploración guiada:** al explorar, casi siempre elige entre las 3 acciones mejor valoradas en vez de una cualquiera (al menos un 10 % sigue siendo totalmente al azar).
- **Mantener la acción:** cada acción exploratoria dura de 2 a 5 pasos, sin cambiar el porcentaje total de exploración.
- **Repasar jugando:** `practice.py` juega en segundo plano los mapas anteriores, un paso de cada 3, y renueva sus recuerdos.

| Variante | Semillas | Nivel 2 mientras se entrena | Nivel 1 mientras entrena el 2 | Nivel 2 al volver al 1 | Nivel 1 al volver |
|---|---:|---:|---:|---:|---:|
| Solo repaso repartido | 4 | 67 % | 53 % | 42 % | 80 % |
| + repasar jugando | 4 | 58 % | 84 % | 71 % | 89 % |
| + exploración guiada | 4 | 63 % | 63 % | 64 % | 88 % |
| + guiada y mantenida | 7 | 77 % | 81 % | 83 % | 86 % |
| **+ guiada, mantenida y repasar jugando (actual)** | 7 | 74 % | 92 % | 87 % | 89 % |

Repasar jugando añade hasta un 33 % más de partidas simuladas por ronda, con las mismas actualizaciones de la red. Cuesta unos 3 puntos en el nivel nuevo, dentro de la variación entre semillas. Los modelos incluidos y la tabla de Resultados son anteriores a estos tres cambios; para entrenar como entonces: `--no-guided --no-hold-explore`.

Los modelos guardados (`.pt`) incluyen hasta 10.000 recuerdos por mapa, así que el repaso continúa al cargarlos. Los archivos antiguos siguen funcionando, pero sin recuerdos.

---

## Funciones Extra para la Exposición
- **Velocidades `1x`, `3x`, `10x`, `MAX`**, botón **Entrenar 40 rondas** con progreso en vivo y selector **Mapas variados** (alterna un mapa aleatorio en cada ronda entre los niveles base y mapas procedurales).
- **Cerebro PyTorch en vivo:** brújula radial de los 9 valores $Q(s,a)$, valor de estado $V(s)$ y activaciones de la red neuronal en tiempo real.
- **Editor en vivo (Modo Profesor):** agrega pilares (que bloquean conos de visión y recalculan el mapa geodésico al instante), barreras láser o cámaras en plena demostración.
- **Modo Humano vs IA:** juega con `WASD` o flechas contra tu propia IA entrenada.
- **Guardar / Cargar modelos `.pt`** desde el panel derecho, con guardado automático del mejor modelo de la sesión en `models/mejor_sesion.pt`.
