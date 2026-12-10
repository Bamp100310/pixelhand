<div align="center">

# PixelHand Servovisual

### Percepción multimodal, conversión a pixel art en tiempo real y control servovisual

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20ROCm%20%7C%20CPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/YOLO11%20%7C%20YOLOv8-Segmentaci%C3%B3n%20%2B%20ByteTrack-00FFFF?style=for-the-badge)](https://docs.ultralytics.com/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarker%203D-0097A7?style=for-the-badge)](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
[![CLIP](https://img.shields.io/badge/CLIP-ViT--B%2F32%20Open%20Vocab-412991?style=for-the-badge)](https://github.com/openai/CLIP)
[![Tests](https://img.shields.io/badge/Pytest-83%2F83%20Passing-2ECC71?style=for-the-badge&logo=pytest&logoColor=white)](#pruebas-y-evaluación-experimental)
[![License: MIT](https://img.shields.io/badge/Licencia-MIT-F1C40F?style=for-the-badge)](LICENSE)

<p>
  <strong>Curso:</strong> Inteligencia Artificial &amp; Mini Robots — Universidad Nacional de Colombia<br/>
  <strong>Autores:</strong> Brayan Alejandro Muñoz Pérez (<a href="https://github.com/Bamp100310">@Bamp100310</a>), Joan Sebastian Roberto Puerto (<a href="https://github.com/JoanSebastianR">@JoanSebastianR</a>) y Edinson Sanchez Fuentes (<a href="https://github.com/Fuentesadmin2021">Fuentesadmin2021</a>)
</p>

[Resumen](#-resumen-del-sistema) ·
[Interfaz HUD](#-interfaz-neon-cripta) ·
[Arquitectura](#-arquitectura-del-sistema) ·
[Fundamento Matemático](#-fundamento-matemático-y-algorítmico) ·
[Instalación](#-instalación) ·
[Uso y Controles](#-uso-y-controles-en-vivo) ·
[Protocolo Serial](#-protocolo-serial-hardware-físico) ·
[Pruebas y Evaluación](#-pruebas-y-evaluación-experimental)

<br/>

![HUD PixelHand Servovisual con objeto en mano](docs/hud_en_mano.png)

</div>

---

## Tabla de Contenidos

1. [Resumen del sistema](#-resumen-del-sistema)
2. [Características principales](#-características-principales)
3. [Interfaz "Neon Cripta"](#-interfaz-neon-cripta)
4. [Arquitectura del sistema](#-arquitectura-del-sistema)
5. [Estructura del repositorio](#-estructura-del-repositorio)
6. [Fundamento matemático y algorítmico](#-fundamento-matemático-y-algorítmico)
7. [Banco de sprites y paletas](#-banco-de-sprites-y-paletas)
8. [Instalación](#-instalación)
9. [Uso y controles en vivo](#-uso-y-controles-en-vivo)
10. [Protocolo serial (hardware físico)](#-protocolo-serial-hardware-físico)
11. [Decisiones de ingeniería y optimizaciones](#-decisiones-de-ingeniería-y-optimizaciones)
12. [Pruebas y evaluación experimental](#-pruebas-y-evaluación-experimental)
13. [Resolución de problemas](#-resolución-de-problemas)
14. [Autoría y licencia](#-autoría-y-licencia)

---

## Resumen del sistema

**PixelHand Servovisual** es un sistema completo de visión por computador e inteligencia artificial embebible para minirobots que integra cuatro capas en tiempo real (~30+ FPS en GPU):

1. **Percepción multimodal simultánea:** detecta hasta **2 manos** con 21 landmarks, lateralidad y pose 3D completa (*yaw*, *pitch*, *roll* y velocidad 3D) mediante **MediaPipe**, mientras segmenta y rastrea instancias de objetos en un hilo paralelo con **YOLO11m-seg / YOLOv8n-seg + ByteTrack**.
2. **Validación robusta de "objeto en mano":** combina contacto geométrico sobre máscara dilatada, proximidad normalizada, coherencia cinemática mano-objeto, memoria ante oclusión de la mano y una **máquina de estados finitos (FSM)** con histéresis temporal independiente de los FPS.
3. **Motor híbrido de pixel art y reconocimiento visual de vocabulario abierto:** cuando un objeto está efectivamente sostenido, **CLIP ViT-B/32** (ejecutándose en hilo asíncrono sobre el recorte sin fondo ni mano) lo identifica contra un **banco local de 1,395 sprites 64×64**, o bien el motor lo pixeliza **en vivo** con submuestreo ponderado por máscara, cuantización perceptual en **CIELAB**, limpieza de píxeles huérfanos y contorno selectivo (*selout*).
4. **Control servovisual en lazo cerrado:** calcula el error visual normalizado $(e_x, e_y)$ respecto a la ventana activa, aplica zona muerta y una ley proporcional incremental para generar comandos normalizados **pan/tilt**, conduciendo tanto una **cámara virtual simulada** como un **minirobot físico por puerto serial** (Arduino/ESP32).

---

## Características principales

- **Pipeline asíncrono multi-hilo:** captura de video (`FuenteVideo`), segmentación (`DetectorAsincrono`) y reconocimiento semántico (`ReconocedorVisual`) desacoplados del bucle principal para sostener fluidez de interfaz y baja latencia.
- **Cero contaminación de fondo en pixel art:** submuestreo normalizado por máscara $I_S = A(I\cdot M)/(A(M)+\varepsilon)$ que garantiza que el fondo jamás tiña los bordes del sprite.
- **Estabilidad temporal sin parpadeo:** arranque en caliente de *k-means* en CIELAB para la paleta adaptativa (`ADAPTATIVA_32`), promedio exponencial (EMA) de color y probabilidades de CLIP, y recuperación de identidad por IoU con sistema de alias ante oclusiones.
- **Funcionamiento 100 % offline tras el primer arranque:** pesos de modelos y banco de 1,395 sprites se preparan automáticamente la primera vez y luego no requieren conexión a internet.
- **Interfaz 100 % pixel art hecha a mano en OpenCV:** sin dependencias de GUI pesadas, con fuente bitmap propia de 5×7, telemetría servovisual en tiempo real y 3 filtros estéticos de cámara.
- **Suite de evaluación y verificación:** **83 pruebas unitarias** sin hardware y protocolo automatizado de evaluación con **ablación** (`completo`, `sin_coherencia`, `sin_histeresis`) y simulación de convergencia servovisual.

---

## Interfaz "Neon Cripta"

La interfaz (`src/visualizador.py` y `src/estilo_pixel.py`) está renderizada píxel a píxel sobre un lienzo de **1280×720** sin antialiasing, fusionando una estética de **atardecer neón costero** (cielo degradado con *dithering*, sol sintético, acentos rosa/cian, minimapa y anuncios cinematográficos) con un **cementerio artesanal** (marcos de madera con escuadras de hierro, pergamino, velas animadas y siluetas).

| Panel / Elemento | Información y elementos visuales |
| :--- | :--- |
| **Cabecera** | Título, cielo animado con sol y estrellas, **5 velas de agarre** (se encienden progresivamente durante `VALIDANDO` y parpadean en `RETENIENDO`), FPS en tiempo real y dispositivo (`GPU` / `CPU`). |
| **Panel de cámara** | Esqueleto de hasta 2 manos (derecha cian, izquierda lila; landmarks en contacto resaltados en dorado), ejes 3D opcionales (`X`), indicador `MANO OCULTA`, máscara del objeto activo con contorno neón y eje principal, vector de error `(dx, dy)`, retícula, zona muerta, **ventana de cámara virtual** y **mapa de pergamino**. |
| **Relicario pixel** | Vitrina con el sprite escalado por factor entero (`INTER_NEAREST`), clase YOLO, origen (`BANCO`, `VIVO`, `FALLBACK_VIVO`), certeza de CLIP (`VISTO POR IA`), tira de **4 mejores coincidencias** (`N` para rotar) o muestra de la paleta adaptativa activa. |
| **Bitácora servovisual** | Estado FSM, objeto e ID, barra de confianza, contacto (`x/10`), coherencia de movimiento, distancia normalizada, velocidades 2D/3D, `(dx, dy)`, `(ex, ey)`, dirección dominante, lateralidad, ángulos Euler (*yaw/pitch/roll*), velocidad en profundidad $v_z$, barras bipolares `PAN/TILT`, ángulos integrados de servos y gráfica de evolución del error. |
| **Anuncios y cinta inferior** | Banners cinematográficos (`¡OBJETO EN MANO!`, `OBJETO LIBERADO`, `¡RELIQUIA GUARDADA!`), atajos de teclado, estado de CLIP (`CLIP LISTO`), modelo activo y filtro actual. |

### Filtros visuales y vistas de cámara

- **`F` — Filtros estéticos** *(no alteran la percepción ni las máscaras)*: `CREPUSCULO` (LUT cálida + líneas de barrido), `NORMAL` (imagen limpia) y `RETRO` (cuantización en tiempo real del frame a la paleta `NEON_CRIPTA_16`).
- **`T` — Alternar vista:** cambia entre la **vista de escena** (frame completo con recuadro de la cámara virtual) y la **vista del robot** (lo que observa la cámara virtual al seguir el objeto).

| Anuncio cinematográfico de activación | Modo `VIVO`: pixel art en tiempo real (`ADAPTATIVA_32`) |
| :---: | :---: |
| ![Anuncio de activación](docs/hud_anuncio.png) | ![Modo vivo con paleta adaptativa](docs/hud_vivo.png) |

---

## Arquitectura del sistema

El diseño sigue el patrón **Pipes & Filters** con contratos de datos inmutables (`@dataclass(frozen=True)` en `src/modelos_datos.py`), patrón **Strategy** (modos `BANCO`/`VIVO`, paletas fijas/adaptativa, `ActuadorSimulado`/`ActuadorSerial`) y concurrencia desacoplada por hilos.

### Flujo de datos y concurrencia

```mermaid
flowchart LR
    CAM["FuenteVideo<br/>(Webcam hilo / Video)"] -->|"frame BGR + dt"| HM["DetectorMano<br/>(MediaPipe 2 manos + Pose 3D)"]
    CAM -->|"frame BGR"| YO["DetectorAsincrono<br/>(YOLO11m/v8n-seg + ByteTrack)"]
    HM -->|"EstadoMano[]"| VAL["ValidadorContacto<br/>(Contacto + Coherencia + FSM)"]
    YO -->|"ObjetoDetectado[]"| VAL
    VAL -->|"objeto activo / candidato"| CLIP["ReconocedorVisual<br/>(CLIP ViT-B/32 hilo async)"]
    VAL -->|"ResultadoContacto"| MPA["MotorPixelArt<br/>(Banco 1395 / Modo Vivo CIELAB)"]
    CLIP -->|"Top-4 + certeza EMA"| MPA
    VAL -->|"centro + estado FSM"| CTRL["Control Servovisual<br/>(Error + Zona Muerta + Ley P)"]
    CTRL -->|"ComandoServovisual"| ACT{"Actuador<br/>(Strategy)"}
    ACT -->|"Simulación"| SIM["ActuadorSimulado<br/>(Cámara Virtual 0.6W×0.6H)"]
    ACT -->|"Hardware"| SER["ActuadorSerial<br/>(ASCII 115200 baud ≤30 Hz)"]
    HM --> HUD["Visualizador HUD<br/>('Neon Cripta' 1280×720)"]
    YO --> HUD
    VAL --> HUD
    MPA --> HUD
    CTRL --> HUD
    SIM --> HUD
```

### Máquina de estados finitos (FSM) con histéresis temporal

Todas las transiciones se acumulan en **segundos reales (`dt`)**, haciendo el comportamiento invariante a la tasa de cuadros (15, 30 o 60 FPS):

```mermaid
stateDiagram-v2
    [*] --> INACTIVO
    INACTIVO --> VALIDANDO : Candidato válido (contacto + coherencia)
    VALIDANDO --> ACTIVO : t_on >= T_act (0.25 s)
    VALIDANDO --> INACTIVO : Pérdida de candidato (sin memoria)
    ACTIVO --> ACTIVO : Objetivo válido o mano oculta (<= 3.0 s)
    ACTIVO --> RETENIENDO : Pérdida momentánea de contacto/track
    RETENIENDO --> ACTIVO : Reaparece objetivo o recuperación por IoU (>= 0.30)
    RETENIENDO --> INACTIVO : t_off >= T_perd (0.50 s)
```

---

## Estructura del repositorio

El código fuente comprende **~5,650 líneas de Python** distribuidas en 20 archivos modulares, con `configuracion.py` como única fuente de constantes y parámetros:

```text
pixelhand/
├── configuracion.py            # Única fuente de verdad: umbrales, tiempos, paletas RGB, ganancias y tema
├── main.py                     # CLI, bucle principal, eventos de teclado, grabación y telemetría CSV
├── requirements.txt            # Dependencias con rangos compatibles (CPU/CUDA/ROCm + opcionales)
├── pytest.ini                  # Configuración de pruebas unitarias
├── LICENSE                     # Licencia MIT
├── banco_sprites/
│   └── indice.json             # Índice del banco personalizado del usuario (tecla G)
├── docs/                       # Capturas del HUD y mosaico de muestra del banco
├── scripts/
│   ├── construir_banco.py      # Generador offline del banco de 1,395 sprites 64×64 + mosaico
│   ├── etiquetar_video.py      # Herramienta interactiva de etiquetado cuadro a cuadro (ground truth)
│   ├── evaluar_sistema.py      # Evaluación experimental con ablación y convergencia servovisual
│   └── vista_previa_hud.py     # Render sintético del HUD sin cámara ni modelos (benchmark de composición)
├── src/
│   ├── modelos_datos.py        # DTOs inmutables y enumeraciones (EstadoMano, ObjetoDetectado, etc.)
│   ├── fuente_video.py         # Captura de cámara en hilo dedicado o lectura determinista de video
│   ├── detector_mano.py        # Adaptador MediaPipe (Tasks/Solutions), pose 3D, Euler y EMA 3D
│   ├── detector_objetos.py     # YOLO-seg + ByteTrack, filtro 'person', momentos 2D y wrapper asíncrono
│   ├── validador_contacto.py   # Dilatación morfológica, coherencia cinemática, IoU/alias y FSM
│   ├── reconocedor_visual.py   # CLIP ViT-B/32 asíncrono con caché de embeddings y fusión con YOLO
│   ├── banco_masivo.py         # Motor del banco de 1,395 sprites + mapa COCO + índice invertido
│   ├── motor_pixel_art.py      # Única capa BGR↔RGB↔CIELAB, k-means adaptativo, selout y banco usuario
│   ├── control_servovisual.py  # Error visual, zona muerta, ley P, cámara virtual y protocolo serial
│   ├── pipeline.py             # Orquestador por frame compartido entre ejecución en vivo y evaluación
│   ├── estilo_pixel.py         # Fuente bitmap 5×7 propia y primitivas gráficas sin antialiasing
│   └── visualizador.py         # Compositor del HUD "Neon Cripta" (1280×720)
└── tests/
    ├── test_nucleo.py          # 74 pruebas unitarias sin dependencia de cámara ni pesos de red
    └── test_actuador_serial.py # 9 pruebas del actuador serial con un puerto simulado
```

---

## Fundamento matemático y algorítmico

### 1. Pose 3D y cinemática de la mano (`src/detector_mano.py`)

A partir de los landmarks 3D en metros de la muñeca ($\mathbf{p}_0$), nudillo índice ($\mathbf{p}_5$) y nudillo meñique ($\mathbf{p}_{17}$), se construye una **base ortonormal derecha** $\mathbf{R} = [\mathbf{u}_x \mid \mathbf{u}_y \mid \mathbf{u}_z] \in SO(3)$:

$$\mathbf{v}_1 = \mathbf{p}_5 - \mathbf{p}_0, \qquad \mathbf{v}_2 = \mathbf{p}_{17} - \mathbf{p}_0$$

$$\mathbf{u}_x = \frac{\mathbf{v}_1}{\max(\|\mathbf{v}_1\|, \varepsilon)}, \qquad \mathbf{u}_z = s \cdot \frac{\mathbf{v}_1 \times \mathbf{v}_2}{\max(\|\mathbf{v}_1 \times \mathbf{v}_2\|, \varepsilon)}, \qquad \mathbf{u}_y = \mathbf{u}_z \times \mathbf{u}_x$$

donde $s \in \{+1, -1\}$ proviene de la etiqueta **cruda** de lateralidad de MediaPipe (quiralidad geométrica de la imagen procesada). Los ángulos de Euler $(\text{yaw}, \text{pitch}, \text{roll})$ se extraen bajo convención **Z–Y–X** con manejo explícito de bloqueo de cardán cuando $|r_{31}| > 0.999$.

La velocidad en profundidad relativa $v_z$ se estima mediante la derivada temporal del logaritmo de la escala aparente de la palma $\sigma_t$ (perímetro medio del triángulo $(0, 5, 17)$ en píxeles), suavizada con filtro EMA ($\alpha = 0.35$, reinicio tras $0.3\,\text{s}$ sin detección):

$$\mathbf{v}_t = \alpha \cdot \frac{(x_t, y_t, \ln \sigma_t) - (x_{t-1}, y_{t-1}, \ln \sigma_{t-1})}{\max(\Delta t, 10^{-3})} + (1 - \alpha)\,\mathbf{v}_{t-1}$$

### 2. Precondición "Objeto en Mano" (`src/validador_contacto.py`)

Un objeto detectado $i$ es un **candidato válido** para una mano si cumple conjuntamente:

1. **Contacto geométrico ($G_i$):** al menos $K_{\min} = 2$ de los 10 landmarks clave $L_c = \{0,4,5,8,9,12,13,16,17,20\}$ caen dentro de la máscara binaria dilatada con elemento circular de radio $r_d = 12\,\text{px}$, **o** el centro de la palma está dentro de la caja expandida un $15\%$ con distancia normalizada a la diagonal del frame $d_i \le \tau_d = 0.14$.
2. **Coherencia cinemática ($C_i$):** evita falsos positivos al pasar la mano frente a un objeto estático. Si $\|\mathbf{v}_{\text{mano}}\| \ge 60\,\text{px/s}$, se exige historial mínimo de 2 muestras y que el objeto acompañe a la mano:

$$\|\mathbf{v}_{\text{obj}} - \mathbf{v}_{\text{mano}}\| \le \tau_v \, \|\mathbf{v}_{\text{mano}}\|, \qquad \tau_v = 0.6$$

3. **Selección y estabilidad:** entre candidatos válidos se elige el de mayor puntaje $S_i = 0.6\,(1 - d_i) + 0.4\,\text{conf}_i$. Una vez en `VALIDANDO` o `ACTIVO`, el ID objetivo conserva prioridad mientras siga siendo válido (evita robos de foco). Si la mano queda tapada detrás del objeto sostenido, el sistema mantiene `ACTIVO` hasta $T_{\text{sin\_mano}} = 3.0\,\text{s}$ mientras el objeto siga visible.

### 3. Motor de pixel art y fusión visual CLIP + YOLO (`src/motor_pixel_art.py`, `src/reconocedor_visual.py`)

- **Submuestreo libre de fondo:** el objeto se aísla en un lienzo cuadrado con $10\%$ de margen y se reduce a resolución $S \in \{32, 48, 64, 128\}$ ponderando por la máscara $M$:
  $$I_S = \frac{\mathcal{A}(I \cdot M)}{\mathcal{A}(M) + \varepsilon}, \qquad \alpha_S = \mathcal{A}(M), \qquad M_S = \mathbb{I}(\alpha_S \ge 0.5)$$
- **Cuantización perceptual CIELAB:** cada píxel visible se proyecta al espacio **CIELAB** (distancia perceptual $\Delta E_{76}$). En modo `ADAPTATIVA_32` se ajusta una paleta propia de hasta 32 colores con *k-means* usando **arranque en caliente** con los centroides del frame previo, realce cromático ($1.15\times$ en $a^*, b^*$), eliminación de píxeles huérfanos y contorno selectivo (*selout*, oscureciendo el color interior vecino a $0.35\times L^*$).
- **Reconocimiento visual de vocabulario abierto:** CLIP ViT-B/32 compara el recorte enmascarado (sobre fondo gris neutro) contra los embeddings precalculados de los **856 sprites clasificados como objetos físicos** (excluyendo caras, gestos y símbolos) cada $0.4\,\text{s}$ con EMA temporal ($\alpha = 0.4$). La clase de YOLO actúa como sesgo multiplicativo sólo cuando su confianza $\ge 0.5$:
  $$p'_j \propto p_j \cdot \big(1 + 2.0 \cdot \text{conf}_{\text{YOLO}}\big) \quad \text{para } j \in \mathcal{M}_{\text{COCO}}(\text{clase})$$

### 4. Control servovisual proporcional incremental (`src/control_servovisual.py`)

Sea $(c_x, c_y)$ el centro de la ventana activa de tamaño $(w_v, h_v)$ y $(x_{\text{obj}}, y_{\text{obj}})$ el centroide del objeto activo. El error normalizado y la ley de control con zona muerta $\delta = 0.08$ y ganancias $K_{p,x} = K_{p,y} = 0.8$ son:

$$e_x = \operatorname{clip}\!\left(\frac{x_{\text{obj}} - c_x}{w_v / 2}, -1, 1\right), \qquad e_y = \operatorname{clip}\!\left(\frac{y_{\text{obj}} - c_y}{h_v / 2}, -1, 1\right)$$

$$u_{\text{pan}} = \operatorname{clip}\!\big(s_{\text{pan}} K_{p,x}\,\mathcal{Z}_\delta(e_x), -1, 1\big), \qquad u_{\text{tilt}} = \operatorname{clip}\!\big(s_{\text{tilt}} K_{p,y}\,\mathcal{Z}_\delta(e_y), -1, 1\big)$$

donde $\mathcal{Z}_\delta(e) = 0$ si $|e| < \delta$ y $e$ en caso contrario, $s_{\text{pan}} = +1$, $s_{\text{tilt}} = -1$. Fuera del estado `ACTIVO`, el comando emitido es estrictamente $(0, 0)$.

---

## Banco de sprites y paletas

El motor soporta **dos estrategias intercambiables en caliente (`M`)** y **cinco paletas (`P`)**:

| Paleta | Colores | Estilo |
| :--- | :-: | :--- |
| `ADAPTATIVA_32` *(defecto)* | Hasta 32 | Paleta dinámica por objeto (k-means en CIELAB, look 16-bit) |
| `PICO8_16` | 16 | Consola fantasy PICO-8 |
| `ENDESGA_32` | 32 | Paleta clásica de pixel art de alto rango tonal |
| `NEON_CRIPTA_16` | 16 | Paleta propia coherente con el HUD del proyecto |
| `GAMEBOY_4` | 4 | Monocromo verde retro clásico |

### Jerarquía de resolución en modo `BANCO`

1. **Banco del usuario (`banco_sprites/indice.json`):** prioridad máxima; cualquier sprite guardado con la tecla `G` se asocia permanentemente a esa clase.
2. **Reconocimiento visual (CLIP ViT-B/32):** si CLIP está listo y su certeza supera `0.12`, selecciona el sprite más parecido visualmente entre los 856 objetos físicos del banco.
3. **Buscador por clase (respaldo instantáneo):** consulta primero el mapa curado de 80 clases COCO, luego un diccionario de sinónimos y finalmente un índice invertido sobre nombres y alias en inglés.
4. **Respaldo en vivo (`FALLBACK_VIVO`):** si no existe coincidencia satisfactoria, genera el sprite en tiempo real desde la máscara real.

> **Nota sobre distribución del banco:** los 1,395 sprites 64×64 se generan localmente a partir de la fuente a color del sistema (`Segoe UI Emoji` en Windows) usando el mismo motor de pixel art; no se versionan en Git por licencia de la fuente. `main.py` los construye automáticamente en el primer arranque (~15 s) o manualmente mediante `python scripts/construir_banco.py --muestra docs/banco_muestra.png`.

![Muestra del banco de sprites generado](docs/banco_muestra.png)

---

## Instalación

**Requisitos previos:** Python **3.10+**, webcam ≥ 640×480 a 30 FPS (o archivo de video `.mp4`/`.avi`).

### Windows (PowerShell)

```powershell
git clone https://github.com/Bamp100310/pixelhand.git
cd pixelhand

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1) Instale PyTorch según su hardware (https://pytorch.org): CPU, NVIDIA CUDA o AMD ROCm
# 2) Instale el resto de dependencias del proyecto
pip install -r requirements.txt
```

### Linux / macOS

```bash
git clone https://github.com/Bamp100310/pixelhand.git
cd pixelhand

python3 -m venv .venv
source .venv/bin/activate

# 1) Instale PyTorch adecuado a su hardware desde https://pytorch.org
# 2) Instale las dependencias
pip install -r requirements.txt
```

> **Tip para entornos con GPU preinstalada (p. ej., PyTorch-ROCm en Radeon RX 9070 XT):** puede reutilizar la instalación global de PyTorch creando el entorno virtual con `python -m venv --system-site-packages .venv`.

En el primer arranque se descargan automáticamente en `modelos/` los pesos necesarios (`yolo11m-seg.pt` en GPU o `yolov8n-seg.pt` en CPU, `hand_landmarker.task` y CLIP ViT-B/32 en `~/.cache/clip`) y se construye el banco de sprites. Posteriormente, el sistema opera **100 % sin conexión**.

---

## Uso y controles en vivo

### Ejemplos rápidos

```powershell
# Ejecución estándar con cámara frontal espejada (modo BANCO + CLIP + cámara virtual)
python main.py --fuente 0 --espejo

# Modo pixel art en vivo del objeto real con paleta PICO-8 a 48x48
python main.py --fuente 0 --espejo --modo VIVO --paleta PICO8_16 --resolucion 48

# Equipo con CPU limitada (mayor velocidad)
python main.py --fuente 0 --espejo --imgsz 320 --saltar-inferencia 2 --prioridad-alta

# Conectar a un minirobot físico pan/tilt por puerto serial
python main.py --fuente 0 --espejo --puerto-serial COM3 --baudrate 115200

# Procesar un video en bucle grabando el HUD y exportando telemetría CSV
python main.py --fuente demo.mp4 --bucle --grabar-hud salida_hud.mp4 --registro telemetria.csv
```

### Parámetros de línea de comandos

| Parámetro | Descripción |
| :--- | :--- |
| `--fuente` | Índice de cámara (`0`, `1`…) o ruta de video (`.mp4`, `.avi`). Defecto: `0`. |
| `--modo` | `BANCO` *(defecto: sprite del banco vía CLIP/clase)* o `VIVO` *(pixeliza el objeto real)*. |
| `--resolucion` | Resolución del modo vivo: `32`, `48`, `64` *(defecto)* o `128`. |
| `--paleta` | `ADAPTATIVA_32` *(defecto)*, `PICO8_16`, `ENDESGA_32`, `NEON_CRIPTA_16`, `GAMEBOY_4`. |
| `--sin-contorno` | Desactiva el contorno exterior de 1 px. |
| `--reconstruir-banco` | Regenera el banco masivo de sprites antes de iniciar. |
| `--sin-reconocimiento` | Desactiva CLIP; el banco busca únicamente por clase YOLO. |
| `--sincrono` | Corre YOLO en el hilo principal (determinista, menor FPS). |
| `--espejo` | Espeja el frame horizontalmente (recomendado para cámara frontal y lateralidad correcta). |
| `--imgsz` | Resolución de inferencia de YOLO (defecto: `416` CPU / `640` GPU). |
| `--saltar-inferencia N` | Ejecuta YOLO cada `N` frames reutilizando las detecciones intermedias. |
| `--dispositivo`, `--modelo` | Forzar `cuda`/`mps`/`cpu` o elegir otros pesos `*-seg.pt` (p. ej. `modelos/yolo11s-seg.pt`). |
| `--sin-camara-virtual` | Calcula el error respecto al centro del frame completo. |
| `--puerto-serial`, `--baudrate` | Activa `ActuadorSerial` hacia hardware físico (defecto `115200` baud). |
| `--grabar`, `--grabar-hud` | Graba video crudo (para evaluación) o el HUD completo en MP4/AVI. |
| `--registro` | Exporta telemetría por frame a CSV (`frame, t, dt, estado, id, clase, dx, dy, ex, ey, pan, tilt, fps`). |
| `--filtro`, `--bucle` | Filtro inicial (`CREPUSCULO`, `NORMAL`, `RETRO`); reproducir video en bucle. |
| `--prioridad-alta` | Eleva prioridad del proceso del SO (útil bajo carga de CPU). |
| `--sin-ventana`, `--max-frames`, `--captura` | Ejecución headless para pruebas automatizadas y captura final PNG. |

### Atajos de teclado en ejecución

| Tecla | Acción | Tecla | Acción |
| :-: | :--- | :-: | :--- |
| `M` | Alternar modo `BANCO` / `VIVO` | `V` | Recentrar cámara virtual y servos |
| `N` | Siguiente coincidencia del banco (Top-4) | `F` | Rotar filtro (`CREPUSCULO` / `NORMAL` / `RETRO`) |
| `P` | Rotar paleta de color | `T` | Alternar vista de escena / vista del robot |
| `R` | Rotar resolución (`32 → 48 → 64 → 128`) | `X` | Mostrar / ocultar ejes 3D de la mano |
| `C` | Activar / desactivar contorno de 1 px | `S` | Guardar captura del HUD en `capturas/` |
| `G` | Guardar sprite actual en el banco del usuario | `ESPACIO` | Pausar / reanudar |
| `Q` / `ESC` | Salir liberando cámara, hilos y puerto serial | | |

---

## Protocolo serial (hardware físico)

Al ejecutar con `--puerto-serial COM3` (o `/dev/ttyUSB0` en Linux), `ActuadorSerial` envía velocidades normalizadas en texto ASCII a **115200 baud**, limitadas a **≤ 30 Hz** (con envío inmediato ante cualquier cambio de estado) y enviando una trama nula de seguridad al cerrar:

```text
PAN:+0.42,TILT:-0.15,ESTADO:SIGUIENDO\n
```

- `PAN`, `TILT` $\in [-1.00, +1.00]$: velocidades angulares normalizadas que el firmware integra sobre los ángulos de los servos ($\theta \leftarrow \operatorname{clip}(\theta + \omega_{\max} u\,\Delta t, 0^\circ, 180^\circ)$).
- `ESTADO` $\in \{\texttt{SIGUIENDO}, \texttt{CENTRADO}, \texttt{ESPERANDO}, \texttt{RETENIENDO}\}$.

---

## Decisiones de ingeniería y optimizaciones

- **Signo de lateralidad $s$:** la dirección de $\mathbf{v}_1 \times \mathbf{v}_2$ depende de la quiralidad de la mano *en la imagen procesada*, no de la etiqueta corregida para el usuario; por eso $s$ se evalúa con la etiqueta cruda de MediaPipe y la corrección de espejado se aplica únicamente a la etiqueta mostrada.
- **Compensación de MediaPipe Tasks:** el backend `tasks` entrega `Left/Right` invertido frente a su documentación en cámara real; se parametriza en `LATERALIDAD_TASKS_INVERTIDA` en `configuracion.py`.
- **Mano oculta tras el objeto:** al sujetar un objeto por detrás, los landmarks de la mano desaparecen. Si el objeto ya está `ACTIVO` y continúa segmentado, el validador mantiene el estado hasta `T_SIN_MANO = 3.0 s` mostrando `MANO OCULTA`, sin activar nunca un objeto que no haya sido tocado previamente.
- **Normalización ortonormal exacta:** se usa $\mathbf{v}/\max(\|\mathbf{v}\|, \varepsilon)$ en vez de $\mathbf{v}/(\|\mathbf{v}\|+\varepsilon)$, previniendo división por cero mientras preserva exactamente $\mathbf{R}^\top\mathbf{R}=\mathbf{I}$ y $\det(\mathbf{R})=1$.
- **Detecciones débiles para ByteTrack:** `DetectorObjetos` alimenta al tracker con umbral `CONF_TRACKER = 0.10` (segunda etapa de asociación de ByteTrack) y filtra detecciones no confirmadas con `TAU_CONFIANZA = 0.30`, mejorando la continuidad de tracks en ángulos difíciles.
- **Acumulación de $\Delta t$ con `--saltar-inferencia`:** `ValidadorContacto` acumula $\Delta t$ entre detecciones frescas para evitar velocidades nulas o picos artificiales en frames reutilizados.
- **Estabilidad en GPU AMD (PyTorch-ROCm en Windows):** se desactiva MIOpen (`ROCM_DESACTIVAR_MIOPEN = True`) y las rutas rápidas de atención de PyTorch en CLIP (`mha.fastpath`, `flash_sdp`, `mem_efficient_sdp`), eliminando oscilaciones de latencia (40–120 ms) y errores `hipErrorInvalidValue`.

---

## Pruebas y evaluación experimental

### 1. Suite de pruebas unitarias (83 pruebas)

Ejecute toda la suite sin necesidad de webcam ni pesos descargados:

```powershell
python -m pytest -v
```

**Resultado verificado:** `83 passed in ~1.5s`. Cobertura principal:
- **Pose 3D y cinemática:** ortonormalidad de $\mathbf{R}$, $\det(\mathbf{R})=1$, Euler Z-Y-X y bloqueo de cardán, lateralidad con/sin espejado, signo de $v_z$, reinicio del filtro EMA.
- **Validador y FSM:** histéresis temporal a 15 FPS, 30 FPS y $\Delta t$ variable; alternancia de IDs, IDs nulos, recuperación por IoU con alias; coherencia de movimiento; conteo de contacto con dilatación; soporte multi-mano y memoria con mano oculta.
- **Motor de pixel art y banco:** ausencia estricta de contaminación del fondo, alfa binaria, contorno exterior y selectivo, paleta adaptativa estable entre frames, limpieza de píxeles huérfanos, mapa COCO, sinónimos, alternativas con `N`, filtro de objetos del banco y fusión multiplicativa CLIP + YOLO.
- **Control servovisual y percepción:** zona muerta, saturación, signos, comando nulo fuera de `ACTIVO`, trama serial ASCII, convergencia en lazo cerrado, momentos de orientación 2D y reescalado exacto de máscaras letterbox.
- **Actuador serial (sin hardware):** apertura del puerto, error claro sin `pyserial` o con puerto inexistente, límite de 30 Hz, envío inmediato al cambiar de estado, fallo de escritura, trama de parada al cerrar y liberación del puerto aunque el cable se haya desconectado.

### 2. Convergencia servovisual verificada (lazo cerrado simulado)

Medida mediante `simular_convergencia()` en `src/control_servovisual.py` (cámara virtual $0.6W \times 0.6H$, $K_p = 0.8$, $k_v = 400\,\text{px/s}$, $\delta = 0.08$, objeto estacionario en frame de $640 \times 480$):

| Objetivo $(x, y)$ [px] | Tiempo hasta $\|e\| < \delta$ | Sobreoscilación máx. | Criterio ($\le 1.5\,\text{s}$ y $\le 15\%$) |
| :--- | ---: | ---: | :-: |
| `(440, 330)` | `1.20 s` | `0.0 %` | Cumple |
| `(200, 150)` | `1.20 s` | `0.0 %` | Cumple |
| `(420, 160)` | `1.10 s` | `0.0 %` | Cumple |
| `(230, 320)` | `1.03 s` | `0.0 %` | Cumple |

### 3. Rendimiento medido en tiempo real

Perfil medido en equipo de desarrollo (**AMD Radeon RX 9070 XT** con PyTorch-ROCm, 640×480, `imgsz=640`):

| Etapa del pipeline | Tiempo medio | Ejecución |
| :--- | ---: | :--- |
| MediaPipe Hand Landmarker (hasta 2 manos) | ~5–10 ms | Hilo principal |
| `yolo11m-seg` + ByteTrack (`yolo11s-seg` / `yolov8n-seg`) | ~40 ms (~27 ms / ~15 ms) | Hilo asíncrono (`DetectorAsincrono`) |
| CLIP ViT-B/32 (cada 0.4 s sobre objeto activo) | ~20 ms | Hilo asíncrono (`ReconocedorVisual`) |
| Compositor HUD "Neon Cripta" (1280×720) | ~7 ms | Hilo principal |
| **Aplicación completa** | **~32 FPS** *(tope de cámara)* | Detecciones a ~20–25 Hz |

### 4. Protocolo reproducible de ablación en video

El proyecto incluye herramientas completas para evaluar precisión, recall, latencia de activación, falsas activaciones/min y parpadeos/min comparando tres configuraciones (`completo`, `sin_coherencia`, `sin_histeresis`):

```powershell
# 1) Grabar videos de prueba (escenarios a: agarre, b: mano frente a objeto fijo, c: retomar, d: cambio, e: oclusión)
python main.py --fuente 0 --espejo --grabar evaluacion/video01.mp4

# 2) Etiquetar intervalos ground-truth cuadro a cuadro
python scripts/etiquetar_video.py evaluacion/video01.mp4 --escenario a --espejo

# 3) Ejecutar evaluación con ablación (genera evaluacion/reporte.md y evaluacion/reporte.json)
python scripts/evaluar_sistema.py --espejo --prioridad-alta
```

También puede verificar el rendimiento y el aspecto visual del HUD sin cámara usando datos sintéticos:

```powershell
python scripts/vista_previa_hud.py capturas/hud_prueba.png
```

---

## Resolución de problemas

| Síntoma | Causa probable y solución |
| :--- | :--- |
| `No se pudo abrir la cámara 0` | Otra app está usando la cámara o faltan permisos del SO; pruebe `--fuente 1`. |
| Lateralidad invertida (`IZQ`/`DER`) | Agregue `--espejo` con cámara frontal. Si persiste, ajuste `LATERALIDAD_TASKS_INVERTIDA` en `configuracion.py`. |
| Mano perdida al agarrar por detrás | Muestre brevemente la mano antes de envolver el objeto; una vez en `ACTIVO`, el sistema tolera hasta `3 s` con la mano oculta. |
| FPS bajos en equipos sin GPU | Use `--imgsz 320 --saltar-inferencia 2 --prioridad-alta` o `--sin-reconocimiento`. |
| Latencia irregular en GPU AMD (ROCm) | Verifique que `ROCM_DESACTIVAR_MIOPEN = True` esté activo en `configuracion.py`. |
| El objeto no pasa a `EN MANO` | Requiere segmentación de YOLO y ≥ 2 landmarks en contacto; acérquelo a la cámara y mejore contraste con el fondo. |
| Sprite no coincide con el objeto | Espere ~0.5 s a que CLIP muestre `CLIP LISTO`; use `N` para rotar el Top-4 o `M` para cambiar a modo `VIVO`. |
| Sin internet en primer arranque | Copie manualmente `yolo11m-seg.pt` (o `yolov8n-seg.pt`) y `hand_landmarker.task` dentro de `modelos/`. |
| Error al abrir puerto serial | Verifique nombre del puerto (`COM3`, `/dev/ttyUSB0`), cable USB y que el monitor serial no esté ocupado. |

---

## Autoría y licencia

Desarrollado por **Brayan Alejandro Muñoz Pérez** ([@Bamp100310](https://github.com/Bamp100310)), **Joan Sebastian Roberto Puerto** ([@JoanSebastianR](https://github.com/JoanSebastianR)) y **Edinson Sanchez Fuentes** ([@Fuentesadmin2021](https://github.com/Fuentesadmin2021)) como proyecto final del curso **Inteligencia Artificial & Mini Robots** — Universidad Nacional de Colombia.

Distribuido bajo licencia **MIT**. Consulte [LICENSE](LICENSE) para más detalles.
