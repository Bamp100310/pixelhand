"""Fuente única de verdad de PixelHand Servovisual.

Todos los umbrales, tiempos, rutas, paletas (en RGB), ganancias del controlador
y colores del tema visual viven aquí. Ningún otro módulo debe declarar
constantes mágicas.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
RAIZ_PROYECTO = Path(__file__).resolve().parent
DIR_MODELOS = RAIZ_PROYECTO / "modelos"
DIR_BANCO = RAIZ_PROYECTO / "banco_sprites"
DIR_EVALUACION = RAIZ_PROYECTO / "evaluacion"
ARCHIVO_INDICE_BANCO = "indice.json"
DIR_BANCO_EMOJI = DIR_BANCO / "emoji"       # banco masivo generado con scripts/construir_banco.py
FUENTE_EMOJI = Path("C:/Windows/Fonts/seguiemj.ttf")
RESOLUCION_BANCO = 64
UMBRAL_BUSQUEDA = 0.5             # puntaje mínimo para aceptar una coincidencia del buscador
RECONOCIMIENTO_VISUAL = True      # CLIP reordena el banco según lo que el objeto *parece*
PERIODO_RECONOCIMIENTO = 0.4      # s entre reconocimientos del mismo objeto
ALFA_RECONOCIMIENTO = 0.4         # promedio temporal de las probabilidades
UMBRAL_RECONOCIMIENTO = 0.12      # prob. mínima del primer resultado para confiar en CLIP
CONF_SESGO_YOLO = 0.5             # la clase YOLO sólo sesga si su confianza es >= este valor
SESGO_YOLO = 2.0                  # factor multiplicativo: p *= 1 + SESGO_YOLO * conf_yolo

MODELO_YOLO = "yolov8n-seg.pt"          # CPU: ligero (RNF-01)
MODELO_YOLO_GPU = "yolo11m-seg.pt"      # GPU: mucho mejor recall en objetos sostenidos (p. ej. celulares)
MODELO_MANO = "hand_landmarker.task"
URL_MODELO_MANO = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# ---------------------------------------------------------------------------
# Captura (RF-01)
# ---------------------------------------------------------------------------
CAPTURA_ANCHO = 640
CAPTURA_ALTO = 480
CAPTURA_FPS = 30
DT_MINIMO = 1e-3                  # s, cota inferior de dt (sección 5.1)
DT_MAXIMO = 0.25                  # s, evita saltos enormes tras pausas/bloqueos

# ---------------------------------------------------------------------------
# Detector de mano (RF-02, sección 5.1)
# ---------------------------------------------------------------------------
MANOS_MAXIMAS = 2
MANO_CONF_DETECCION = 0.4         # algo más permisivo: manos de perfil o agarrando
MANO_CONF_PRESENCIA = 0.4
MANO_CONF_SEGUIMIENTO = 0.4
# MediaPipe Tasks entrega la etiqueta Left/Right invertida respecto a la documentación
# (verificado con la cámara del usuario): se corrige aquí.
LATERALIDAD_TASKS_INVERTIDA = True
EPSILON = 1e-6
ALFA_EMA_VELOCIDAD = 0.35
TIEMPO_REINICIO_FILTRO = 0.3      # s sin mano antes de reiniciar el filtro EMA
LONGITUD_EJES_PX = 70             # L, longitud visual de los ejes proyectados
UMBRAL_BLOQUEO_CARDAN = 0.999
INDICES_PALMA = (0, 5, 9, 13, 17)  # centro de la palma
INDICES_CONTACTO = (0, 4, 5, 8, 9, 12, 13, 16, 17, 20)  # conjunto L_c
CONEXIONES_MANO = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

# ---------------------------------------------------------------------------
# Detector de objetos (RF-03)
# ---------------------------------------------------------------------------
TAU_CONFIANZA = 0.30
CONF_TRACKER = 0.10                # ByteTrack usa también detecciones débiles para no perder tracks
CLASE_EXCLUIDA = 0                # 'person' en COCO
IMGSZ_CPU = 416
IMGSZ_GPU = 640
TRACKER = "bytetrack.yaml"
UMBRAL_MASCARA = 0.5
RELACION_AUTOVALORES_MIN = 1.2    # por debajo, orientación indefinida
ROCM_DESACTIVAR_MIOPEN = True     # GPUs AMD (PyTorch-ROCm): latencia estable sin MIOpen
HILOS_TORCH_GPU = 2               # con GPU, pocos hilos de CPU evitan contención con MediaPipe

# ---------------------------------------------------------------------------
# Validador "objeto en mano" (RF-04, sección 5.2)
# ---------------------------------------------------------------------------
RADIO_DILATACION_PX = 12          # r_d
K_MIN_CONTACTO = 2                # K_min
TAU_DISTANCIA = 0.14              # tau_d
EXPANSION_CAJA = 0.15             # 15 %
V_MIN_MANO = 60.0                 # px/s
TAU_VELOCIDAD = 0.6               # tau_v
PESO_DISTANCIA = 0.6
PESO_CONFIANZA = 0.4
HISTORIAL_MIN_FRAMES = 2
UMBRAL_IOU = 0.3
T_ACTIVACION = 0.25               # s
T_PERDIDA = 0.5                   # s
T_OLVIDO_TRACK = 1.5              # s sin ver un track antes de descartar su historial
T_MEMORIA_CONTACTO = 1.0          # s: un objeto tocado hace poco sigue válido si la mano se oculta detrás
T_SIN_MANO = 3.0                  # s: objeto ACTIVO que sigue visible aunque no se vea ninguna mano

# ---------------------------------------------------------------------------
# Motor de pixel art (RF-05, sección 5.3)
# ---------------------------------------------------------------------------
RESOLUCIONES = (32, 48, 64, 128)
RESOLUCION_DEFECTO = 64
MARGEN_RECORTE = 0.10
UMBRAL_COBERTURA = 0.5
BETA_SUAVIZADO = 0.5
COLORES_ADAPTATIVA = 32           # paleta propia por objeto (k-means en CIELAB)
REALCE_SATURACION = 1.15          # estilo pixel art: color un poco más vivo
LIMPIAR_PIXELES_SUELTOS = True
TAMANO_SPRITE_HUD = 256

# Paletas declaradas en RGB (RNF-07)
PALETAS: dict[str, tuple[tuple[int, int, int], ...]] = {
    "PICO8_16": (
        (0, 0, 0), (29, 43, 83), (126, 37, 83), (0, 135, 81),
        (171, 82, 54), (95, 87, 79), (194, 195, 199), (255, 241, 232),
        (255, 0, 77), (255, 163, 0), (255, 236, 39), (0, 228, 54),
        (41, 173, 255), (131, 118, 156), (255, 119, 168), (255, 204, 170),
    ),
    "ENDESGA_32": tuple(
        tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[misc]
        for h in (
            "be4a2f", "d77643", "ead4aa", "e4a672", "b86f50", "733e39", "3e2731", "a22633",
            "e43b44", "f77622", "feae34", "fee761", "63c74d", "3e8948", "265c42", "193c3e",
            "124e89", "0099db", "2ce8f5", "ffffff", "c0cbdc", "8b9bb4", "5a6988", "3a4466",
            "262b44", "181425", "ff0044", "68386c", "b55088", "f6757a", "e8b796", "c28569",
        )
    ),
    "NEON_CRIPTA_16": (
        (13, 9, 20), (36, 24, 48), (68, 40, 64), (110, 60, 80),
        (46, 34, 26), (94, 64, 40), (150, 108, 64), (214, 180, 120),
        (240, 228, 200), (255, 64, 160), (255, 120, 60), (255, 200, 80),
        (60, 220, 230), (40, 120, 180), (70, 140, 80), (150, 200, 90),
    ),
    "GAMEBOY_4": ((15, 56, 15), (48, 98, 48), (139, 172, 15), (155, 188, 15)),
}
PALETA_ADAPTATIVA = "ADAPTATIVA_32"
PALETA_DEFECTO = PALETA_ADAPTATIVA

# ---------------------------------------------------------------------------
# Control servovisual (RF-06, sección 5.4)
# ---------------------------------------------------------------------------
ZONA_MUERTA = 0.08                # delta
KP_X = 0.8
KP_Y = 0.8
SIGNO_PAN = +1
SIGNO_TILT = -1
OMEGA_MAX_GRADOS = 90.0           # grados/s
THETA_MIN_GRADOS = 0.0
THETA_MAX_GRADOS = 180.0
THETA_INICIAL_GRADOS = 90.0
RAZON_CAMARA_VIRTUAL = 0.6        # r
VELOCIDAD_CAMARA_VIRTUAL = 400.0  # k_v, px/s
BAUDRATE_DEFECTO = 115200
FRECUENCIA_SERIAL_MAX = 30.0      # Hz

# ---------------------------------------------------------------------------
# Tema visual "Neon Cripta" (sólo presentación; colores en RGB)
# Inspiración: atardecer neón costero + cementerio artesanal de madera y velas.
# ---------------------------------------------------------------------------
LIENZO_ANCHO = 1280
LIENZO_ALTO = 720
NOMBRE_VENTANA = "PixelHand Servovisual"

TEMA: dict[str, tuple[int, int, int]] = {
    "noche": (13, 9, 20),
    "violeta_oscuro": (30, 20, 42),
    "violeta": (58, 34, 70),
    "piedra_1": (24, 20, 30),
    "piedra_2": (32, 26, 40),
    "piedra_3": (42, 34, 52),
    "madera_oscura": (46, 30, 22),
    "madera": (92, 60, 38),
    "madera_clara": (138, 94, 56),
    "hierro": (70, 70, 84),
    "hierro_claro": (130, 130, 150),
    "pergamino": (226, 200, 150),
    "pergamino_oscuro": (176, 142, 96),
    "tinta": (44, 26, 20),
    "hueso": (240, 230, 206),
    "rosa_neon": (255, 56, 160),
    "rosa_suave": (255, 140, 200),
    "naranja_ocaso": (255, 120, 60),
    "oro": (255, 204, 72),
    "cian_neon": (56, 228, 236),
    "lila": (190, 140, 255),
    "azul_profundo": (34, 90, 160),
    "musgo": (96, 168, 86),
    "rojo_sangre": (210, 40, 60),
    "vela": (255, 236, 160),
    "llama": (255, 150, 40),
    "eje_x": (255, 70, 90),
    "eje_y": (90, 255, 120),
    "eje_z": (70, 150, 255),
}
CIELO_OCASO: tuple[tuple[int, int, int], ...] = (
    (22, 12, 40), (40, 16, 64), (72, 20, 88), (118, 26, 110),
    (170, 34, 120), (218, 56, 118), (246, 96, 100), (255, 140, 84), (255, 186, 92),
)
MOSTRAR_EJES = False              # ejes 3D de la mano (tecla X)
DURACION_TOAST = 2.6              # s
DURACION_ANUNCIO = 1.4            # s
FILTROS_CAMARA = ("CREPUSCULO", "NORMAL", "RETRO")
