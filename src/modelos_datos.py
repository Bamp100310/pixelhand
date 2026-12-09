"""Contratos de datos (DTOs) y enumeraciones compartidas entre módulos.

Los arreglos NumPy contenidos se consideran de solo lectura por convención.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class EstadoContacto(Enum):
    INACTIVO = "SIN CONTACTO"
    VALIDANDO = "VALIDANDO"
    ACTIVO = "EN MANO"
    RETENIENDO = "RETENIENDO"


class ModoPixelArt(Enum):
    VIVO = "VIVO"
    BANCO = "BANCO"


@dataclass(frozen=True)
class EstadoMano:
    detectada: bool
    lateralidad: str = ""                             # "Left" / "Right", ya corregida por espejado
    centro_px: Optional[tuple[int, int]] = None
    landmarks_px: Optional[np.ndarray] = None         # Forma (21, 2), dtype=int32
    landmarks_mundo: Optional[np.ndarray] = None      # Forma (21, 3), dtype=float32, metros
    matriz_rotacion: Optional[np.ndarray] = None      # Forma (3, 3), dtype=float32
    euler_grados: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (yaw, pitch, roll)
    velocidad_3d: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (px/s, px/s, 1/s)
    escala_palma_px: float = 0.0
    confianza: float = 0.0

    @staticmethod
    def no_detectada() -> "EstadoMano":
        return EstadoMano(False)


@dataclass(frozen=True)
class ObjetoDetectado:
    id_seguimiento: Optional[int]
    id_clase: int
    nombre_clase: str
    confianza: float
    caja_xyxy: tuple[int, int, int, int]
    centro_px: tuple[int, int]
    mascara_binaria: np.ndarray       # Forma (H, W), dtype=uint8 (0 o 1)
    angulo_grados: Optional[float]    # Orientación 2D; None si es indefinida


@dataclass(frozen=True)
class ResultadoContacto:
    estado: EstadoContacto
    objeto_activo: Optional[ObjetoDetectado]
    landmarks_en_contacto: int
    distancia_normalizada: float
    velocidad_objeto_px: tuple[float, float]
    coherencia_movimiento: bool
    # Campos adicionales (con valor por defecto) para la visualización
    objeto_candidato: Optional[ObjetoDetectado] = None
    progreso_activacion: float = 0.0  # t_on / T_act en VALIDANDO, 1.0 en ACTIVO
    progreso_perdida: float = 0.0     # t_off / T_perd en RETENIENDO
    contacto_geometrico: bool = False
    indices_contacto: tuple[int, ...] = ()
    mano_oculta: bool = False          # contacto sostenido con la mano tapada por el objeto
    indice_mano: int = 0               # mano (en la lista del frame) que sostiene el objeto


@dataclass(frozen=True)
class ResultadoPixelArt:
    sprite_rgba: Optional[np.ndarray] # Forma (S, S, 4), dtype=uint8
    origen: str                       # "VIVO", "BANCO", "FALLBACK_VIVO" o "VACIO"
    paleta_activa: str
    resolucion: int
    clase_asociada: str
    nombre_sprite: str = ""           # nombre de la entrada del banco (o de la clase)
    indice_banco: int = -1            # índice en el banco masivo (-1 si no aplica)
    alternativa: int = 0              # coincidencia mostrada (tecla N)
    coincidencias: tuple = ()         # ((nombre, sprite_rgba), ...) para la vitrina
    metodo: str = ""                  # "VISUAL" (CLIP), "CLASE" (etiqueta YOLO) o "USUARIO"
    certeza: float = 0.0              # probabilidad del reconocimiento visual


@dataclass(frozen=True)
class ComandoServovisual:
    dx_px: int
    dy_px: int
    error_norm: tuple[float, float]   # (ex, ey)
    cmd_pan: float                    # Velocidad normalizada en [-1.0, 1.0]
    cmd_tilt: float                   # Velocidad normalizada en [-1.0, 1.0]
    direccion: str                    # CENTRADO, IZQUIERDA, DERECHA, ARRIBA, ABAJO, ESPERANDO, RETENIENDO
    activo: bool


COMANDO_NULO = ComandoServovisual(0, 0, (0.0, 0.0), 0.0, 0.0, "ESPERANDO", False)
