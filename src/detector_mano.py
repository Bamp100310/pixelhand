"""Detector de mano: MediaPipe + lateralidad + pose 3D + cinemática (RF-02, sección 5.1).

El adaptador interno soporta tanto la API heredada ``mediapipe.solutions.hands``
como ``mediapipe.tasks.vision.HandLandmarker`` (descargando el modelo ``.task``
automáticamente si falta).
"""
from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import configuracion as cfg
from src.modelos_datos import EstadoMano


class ErrorRecurso(RuntimeError):
    """Error accionable por recurso faltante (modelo, cámara, puerto...)."""


# ---------------------------------------------------------------------------
# Matemática pura (probada en tests/test_nucleo.py)
# ---------------------------------------------------------------------------
def signo_lateralidad(etiqueta_cruda: str) -> int:
    """s de la sección 5.1 a partir de la etiqueta *cruda* de MediaPipe.

    La etiqueta cruda describe la quiralidad geométrica de la mano tal como
    aparece en la imagen procesada, que es exactamente lo que determina el
    sentido de v1 x v2. Por eso s se calcula con ella (y no con la etiqueta
    corregida por espejado, que describe la mano real del usuario).
    """
    return 1 if etiqueta_cruda == "Right" else -1


def corregir_lateralidad(etiqueta_cruda: str, espejado: bool, invertida: bool = False) -> str:
    """Mano real del usuario a partir de la etiqueta cruda.

    MediaPipe asume imagen tipo selfie; sin espejado las etiquetas se intercambian.
    ``invertida`` compensa backends que entregan la etiqueta al revés (MediaPipe Tasks).
    """
    if etiqueta_cruda not in ("Left", "Right"):
        return etiqueta_cruda
    cambiar = (not espejado) != invertida
    if not cambiar:
        return etiqueta_cruda
    return "Left" if etiqueta_cruda == "Right" else "Right"


def base_palma(p0: np.ndarray, p5: np.ndarray, p17: np.ndarray, signo: int) -> np.ndarray:
    """Matriz R = [u_x | u_y | u_z] (columnas) de la base ortonormal derecha de la palma."""
    eps = cfg.EPSILON
    v1 = np.asarray(p5, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
    v2 = np.asarray(p17, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
    # max(||v||, eps) cumple el papel de +eps (evitar /0) y deja vectores exactamente unitarios.
    ux = v1 / max(float(np.linalg.norm(v1)), eps)
    normal = np.cross(v1, v2)
    uz = signo * normal / max(float(np.linalg.norm(normal)), eps)
    uz = uz - np.dot(uz, ux) * ux          # robustez numérica (ya es ortogonal en teoría)
    uz /= max(float(np.linalg.norm(uz)), eps)
    uy = np.cross(uz, ux)
    return np.stack([ux, uy, uz], axis=1)


def rotacion_a_euler(r: np.ndarray) -> tuple[float, float, float]:
    """Ángulos (yaw, pitch, roll) en grados con convención Z-Y-X."""
    r31 = float(r[2, 0])
    pitch = math.asin(max(-1.0, min(1.0, -r31)))
    if abs(r31) > cfg.UMBRAL_BLOQUEO_CARDAN:
        roll = 0.0
        yaw = math.atan2(-float(r[0, 1]), float(r[1, 1]))
    else:
        roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def euler_a_rotacion(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """R = Rz(yaw) Ry(pitch) Rx(roll), ángulos en grados."""
    y, p, r = (math.radians(a) for a in (yaw, pitch, roll))
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return rz @ ry @ rx


def escala_palma(landmarks_px: np.ndarray) -> float:
    """sigma_t: perímetro medio del triángulo (0, 5, 17) en píxeles."""
    l0, l5, l17 = (landmarks_px[i].astype(np.float64) for i in (0, 5, 17))
    return float(
        (np.linalg.norm(l0 - l5) + np.linalg.norm(l0 - l17) + np.linalg.norm(l5 - l17)) / 3.0
    )


def centro_palma(landmarks_px: np.ndarray) -> tuple[int, int]:
    c = landmarks_px[list(cfg.INDICES_PALMA)].astype(np.float64).mean(axis=0)
    return int(round(c[0])), int(round(c[1]))


def proyectar_ejes(
    centro: tuple[int, int], rotacion: np.ndarray, longitud: float = cfg.LONGITUD_EJES_PX
) -> list[tuple[int, int]]:
    """Extremos 2D de los ejes (X, Y, Z) proyectados ortográficamente desde la palma."""
    xh, yh = centro
    return [
        (int(round(xh + longitud * rotacion[0, k])), int(round(yh + longitud * rotacion[1, k])))
        for k in range(3)
    ]


class FiltroVelocidad:
    """EMA de (v_x, v_y, v_z) con reinicio tras pérdidas largas de la mano."""

    def __init__(self, alfa: float = cfg.ALFA_EMA_VELOCIDAD,
                 tiempo_reinicio: float = cfg.TIEMPO_REINICIO_FILTRO) -> None:
        self.alfa = alfa
        self.tiempo_reinicio = tiempo_reinicio
        self.reiniciar()

    def reiniciar(self) -> None:
        self.velocidad = np.zeros(3, dtype=np.float64)
        self._previa: Optional[tuple[float, float, float]] = None
        self._tiempo_sin_mano = 0.0

    def perder(self, dt: float) -> None:
        self._tiempo_sin_mano += dt
        if self._tiempo_sin_mano > self.tiempo_reinicio:
            self.reiniciar()

    def actualizar(self, x: float, y: float, sigma: float, dt: float) -> tuple[float, float, float]:
        self._tiempo_sin_mano = 0.0
        muestra = (float(x), float(y), math.log(max(sigma, cfg.EPSILON)))
        if self._previa is not None:
            dt_ef = max(dt, cfg.DT_MINIMO)
            inst = np.array([(muestra[k] - self._previa[k]) / dt_ef for k in range(3)])
            self.velocidad = self.alfa * inst + (1.0 - self.alfa) * self.velocidad
        self._previa = muestra
        return tuple(float(v) for v in self.velocidad)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Adaptador MediaPipe
# ---------------------------------------------------------------------------
@dataclass
class _ManoCruda:
    normalizados: np.ndarray   # (21, 2) en [0, 1]
    mundo: np.ndarray          # (21, 3) metros
    etiqueta: str
    puntaje: float


def asegurar_modelo_mano(ruta: Path) -> Path:
    """Descarga ``hand_landmarker.task`` si no existe (una sola vez)."""
    if ruta.exists() and ruta.stat().st_size > 0:
        return ruta
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_suffix(".descargando")
    try:
        print(f"[PixelHand] Descargando modelo de mano en {ruta} ...")
        urllib.request.urlretrieve(cfg.URL_MODELO_MANO, temporal)
        temporal.replace(ruta)
    except Exception as exc:  # pragma: no cover - depende de la red
        temporal.unlink(missing_ok=True)
        raise ErrorRecurso(
            f"No se encontró '{ruta.name}' y no fue posible descargarlo ({exc}). "
            f"Descárguelo manualmente desde {cfg.URL_MODELO_MANO} y guárdelo en {ruta.parent}."
        ) from exc
    return ruta


class _BackendTasks:
    def __init__(self, ruta_modelo: Path, manos: int) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        opciones = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(asegurar_modelo_mano(ruta_modelo))),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=manos,
            min_hand_detection_confidence=cfg.MANO_CONF_DETECCION,
            min_hand_presence_confidence=cfg.MANO_CONF_PRESENCIA,
            min_tracking_confidence=cfg.MANO_CONF_SEGUIMIENTO,
        )
        self._detector = vision.HandLandmarker.create_from_options(opciones)
        self._ts_ms = 0

    def procesar(self, rgb: np.ndarray, dt: float) -> list[_ManoCruda]:
        self._ts_ms += max(1, int(round(dt * 1000)))
        imagen = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._detector.detect_for_video(imagen, self._ts_ms)
        manos = []
        for i, lms in enumerate(res.hand_landmarks):
            mundo = res.hand_world_landmarks[i]
            cat = res.handedness[i][0]
            manos.append(_ManoCruda(
                np.array([(p.x, p.y) for p in lms], dtype=np.float32),
                np.array([(p.x, p.y, p.z) for p in mundo], dtype=np.float32),
                cat.category_name, float(cat.score),
            ))
        return manos

    def cerrar(self) -> None:
        self._detector.close()


class _BackendSolutions:  # pragma: no cover - depende de la versión instalada
    def __init__(self, manos: int) -> None:
        import mediapipe as mp

        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=manos, model_complexity=1,
            min_detection_confidence=cfg.MANO_CONF_DETECCION,
            min_tracking_confidence=cfg.MANO_CONF_SEGUIMIENTO,
        )

    def procesar(self, rgb: np.ndarray, dt: float) -> list[_ManoCruda]:
        res = self._hands.process(rgb)
        if not res.multi_hand_landmarks:
            return []
        manos = []
        for i, lms in enumerate(res.multi_hand_landmarks):
            mundo = res.multi_hand_world_landmarks[i]
            cat = res.multi_handedness[i].classification[0]
            manos.append(_ManoCruda(
                np.array([(p.x, p.y) for p in lms.landmark], dtype=np.float32),
                np.array([(p.x, p.y, p.z) for p in mundo.landmark], dtype=np.float32),
                cat.label, float(cat.score),
            ))
        return manos

    def cerrar(self) -> None:
        self._hands.close()


class _Ranura:
    """Asocia cada mano física a su propio filtro de velocidad entre frames."""

    def __init__(self) -> None:
        self.filtro = FiltroVelocidad()
        self.centro: Optional[tuple[int, int]] = None
        self.sin_ver = 0.0


class DetectorMano:
    """Entrega una lista de :class:`EstadoMano` por frame (ordenada por confianza)."""

    def __init__(self, espejado: bool, manos_maximas: int = cfg.MANOS_MAXIMAS,
                 ruta_modelo: Optional[Path] = None, invertir_lateralidad: bool = False) -> None:
        import mediapipe as mp

        self.espejado = espejado
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._backend = _BackendSolutions(manos_maximas)
            self.backend = "mediapipe.solutions"
            invertida = False
        else:
            self._backend = _BackendTasks(ruta_modelo or cfg.DIR_MODELOS / cfg.MODELO_MANO,
                                          manos_maximas)
            self.backend = "mediapipe.tasks"
            invertida = cfg.LATERALIDAD_TASKS_INVERTIDA
        self._invertida = invertida != invertir_lateralidad
        self._ranuras = [_Ranura() for _ in range(manos_maximas)]

    def _asignar_ranuras(self, centros: list[tuple[int, int]], diagonal: float) -> list[_Ranura]:
        libres = list(self._ranuras)
        asignadas: list[Optional[_Ranura]] = [None] * len(centros)
        pares = []
        for i, c in enumerate(centros):
            for r in libres:
                if r.centro is not None:
                    pares.append((math.hypot(c[0] - r.centro[0], c[1] - r.centro[1]), i, r))
        for dist, i, r in sorted(pares, key=lambda x: x[0]):
            if asignadas[i] is None and r in libres and dist < 0.25 * diagonal:
                asignadas[i] = r
                libres.remove(r)
        for i in range(len(centros)):
            if asignadas[i] is None:
                r = libres.pop(0)
                r.filtro.reiniciar()
                asignadas[i] = r
        return asignadas  # type: ignore[return-value]

    def procesar(self, frame_bgr: np.ndarray, dt: float) -> list[EstadoMano]:
        alto, ancho = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        crudas = sorted(self._backend.procesar(rgb, dt), key=lambda m: -m.puntaje)[:len(self._ranuras)]
        lms = []
        for mano in crudas:
            lm_px = np.empty((21, 2), dtype=np.int32)
            lm_px[:, 0] = np.clip(np.round(mano.normalizados[:, 0] * ancho), 0, ancho - 1)
            lm_px[:, 1] = np.clip(np.round(mano.normalizados[:, 1] * alto), 0, alto - 1)
            lms.append(lm_px)
        centros = [centro_palma(lm) for lm in lms]
        ranuras = self._asignar_ranuras(centros, math.hypot(ancho, alto))
        usadas = set(map(id, ranuras))
        for r in self._ranuras:
            if id(r) not in usadas:
                r.filtro.perder(dt)
                r.sin_ver += dt
                if r.sin_ver > cfg.TIEMPO_REINICIO_FILTRO:
                    r.centro = None
        estados = []
        for mano, lm_px, centro, ranura in zip(crudas, lms, centros, ranuras):
            rot = base_palma(mano.mundo[0], mano.mundo[5], mano.mundo[17],
                             signo_lateralidad(mano.etiqueta)).astype(np.float32)
            sigma = escala_palma(lm_px)
            velocidad = ranura.filtro.actualizar(centro[0], centro[1], sigma, dt)
            ranura.centro, ranura.sin_ver = centro, 0.0
            estados.append(EstadoMano(
                detectada=True,
                lateralidad=corregir_lateralidad(mano.etiqueta, self.espejado, self._invertida),
                centro_px=centro,
                landmarks_px=lm_px,
                landmarks_mundo=mano.mundo,
                matriz_rotacion=rot,
                euler_grados=rotacion_a_euler(rot),
                velocidad_3d=velocidad,
                escala_palma_px=sigma,
                confianza=mano.puntaje,
            ))
        return estados

    def cerrar(self) -> None:
        self._backend.cerrar()
