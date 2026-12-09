"""Captura de video (webcam o archivo) con espejado opcional y dt real (RF-01)."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import configuracion as cfg
from src.detector_mano import ErrorRecurso


class FuenteVideo:
    """Entrega ``(frame_bgr, frame_crudo, dt)``.

    * Cámara: un hilo lee continuamente para que la inferencia no espere al
      sensor; ``dt`` es el intervalo real entre cuadros procesados.
    * Archivo: lectura secuencial determinista con ``dt = 1 / fps_del_video``.
    """

    def __init__(self, fuente: str, espejo: bool = False, ancho: int = cfg.CAPTURA_ANCHO,
                 alto: int = cfg.CAPTURA_ALTO, fps: int = cfg.CAPTURA_FPS, bucle: bool = False) -> None:
        self.espejo = espejo
        self.bucle = bucle
        self.es_camara = fuente.isdigit()
        if self.es_camara:
            indice = int(fuente)
            api = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
            self._cap = cv2.VideoCapture(indice, api)
            if not self._cap.isOpened():
                self._cap = cv2.VideoCapture(indice)
            if not self._cap.isOpened():
                raise ErrorRecurso(
                    f"No se pudo abrir la cámara {indice}. Verifique que esté conectada, que otra "
                    "aplicación no la esté usando y los permisos de cámara del sistema; pruebe --fuente 1."
                )
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
            self._cap.set(cv2.CAP_PROP_FPS, fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.descripcion = f"CAM {indice}"
        else:
            ruta = Path(fuente)
            if not ruta.exists():
                raise ErrorRecurso(f"No existe el archivo de video '{ruta}'.")
            self._cap = cv2.VideoCapture(str(ruta))
            if not self._cap.isOpened():
                raise ErrorRecurso(f"OpenCV no pudo abrir '{ruta}' (¿códec no soportado?).")
            self.descripcion = ruta.name
        self.fps_nominal = float(self._cap.get(cv2.CAP_PROP_FPS)) or float(fps)
        if not (1.0 <= self.fps_nominal <= 240.0):
            self.fps_nominal = float(fps)
        ok, primero = self._cap.read()
        if not ok or primero is None:
            raise ErrorRecurso(f"La fuente '{fuente}' no entregó ningún cuadro.")
        self.alto, self.ancho = primero.shape[:2]
        self.descripcion += f" {self.ancho}X{self.alto}"
        self._pendiente: Optional[np.ndarray] = primero
        self._t_previo: Optional[float] = None
        self._activo = True
        self._ultimo: Optional[np.ndarray] = None
        self._nuevo = threading.Event()
        self._candado = threading.Lock()
        self._error: Optional[str] = None
        self.indice_frame = 0
        if self.es_camara:
            self._ultimo = primero
            self._nuevo.set()
            self._pendiente = None
            self._hilo = threading.Thread(target=self._leer_continuo, daemon=True)
            self._hilo.start()

    def _leer_continuo(self) -> None:
        fallos = 0
        while self._activo:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                fallos += 1
                if fallos > 30:
                    self._error = "La cámara dejó de entregar cuadros (¿se desconectó?)."
                    self._nuevo.set()
                    return
                time.sleep(0.01)
                continue
            fallos = 0
            with self._candado:
                self._ultimo = frame
            self._nuevo.set()

    def leer(self) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
        """Siguiente cuadro o ``None`` al terminar el archivo."""
        if self.es_camara:
            if not self._nuevo.wait(timeout=3.0):
                raise ErrorRecurso("La cámara no entrega cuadros desde hace 3 s (¿se desconectó?).")
            if self._error:
                raise ErrorRecurso(self._error)
            with self._candado:
                crudo = self._ultimo
                self._nuevo.clear()
            ahora = time.perf_counter()
            dt = (1.0 / self.fps_nominal) if self._t_previo is None else ahora - self._t_previo
            self._t_previo = ahora
        else:
            if self._pendiente is not None:
                crudo, self._pendiente = self._pendiente, None
            else:
                ok, crudo = self._cap.read()
                if not ok or crudo is None:
                    if not self.bucle:
                        return None
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, crudo = self._cap.read()
                    if not ok or crudo is None:
                        return None
            dt = 1.0 / self.fps_nominal
        assert crudo is not None
        dt = min(max(dt, cfg.DT_MINIMO), cfg.DT_MAXIMO)
        self.indice_frame += 1
        frame = cv2.flip(crudo, 1) if self.espejo else crudo.copy()
        return frame, crudo, dt

    def cerrar(self) -> None:
        self._activo = False
        if self.es_camara and hasattr(self, "_hilo"):
            self._hilo.join(timeout=1.0)
        self._cap.release()
