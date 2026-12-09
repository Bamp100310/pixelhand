"""Segmentación + seguimiento de instancias con YOLO-seg (YOLO11m-seg GPU / YOLOv8n-seg CPU) y ByteTrack (RF-03, sección 5.5)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import configuracion as cfg
from src.detector_mano import ErrorRecurso
from src.modelos_datos import ObjetoDetectado


# ---------------------------------------------------------------------------
# Matemática pura
# ---------------------------------------------------------------------------
def orientacion_mascara(mascara: np.ndarray) -> tuple[Optional[float], Optional[tuple[int, int]]]:
    """Ángulo del eje principal (grados, sistema de imagen) y centroide por momentos.

    Devuelve ``(None, centro)`` si el objeto es casi circular
    (relación de autovalores < ``RELACION_AUTOVALORES_MIN``).
    """
    m = cv2.moments(mascara, binaryImage=True)
    if m["m00"] <= 0:
        return None, None
    centro = (int(round(m["m10"] / m["m00"])), int(round(m["m01"] / m["m00"])))
    mu20, mu02, mu11 = m["mu20"], m["mu02"], m["mu11"]
    traza = (mu20 + mu02) / 2.0
    radicando = math.sqrt(4.0 * mu11 * mu11 + (mu20 - mu02) ** 2) / 2.0
    l_mayor, l_menor = traza + radicando, traza - radicando
    if l_menor <= cfg.EPSILON or l_mayor / l_menor < cfg.RELACION_AUTOVALORES_MIN:
        return None, centro
    angulo = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    return math.degrees(angulo), centro


def mascaras_a_frame(datos: np.ndarray, forma_orig: tuple[int, int]) -> np.ndarray:
    """Reescala máscaras (N, h, w) del tensor letterbox al tamaño exacto del frame."""
    n, mh, mw = datos.shape
    alto, ancho = forma_orig
    ganancia = min(mh / alto, mw / ancho)
    pad_x = (mw - ancho * ganancia) / 2.0
    pad_y = (mh - alto * ganancia) / 2.0
    x0, y0 = int(round(pad_x - 0.1)), int(round(pad_y - 0.1))
    x1, y1 = int(round(mw - pad_x + 0.1)), int(round(mh - pad_y + 0.1))
    salida = np.zeros((n, alto, ancho), dtype=np.uint8)
    for i in range(n):
        recorte = datos[i, y0:y1, x0:x1]
        escalada = cv2.resize(recorte, (ancho, alto), interpolation=cv2.INTER_LINEAR)
        salida[i] = (escalada > cfg.UMBRAL_MASCARA).astype(np.uint8)
    return salida


def elegir_dispositivo() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # pragma: no cover
        pass
    return "cpu"


def _ajustar_backend_gpu(dispositivo: str) -> None:
    """Ajustes para inferencia en GPU.

    * Pocos hilos de CPU para PyTorch: con GPU apenas los usa y, si compiten con
      MediaPipe u otros procesos, retrasan el lanzamiento de kernels.
    * En PyTorch-ROCm, MIOpen elige kernels con mediciones inestables en Windows
      (latencias de 40-120 ms); los kernels nativos de PyTorch son estables.
    """
    if dispositivo == "cpu":
        return
    try:
        import torch

        torch.set_num_threads(cfg.HILOS_TORCH_GPU)
        if dispositivo == "cuda" and cfg.ROCM_DESACTIVAR_MIOPEN and getattr(torch.version, "hip", None):
            torch.backends.cudnn.enabled = False
    except Exception:  # pragma: no cover
        pass


class DetectorObjetos:
    """Encapsula YOLO-seg + ByteTrack. Excluye la clase ``person``."""

    def __init__(self, ruta_modelo: Optional[Path] = None, imgsz: Optional[int] = None,
                 conf: float = cfg.TAU_CONFIANZA, dispositivo: Optional[str] = None,
                 saltar_inferencia: int = 1) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise ErrorRecurso("Falta 'ultralytics'. Ejecute: pip install -r requirements.txt") from exc

        self.dispositivo = dispositivo or elegir_dispositivo()
        _ajustar_backend_gpu(self.dispositivo)
        por_defecto = cfg.MODELO_YOLO if self.dispositivo == "cpu" else cfg.MODELO_YOLO_GPU
        ruta = Path(ruta_modelo or cfg.DIR_MODELOS / por_defecto)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Ultralytics descarga automáticamente los pesos oficiales si la ruta no existe.
            self._modelo = YOLO(str(ruta))
        except Exception as exc:
            raise ErrorRecurso(
                f"No se pudo cargar el modelo '{ruta}'. Verifique la conexión para la descarga "
                f"inicial o copie manualmente los pesos en {ruta.parent}. Detalle: {exc}"
            ) from exc
        if getattr(self._modelo, "task", "segment") != "segment":
            raise ErrorRecurso(f"El modelo '{ruta.name}' no es de segmentación (use un '*-seg.pt').")

        self.imgsz = imgsz or (cfg.IMGSZ_CPU if self.dispositivo == "cpu" else cfg.IMGSZ_GPU)
        self.conf = conf
        self.saltar = max(1, int(saltar_inferencia))
        self.nombres: dict[int, str] = dict(self._modelo.names)
        self._clases = [c for c in self.nombres if c != cfg.CLASE_EXCLUIDA]
        self._contador = 0
        self._ultimas: list[ObjetoDetectado] = []
        self.frescas = False
        self.nombre_modelo = ruta.name

    def calentar(self, forma: tuple[int, int]) -> None:
        """Primera inferencia (compila kernels) para no penalizar el primer frame real."""
        vacio = np.zeros((forma[0], forma[1], 3), dtype=np.uint8)
        self._modelo.predict(vacio, imgsz=self.imgsz, device=self.dispositivo, verbose=False,
                             classes=self._clases, conf=self.conf)

    def procesar(self, frame_bgr: np.ndarray) -> list[ObjetoDetectado]:
        """Ejecuta la inferencia cada ``saltar`` frames; en los demás reutiliza la última."""
        self._contador += 1
        if self._contador > 1 and (self._contador - 1) % self.saltar != 0:
            self.frescas = False
            return self._ultimas
        self.frescas = True
        # El tracker recibe también detecciones débiles (ByteTrack las usa en su 2.ª asociación);
        # a la salida sólo quedan tracks confirmados o detecciones con confianza >= tau_conf.
        resultados = self._modelo.track(
            frame_bgr, persist=True, tracker=cfg.TRACKER, imgsz=self.imgsz, conf=cfg.CONF_TRACKER,
            classes=self._clases, device=self.dispositivo, verbose=False,
        )
        self._ultimas = self._convertir(resultados[0], frame_bgr.shape[:2])
        return self._ultimas

    def _convertir(self, res, forma: tuple[int, int]) -> list[ObjetoDetectado]:
        if res.boxes is None or len(res.boxes) == 0 or res.masks is None:
            return []
        cajas = res.boxes.xyxy.cpu().numpy()
        clases = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()
        ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else None
        mascaras = mascaras_a_frame(res.masks.data.float().cpu().numpy(), forma)
        alto, ancho = forma
        objetos = []
        for i in range(len(cajas)):
            if clases[i] == cfg.CLASE_EXCLUIDA:
                continue
            if ids is None and confs[i] < self.conf:
                continue
            x0, y0, x1, y1 = (int(round(v)) for v in cajas[i])
            x0, x1 = max(0, x0), min(ancho - 1, x1)
            y0, y1 = max(0, y0), min(alto - 1, y1)
            mascara = mascaras[i]
            if not mascara.any():
                continue
            angulo, centro = orientacion_mascara(mascara)
            if centro is None:
                centro = ((x0 + x1) // 2, (y0 + y1) // 2)
            objetos.append(ObjetoDetectado(
                id_seguimiento=int(ids[i]) if ids is not None else None,
                id_clase=int(clases[i]),
                nombre_clase=self.nombres.get(int(clases[i]), str(clases[i])),
                confianza=float(confs[i]),
                caja_xyxy=(x0, y0, x1, y1),
                centro_px=centro,
                mascara_binaria=mascara,
                angulo_grados=angulo,
            ))
        return objetos


class DetectorAsincrono:
    """Ejecuta :class:`DetectorObjetos` en un hilo propio, en paralelo con MediaPipe y el HUD.

    ``procesar`` entrega el frame más reciente al hilo (descartando los atrasados) y devuelve
    las últimas detecciones disponibles; ``frescas`` indica si llegaron resultados nuevos desde
    la llamada anterior (el validador acumula dt mientras tanto). Las máscaras pueden tener un
    frame de retraso respecto a la mano, cubierto de sobra por la dilatación de contacto.
    La evaluación offline usa el detector síncrono para ser determinista.
    """

    def __init__(self, detector: DetectorObjetos) -> None:
        import threading

        self._det = detector
        self._cond = threading.Condition()
        self._pendiente: Optional[np.ndarray] = None
        self._ultimas: list[ObjetoDetectado] = []
        self._nuevas = False
        self._error: Optional[BaseException] = None
        self._activo = True
        self.frescas = False
        self.latencia_ms = 0.0
        self._hilo = threading.Thread(target=self._bucle, name="yolo", daemon=True)
        self._hilo.start()

    def __getattr__(self, nombre):  # nombre_modelo, dispositivo, imgsz, calentar...
        return getattr(self._det, nombre)

    def _bucle(self) -> None:
        import time

        while True:
            with self._cond:
                while self._activo and self._pendiente is None:
                    self._cond.wait()
                if not self._activo:
                    return
                frame, self._pendiente = self._pendiente, None
            try:
                t0 = time.perf_counter()
                objetos = self._det.procesar(frame)
                self.latencia_ms = (time.perf_counter() - t0) * 1000.0
            except BaseException as exc:  # se relanza en el hilo principal
                with self._cond:
                    self._error = exc
                return
            with self._cond:
                self._ultimas, self._nuevas = objetos, True

    def procesar(self, frame_bgr: np.ndarray) -> list[ObjetoDetectado]:
        with self._cond:
            if self._error is not None:
                raise self._error
            self._pendiente = frame_bgr
            self._cond.notify()
            self.frescas, self._nuevas = self._nuevas, False
            return self._ultimas

    def cerrar(self) -> None:
        with self._cond:
            self._activo = False
            self._cond.notify()
        self._hilo.join(timeout=2.0)
