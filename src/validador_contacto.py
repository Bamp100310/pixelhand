"""Precondición "objeto en mano": contacto + coherencia de movimiento + FSM temporal (RF-04, 5.2)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence, Union

import cv2
import numpy as np

import configuracion as cfg
from src.modelos_datos import EstadoContacto, EstadoMano, ObjetoDetectado, ResultadoContacto


# ---------------------------------------------------------------------------
# Funciones puras
# ---------------------------------------------------------------------------
def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


_KERNELS: dict[int, np.ndarray] = {}


def _kernel_circular(radio: int) -> np.ndarray:
    if radio not in _KERNELS:
        _KERNELS[radio] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radio + 1, 2 * radio + 1))
    return _KERNELS[radio]


def landmarks_en_contacto(mascara: np.ndarray, caja: tuple[int, int, int, int],
                          landmarks_px: np.ndarray, radio: int = cfg.RADIO_DILATACION_PX,
                          indices: tuple[int, ...] = cfg.INDICES_CONTACTO) -> list[int]:
    """Índices de L_c dentro de la máscara dilatada (dilatación sólo en la caja ampliada)."""
    alto, ancho = mascara.shape[:2]
    x0, y0 = max(0, caja[0] - radio), max(0, caja[1] - radio)
    x1, y1 = min(ancho, caja[2] + radio + 1), min(alto, caja[3] + radio + 1)
    if x1 <= x0 or y1 <= y0:
        return []
    roi = cv2.dilate(mascara[y0:y1, x0:x1], _kernel_circular(radio))
    dentro = []
    for i in indices:
        x, y = int(landmarks_px[i][0]), int(landmarks_px[i][1])
        if x0 <= x < x1 and y0 <= y < y1 and roi[y - y0, x - x0]:
            dentro.append(i)
    return dentro


def contar_contacto(mascara: np.ndarray, caja: tuple[int, int, int, int],
                    landmarks_px: np.ndarray, radio: int = cfg.RADIO_DILATACION_PX,
                    indices: tuple[int, ...] = cfg.INDICES_CONTACTO) -> int:
    """c_i de la sección 5.2."""
    return len(landmarks_en_contacto(mascara, caja, landmarks_px, radio, indices))


def caja_expandida(caja: tuple[int, int, int, int], factor: float = cfg.EXPANSION_CAJA
                   ) -> tuple[float, float, float, float]:
    w, h = caja[2] - caja[0], caja[3] - caja[1]
    return (caja[0] - factor * w / 2, caja[1] - factor * h / 2,
            caja[2] + factor * w / 2, caja[3] + factor * h / 2)


def contacto_geometrico(c_i: int, d_i: float, centro_mano: tuple[int, int],
                        caja: tuple[int, int, int, int]) -> bool:
    bx0, by0, bx1, by1 = caja_expandida(caja)
    dentro = bx0 <= centro_mano[0] <= bx1 and by0 <= centro_mano[1] <= by1
    return c_i >= cfg.K_MIN_CONTACTO or (d_i <= cfg.TAU_DISTANCIA and dentro)


def coherencia_movimiento(v_mano: tuple[float, float], v_obj: tuple[float, float],
                          historial: int, v_min: float = cfg.V_MIN_MANO,
                          tau_v: float = cfg.TAU_VELOCIDAD) -> bool:
    """C_i: verdadero si la mano está casi quieta o el objeto la acompaña."""
    rapidez_mano = math.hypot(*v_mano)
    if rapidez_mano < v_min:
        return True
    if historial < cfg.HISTORIAL_MIN_FRAMES:
        return False
    diferencia = math.hypot(v_obj[0] - v_mano[0], v_obj[1] - v_mano[1])
    return diferencia <= tau_v * rapidez_mano


# ---------------------------------------------------------------------------
# Historial de tracks (velocidad del centroide por ID)
# ---------------------------------------------------------------------------
@dataclass
class _Track:
    caja: tuple[int, int, int, int]
    clase: int
    centro: tuple[float, float]
    velocidad: np.ndarray = field(default_factory=lambda: np.zeros(2))
    muestras: int = 1
    dt_acumulado: float = 0.0
    sin_ver: float = 0.0
    t_contacto: float = math.inf    # s desde el último contacto válido con alguna mano


@dataclass
class _Evaluacion:
    objeto: ObjetoDetectado
    contacto: int
    distancia: float
    geometrico: bool
    coherente: bool
    velocidad: tuple[float, float]
    indices: tuple[int, ...] = ()
    memoria: bool = False            # sostenido por memoria (mano oculta tras el objeto)
    indice_mano: int = 0

    @property
    def valido(self) -> bool:
        return self.geometrico and self.coherente


class ValidadorContacto:
    """Evalúa candidatos y gobierna la FSM con histéresis expresada en segundos."""

    def __init__(self, t_activacion: float = cfg.T_ACTIVACION, t_perdida: float = cfg.T_PERDIDA,
                 usar_coherencia: bool = True, usar_histeresis: bool = True,
                 alfa: float = cfg.ALFA_EMA_VELOCIDAD) -> None:
        self.t_activacion = t_activacion if usar_histeresis else 0.0
        self.t_perdida = t_perdida if usar_histeresis else 0.0
        self.usar_coherencia = usar_coherencia
        self.usar_histeresis = usar_histeresis
        self.alfa = alfa
        self._tracks: dict[int, _Track] = {}
        self._alias: dict[int, int] = {}
        self._siguiente_sintetico = -1
        self._dt_pendiente = 0.0
        self.t_sin_mano = 0.0
        self.reiniciar()

    def reiniciar(self) -> None:
        self.estado = EstadoContacto.INACTIVO
        self.id_objetivo: Optional[int] = None
        self.t_on = 0.0
        self.t_off = 0.0
        self.objeto_activo: Optional[ObjetoDetectado] = None
        self._ultima_eval: Optional[_Evaluacion] = None

    # -- Identidad -----------------------------------------------------------
    def _asignar_ids(self, objetos: list[ObjetoDetectado]) -> list[ObjetoDetectado]:
        salida, usados = [], set()
        for obj in objetos:
            ident = obj.id_seguimiento
            if ident is not None:
                ident = self._alias.get(ident, ident)
            else:
                # Track no confirmado: asocia por clase + IoU al historial previo.
                mejor, mejor_iou = None, cfg.UMBRAL_IOU
                for tid, tr in self._tracks.items():
                    if tid in usados or tr.clase != obj.id_clase:
                        continue
                    v = iou(tr.caja, obj.caja_xyxy)
                    if v >= mejor_iou:
                        mejor, mejor_iou = tid, v
                if mejor is None:
                    mejor = self._siguiente_sintetico
                    self._siguiente_sintetico -= 1
                ident = mejor
            usados.add(ident)
            salida.append(obj if ident == obj.id_seguimiento else replace(obj, id_seguimiento=ident))
        return salida

    def _actualizar_tracks(self, objetos: list[ObjetoDetectado], dt: float, frescas: bool) -> None:
        if not frescas:
            self._dt_pendiente += dt
            return
        dt_total = self._dt_pendiente + dt
        self._dt_pendiente = 0.0
        vistos = set()
        for obj in objetos:
            ident = obj.id_seguimiento
            assert ident is not None
            vistos.add(ident)
            centro = (float(obj.centro_px[0]), float(obj.centro_px[1]))
            tr = self._tracks.get(ident)
            if tr is None:
                self._tracks[ident] = _Track(obj.caja_xyxy, obj.id_clase, centro)
                continue
            dt_ef = max(dt_total + tr.dt_acumulado, cfg.DT_MINIMO)
            inst = np.array([(centro[0] - tr.centro[0]) / dt_ef, (centro[1] - tr.centro[1]) / dt_ef])
            tr.velocidad = inst if tr.muestras == 1 else self.alfa * inst + (1 - self.alfa) * tr.velocidad
            tr.centro, tr.caja, tr.clase = centro, obj.caja_xyxy, obj.id_clase
            tr.muestras += 1
            tr.dt_acumulado = 0.0
            tr.sin_ver = 0.0
        for ident in list(self._tracks):
            if ident in vistos:
                continue
            tr = self._tracks[ident]
            tr.sin_ver += dt_total
            tr.dt_acumulado += dt_total
            if tr.sin_ver > cfg.T_OLVIDO_TRACK and ident != self.id_objetivo:
                del self._tracks[ident]
                self._alias = {k: v for k, v in self._alias.items() if v != ident}

    # -- Evaluación de candidatos -------------------------------------------
    def _evaluar(self, manos: Sequence[EstadoMano], objetos: list[ObjetoDetectado],
                 forma: tuple[int, int]) -> list[_Evaluacion]:
        """Una evaluación por objeto: la de la mano con mejor contacto (varias manos)."""
        diagonal = math.hypot(forma[0], forma[1])
        evaluaciones = []
        for obj in objetos:
            tr = self._tracks.get(obj.id_seguimiento)  # type: ignore[arg-type]
            v_obj = (float(tr.velocidad[0]), float(tr.velocidad[1])) if tr else (0.0, 0.0)
            historial = tr.muestras if tr else 0
            mejor: Optional[_Evaluacion] = None
            for k, mano in enumerate(manos):
                if mano.landmarks_px is None or mano.centro_px is None:
                    continue
                indices = landmarks_en_contacto(obj.mascara_binaria, obj.caja_xyxy, mano.landmarks_px)
                c_i = len(indices)
                d_i = math.hypot(mano.centro_px[0] - obj.centro_px[0],
                                 mano.centro_px[1] - obj.centro_px[1]) / diagonal
                g_i = contacto_geometrico(c_i, d_i, mano.centro_px, obj.caja_xyxy)
                v_mano = (mano.velocidad_3d[0], mano.velocidad_3d[1])
                c_ok = coherencia_movimiento(v_mano, v_obj, historial) if self.usar_coherencia else True
                ev = _Evaluacion(obj, c_i, d_i, g_i, c_ok, v_obj, tuple(indices), indice_mano=k)
                if mejor is None or (ev.valido, ev.contacto, -ev.distancia) >                         (mejor.valido, mejor.contacto, -mejor.distancia):
                    mejor = ev
            if mejor is not None:
                evaluaciones.append(mejor)
        return evaluaciones

    def _por_memoria(self, objetos: list[ObjetoDetectado], limite: float) -> Optional[_Evaluacion]:
        """Objetivo visible tocado hace <= ``limite`` s mientras ninguna mano es visible."""
        if self.id_objetivo is None:
            return None
        obj = next((o for o in objetos if o.id_seguimiento == self.id_objetivo), None)
        tr = self._tracks.get(self.id_objetivo)
        if obj is None or tr is None or tr.sin_ver > 0.0:
            return None
        if self.t_sin_mano > limite:
            return None
        previa = self._ultima_eval
        return _Evaluacion(obj, 0, previa.distancia if previa else 0.0, False, True,
                           (float(tr.velocidad[0]), float(tr.velocidad[1])), (), memoria=True)

    @staticmethod
    def _puntaje(e: _Evaluacion) -> float:
        return cfg.PESO_DISTANCIA * (1.0 - e.distancia) + cfg.PESO_CONFIANZA * e.objeto.confianza

    # -- FSM -----------------------------------------------------------------
    def actualizar(self, manos: Union[EstadoMano, Sequence[EstadoMano]], objetos: list[ObjetoDetectado],
                   dt: float, forma_frame: tuple[int, int],
                   detecciones_frescas: bool = True) -> ResultadoContacto:
        if isinstance(manos, EstadoMano):
            manos = [manos]
        manos = [m for m in manos if m.detectada]
        self.t_sin_mano = 0.0 if manos else self.t_sin_mano + dt
        objetos = self._asignar_ids(objetos)
        self._actualizar_tracks(objetos, dt, detecciones_frescas)
        evaluaciones = self._evaluar(manos, objetos, forma_frame)
        validas = [e for e in evaluaciones if e.valido]
        for tr in self._tracks.values():
            tr.t_contacto += dt
        for e in validas:
            tr = self._tracks.get(e.objeto.id_seguimiento)  # type: ignore[arg-type]
            if tr is not None:
                tr.t_contacto = 0.0
        ganador = max(validas, key=self._puntaje) if validas else None
        del_objetivo = next((e for e in validas if e.objeto.id_seguimiento == self.id_objetivo), None)
        if del_objetivo is None and not manos and self.estado != EstadoContacto.INACTIVO:
            # La mano puede quedar oculta detrás del objeto que sostiene: mientras el objeto
            # siga visible se conserva el contacto (validando: memoria corta; activo: más larga).
            tr = self._tracks.get(self.id_objetivo) if self.id_objetivo is not None else None
            if self.estado == EstadoContacto.VALIDANDO:
                if tr is not None and tr.t_contacto <= cfg.T_MEMORIA_CONTACTO:
                    del_objetivo = self._por_memoria(objetos, cfg.T_MEMORIA_CONTACTO)
            else:
                del_objetivo = self._por_memoria(objetos, cfg.T_SIN_MANO)
        referencia: Optional[_Evaluacion] = None

        if self.estado == EstadoContacto.INACTIVO:
            if ganador is not None:
                self._iniciar_validacion(ganador, dt)
                referencia = ganador
        elif self.estado == EstadoContacto.VALIDANDO:
            if del_objetivo is not None:
                self.t_on += dt
                referencia = del_objetivo
                if self.t_on >= self.t_activacion:
                    self.estado = EstadoContacto.ACTIVO
                    self.objeto_activo = del_objetivo.objeto
                    self.t_off = 0.0
            elif ganador is not None:
                self._iniciar_validacion(ganador, dt)
                referencia = ganador
            else:
                self.reiniciar()
        elif self.estado == EstadoContacto.ACTIVO:
            if del_objetivo is not None:
                self.objeto_activo = del_objetivo.objeto
                self.t_off = 0.0
                referencia = del_objetivo
            else:
                self._entrar_retencion(dt)
        elif self.estado == EstadoContacto.RETENIENDO:
            recuperado = del_objetivo or self._recuperar_por_iou(evaluaciones)
            if recuperado is not None:
                self.estado = EstadoContacto.ACTIVO
                self.objeto_activo = recuperado.objeto
                self.t_off = 0.0
                referencia = recuperado
            else:
                self.t_off += dt
                if self.t_off >= self.t_perdida:
                    self.reiniciar()

        # Histéresis desactivada (ablación): activación inmediata.
        if (not self.usar_histeresis and self.estado == EstadoContacto.VALIDANDO
                and self.t_on >= self.t_activacion):
            self.estado = EstadoContacto.ACTIVO
            self.objeto_activo = referencia.objeto if referencia else None

        if referencia is not None:
            self._ultima_eval = referencia
        return self._resultado(referencia, ganador)

    def _iniciar_validacion(self, ev: _Evaluacion, dt: float) -> None:
        self.estado = EstadoContacto.VALIDANDO
        self.id_objetivo = ev.objeto.id_seguimiento
        self.t_on = dt
        self.objeto_activo = None

    def _entrar_retencion(self, dt: float) -> None:
        self.t_off = dt
        if self.t_off >= self.t_perdida:
            self.reiniciar()
        else:
            self.estado = EstadoContacto.RETENIENDO

    def _recuperar_por_iou(self, evaluaciones: list[_Evaluacion]) -> Optional[_Evaluacion]:
        if self.objeto_activo is None:
            return None
        previo = self.objeto_activo
        mejor, mejor_iou = None, cfg.UMBRAL_IOU
        for e in evaluaciones:
            if e.objeto.id_clase != previo.id_clase or not e.geometrico:
                continue
            v = iou(e.objeto.caja_xyxy, previo.caja_xyxy)
            if v >= mejor_iou:
                mejor, mejor_iou = e, v
        if mejor is None:
            return None
        nuevo_id = mejor.objeto.id_seguimiento
        if nuevo_id is not None and nuevo_id != self.id_objetivo and self.id_objetivo is not None:
            self._alias[nuevo_id] = self.id_objetivo
            if nuevo_id in self._tracks:
                self._tracks[self.id_objetivo] = self._tracks.pop(nuevo_id)
        mejor.objeto = replace(mejor.objeto, id_seguimiento=self.id_objetivo)
        return mejor

    def _resultado(self, ref: Optional[_Evaluacion], ganador: Optional[_Evaluacion]) -> ResultadoContacto:
        ev = (ref or self._ultima_eval) if self.estado != EstadoContacto.INACTIVO else ref
        activo = self.objeto_activo if self.estado in (EstadoContacto.ACTIVO,
                                                        EstadoContacto.RETENIENDO) else None
        candidato = ref.objeto if (ref and self.estado == EstadoContacto.VALIDANDO) else None
        if self.estado == EstadoContacto.VALIDANDO:
            progreso = min(1.0, self.t_on / self.t_activacion) if self.t_activacion > 0 else 1.0
        elif self.estado in (EstadoContacto.ACTIVO, EstadoContacto.RETENIENDO):
            progreso = 1.0
        else:
            progreso = 0.0
        perdida = (min(1.0, self.t_off / self.t_perdida) if self.t_perdida > 0 else 0.0) \
            if self.estado == EstadoContacto.RETENIENDO else 0.0
        return ResultadoContacto(
            estado=self.estado,
            objeto_activo=activo,
            landmarks_en_contacto=ev.contacto if ev else 0,
            distancia_normalizada=ev.distancia if ev else 1.0,
            velocidad_objeto_px=ev.velocidad if ev else (0.0, 0.0),
            coherencia_movimiento=ev.coherente if ev else False,
            objeto_candidato=candidato,
            progreso_activacion=progreso,
            progreso_perdida=perdida,
            contacto_geometrico=ev.geometrico if ev else False,
            indices_contacto=ev.indices if (ev and ref is not None) else (),
            mano_oculta=bool(ref is not None and ref.memoria),
            indice_mano=ev.indice_mano if ev else 0,
        )
