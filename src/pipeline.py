"""Cadena de procesamiento por frame (Pipes & Filters), reutilizada por main.py y la evaluación."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.control_servovisual import ActuadorSimulado, ControladorActuador, calcular_comando
from src.detector_mano import DetectorMano
from src.detector_objetos import DetectorObjetos
from src.modelos_datos import (ComandoServovisual, EstadoContacto, EstadoMano, ObjetoDetectado,
                               ResultadoContacto, ResultadoPixelArt)
from src.motor_pixel_art import MotorPixelArt
from src.validador_contacto import ValidadorContacto


@dataclass(frozen=True)
class SalidaFrame:
    mano: EstadoMano                  # mano principal (la que sostiene, o la más confiable)
    manos: list[EstadoMano]           # todas las manos detectadas
    objetos: list[ObjetoDetectado]
    contacto: ResultadoContacto
    pixel: ResultadoPixelArt
    comando: ComandoServovisual
    vista: tuple[int, int, int, int]


class Pipeline:
    def __init__(self, detector_mano: DetectorMano, detector_objetos: DetectorObjetos,
                 validador: ValidadorContacto, motor: Optional[MotorPixelArt],
                 actuador: ControladorActuador, ancho: int, alto: int) -> None:
        self.detector_mano = detector_mano
        self.detector_objetos = detector_objetos
        self.validador = validador
        self.motor = motor
        self.actuador = actuador
        self.ancho, self.alto = ancho, alto

    def vista(self) -> tuple[int, int, int, int]:
        if isinstance(self.actuador, ActuadorSimulado):
            return self.actuador.vista_actual()
        return 0, 0, self.ancho, self.alto

    def procesar(self, frame: np.ndarray, dt: float) -> SalidaFrame:
        # (1) Percepción secuencial sobre el mismo frame
        objetos = self.detector_objetos.procesar(frame)   # (asíncrono: no bloquea)
        manos = self.detector_mano.procesar(frame, dt)
        # (2) Precondición "objeto en mano" + FSM
        contacto = self.validador.actualizar(manos, objetos, dt, frame.shape[:2],
                                             detecciones_frescas=self.detector_objetos.frescas)
        if manos:
            mano = manos[contacto.indice_mano] if contacto.indice_mano < len(manos) else manos[0]
        else:
            mano = EstadoMano.no_detectada()
        # (3) Pixel art (sólo con objeto activo) y control servovisual
        activo = contacto.objeto_activo
        if self.motor is None:
            pixel = ResultadoPixelArt(None, "VACIO", "", 0, "")
        elif (contacto.estado == EstadoContacto.RETENIENDO and self.motor.ultimo is not None
              and self.motor.ultimo.sprite_rgba is not None):
            pixel = self.motor.ultimo   # periodo de gracia: conserva el último sprite
        else:
            rec = getattr(self.motor, "reconocedor", None)
            objetivo = activo or contacto.objeto_candidato   # desde VALIDANDO: listo al activarse
            if rec is not None and objetivo is not None:
                rec.solicitar(frame, objetivo)   # asíncrono: el resultado llega en frames siguientes
            pixel = self.motor.procesar(frame, activo)
        vista = self.vista()
        comando = calcular_comando(activo.centro_px if activo else None, vista, contacto.estado)
        self.actuador.enviar_comando(comando, dt)
        return SalidaFrame(mano, manos, objetos, contacto, pixel, comando, vista)

    def cerrar(self) -> None:
        self.actuador.cerrar()
        rec = getattr(self.motor, "reconocedor", None)
        if rec is not None:
            rec.cerrar()
        if hasattr(self.detector_objetos, "cerrar"):
            self.detector_objetos.cerrar()
        self.detector_mano.cerrar()
