"""Control servovisual proporcional incremental y actuadores (RF-06, sección 5.4)."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

import configuracion as cfg
from src.detector_mano import ErrorRecurso
from src.modelos_datos import ComandoServovisual, EstadoContacto


def _clip(v: float, a: float, b: float) -> float:
    return float(min(b, max(a, v)))


def aplicar_zona_muerta(e: float, delta: float = cfg.ZONA_MUERTA) -> float:
    return 0.0 if abs(e) < delta else e


def calcular_comando(centro_objeto: Optional[tuple[int, int]],
                     vista: tuple[int, int, int, int],
                     estado: EstadoContacto,
                     kp: tuple[float, float] = (cfg.KP_X, cfg.KP_Y),
                     signos: tuple[int, int] = (cfg.SIGNO_PAN, cfg.SIGNO_TILT),
                     zona_muerta: float = cfg.ZONA_MUERTA) -> ComandoServovisual:
    """Error visual, zona muerta y ley P incremental. Comando nulo fuera de ``ACTIVO``."""
    ox, oy, wv, hv = vista
    if centro_objeto is None:
        return ComandoServovisual(0, 0, (0.0, 0.0), 0.0, 0.0,
                                  "RETENIENDO" if estado == EstadoContacto.RETENIENDO else "ESPERANDO",
                                  False)
    cx, cy = ox + wv / 2.0, oy + hv / 2.0
    dx, dy = centro_objeto[0] - cx, centro_objeto[1] - cy
    ex = _clip(dx / (wv / 2.0), -1.0, 1.0)
    ey = _clip(dy / (hv / 2.0), -1.0, 1.0)
    if estado != EstadoContacto.ACTIVO:
        direccion = "RETENIENDO" if estado == EstadoContacto.RETENIENDO else "ESPERANDO"
        return ComandoServovisual(int(round(dx)), int(round(dy)), (ex, ey), 0.0, 0.0, direccion, False)
    exm, eym = aplicar_zona_muerta(ex, zona_muerta), aplicar_zona_muerta(ey, zona_muerta)
    u_pan = _clip(signos[0] * kp[0] * exm, -1.0, 1.0)
    u_tilt = _clip(signos[1] * kp[1] * eym, -1.0, 1.0)
    if exm == 0.0 and eym == 0.0:
        direccion = "CENTRADO"
    elif abs(exm) >= abs(eym):
        direccion = "DERECHA" if exm > 0 else "IZQUIERDA"
    else:
        direccion = "ABAJO" if eym > 0 else "ARRIBA"
    return ComandoServovisual(int(round(dx)), int(round(dy)), (ex, ey), u_pan, u_tilt, direccion, True)


class ControladorActuador(ABC):
    @abstractmethod
    def enviar_comando(self, comando: ComandoServovisual, dt: float) -> None:
        """Despacha el comando al backend (cámara virtual o puerto serial)."""

    @abstractmethod
    def cerrar(self) -> None:
        """Libera recursos asociados al actuador de forma segura."""


class _Servos:
    """Integra theta <- clip(theta + omega_max * u * dt) para pan y tilt (grados)."""

    def __init__(self) -> None:
        self.pan = cfg.THETA_INICIAL_GRADOS
        self.tilt = cfg.THETA_INICIAL_GRADOS

    def integrar(self, comando: ComandoServovisual, dt: float) -> None:
        w = cfg.OMEGA_MAX_GRADOS * dt
        self.pan = _clip(self.pan + w * comando.cmd_pan, cfg.THETA_MIN_GRADOS, cfg.THETA_MAX_GRADOS)
        self.tilt = _clip(self.tilt + w * comando.cmd_tilt, cfg.THETA_MIN_GRADOS, cfg.THETA_MAX_GRADOS)


class ActuadorSimulado(ControladorActuador):
    """Cámara virtual: ventana r*W x r*H que se desplaza dentro del frame (lazo cerrado simulado)."""

    def __init__(self, ancho: int, alto: int, razon: float = cfg.RAZON_CAMARA_VIRTUAL,
                 velocidad: float = cfg.VELOCIDAD_CAMARA_VIRTUAL, habilitada: bool = True) -> None:
        self.ancho, self.alto = ancho, alto
        self.habilitada = habilitada
        self.razon = razon if habilitada else 1.0
        self.velocidad = velocidad
        self.vw = int(round(self.razon * ancho))
        self.vh = int(round(self.razon * alto))
        self.servos = _Servos()
        self.recentrar()

    def recentrar(self) -> None:
        self.ox = (self.ancho - self.vw) / 2.0
        self.oy = (self.alto - self.vh) / 2.0
        self.servos = _Servos()

    def vista_actual(self) -> tuple[int, int, int, int]:
        return int(round(self.ox)), int(round(self.oy)), self.vw, self.vh

    def enviar_comando(self, comando: ComandoServovisual, dt: float) -> None:
        self.servos.integrar(comando, dt)
        if not self.habilitada:
            return
        self.ox = _clip(self.ox + self.velocidad * comando.cmd_pan * dt, 0.0, self.ancho - self.vw)
        self.oy = _clip(self.oy - self.velocidad * comando.cmd_tilt * dt, 0.0, self.alto - self.vh)

    def cerrar(self) -> None:
        return None


def formatear_trama(comando: ComandoServovisual) -> str:
    estado = "SIGUIENDO" if comando.activo else comando.direccion
    if comando.activo and comando.direccion == "CENTRADO":
        estado = "CENTRADO"
    return f"PAN:{comando.cmd_pan:+.2f},TILT:{comando.cmd_tilt:+.2f},ESTADO:{estado}\n"


class ActuadorSerial(ControladorActuador):
    """Envía velocidades normalizadas por serial ASCII (115200 baud, <= 30 Hz)."""

    def __init__(self, puerto: str, baudrate: int = cfg.BAUDRATE_DEFECTO,
                 frecuencia_max: float = cfg.FRECUENCIA_SERIAL_MAX) -> None:
        try:
            import serial  # importación condicional (pyserial)
        except ImportError as exc:
            raise ErrorRecurso("Para usar --puerto-serial instale pyserial: pip install pyserial") from exc
        try:
            self._puerto = serial.Serial(puerto, baudrate=baudrate, timeout=0, write_timeout=0.05)
        except Exception as exc:
            raise ErrorRecurso(
                f"No se pudo abrir el puerto serial '{puerto}' ({exc}). Verifique el cable, "
                "el nombre del puerto (p. ej. COM3 o /dev/ttyUSB0) y que no esté en uso."
            ) from exc
        self.periodo = 1.0 / frecuencia_max
        self._ultimo_envio = 0.0
        self._ultimo_activo: Optional[bool] = None
        self.servos = _Servos()
        self.ultima_trama = ""

    def enviar_comando(self, comando: ComandoServovisual, dt: float) -> None:
        self.servos.integrar(comando, dt)
        ahora = time.perf_counter()
        cambio = comando.activo != self._ultimo_activo
        if not cambio and ahora - self._ultimo_envio < self.periodo:
            return
        self.ultima_trama = formatear_trama(comando)
        try:
            self._puerto.write(self.ultima_trama.encode("ascii"))
        except Exception as exc:
            raise ErrorRecurso(f"Falló la escritura en el puerto serial: {exc}") from exc
        self._ultimo_envio = ahora
        self._ultimo_activo = comando.activo

    def cerrar(self) -> None:
        # Si el cable se desconectó la escritura falla, pero el puerto se cierra igual
        # para que no quede ocupado (en Windows el COM no se puede volver a abrir).
        try:
            self._puerto.write(b"PAN:+0.00,TILT:+0.00,ESTADO:ESPERANDO\n")
        except Exception:
            pass
        finally:
            try:
                self._puerto.close()
            except Exception:
                pass


def simular_convergencia(objetivo: tuple[int, int], ancho: int = cfg.CAPTURA_ANCHO,
                         alto: int = cfg.CAPTURA_ALTO, dt: float = 1 / 30,
                         t_max: float = 5.0) -> dict:
    """Lazo cerrado con objeto inmóvil: tiempo hasta |e| < delta y sobreoscilación (sección 8.3)."""
    act = ActuadorSimulado(ancho, alto)
    e0: Optional[np.ndarray] = None
    t, t_conv = 0.0, None
    sobre = 0.0
    historia = []
    while t < t_max:
        cmd = calcular_comando(objetivo, act.vista_actual(), EstadoContacto.ACTIVO)
        e = np.array(cmd.error_norm)
        if e0 is None:
            e0 = e.copy()
        for k in range(2):
            if e0[k] != 0 and np.sign(e[k]) == -np.sign(e0[k]):
                sobre = max(sobre, abs(e[k]) / abs(e0[k]))
        historia.append((t, float(e[0]), float(e[1])))
        if t_conv is None and abs(e[0]) < cfg.ZONA_MUERTA and abs(e[1]) < cfg.ZONA_MUERTA:
            t_conv = t
        act.enviar_comando(cmd, dt)
        t += dt
    return {"tiempo_convergencia": t_conv, "sobreoscilacion": sobre, "historia": historia}
