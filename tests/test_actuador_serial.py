"""Pruebas del ActuadorSerial sin hardware: se reemplaza pyserial por un puerto falso."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.control_servovisual as cs  # noqa: E402
from src.control_servovisual import ActuadorSerial, calcular_comando  # noqa: E402
from src.detector_mano import ErrorRecurso  # noqa: E402
from src.modelos_datos import EstadoContacto  # noqa: E402

VISTA = (0, 0, 640, 480)


class PuertoFalso:
    def __init__(self, puerto, baudrate=None, timeout=None, write_timeout=None):
        self.puerto = puerto
        self.baudrate = baudrate
        self.escrito: list[bytes] = []
        self.abierto = True
        self.fallar_escritura = False

    def write(self, datos: bytes) -> int:
        if self.fallar_escritura:
            raise OSError("dispositivo desconectado")
        self.escrito.append(datos)
        return len(datos)

    def close(self) -> None:
        self.abierto = False


@pytest.fixture
def serial_falso(monkeypatch):
    """Instala un módulo 'serial' falso y devuelve la lista de puertos creados."""
    creados: list[PuertoFalso] = []

    def fabricar(*args, **kwargs):
        p = PuertoFalso(*args, **kwargs)
        creados.append(p)
        return p

    modulo = types.ModuleType("serial")
    modulo.Serial = fabricar
    monkeypatch.setitem(sys.modules, "serial", modulo)
    return creados


class Reloj:
    """Sustituye time.perf_counter para controlar el tiempo en las pruebas."""

    def __init__(self, monkeypatch):
        self.t = 100.0
        monkeypatch.setattr(cs.time, "perf_counter", lambda: self.t)


def comando(estado=EstadoContacto.ACTIVO, centro=(480, 300)):
    return calcular_comando(centro, VISTA, estado)


def test_abre_el_puerto_con_los_parametros(serial_falso):
    ActuadorSerial("COM7", baudrate=9600)
    assert serial_falso[0].puerto == "COM7" and serial_falso[0].baudrate == 9600


def test_sin_pyserial_da_error_claro(monkeypatch):
    monkeypatch.setitem(sys.modules, "serial", None)
    with pytest.raises(ErrorRecurso, match="pyserial"):
        ActuadorSerial("COM7")


def test_puerto_inexistente_da_error_claro(monkeypatch):
    modulo = types.ModuleType("serial")

    def no_existe(*args, **kwargs):
        raise OSError("could not open port 'COM99'")

    modulo.Serial = no_existe
    monkeypatch.setitem(sys.modules, "serial", modulo)
    with pytest.raises(ErrorRecurso, match="COM99"):
        ActuadorSerial("COM99")


def test_limita_la_frecuencia_de_envio(serial_falso, monkeypatch):
    reloj = Reloj(monkeypatch)
    act = ActuadorSerial("COM7", frecuencia_max=30.0)
    cmd = comando()
    # 1 segundo a 120 Hz: solo deben salir unas 30 tramas
    for _ in range(120):
        act.enviar_comando(cmd, 1 / 120)
        reloj.t += 1 / 120
    enviadas = len(serial_falso[0].escrito)
    assert 29 <= enviadas <= 31
    assert serial_falso[0].escrito[0] == b"PAN:+0.40,TILT:-0.20,ESTADO:SIGUIENDO\n"


def test_cambio_de_estado_se_envia_de_inmediato(serial_falso, monkeypatch):
    Reloj(monkeypatch)              # el tiempo no avanza: sin cambio no saldría nada
    act = ActuadorSerial("COM7")
    act.enviar_comando(comando(), 1 / 30)
    act.enviar_comando(comando(), 1 / 30)
    act.enviar_comando(comando(EstadoContacto.INACTIVO), 1 / 30)
    tramas = serial_falso[0].escrito
    assert len(tramas) == 2
    assert tramas[1].startswith(b"PAN:+0.00,TILT:+0.00,ESTADO:ESPERANDO")
    assert act.ultima_trama == tramas[1].decode("ascii")


def test_error_de_escritura_se_reporta(serial_falso):
    act = ActuadorSerial("COM7")
    serial_falso[0].fallar_escritura = True
    with pytest.raises(ErrorRecurso, match="serial"):
        act.enviar_comando(comando(), 1 / 30)


def test_cerrar_detiene_los_servos_y_libera_el_puerto(serial_falso):
    act = ActuadorSerial("COM7")
    act.cerrar()
    puerto = serial_falso[0]
    assert puerto.escrito[-1] == b"PAN:+0.00,TILT:+0.00,ESTADO:ESPERANDO\n"
    assert not puerto.abierto


def test_cerrar_libera_el_puerto_aunque_falle_la_escritura(serial_falso):
    act = ActuadorSerial("COM7")
    serial_falso[0].fallar_escritura = True
    act.cerrar()                    # no debe lanzar excepción
    assert not serial_falso[0].abierto


def test_servos_integran_y_respetan_limites(serial_falso):
    act = ActuadorSerial("COM7")
    cmd = calcular_comando((640, 0), VISTA, EstadoContacto.ACTIVO, kp=(5.0, 5.0))
    for _ in range(300):
        act.enviar_comando(cmd, 1 / 30)
    assert act.servos.pan == cs.cfg.THETA_MAX_GRADOS
    assert act.servos.tilt == cs.cfg.THETA_MAX_GRADOS
