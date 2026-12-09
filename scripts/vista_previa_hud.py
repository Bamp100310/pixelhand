"""Renderiza el HUD con datos sintéticos (sin cámara ni modelos) para revisar el diseño.

Uso:  python scripts/vista_previa_hud.py [salida.png]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import configuracion as cfg  # noqa: E402
from src.control_servovisual import ActuadorSimulado, calcular_comando  # noqa: E402
from src.detector_mano import base_palma, centro_palma, escala_palma, rotacion_a_euler  # noqa: E402
from src.detector_objetos import orientacion_mascara  # noqa: E402
from src.modelos_datos import EstadoContacto, EstadoMano, ObjetoDetectado, ResultadoContacto  # noqa: E402
from src.motor_pixel_art import MotorPixelArt  # noqa: E402
from src.visualizador import InfoHUD, Visualizador  # noqa: E402


def escena_sintetica(ancho: int = 640, alto: int = 480) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:alto, 0:ancho]
    frame = np.zeros((alto, ancho, 3), np.uint8)
    frame[..., 0] = (90 + 60 * xx / ancho).astype(np.uint8)
    frame[..., 1] = (80 + 40 * yy / alto).astype(np.uint8)
    frame[..., 2] = (110 + 50 * (1 - yy / alto)).astype(np.uint8)
    cv2.rectangle(frame, (40, 300), (200, 470), (60, 70, 90), -1)       # mesa
    cv2.rectangle(frame, (470, 60), (600, 200), (150, 160, 170), -1)    # cuadro en la pared
    # Taza (objeto activo)
    mascara = np.zeros((alto, ancho), np.uint8)
    cv2.ellipse(mascara, (360, 250), (46, 62), 12, 0, 360, 1, -1)
    cv2.circle(mascara, (410, 240), 18, 1, 6)
    frame[mascara.astype(bool)] = (40, 60, 210)
    cv2.ellipse(frame, (348, 230), (14, 30), 12, 0, 360, (120, 150, 255), -1)
    # Botella secundaria
    m2 = np.zeros_like(mascara)
    cv2.rectangle(m2, (520, 260), (560, 400), 1, -1)
    cv2.rectangle(m2, (532, 230), (548, 262), 1, -1)
    frame[m2.astype(bool)] = (60, 160, 70)
    ruido = np.random.default_rng(1).integers(0, 18, frame.shape, dtype=np.uint8)
    return cv2.add(frame, ruido), mascara, m2


def mano_sintetica() -> np.ndarray:
    lm = np.zeros((21, 2), np.int32)
    lm[0] = (300, 400)
    pulgar = [(270, 380), (250, 350), (245, 320), (250, 295)]
    for i, p in enumerate(pulgar, start=1):
        lm[i] = p
    bases = [(300, 300), (330, 290), (358, 296), (382, 312)]
    for f, (bx, by) in enumerate(bases):
        idx = 5 + 4 * f
        lm[idx] = (bx, by)
        for s in range(1, 4):
            lm[idx + s] = (bx + 6 * s + 8 * s, by - 18 * s + 6 * s * (f == 0))
    return lm


def main() -> None:
    salida = Path(sys.argv[1]) if len(sys.argv) > 1 else cfg.RAIZ_PROYECTO / "capturas" / "vista_previa.png"
    salida.parent.mkdir(parents=True, exist_ok=True)
    frame, m1, m2 = escena_sintetica()
    ang1, c1 = orientacion_mascara(m1)
    ang2, c2 = orientacion_mascara(m2)
    taza = ObjetoDetectado(7, 41, "cup", 0.91, (314, 186, 428, 314), c1, m1, ang1)
    botella = ObjetoDetectado(3, 39, "bottle", 0.78, (520, 230, 560, 400), c2, m2, ang2)
    lm = mano_sintetica()
    mundo = np.c_[lm.astype(np.float32) / 4000.0, np.zeros(21, np.float32)]
    mundo[5, 2], mundo[17, 2] = -0.01, 0.012
    rot = base_palma(mundo[0], mundo[5], mundo[17], 1).astype(np.float32)
    mano = EstadoMano(True, "Right", centro_palma(lm), lm, mundo, rot, rotacion_a_euler(rot),
                      (82.0, -35.0, 0.21), escala_palma(lm), 0.97)
    contacto = ResultadoContacto(EstadoContacto.ACTIVO, taza, 4, 0.061, (79.0, -31.0), True,
                                 progreso_activacion=1.0, contacto_geometrico=True,
                                 indices_contacto=(8, 12, 4, 16))
    from src.banco_masivo import BancoMasivo
    from src.modelos_datos import ModoPixelArt
    vivo = len(sys.argv) > 2 and sys.argv[2] == "vivo"
    banco = BancoMasivo()
    motor = MotorPixelArt(modo=ModoPixelArt.VIVO if vivo else ModoPixelArt.BANCO, banco_masivo=banco)
    act = ActuadorSimulado(640, 480)
    act.ox, act.oy = 150, 70
    vista = act.vista_actual()
    comando = calcular_comando(taza.centro_px, vista, EstadoContacto.ACTIVO)
    vis = Visualizador()
    vis._estado_previo = EstadoContacto.ACTIVO
    pixel = motor.procesar(frame, taza)
    info = InfoHUD(fps=29.7, dispositivo="GPU · RX 9070 XT", modelo="YOLO11M-SEG@640",
                   backend_mano="MEDIAPIPE.TASKS", fuente="CAM 0 640X480", paleta_nombre=motor.nombre_paleta,
                   paleta_rgb=motor.paleta.rgb, servo_pan=97.5, servo_tilt=84.0, modo_pixel=motor.modo.value,
                   manos=[mano], total_banco=len(banco))
    if len(sys.argv) > 2 and sys.argv[2] == "anuncio":
        vis.anunciar("¡OBJETO EN MANO!", "CUP")
        time.sleep(0.5)
    lienzo = None
    for _ in range(3):
        lienzo = vis.componer(frame, mano, [taza, botella], contacto, pixel, comando, vista, info)
    t0 = time.perf_counter()
    for _ in range(30):
        vis.componer(frame, mano, [taza, botella], contacto, pixel, comando, vista, info)
    print(f"Composición media: {(time.perf_counter() - t0) / 30 * 1000:.1f} ms")
    cv2.imwrite(str(salida), lienzo)
    print(f"Guardado {salida}")


if __name__ == "__main__":
    main()
