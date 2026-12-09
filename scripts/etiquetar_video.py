"""Marca por teclado los intervalos reales de "objeto en mano" de un video (sección 8.3).

Uso:
    python scripts/etiquetar_video.py evaluacion/video01.mp4 [--escenario a] [--espejo]

Controles:
    ESPACIO  reproducir / pausar          D / →   avanzar 1 frame
    A / ←    retroceder 1 frame           W / S   avanzar / retroceder 1 s
    E        alternar pincel "EN MANO" (marca los frames que se recorren)
    X        alternar pincel "BORRAR"     + / -   velocidad de reproducción
    G        guardar                      Q / ESC guardar y salir

Genera ``<video>.etiquetas.json`` con los intervalos (frames inclusivos y segundos).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import estilo_pixel as ep  # noqa: E402
from src.estilo_pixel import c  # noqa: E402

TECLAS_DER = {83, 2555904, ord("d")}
TECLAS_IZQ = {81, 2424832, ord("a")}


def intervalos_desde_etiquetas(etiquetas: np.ndarray) -> list[list[int]]:
    intervalos, inicio = [], None
    for i, v in enumerate(etiquetas):
        if v and inicio is None:
            inicio = i
        elif not v and inicio is not None:
            intervalos.append([inicio, i - 1])
            inicio = None
    if inicio is not None:
        intervalos.append([inicio, len(etiquetas) - 1])
    return intervalos


def ruta_etiquetas(video: Path) -> Path:
    return video.with_name(video.stem + ".etiquetas.json")


def cargar_etiquetas(video: Path, n: int) -> tuple[np.ndarray, dict]:
    etiquetas = np.zeros(n, dtype=bool)
    ruta = ruta_etiquetas(video)
    meta: dict = {}
    if ruta.exists():
        meta = json.loads(ruta.read_text(encoding="utf-8"))
        for a, b in meta.get("intervalos", []):
            etiquetas[a:b + 1] = True
    return etiquetas, meta


def guardar(video: Path, etiquetas: np.ndarray, fps: float, escenario: str) -> Path:
    intervalos = intervalos_desde_etiquetas(etiquetas)
    datos = {
        "video": video.name,
        "fps": fps,
        "frames": int(len(etiquetas)),
        "escenario": escenario,
        "intervalos": intervalos,
        "intervalos_s": [[round(a / fps, 3), round((b + 1) / fps, 3)] for a, b in intervalos],
    }
    ruta = ruta_etiquetas(video)
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
    return ruta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--escenario", default="", help="a: tomar/mover/soltar, b: mano frente a objeto "
                        "fijo, c: soltar y retomar, d: cambiar objeto, e: oclusión fuerte")
    parser.add_argument("--espejo", action="store_true", help="Muestra el video espejado (sólo visual).")
    args = parser.parse_args()
    video = Path(args.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"No se pudo abrir {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    etiquetas, meta = cargar_etiquetas(video, n)
    escenario = args.escenario or meta.get("escenario", "")
    idx, ultimo_leido, frame = 0, -1, None
    reproduciendo, pincel, velocidad = False, None, 1.0
    ventana = "Etiquetado - PixelHand"
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)

    while True:
        if idx != ultimo_leido:
            if idx != ultimo_leido + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, leido = cap.read()
            if not ok:
                idx = max(0, min(idx, n - 1))
                reproduciendo = False
            else:
                frame = leido
                ultimo_leido = idx
        if pincel is not None:
            etiquetas[idx] = pincel
        assert frame is not None
        vista = cv2.flip(frame, 1) if args.espejo else frame.copy()
        h, w = vista.shape[:2]
        if etiquetas[idx]:
            ep.rect(vista, 0, 0, w, 30, c("rosa_neon"))
            ep.texto(vista, "EN MANO", 10, 8, c("noche"), 2)
        estado = {True: "PINCEL: EN MANO", False: "PINCEL: BORRAR", None: "PINCEL: --"}[pincel]
        ep.texto(vista, f"{idx}/{n - 1}  {idx / fps:6.2f} S  X{velocidad:g}  {estado}", 10, h - 40,
                 c("hueso"), 1, contorno=c("noche"))
        # Línea de tiempo
        barra_y = h - 20
        ep.rect(vista, 0, barra_y, w, h, c("noche"))
        if n > 0:
            cols = np.linspace(0, n - 1, w).astype(int)
            fila = np.where(etiquetas[cols][:, None], np.array(c("rosa_neon")), np.array(c("piedra_3")))
            vista[barra_y + 4:h - 4, :] = fila[None, :, :]
            cx = int(idx / max(1, n - 1) * (w - 1))
            ep.rect(vista, cx - 1, barra_y, cx + 2, h, c("oro"))
        cv2.imshow(ventana, vista)
        tecla = cv2.waitKeyEx(int(1000 / (fps * velocidad)) if reproduciendo else 0)
        k = tecla & 0xFF if tecla >= 0 else -1
        if k in (27, ord("q")):
            break
        if k == ord(" "):
            reproduciendo = not reproduciendo
        elif tecla in TECLAS_DER or k == ord("d"):
            idx = min(n - 1, idx + 1)
        elif tecla in TECLAS_IZQ or k == ord("a"):
            idx = max(0, idx - 1)
        elif k == ord("w"):
            idx = min(n - 1, idx + int(fps))
        elif k == ord("s"):
            idx = max(0, idx - int(fps))
        elif k == ord("e"):
            pincel = None if pincel is True else True
        elif k == ord("x"):
            pincel = None if pincel is False else False
        elif k in (ord("+"), ord("=")):
            velocidad = min(4.0, velocidad * 2)
        elif k == ord("-"):
            velocidad = max(0.25, velocidad / 2)
        elif k == ord("g"):
            print(f"Guardado {guardar(video, etiquetas, fps, escenario)}")
        elif tecla < 0 and reproduciendo:
            if idx >= n - 1:
                reproduciendo = False
            else:
                idx += 1
    ruta = guardar(video, etiquetas, fps, escenario)
    print(f"Etiquetas guardadas en {ruta}: {intervalos_desde_etiquetas(etiquetas)}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
