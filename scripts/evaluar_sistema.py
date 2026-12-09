"""Protocolo de evaluación experimental (sección 8.3) con ablación.

Para cada video con etiquetas (``<video>.etiquetas.json``, ver etiquetar_video.py)
ejecuta la percepción una sola vez y reproduce la lógica con tres configuraciones:
``completo``, ``sin_coherencia`` y ``sin_histeresis``. Calcula FPS, precisión/recall
por frame, latencia de activación, falsas activaciones/min, parpadeos/min y la
convergencia servovisual de la cámara virtual. Escribe ``evaluacion/reporte.md``.

Uso:
    python scripts/evaluar_sistema.py [--videos evaluacion] [--espejo] [--imgsz 640]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import configuracion as cfg  # noqa: E402
from src.control_servovisual import ActuadorSimulado, calcular_comando, simular_convergencia  # noqa: E402
from src.modelos_datos import EstadoContacto, EstadoMano, ObjetoDetectado  # noqa: E402
from src.validador_contacto import ValidadorContacto  # noqa: E402

CONFIGURACIONES = {
    "completo": dict(),
    "sin_coherencia": dict(usar_coherencia=False),
    "sin_histeresis": dict(usar_histeresis=False),
}


@dataclass
class ObjetoCompacto:
    """Detección con la máscara recortada a su caja (para cachear la percepción en memoria)."""
    base: ObjetoDetectado
    recorte: np.ndarray

    @classmethod
    def desde(cls, obj: ObjetoDetectado) -> "ObjetoCompacto":
        x0, y0, x1, y1 = obj.caja_xyxy
        return cls(obj, obj.mascara_binaria[y0:y1 + 1, x0:x1 + 1].copy())

    def expandir(self, forma: tuple[int, int]) -> ObjetoDetectado:
        from dataclasses import replace
        m = np.zeros(forma, np.uint8)
        x0, y0, x1, y1 = self.base.caja_xyxy
        m[y0:y1 + 1, x0:x1 + 1] = self.recorte
        return replace(self.base, mascara_binaria=m)


def percibir(video: Path, espejo: bool, imgsz: Optional[int], saltar: int):
    """Ejecuta mano + segmentación una vez; devuelve la secuencia cacheada y los tiempos."""
    from src.detector_mano import DetectorMano
    from src.detector_objetos import DetectorObjetos
    from src.fuente_video import FuenteVideo
    from src.motor_pixel_art import MotorPixelArt

    fuente = FuenteVideo(str(video), espejo=espejo)
    mano_det = DetectorMano(espejado=espejo)
    obj_det = DetectorObjetos(imgsz=imgsz, saltar_inferencia=saltar)
    obj_det.calentar((fuente.alto, fuente.ancho))
    validador = ValidadorContacto()
    from src.modelos_datos import ModoPixelArt
    motor = MotorPixelArt(modo=ModoPixelArt.VIVO)   # mide el camino más costoso (conversión en vivo)
    actuador = ActuadorSimulado(fuente.ancho, fuente.alto)
    secuencia, tiempos = [], []
    while True:
        datos = fuente.leer()
        if datos is None:
            break
        frame, _, dt = datos
        t0 = time.perf_counter()
        manos = mano_det.procesar(frame, dt)
        objetos = obj_det.procesar(frame)
        contacto = validador.actualizar(manos, objetos, dt, frame.shape[:2], obj_det.frescas)
        motor.procesar(frame, contacto.objeto_activo)
        cmd = calcular_comando(contacto.objeto_activo.centro_px if contacto.objeto_activo else None,
                               actuador.vista_actual(), contacto.estado)
        actuador.enviar_comando(cmd, dt)
        tiempos.append(time.perf_counter() - t0)
        ligeras = [EstadoMano(m.detectada, m.lateralidad, m.centro_px, m.landmarks_px, None, None,
                              m.euler_grados, m.velocidad_3d, m.escala_palma_px, m.confianza) for m in manos]
        secuencia.append((ligeras, [ObjetoCompacto.desde(o) for o in objetos], obj_det.frescas, dt))
    forma = (fuente.alto, fuente.ancho)
    fps = fuente.fps_nominal
    mano_det.cerrar()
    fuente.cerrar()
    return secuencia, np.array(tiempos[10:] or tiempos), forma, fps


def reproducir(secuencia, forma, opciones: dict) -> np.ndarray:
    v = ValidadorContacto(**opciones)
    estados = []
    for manos, compactos, frescas, dt in secuencia:
        objetos = [c.expandir(forma) for c in compactos]
        estados.append(v.actualizar(manos, objetos, dt, forma, frescas).estado)
    return np.array([e.name for e in estados])


def metricas(estados: np.ndarray, etiquetas: np.ndarray, intervalos: list[list[int]], fps: float) -> dict:
    activo = estados == EstadoContacto.ACTIVO.name
    tp = int(np.sum(activo & etiquetas))
    fp = int(np.sum(activo & ~etiquetas))
    fn = int(np.sum(~activo & etiquetas))
    minutos = len(estados) / fps / 60.0
    entradas = [i for i in range(len(activo)) if activo[i] and (i == 0 or not activo[i - 1])]
    falsas = sum(1 for i in entradas if not etiquetas[i])
    latencias, perdidas = [], 0
    for a, b in intervalos:
        idx = np.nonzero(activo[a:b + 1])[0]
        if idx.size:
            latencias.append(idx[0] / fps)
        else:
            perdidas += 1
    parpadeos = 0
    for i in entradas:
        j = i - 1
        vio_inactivo = False
        while j >= 0 and not activo[j] and (i - j) / fps < 1.0:
            vio_inactivo |= estados[j] == EstadoContacto.INACTIVO.name
            j -= 1
        if j >= 0 and activo[j] and vio_inactivo:
            parpadeos += 1
    return {
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "latencia_s": float(np.mean(latencias)) if latencias else float("nan"),
        "agarres_no_detectados": perdidas,
        "falsas_por_min": falsas / minutos if minutos else 0.0,
        "parpadeos_por_min": parpadeos / minutos if minutos else 0.0,
        "frames": int(len(estados)),
        "tp": tp, "fp": fp, "fn": fn, "falsas": falsas, "parpadeos": parpadeos, "minutos": minutos,
    }


def agregar(filas: list[dict]) -> dict:
    tp = sum(f["tp"] for f in filas)
    fp = sum(f["fp"] for f in filas)
    fn = sum(f["fn"] for f in filas)
    minutos = sum(f["minutos"] for f in filas) or 1e-9
    lat = [f["latencia_s"] for f in filas if f["latencia_s"] == f["latencia_s"]]
    return {
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "latencia_s": float(np.mean(lat)) if lat else float("nan"),
        "falsas_por_min": sum(f["falsas"] for f in filas) / minutos,
        "parpadeos_por_min": sum(f["parpadeos"] for f in filas) / minutos,
    }


def fmt(v: float, d: int = 2) -> str:
    return "—" if v != v else f"{v:.{d}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", default=str(cfg.DIR_EVALUACION))
    parser.add_argument("--espejo", action="store_true", help="Igual que en la ejecución en vivo.")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--saltar-inferencia", type=int, default=1)
    parser.add_argument("--reporte", default=str(cfg.DIR_EVALUACION / "reporte.md"))
    parser.add_argument("--prioridad-alta", action="store_true",
                        help="Eleva la prioridad del proceso para medir FPS sin interferencias.")
    args = parser.parse_args()
    if args.prioridad_alta:
        from main import elevar_prioridad
        elevar_prioridad()

    carpeta = Path(args.videos)
    videos = sorted(p for p in carpeta.glob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov")
                    and (p.with_name(p.stem + ".etiquetas.json")).exists())
    resultados: dict[str, list[dict]] = {k: [] for k in CONFIGURACIONES}
    detalle, tiempos_todos = [], []
    for video in videos:
        meta = json.loads(video.with_name(video.stem + ".etiquetas.json").read_text(encoding="utf-8"))
        print(f"[evaluación] {video.name} ...")
        secuencia, tiempos, forma, fps = percibir(video, args.espejo, args.imgsz, args.saltar_inferencia)
        tiempos_todos.append(tiempos)
        n = len(secuencia)
        etiquetas = np.zeros(n, dtype=bool)
        intervalos = [[a, min(b, n - 1)] for a, b in meta.get("intervalos", []) if a < n]
        for a, b in intervalos:
            etiquetas[a:b + 1] = True
        for nombre, opciones in CONFIGURACIONES.items():
            m = metricas(reproducir(secuencia, forma, opciones), etiquetas, intervalos, fps)
            m.update(video=video.name, escenario=meta.get("escenario", ""), config=nombre)
            resultados[nombre].append(m)
            detalle.append(m)

    lineas = ["# Reporte de evaluación — PixelHand Servovisual", "",
              f"Videos evaluados: {len(videos)} · fecha {time.strftime('%Y-%m-%d %H:%M')}", ""]
    if tiempos_todos:
        t = np.concatenate(tiempos_todos)
        fps_frame = 1.0 / np.maximum(t, 1e-6)
        lineas += ["## Rendimiento (procesamiento por frame, sin dibujo del HUD)", "",
                   "| FPS mediana | FPS percentil 5 | ms mediana |", "| ---: | ---: | ---: |",
                   f"| {np.median(fps_frame):.1f} | {np.percentile(fps_frame, 5):.1f} | {np.median(t) * 1000:.1f} |", ""]
        lineas += ["## Métricas agregadas y ablación", "",
                   "| Configuración | Precisión | Recall | Latencia (s) | Falsas act./min | Parpadeos/min |",
                   "| :--- | ---: | ---: | ---: | ---: | ---: |"]
        for nombre, filas in resultados.items():
            a = agregar(filas)
            lineas.append(f"| {nombre} | {fmt(a['precision'])} | {fmt(a['recall'])} | {fmt(a['latencia_s'])} | "
                          f"{fmt(a['falsas_por_min'])} | {fmt(a['parpadeos_por_min'])} |")
        lineas += ["", "Metas: precisión ≥ 0.90, recall ≥ 0.85, latencia ≤ 0.5 s, falsas ≤ 0.5/min "
                   "(escenario b), parpadeos ≤ 1/min.", "",
                   "## Detalle por video", "",
                   "| Video | Esc. | Config. | Precisión | Recall | Latencia | Falsas/min | Parpadeos/min |",
                   "| :--- | :-: | :--- | ---: | ---: | ---: | ---: | ---: |"]
        for m in detalle:
            lineas.append(f"| {m['video']} | {m['escenario']} | {m['config']} | {fmt(m['precision'])} | "
                          f"{fmt(m['recall'])} | {fmt(m['latencia_s'])} | {fmt(m['falsas_por_min'])} | "
                          f"{fmt(m['parpadeos_por_min'])} |")
    else:
        lineas += ["> No se encontraron videos con etiquetas. Grabe con `python main.py --grabar "
                   "evaluacion/video01.mp4` y etiquete con `python scripts/etiquetar_video.py`.", ""]

    lineas += ["", "## Convergencia servovisual (cámara virtual, objeto inmóvil)", "",
               "| Objetivo (px) | Tiempo hasta \\|e\\| < δ (s) | Sobreoscilación máx. |", "| :--- | ---: | ---: |"]
    for objetivo in ((440, 330), (200, 150), (420, 160), (230, 320)):
        r = simular_convergencia(objetivo)
        tc = r["tiempo_convergencia"]
        lineas.append(f"| {objetivo} | {fmt(tc if tc is not None else float('nan'))} | "
                      f"{r['sobreoscilacion'] * 100:.1f} % |")
    lineas += ["", "Meta: ≤ 1.5 s y ≤ 15 %."]
    ruta = Path(args.reporte)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    ruta.with_suffix(".json").write_text(json.dumps(detalle, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lineas))
    print(f"\nReporte escrito en {ruta}")


if __name__ == "__main__":
    main()
