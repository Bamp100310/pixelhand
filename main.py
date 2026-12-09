"""PixelHand Servovisual — orquestador CLI, eventos de teclado y bucle principal.

Ejemplo:
    python main.py --fuente 0 --resolucion 32 --paleta PICO8_16 --espejo
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Optional

# Silencia los registros informativos de MediaPipe/TFLite/ROCm antes de importarlos.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MIOPEN_LOG_LEVEL", "1")

import cv2  # noqa: E402

import configuracion as cfg  # noqa: E402
from src.detector_mano import ErrorRecurso  # noqa: E402


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="PixelHand Servovisual: objeto en mano -> pixel art -> control servovisual.")
    p.add_argument("--fuente", default="0", help="Índice de cámara (0, 1...) o ruta de video (.mp4/.avi).")
    p.add_argument("--resolucion", type=int, choices=cfg.RESOLUCIONES, default=cfg.RESOLUCION_DEFECTO)
    p.add_argument("--paleta", choices=[cfg.PALETA_ADAPTATIVA, *cfg.PALETAS], default=cfg.PALETA_DEFECTO)
    p.add_argument("--sin-contorno", action="store_true", help="Desactiva el contorno de 1 px.")
    p.add_argument("--modo", choices=["BANCO", "VIVO"], default="BANCO",
                   help="BANCO: busca un sprite del banco por clase; VIVO: pixeliza el objeto real.")
    p.add_argument("--reconstruir-banco", action="store_true",
                   help="Regenera el banco masivo de sprites antes de iniciar.")
    p.add_argument("--sin-reconocimiento", action="store_true",
                   help="No usa CLIP: el banco se busca sólo por la clase de YOLO.")
    p.add_argument("--sincrono", action="store_true",
                   help="Ejecuta YOLO en el mismo hilo que MediaPipe (más lento, determinista).")
    p.add_argument("--espejo", action="store_true", help="Espeja el frame (cámara frontal tipo selfie).")
    p.add_argument("--imgsz", type=int, default=None, help="Tamaño de inferencia (defecto 416 CPU / 640 GPU).")
    p.add_argument("--dispositivo", default=None, help="cuda, mps o cpu (autodetectado por defecto).")
    p.add_argument("--modelo", default=None,
                   help="Pesos de segmentación (defecto: yolo11m-seg en GPU, yolov8n-seg en CPU).")
    p.add_argument("--saltar-inferencia", type=int, default=1, metavar="N",
                   help="Ejecuta la segmentación cada N frames reutilizando las detecciones.")
    p.add_argument("--sin-camara-virtual", action="store_true", help="Usa el frame completo como vista.")
    p.add_argument("--grabar", metavar="RUTA", help="Graba los cuadros crudos (para evaluación).")
    p.add_argument("--grabar-hud", metavar="RUTA", help="Graba el HUD compuesto.")
    p.add_argument("--registro", metavar="RUTA_CSV", help="Registra la telemetría por frame en CSV.")
    p.add_argument("--puerto-serial", metavar="PUERTO", help="Activa ActuadorSerial (p. ej. COM3).")
    p.add_argument("--baudrate", type=int, default=cfg.BAUDRATE_DEFECTO)
    p.add_argument("--filtro", choices=cfg.FILTROS_CAMARA, default=cfg.FILTROS_CAMARA[0],
                   help="Filtro estético del panel de cámara (no afecta la percepción).")
    p.add_argument("--bucle", action="store_true", help="Repite el video al terminar.")
    p.add_argument("--max-frames", type=int, default=0, help="Termina tras N frames (0 = sin límite).")
    p.add_argument("--sin-ventana", action="store_true", help="No abre ventana (ejecución sin pantalla).")
    p.add_argument("--captura", metavar="RUTA_PNG", help="Guarda el último HUD como PNG al salir.")
    p.add_argument("--prioridad-alta", action="store_true",
                   help="Eleva la prioridad del proceso (útil si otros programas saturan la CPU).")
    p.add_argument("--depurar", action="store_true", help="Muestra la traza completa ante errores.")
    return p


def describir_dispositivo(dispositivo: str) -> str:
    if dispositivo == "cuda":
        try:
            import torch
            nombre = torch.cuda.get_device_name(0)
            for prefijo in ("NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "AMD "):
                nombre = nombre.replace(prefijo, "")
            return f"GPU · {nombre}"
        except Exception:
            return "GPU · CUDA"
    return {"mps": "GPU · APPLE MPS", "cpu": "CPU"}.get(dispositivo, dispositivo.upper())


def preparar_banco_masivo(reconstruir: bool):
    """Carga el banco masivo; lo genera la primera vez (o con --reconstruir-banco)."""
    from src.banco_masivo import BancoMasivo, construir_banco

    banco = BancoMasivo()
    if banco.disponible and not reconstruir:
        return banco
    if not cfg.FUENTE_EMOJI.exists():
        print(f"[PixelHand] Aviso: no se encontró {cfg.FUENTE_EMOJI}; el modo BANCO usará conversión en vivo.")
        return banco
    print("[PixelHand] Generando el banco de sprites (sólo la primera vez, ~15 s)...")

    def progreso(k: int, n: int) -> None:
        if k % 200 == 0:
            print(f"[PixelHand]   {k}/{n}")

    try:
        total = construir_banco(progreso=progreso)
    except Exception as exc:
        print(f"[PixelHand] Aviso: no se pudo generar el banco ({exc}).")
        return banco
    print(f"[PixelHand] Banco listo: {total} sprites.")
    return BancoMasivo()


def elevar_prioridad() -> None:
    try:
        import psutil

        proceso = psutil.Process()
        if sys.platform.startswith("win"):
            proceso.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
        else:
            proceso.nice(-5)
        print("[PixelHand] Prioridad del proceso elevada.")
    except Exception as exc:
        print(f"[PixelHand] Aviso: no se pudo elevar la prioridad ({exc}).")


class Aplicacion:
    def __init__(self, args: argparse.Namespace) -> None:
        from src.control_servovisual import ActuadorSerial, ActuadorSimulado
        from src.detector_mano import DetectorMano
        from src.detector_objetos import DetectorAsincrono, DetectorObjetos
        from src.fuente_video import FuenteVideo
        from src.modelos_datos import ModoPixelArt
        from src.motor_pixel_art import MotorPixelArt
        from src.pipeline import Pipeline
        from src.validador_contacto import ValidadorContacto
        from src.visualizador import InfoHUD, Visualizador

        self.args = args
        if args.prioridad_alta:
            elevar_prioridad()
        print("[PixelHand] Abriendo fuente de video...")
        self.fuente = FuenteVideo(args.fuente, espejo=args.espejo, bucle=args.bucle)
        ancho, alto = self.fuente.ancho, self.fuente.alto
        print("[PixelHand] Cargando MediaPipe y YOLO-seg...")
        mano = DetectorMano(espejado=args.espejo)
        ruta_modelo = Path(args.modelo) if args.modelo else None
        objetos = DetectorObjetos(ruta_modelo, imgsz=args.imgsz, dispositivo=args.dispositivo,
                                  saltar_inferencia=args.saltar_inferencia)
        objetos.calentar((alto, ancho))
        if not args.sincrono and args.saltar_inferencia <= 1:
            objetos = DetectorAsincrono(objetos)
        banco_masivo = preparar_banco_masivo(args.reconstruir_banco)
        reconocedor = None
        if banco_masivo.disponible and cfg.RECONOCIMIENTO_VISUAL and not args.sin_reconocimiento:
            from src.reconocedor_visual import ReconocedorVisual
            reconocedor = ReconocedorVisual(banco_masivo, objetos.dispositivo)
        self.reconocedor = reconocedor
        motor = MotorPixelArt(args.resolucion, args.paleta, contorno=not args.sin_contorno,
                              modo=ModoPixelArt(args.modo), banco_masivo=banco_masivo, reconocedor=reconocedor)
        if args.puerto_serial:
            actuador = ActuadorSerial(args.puerto_serial, args.baudrate)
            salida = f"SERIAL {args.puerto_serial}"
            camara_virtual = False
        else:
            camara_virtual = not args.sin_camara_virtual
            actuador = ActuadorSimulado(ancho, alto, habilitada=camara_virtual)
            salida = "CÁMARA VIRTUAL" if camara_virtual else "SIMULADO"
        self.pipeline = Pipeline(mano, objetos, ValidadorContacto(), motor, actuador, ancho, alto)
        self.motor = motor
        self.visual = Visualizador()
        self.info = InfoHUD(
            dispositivo=describir_dispositivo(objetos.dispositivo),
            modelo=f"{objetos.nombre_modelo.replace('.pt', '')}@{objetos.imgsz}",
            backend_mano=mano.backend, fuente=self.fuente.descripcion, camara_virtual=camara_virtual,
            salida=salida, filtro=args.filtro, grabando=bool(args.grabar or args.grabar_hud),
            total_banco=len(banco_masivo),
        )
        self._grabador: Optional[cv2.VideoWriter] = None
        self._grabador_hud: Optional[cv2.VideoWriter] = None
        if args.grabar:
            self._grabador = self._abrir_grabador(args.grabar, (ancho, alto))
        if args.grabar_hud:
            self._grabador_hud = self._abrir_grabador(args.grabar_hud, (cfg.LIENZO_ANCHO, cfg.LIENZO_ALTO))
        self._registro = None
        if args.registro:
            Path(args.registro).parent.mkdir(parents=True, exist_ok=True)
            self._archivo_registro = open(args.registro, "w", newline="", encoding="utf-8")
            self._registro = csv.writer(self._archivo_registro)
            self._registro.writerow(["frame", "t", "dt", "estado", "id", "clase", "dx", "dy", "ex", "ey",
                                     "pan", "tilt", "fps"])
        self.ultimo_lienzo = None
        self.pausado = False

    def _abrir_grabador(self, ruta: str, tamano: tuple[int, int]) -> cv2.VideoWriter:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*("mp4v" if ruta.lower().endswith(".mp4") else "XVID"))
        grabador = cv2.VideoWriter(ruta, fourcc, self.fuente.fps_nominal, tamano)
        if not grabador.isOpened():
            raise ErrorRecurso(f"No se pudo crear el archivo de grabación '{ruta}'.")
        return grabador

    # ------------------------------------------------------------------
    def manejar_tecla(self, tecla: int) -> bool:
        """Devuelve False si se debe terminar."""
        if tecla < 0:
            return True
        k = chr(tecla & 0xFF).lower() if (tecla & 0xFF) < 128 else ""
        v = self.visual
        if tecla & 0xFF == 27 or k == "q":
            return False
        if k == "m":
            modo = self.motor.alternar_modo()
            v.notificar(f"MODO {modo.value}: " + ("SPRITES DEL BANCO" if modo.value == "BANCO"
                                                   else "PIXEL ART DEL OBJETO REAL"), "cian_neon")
        elif k == "n":
            self.motor.siguiente_alternativa()
            v.notificar("SIGUIENTE COINCIDENCIA DEL BANCO", "cian_neon")
        elif k == "x":
            self.info.mostrar_ejes = not self.info.mostrar_ejes
            v.notificar("EJES DE LA MANO " + ("VISIBLES" if self.info.mostrar_ejes else "OCULTOS"), "cian_neon")
        elif k == "p":
            v.notificar(f"PALETA {self.motor.rotar_paleta().replace('_', ' ')}", "cian_neon")
        elif k == "r":
            s = self.motor.rotar_resolucion()
            v.notificar(f"RESOLUCIÓN {s}X{s}", "cian_neon")
        elif k == "c":
            v.notificar("CONTORNO " + ("ACTIVADO" if self.motor.alternar_contorno() else "DESACTIVADO"),
                        "cian_neon")
        elif k == "g":
            self._guardar_sprite()
        elif k == "v":
            act = self.pipeline.actuador
            if hasattr(act, "recentrar"):
                act.recentrar()
                v.notificar("CÁMARA VIRTUAL RECENTRADA", "cian_neon")
        elif k == "f":
            filtros = list(cfg.FILTROS_CAMARA)
            self.info.filtro = filtros[(filtros.index(self.info.filtro) + 1) % len(filtros)]
            v.notificar(f"FILTRO {self.info.filtro}", "cian_neon")
        elif k == "t":
            self.info.vista_robot = not self.info.vista_robot
            v.notificar("VISTA DEL ROBOT" if self.info.vista_robot else "VISTA DE ESCENA", "cian_neon")
        elif k == " ":
            self.pausado = not self.pausado
            self.info.pausado = self.pausado
        elif k == "s" and self.ultimo_lienzo is not None:
            ruta = cfg.RAIZ_PROYECTO / "capturas" / f"hud_{time.strftime('%Y%m%d_%H%M%S')}.png"
            ruta.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(ruta), self.ultimo_lienzo)
            v.notificar(f"CAPTURA GUARDADA: {ruta.name}", "musgo")
        return True

    def _guardar_sprite(self) -> None:
        from src.modelos_datos import EstadoContacto

        if self.pipeline.validador.estado != EstadoContacto.ACTIVO:
            self.visual.notificar("NO HAY OBJETO EN MANO PARA GUARDAR", "rojo_sangre")
            return
        try:
            ruta = self.motor.guardar_actual()
        except OSError as exc:
            self.visual.notificar(f"ERROR AL GUARDAR: {exc}", "rojo_sangre")
            return
        if ruta is None:
            self.visual.notificar("SIN SPRITE PARA GUARDAR", "rojo_sangre")
        else:
            self.visual.notificar(f"SPRITE GUARDADO EN BANCO_SPRITES/{ruta.name}", "musgo")
            self.visual.anunciar("¡RELIQUIA GUARDADA!", ruta.name.upper(), "oro")

    # ------------------------------------------------------------------
    def ejecutar(self) -> None:
        args = self.args
        if not args.sin_ventana:
            cv2.namedWindow(cfg.NOMBRE_VENTANA, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
            cv2.resizeWindow(cfg.NOMBRE_VENTANA, cfg.LIENZO_ANCHO, cfg.LIENZO_ALTO)
        fps_ema = 0.0
        t_previo = time.perf_counter()
        t_total = 0.0
        n = 0
        salida = None
        datos = None
        while True:
            if not self.pausado or datos is None:
                datos = self.fuente.leer()
                if datos is None:
                    print("[PixelHand] Fin del video.")
                    break
                frame, crudo, dt = datos
                if self._grabador is not None:
                    self._grabador.write(crudo)
                salida = self.pipeline.procesar(frame, dt)
                t_total += dt
                n += 1
            ahora = time.perf_counter()
            periodo = max(ahora - t_previo, 1e-3)
            t_previo = ahora
            if not self.pausado:
                fps_ema = 1.0 / periodo if fps_ema == 0 else 0.9 * fps_ema + 0.1 / periodo
            self._actualizar_info(fps_ema)
            self.info.manos = salida.manos if salida is not None else []
            px = salida.pixel if salida is not None else None
            self.info.nombre_visual = px.nombre_sprite if (px is not None and px.metodo == "VISUAL"
                                                           and px.origen == "BANCO") else ""
            assert salida is not None
            lienzo = self.visual.componer(datos[0], salida.mano, salida.objetos, salida.contacto,
                                          salida.pixel, salida.comando, salida.vista, self.info)
            self.ultimo_lienzo = lienzo
            if self._grabador_hud is not None and not self.pausado:
                self._grabador_hud.write(lienzo)
            if self._registro is not None and not self.pausado:
                obj = salida.contacto.objeto_activo
                c = salida.comando
                self._registro.writerow([n, f"{t_total:.4f}", f"{datos[2]:.4f}", salida.contacto.estado.name,
                                         obj.id_seguimiento if obj else "", obj.nombre_clase if obj else "",
                                         c.dx_px, c.dy_px, f"{c.error_norm[0]:.4f}", f"{c.error_norm[1]:.4f}",
                                         f"{c.cmd_pan:.4f}", f"{c.cmd_tilt:.4f}", f"{fps_ema:.2f}"])
            if not args.sin_ventana:
                cv2.imshow(cfg.NOMBRE_VENTANA, lienzo)
                tecla = cv2.waitKeyEx(1)
                if not self.manejar_tecla(tecla):
                    break
                if cv2.getWindowProperty(cfg.NOMBRE_VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                    break
            if args.max_frames and n >= args.max_frames:
                break
        print(f"[PixelHand] {n} frames procesados. FPS final ~{fps_ema:.1f}")

    def _actualizar_info(self, fps: float) -> None:
        self.info.fps = fps
        rec = getattr(self, "reconocedor", None)
        if rec is not None and rec.error and not getattr(self, "_aviso_clip", False):
            self._aviso_clip = True
            print(f"[PixelHand] Aviso: reconocimiento visual desactivado ({rec.error}).")
            self.visual.notificar("RECONOCIMIENTO VISUAL NO DISPONIBLE: BÚSQUEDA POR CLASE", "naranja_ocaso")
        self.info.reconocimiento = ("LISTO" if rec.listo else ("ERROR" if rec.error else "CARGANDO")) if rec else "OFF"
        self.info.modo_pixel = self.motor.modo.value
        self.info.paleta_nombre = self.motor.nombre_paleta
        self.info.paleta_rgb = self.motor.paleta.rgb
        self.info.resolucion = self.motor.resolucion
        self.info.contorno = self.motor.contorno
        servos = getattr(self.pipeline.actuador, "servos", None)
        if servos is not None:
            self.info.servo_pan, self.info.servo_tilt = servos.pan, servos.tilt

    def cerrar(self) -> None:
        if self.args.captura and self.ultimo_lienzo is not None:
            Path(self.args.captura).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(self.args.captura, self.ultimo_lienzo)
            print(f"[PixelHand] Captura guardada en {self.args.captura}")
        for g in (self._grabador, self._grabador_hud):
            if g is not None:
                g.release()
        if self._registro is not None:
            self._archivo_registro.close()
        self.pipeline.cerrar()
        self.fuente.cerrar()
        cv2.destroyAllWindows()


def main(argv: Optional[list[str]] = None) -> int:
    args = construir_parser().parse_args(argv)
    app: Optional[Aplicacion] = None
    codigo = 0
    try:
        app = Aplicacion(args)
        app.ejecutar()
    except ErrorRecurso as exc:
        print(f"\n[PixelHand] ERROR: {exc}", file=sys.stderr)
        codigo = 1
    except KeyboardInterrupt:
        print("\n[PixelHand] Interrumpido por el usuario.")
    except Exception as exc:  # RNF-05: sin volcados de pila sin controlar
        print(f"\n[PixelHand] ERROR inesperado: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("[PixelHand] Ejecute con --depurar para ver la traza completa.", file=sys.stderr)
        if args.depurar:
            traceback.print_exc()
        codigo = 2
    finally:
        if app is not None:
            try:
                app.cerrar()
            except Exception as exc:
                print(f"[PixelHand] Aviso al cerrar: {exc}", file=sys.stderr)
    return codigo


if __name__ == "__main__":
    sys.exit(main())
