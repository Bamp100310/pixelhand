"""Compositor del HUD "Neon Cripta" en OpenCV (RF-06).

Panel izquierdo: cámara enriquecida (máscaras, esqueleto y ejes 3D de la mano,
vector (dx, dy), cámara virtual, mapa de pergamino). Panel derecho: relicario
con el sprite pixel art y bitácora de telemetría. No modifica los datos de entrada.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

import configuracion as cfg
from src import estilo_pixel as ep
from src.estilo_pixel import c
from src.modelos_datos import (ComandoServovisual, EstadoContacto, EstadoMano, ObjetoDetectado,
                               ResultadoContacto, ResultadoPixelArt)
from src.motor_pixel_art import Paleta, escalar_sprite, rgba_a_bgra


@dataclass
class InfoHUD:
    fps: float = 0.0
    dispositivo: str = "CPU"
    modelo: str = ""
    backend_mano: str = ""
    fuente: str = ""
    modo_pixel: str = "VIVO"
    paleta_nombre: str = cfg.PALETA_DEFECTO
    paleta_rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.uint8))
    resolucion: int = cfg.RESOLUCION_DEFECTO
    contorno: bool = True
    servo_pan: float = cfg.THETA_INICIAL_GRADOS
    servo_tilt: float = cfg.THETA_INICIAL_GRADOS
    camara_virtual: bool = True
    salida: str = "SIMULADO"
    grabando: bool = False
    filtro: str = cfg.FILTROS_CAMARA[0]
    vista_robot: bool = False
    pausado: bool = False
    mostrar_ejes: bool = cfg.MOSTRAR_EJES
    manos: list = field(default_factory=list)     # todas las manos detectadas
    total_banco: int = 0
    nombre_visual: str = ""                        # nombre reconocido por CLIP para el objeto activo
    reconocimiento: str = "OFF"                    # estado del reconocedor visual


_COLOR_ESTADO = {
    EstadoContacto.INACTIVO: "hierro_claro",
    EstadoContacto.VALIDANDO: "oro",
    EstadoContacto.ACTIVO: "rosa_neon",
    EstadoContacto.RETENIENDO: "naranja_ocaso",
}
_COLOR_ORIGEN = {"VIVO": "rosa_neon", "BANCO": "cian_neon", "FALLBACK_VIVO": "naranja_ocaso",
                 "VACIO": "hierro_claro"}
_FLECHA_DIR = {"DERECHA": "→", "IZQUIERDA": "←", "ARRIBA": "↑", "ABAJO": "↓",
               "CENTRADO": "◆", "ESPERANDO": "·", "RETENIENDO": "~"}


class Visualizador:
    # Geometría del lienzo (1280 x 720)
    ALTO_CABECERA = 68
    CAM = (18, 86, 704, 528)                     # área de imagen (x, y, w, h)
    MARCO_CAM = (8, 76, 732, 624)
    RELICARIO = (744, 76, 1272, 404)
    BITACORA = (744, 412, 1272, 712)
    VITRINA = (762, 112, 256)
    INFO_X = 1032
    TECLAS_Y = 632
    CINTA = (8, 662, 732, 712)
    RADAR = (168, 126)

    def __init__(self) -> None:
        self.ancho, self.alto = cfg.LIENZO_ANCHO, cfg.LIENZO_ALTO
        self._paleta_retro = Paleta("NEON_CRIPTA_16", cfg.PALETAS["NEON_CRIPTA_16"])
        self._lut_crepusculo = self._crear_lut()
        self._estrellas = self._crear_estrellas()
        self._base = self._construir_base()
        self._radar_base = ep.textura_pergamino(self.RADAR[1], self.RADAR[0], semilla=21)
        self._vitrina_base = self._crear_vitrina()
        self._historial = deque(maxlen=150)
        self._mensajes: deque[tuple[str, str, float]] = deque(maxlen=4)
        self._anuncio: Optional[tuple[str, str, str, float]] = None
        self._estado_previo = EstadoContacto.INACTIVO
        self._clase_previa = ""
        self._nombre_visual = ""
        self._obj_visual = None
        self._t0 = time.perf_counter()
        self.notificar("SISTEMA LISTO · SOSTÉN UN OBJETO FRENTE A LA CÁMARA", "cian_neon")

    # ------------------------------------------------------------------
    # Recursos estáticos
    # ------------------------------------------------------------------
    @staticmethod
    def _crear_lut() -> np.ndarray:
        x = np.arange(256, dtype=np.float32) / 255.0
        curva = x + 0.10 * np.sin(2 * np.pi * x) * (1 - x)           # contraste suave
        sombras = np.clip(1.0 - x / 0.55, 0, 1) ** 1.5
        luces = np.clip((x - 0.55) / 0.45, 0, 1) ** 1.2
        r = curva + 0.06 * sombras + 0.07 * luces
        g = curva * 0.96 + 0.01 * sombras
        b = curva + 0.12 * sombras - 0.06 * luces
        lut = np.stack([b, g, r], axis=1)
        return (np.clip(lut, 0, 1) * 255).astype(np.uint8).reshape(256, 1, 3)

    def _crear_estrellas(self) -> list[tuple[int, int, float]]:
        rng = np.random.default_rng(42)
        estrellas = []
        while len(estrellas) < 34:
            x, y = int(rng.integers(380, 990)) // 2 * 2, int(rng.integers(4, 34)) // 2 * 2
            if (x - 640) ** 2 + (y - 60) ** 2 > 52 ** 2:   # no sobre el sol
                estrellas.append((x, y, float(rng.random() * 6.28)))
        return estrellas

    def _crear_vitrina(self) -> np.ndarray:
        lado = self.VITRINA[2]
        base = ep.tablero(lado, lado, 16, (30, 22, 38), (38, 28, 48))
        return base

    def _construir_base(self) -> np.ndarray:
        img = ep.textura_piedra(self.alto, self.ancho)
        self._dibujar_cabecera(img)
        x0, y0, x1, y1 = self.MARCO_CAM
        ep.rect(img, x0 + 10, y0 + 10, x1 - 10, y1 - 10, c("noche"))
        ep.marco_madera(img, x0, y0, x1, y1, 10, semilla=8)
        for (px0, py0, px1, py1), titulo, sem in ((self.RELICARIO, "RELICARIO PIXEL", 12),
                                                   (self.BITACORA, "BITÁCORA SERVOVISUAL", 16)):
            interior = ep.textura_ruido(py1 - py0 - 16, px1 - px0 - 16,
                                        [c("violeta_oscuro"), c("violeta_oscuro"), c("piedra_2")],
                                        sem, bloque=2, densidades=[0.5, 0.42, 0.08])
            img[py0 + 8:py1 - 8, px0 + 8:px1 - 8] = interior
            ep.marco_madera(img, px0, py0, px1, py1, 8, semilla=sem)
            ep.cinta_titulo(img, (px0 + px1) // 2, py0 + 2, titulo, 2)
        self._dibujar_etiquetas_bitacora(img)
        self._dibujar_teclas(img)
        x0, y0, x1, y1 = self.CINTA
        img[y0:y1, x0:x1] = ep.textura_pergamino(y1 - y0, x1 - x0, semilla=31)
        ep.rect_borde(img, x0, y0, x1, y1, c("tinta"), 2)
        ep.remache(img, x0 + 8, y0 + 8)
        ep.remache(img, x1 - 9, y0 + 8)
        ep.remache(img, x0 + 8, y1 - 9)
        ep.remache(img, x1 - 9, y1 - 9)
        return img

    def _dibujar_cabecera(self, img: np.ndarray) -> None:
        h = self.ALTO_CABECERA
        cielo = np.zeros((h, self.ancho, 3), dtype=np.uint8)
        colores = [ep.bgr(col) for col in cfg.CIELO_OCASO]
        umbral = ep.bayer(h, self.ancho, 2)
        for y in range(h):
            pos = y / (h - 1) * (len(colores) - 1)
            i = min(int(pos), len(colores) - 2)
            frac = pos - i
            fila = umbral[y] < frac
            cielo[y, ~fila] = colores[i]
            cielo[y, fila] = colores[i + 1]
        img[:h] = cielo
        # Sol sintético con franjas
        cx, cy, radio = 640, 60, 46
        yy, xx = np.mgrid[0:h, 0:self.ancho]
        dentro = (xx - cx) ** 2 + (yy - cy) ** 2 <= radio ** 2
        franjas = np.ones_like(dentro)
        for k, y_f in enumerate(range(cy - 22, h, 8)):
            franjas[y_f: y_f + 1 + k // 2] = False
        tonos = [ep.bgr((255, 222, 120)), ep.bgr((255, 170, 90)), ep.bgr((255, 110, 120)), ep.bgr((240, 70, 150))]
        for y in range(max(0, cy - radio), h):
            t = (y - (cy - radio)) / (radio + (h - cy))
            col = tonos[min(len(tonos) - 1, int(t * len(tonos)))]
            fila = dentro[y] & franjas[y]
            img[y, fila] = col
        # Siluetas: palmeras, cementerio y capilla
        sil = ep.bgr((24, 8, 34))
        suelo = h - 6
        ep.rect(img, 360, suelo, self.ancho, h, sil)
        for x, alto, inc in ((420, 38, 1), (456, 28, -1), (548, 46, 1), (728, 42, -1), (930, 40, -1), (962, 30, 1)):
            ep.palmera(img, x, suelo, alto, sil, inc)
        for i, x in enumerate(range(480, 1000, 30)):
            if 590 < x < 690 or 790 < x < 860:
                continue
            ep.lapida(img, x + (i * 7) % 11, suelo, sil, i % 3)
        ep.capilla(img, 800, suelo, sil, ep.bgr((255, 196, 90)))
        # Reja
        for x in range(372, 1000, 6):
            if 796 < x < 846:
                continue
            ep.rect(img, x, suelo - 10, x + 2, suelo, sil)
        ep.rect(img, 372, suelo - 8, 1000, suelo - 6, sil)
        # Horizonte neón
        ep.rect(img, 0, h - 2, self.ancho, h, c("rosa_neon"))
        ep.rect(img, 0, h, self.ancho, h + 2, ep.escalar_color(c("rosa_neon"), 0.4))
        # Título
        ep.texto(img, "PIXELHAND", 18, 12, c("oro"), 4, contorno=c("noche"), sombra=ep.bgr((80, 20, 90)),
                 degradado=[c("vela"), c("oro"), c("naranja_ocaso"), c("rosa_neon")])
        ep.texto(img, "SERVOVISUAL", 252, 14, c("cian_neon"), 2, contorno=c("noche"))
        ep.texto(img, "VISIÓN · IA · MINI ROBOTS", 252, 36, c("hueso"), 1, contorno=c("noche"))
        # Letrero colgante de madera (zona derecha)
        x0, y0, x1, y1 = 1004, 4, 1274, 62
        img[y0:y1, x0:x1] = ep.textura_madera(y1 - y0, x1 - x0, semilla=77)
        ep.rect_borde(img, x0, y0, x1, y1, c("noche"), 2)
        for x in (x0 + 7, x1 - 8):
            ep.remache(img, x, y0 + 7)
            ep.remache(img, x, y1 - 8)
        ep.rect(img, 1016, 14, 1140, 54, ep.escalar_color(c("madera_oscura"), 0.8))
        ep.rect_borde(img, 1016, 14, 1140, 54, c("noche"), 2)
        ep.texto(img, "AGARRE", 1078, 8, c("hueso"), 1, contorno=c("noche"), alinear="centro")

    def _dibujar_etiquetas_bitacora(self, img: np.ndarray) -> None:
        izq = ["ESTADO", "OBJETO", "CONFIANZA", "CONTACTO", "COHERENCIA", "DISTANCIA",
               "VEL OBJETO", "DX  DY", "EX  EY", "DIRECCIÓN"]
        der = ["MANO", "YAW", "PITCH", "ROLL", "VEL XY", "VZ ESCALA", "PAN", "TILT", "SERVOS", "SALIDA"]
        for i, (a, b) in enumerate(zip(izq, der)):
            y = 452 + i * 22
            ep.texto(img, a, 764, y + 4, ep.escalar_color(c("hueso"), 0.75), 1)
            ep.texto(img, b, 1014, y + 4, ep.escalar_color(c("hueso"), 0.75), 1)
            ep.rect(img, 764, y + 18, 1000, y + 19, c("piedra_3"))
            ep.rect(img, 1014, y + 18, 1256, y + 19, c("piedra_3"))
        ep.rect(img, 1005, 448, 1007, 670, c("madera_oscura"))
        ep.texto(img, "ERROR EX/EY", 764, 676, ep.escalar_color(c("hueso"), 0.75), 1)

    def _dibujar_teclas(self, img: np.ndarray) -> None:
        teclas = [("M", "MODO"), ("N", "OTRO"), ("P", "PALETA"), ("R", "RES"), ("G", "GUARDAR"),
                  ("V", "CENTRAR"), ("F", "FILTRO"), ("T", "VISTA"), ("X", "EJES"), ("Q", "SALIR")]
        anchos = [22 + 5 + ep.ancho_texto(e, 1) for _, e in teclas]
        sep = (self.MARCO_CAM[2] - self.MARCO_CAM[0] - sum(anchos)) / (len(teclas) + 1)
        x = self.MARCO_CAM[0] + sep
        self._pos_teclas = {}
        for (l, e), w in zip(teclas, anchos):
            self._pos_teclas[l] = int(x)
            ep.tecla(img, int(x), self.TECLAS_Y, l, e)
            x += w + sep

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    def notificar(self, mensaje: str, color: str = "oro") -> None:
        self._mensajes.appendleft((mensaje, color, time.perf_counter()))

    def anunciar(self, titulo: str, subtitulo: str = "", color: str = "rosa_neon") -> None:
        self._anuncio = (titulo, subtitulo, color, time.perf_counter())

    def componer(self, frame: np.ndarray, mano: EstadoMano, objetos: list[ObjetoDetectado],
                 contacto: ResultadoContacto, pixel: ResultadoPixelArt, comando: ComandoServovisual,
                 vista: tuple[int, int, int, int], info: InfoHUD) -> np.ndarray:
        t = time.perf_counter() - self._t0
        self._detectar_transiciones(contacto)
        self._historial.append(comando.error_norm if contacto.objeto_activo is not None else (np.nan, np.nan))
        if info.nombre_visual:
            if self._anuncio is not None and self._anuncio[0] == "¡OBJETO EN MANO!":
                self._anuncio = (self._anuncio[0], info.nombre_visual.upper()) + self._anuncio[2:]
            if contacto.objeto_activo is not None:
                self._clase_previa = info.nombre_visual.upper()
        self._nombre_visual = info.nombre_visual
        lienzo = self._base.copy()
        self._cabecera_dinamica(lienzo, contacto, info, t)
        self._panel_camara(lienzo, frame, mano, objetos, contacto, comando, vista, info, t)
        self._relicario(lienzo, contacto, pixel, info, t)
        self._bitacora(lienzo, mano, contacto, comando, info, t)
        self._cinta(lienzo, info, t)
        return lienzo

    # ------------------------------------------------------------------
    def _detectar_transiciones(self, contacto: ResultadoContacto) -> None:
        estado = contacto.estado
        if estado == EstadoContacto.ACTIVO and self._estado_previo in (EstadoContacto.VALIDANDO,
                                                                        EstadoContacto.INACTIVO):
            clase = contacto.objeto_activo.nombre_clase.upper() if contacto.objeto_activo else ""
            self.anunciar("¡OBJETO EN MANO!", clase, "rosa_neon")
            self._clase_previa = clase
        elif estado == EstadoContacto.INACTIVO and self._estado_previo in (EstadoContacto.ACTIVO,
                                                                            EstadoContacto.RETENIENDO):
            self.anunciar("OBJETO LIBERADO", self._clase_previa, "hierro_claro")
        self._estado_previo = estado

    def _cabecera_dinamica(self, img: np.ndarray, contacto: ResultadoContacto, info: InfoHUD,
                           t: float) -> None:
        for x, y, fase in self._estrellas:
            v = 0.5 + 0.5 * math.sin(t * 2.2 + fase)
            if v > 0.35:
                col = ep.mezclar(ep.bgr((120, 60, 140)), c("hueso"), v)
                ep.rect(img, x, y, x + 2, y + 2, col)
        for k in range(2):  # murciélagos
            periodo = 9.0 + 4 * k
            fase = ((t + k * 5.1) % periodo) / periodo
            x = int(1000 - fase * 640) // 2 * 2
            y = int(18 + 10 * k + 6 * math.sin(t * 3 + k)) // 2 * 2
            ep.murcielago(img, x, y, int(t * 8 + k), ep.bgr((24, 8, 34)))
        # Velas de agarre
        estado = contacto.estado
        encendidas = 0
        if estado == EstadoContacto.VALIDANDO:
            encendidas = int(math.ceil(contacto.progreso_activacion * 5))
        elif estado in (EstadoContacto.ACTIVO, EstadoContacto.RETENIENDO):
            encendidas = 5
        for i in range(5):
            x = 1024 + i * 23
            ep.vela(img, x, 52, i < encendidas, t, semilla=i,
                    brillo=1.0 if estado == EstadoContacto.ACTIVO else 0.85,
                    apagandose=estado == EstadoContacto.RETENIENDO)
        # FPS y dispositivo
        col_fps = c("musgo") if info.fps >= 25 else (c("oro") if info.fps >= 15 else c("rojo_sangre"))
        ep.texto(img, f"{info.fps:4.1f}", 1262, 14, col_fps, 3, contorno=c("noche"), alinear="der")
        ep.texto(img, "FPS", 1154, 16, c("hueso"), 1, contorno=c("noche"))
        ep.texto(img, info.dispositivo.upper(), 1262, 44, c("cian_neon"), 1, contorno=c("noche"), alinear="der")
        if info.grabando and int(t * 2) % 2 == 0:
            ep.texto(img, "● REC", 1154, 44, c("rojo_sangre"), 1, contorno=c("noche"))
        if info.pausado:
            ep.texto(img, "PAUSA", 1154, 30, c("oro"), 1, contorno=c("noche"))

    # ------------------------------------------------------------------
    # Panel de cámara
    # ------------------------------------------------------------------
    def _filtrar(self, img: np.ndarray, filtro: str) -> np.ndarray:
        if filtro == "CREPUSCULO":
            img = cv2.LUT(img, self._lut_crepusculo)
            img[::3] = (img[::3].astype(np.uint16) * 13 // 16).astype(np.uint8)
            return img
        if filtro == "RETRO":
            h, w = img.shape[:2]
            peq = cv2.resize(img, (max(1, w // 5), max(1, h // 5)), interpolation=cv2.INTER_AREA)
            rgb01 = peq[..., ::-1].astype(np.float32) / 255.0
            cuant = self._paleta_retro.cuantizar(rgb01)[..., ::-1]
            return cv2.resize(np.ascontiguousarray(cuant), (w, h), interpolation=cv2.INTER_NEAREST)
        return img

    def _panel_camara(self, lienzo, frame, mano, objetos, contacto, comando, vista, info, t) -> None:
        cx0, cy0, cw, ch = self.CAM
        H, W = frame.shape[:2]
        robot = info.vista_robot and info.camara_virtual
        rx0, ry0, rw, rh = vista if robot else (0, 0, W, H)
        esc = min(cw / rw, ch / rh)
        dw, dh = int(rw * esc), int(rh * esc)
        img = cv2.resize(frame[ry0:ry0 + rh, rx0:rx0 + rw], (dw, dh), interpolation=cv2.INTER_LINEAR)
        img = self._filtrar(img, info.filtro)

        def m(p) -> tuple[int, int]:
            return int(round((p[0] - rx0) * esc)), int(round((p[1] - ry0) * esc))

        # Oscurece fuera de la cámara virtual (vista de escena)
        if info.camara_virtual and not robot:
            a, b = m((vista[0], vista[1]))
            a2, b2 = m((vista[0] + vista[2], vista[1] + vista[3]))
            oscuro = cv2.convertScaleAbs(img, alpha=0.5)
            oscuro[b:b2, a:a2] = img[b:b2, a:a2]
            img = oscuro

        activo = contacto.objeto_activo
        candidato = contacto.objeto_candidato
        self._obj_visual = activo
        id_act = activo.id_seguimiento if activo else None
        id_cand = candidato.id_seguimiento if candidato else None
        for obj in objetos:
            if obj.id_seguimiento is not None and obj.id_seguimiento in (id_act, id_cand):
                continue
            if obj.id_seguimiento is None and activo is not None and obj.caja_xyxy == activo.caja_xyxy:
                continue
            self._dibujar_objeto(img, obj, m, esc, "secundario", t)
        if candidato is not None:
            self._dibujar_objeto(img, candidato, m, esc, "candidato", t, contacto.progreso_activacion)
        if activo is not None:
            modo = "activo" if contacto.estado == EstadoContacto.ACTIVO else "reteniendo"
            self._dibujar_objeto(img, activo, m, esc, modo, t)

        self._dibujar_vista(img, vista, m, esc, comando, activo, info, robot, t)
        manos = info.manos or ([mano] if mano.detectada else [])
        for k, mk in enumerate(manos):
            principal = mk is mano
            self._dibujar_mano(img, mk, contacto if principal else None, m, esc, info.mostrar_ejes)
        if contacto.mano_oculta and activo is not None:
            ax0, ay0 = m((activo.caja_xyxy[0], activo.caja_xyxy[1]))
            if int(t * 3) % 2 == 0:
                ep.texto(img, "MANO OCULTA · SOSTENIENDO", ax0, ay0 - 30, c("naranja_ocaso"), 1,
                         contorno=c("noche"))
        self._estado_pill(img, contacto, t)
        self._radar(img, frame.shape[:2], vista, mano, objetos, activo, info, t)
        self._dibujar_anuncio(img, t)

        ox, oy = cx0 + (cw - dw) // 2, cy0 + (ch - dh) // 2
        lienzo[oy:oy + dh, ox:ox + dw] = img
        col = c(_COLOR_ESTADO[contacto.estado])
        pulso = 0.75 + 0.25 * math.sin(t * 6) if contacto.estado == EstadoContacto.ACTIVO else 0.7
        ep.rect_borde(lienzo, cx0 - 2, cy0 - 2, cx0 + cw + 2, cy0 + ch + 2, ep.escalar_color(col, pulso), 2)

    def _nombre_obj(self, obj: ObjetoDetectado) -> str:
        return self._nombre_visual if (self._nombre_visual and obj is self._obj_visual) else obj.nombre_clase

    def _dibujar_objeto(self, img, obj: ObjetoDetectado, m, esc, modo: str, t: float,
                        progreso: float = 0.0) -> None:
        x0, y0, x1, y1 = obj.caja_xyxy
        roi = obj.mascara_binaria[y0:y1 + 1, x0:x1 + 1]
        if roi.size == 0:
            return
        contornos, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pts = [np.round((cnt.reshape(-1, 2) + (x0, y0) - (0, 0)) * 1.0).astype(np.float32) for cnt in contornos]
        a = m((x0, y0))
        pts_d = [np.round((p - np.array([x0, y0])) * esc + np.array(a)).astype(np.int32) for p in pts]
        if modo == "activo":
            col = c("rosa_neon")
            # tinte de máscara
            b = m((x1 + 1, y1 + 1))
            ax, ay = max(0, a[0]), max(0, a[1])
            bx, by = min(img.shape[1], b[0]), min(img.shape[0], b[1])
            if bx > ax and by > ay:
                mk = cv2.resize(roi, (b[0] - a[0], b[1] - a[1]), interpolation=cv2.INTER_NEAREST)
                mk = mk[ay - a[1]:by - a[1], ax - a[0]:bx - a[0]].astype(bool)
                region = img[ay:by, ax:bx]
                tinte = (region.astype(np.uint16) * 5 + np.array(col, np.uint16) * 3) // 8
                region[mk] = tinte[mk].astype(np.uint8)
            cv2.polylines(img, pts_d, True, ep.escalar_color(col, 0.45), 6, cv2.LINE_8)
            cv2.polylines(img, pts_d, True, col, 2, cv2.LINE_8)
            etiqueta, col_tag = f"★ {self._nombre_obj(obj)} #{obj.id_seguimiento}", "rosa_neon"
        elif modo == "reteniendo":
            col = c("naranja_ocaso") if int(t * 8) % 2 == 0 else ep.escalar_color(c("naranja_ocaso"), 0.5)
            for p in pts_d:
                for i in range(0, len(p), 2):
                    ep.linea(img, p[i], p[(i + 1) % len(p)], col, 2)
            etiqueta, col_tag = f"~ {self._nombre_obj(obj)} #{obj.id_seguimiento}", "naranja_ocaso"
        elif modo == "candidato":
            col = c("oro")
            grosor = 2 + (int(t * 10) % 2)
            cv2.polylines(img, pts_d, True, col, grosor, cv2.LINE_8)
            etiqueta, col_tag = f"? {self._nombre_obj(obj)} #{obj.id_seguimiento}", "oro"
        else:
            col = ep.escalar_color(c("hierro_claro"), 0.9)
            cv2.polylines(img, pts_d, True, col, 1, cv2.LINE_8)
            etiqueta, col_tag = f"{obj.nombre_clase} {obj.confianza:.2f}", "hierro_claro"

        # Eje principal y centroide (activo / candidato)
        if modo in ("activo", "candidato", "reteniendo"):
            cx, cy = m(obj.centro_px)
            if obj.angulo_grados is not None:
                largo = 0.42 * max(x1 - x0, y1 - y0) * esc
                ang = math.radians(obj.angulo_grados)
                d = (largo * math.cos(ang), largo * math.sin(ang))
                ep.linea(img, (cx - d[0], cy - d[1]), (cx + d[0], cy + d[1]), c("oro"), 2)
            ep.cuadro(img, cx, cy, 6, c("oro"), c("noche"))

        # Etiqueta tipo marbete de pergamino
        tx, ty = m((x0, y0))
        texto_tag = etiqueta.upper()
        w = ep.ancho_texto(texto_tag, 1) + 10
        ty = max(0, ty - 16)
        tx = min(max(0, tx), img.shape[1] - w)
        fondo = c("pergamino") if modo != "secundario" else c("piedra_3")
        ep.rect(img, tx, ty, tx + w, ty + 14, fondo)
        ep.rect_borde(img, tx, ty, tx + w, ty + 14, c(col_tag), 2)
        ep.texto(img, texto_tag, tx + 5, ty + 4, c("tinta") if modo != "secundario" else c("hueso"), 1)
        if modo == "candidato":
            ep.barra(img, tx, ty + 14, w, 6, progreso, c("oro"))

    def _dibujar_vista(self, img, vista, m, esc, comando, activo, info, robot, t) -> None:
        vx, vy, vw, vh = vista
        if not info.camara_virtual:
            H, W = img.shape[:2]
            vx, vy, vw, vh = 0, 0, int(round(W / esc)), int(round(H / esc))
        a, b = m((vx, vy))
        a2, b2 = m((vx + vw, vy + vh))
        cxv, cyv = m((vx + vw / 2.0, vy + vh / 2.0))
        if info.camara_virtual:
            col = c("cian_neon")
            ep.esquinas(img, a + 2, b + 2, a2 - 3, b2 - 3, col, 22, 3)
            etiqueta = "VISTA DEL ROBOT" if robot else "CÁMARA VIRTUAL"
            ep.texto(img, etiqueta, a2 - 30, b + 8, col, 1, contorno=c("noche"), alinear="der")
        # Zona muerta
        zx = int(cfg.ZONA_MUERTA * vw / 2 * esc)
        zy = int(cfg.ZONA_MUERTA * vh / 2 * esc)
        col_zm = ep.escalar_color(c("cian_neon"), 0.6)
        for p0, p1 in (((cxv - zx, cyv - zy), (cxv + zx, cyv - zy)), ((cxv - zx, cyv + zy), (cxv + zx, cyv + zy)),
                       ((cxv - zx, cyv - zy), (cxv - zx, cyv + zy)), ((cxv + zx, cyv - zy), (cxv + zx, cyv + zy))):
            ep.linea_discontinua(img, p0, p1, col_zm, 1, 4, 4)
        # Retícula en cruz
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ep.rect(img, cxv + dx * 6 - (dy != 0), cyv + dy * 6 - (dx != 0),
                    cxv + dx * 16 + (dy != 0) + 1, cyv + dy * 16 + (dx != 0) + 1, c("hueso"))
        ep.cuadro(img, cxv, cyv, 4, c("rosa_neon"))
        # Vector (dx, dy)
        if activo is not None:
            ox, oy = m(activo.centro_px)
            col = c("oro") if comando.activo else ep.escalar_color(c("oro"), 0.5)
            ep.linea_discontinua(img, (cxv, cyv), (ox, oy), ep.escalar_color(col, 0.4), 4, 10, 6, fase=t * 40)
            ep.flecha(img, (cxv, cyv), (ox, oy), col, 2, 12)
            etiqueta = f"DX {comando.dx_px:+d}  DY {comando.dy_px:+d}"
            mx, my = (cxv + ox) // 2 + 10, (cyv + oy) // 2 - 6
            ep.texto(img, etiqueta, mx, my, col, 1, contorno=c("noche"))

    def _dibujar_mano(self, img, mano: EstadoMano, contacto: Optional[ResultadoContacto], m, esc,
                      ejes: bool = False) -> None:
        lm = [m(p) for p in mano.landmarks_px]
        tono = c("cian_neon") if mano.lateralidad == "Right" else c("lila")
        for i, j in cfg.CONEXIONES_MANO:
            ep.linea(img, lm[i], lm[j], ep.escalar_color(tono, 0.45), 5)
        for i, j in cfg.CONEXIONES_MANO:
            ep.linea(img, lm[i], lm[j], tono, 2)
        en_contacto = set(contacto.indices_contacto) if contacto is not None else set()
        for k, p in enumerate(lm):
            if k in en_contacto:
                ep.cuadro(img, p[0], p[1], 8, c("oro"), c("noche"))
            elif k in cfg.INDICES_CONTACTO:
                ep.cuadro(img, p[0], p[1], 6, c("rosa_neon"), c("noche"))
            else:
                ep.cuadro(img, p[0], p[1], 4, c("hueso"), c("noche"))
        if ejes and mano.matriz_rotacion is not None and mano.centro_px is not None:
            centro = m(mano.centro_px)
            extremos = [m(p) for p in _ejes_frame(mano)]
            for (nombre, col), fin in zip((("X", "eje_x"), ("Y", "eje_y"), ("Z", "eje_z")), extremos):
                ep.linea(img, centro, fin, c("noche"), 6)
                ep.linea(img, centro, fin, c(col), 3)
                ep.cuadro(img, fin[0], fin[1], 6, c(col), c("noche"))
                ep.texto(img, nombre, fin[0] + 6, fin[1] - 10, c(col), 1, contorno=c("noche"))
            ep.cuadro(img, centro[0], centro[1], 8, c("hueso"), c("noche"))
        muneca = lm[0]
        lado = {"Right": "DER", "Left": "IZQ"}.get(mano.lateralidad, "?")
        ep.texto(img, f"MANO {lado} {mano.confianza * 100:.0f}%", muneca[0] - 30, muneca[1] + 12,
                 tono, 1, contorno=c("noche"))

    def _estado_pill(self, img, contacto: ResultadoContacto, t: float) -> None:
        estado = contacto.estado
        col = c(_COLOR_ESTADO[estado])
        txt = f"● {estado.value}"
        w = ep.ancho_texto(txt, 2) + 20
        ep.rect(img, 10, 10, 10 + w, 36, c("noche"))
        ep.rect_borde(img, 10, 10, 10 + w, 36, col, 2)
        if estado == EstadoContacto.RETENIENDO:
            ep.barra(img, 10, 38, w, 6, 1.0 - contacto.progreso_perdida, c("naranja_ocaso"))
        elif estado == EstadoContacto.VALIDANDO:
            ep.barra(img, 10, 38, w, 6, contacto.progreso_activacion, c("oro"))
        visible = estado != EstadoContacto.ACTIVO or int(t * 3) % 4 != 0
        ep.texto(img, txt if visible else "  " + estado.value, 20, 17, col, 2)

    def _radar(self, img, forma, vista, mano, objetos, activo, info, t) -> None:
        rw, rh = self.RADAR
        H, W = img.shape[:2]
        x0, y0 = W - rw - 10, H - rh - 10
        capa = self._radar_base.copy()
        ep.rect_borde(capa, 0, 0, rw, rh, c("tinta"), 2)
        fh, fw = forma
        mx0, my0, mw, mh = 8, 18, rw - 16, rh - 26
        e = min(mw / fw, mh / fh)
        ox, oy = mx0 + (mw - int(fw * e)) // 2, my0 + (mh - int(fh * e)) // 2
        tinta = c("tinta")
        ep.rect_borde(capa, ox, oy, ox + int(fw * e), oy + int(fh * e), ep.escalar_color(c("pergamino_oscuro"), 0.8), 1)

        def r(p) -> tuple[int, int]:
            return ox + int(p[0] * e), oy + int(p[1] * e)

        if info.camara_virtual:
            a, b = r((vista[0], vista[1]))
            a2, b2 = r((vista[0] + vista[2], vista[1] + vista[3]))
            ep.rect_borde(capa, a, b, a2, b2, tinta, 2)
            ep.rect(capa, (a + a2) // 2 - 1, (b + b2) // 2 - 1, (a + a2) // 2 + 1, (b + b2) // 2 + 1, tinta)
        for obj in objetos:
            p = r(obj.centro_px)
            ep.cuadro(capa, p[0], p[1], 4, ep.escalar_color(c("pergamino_oscuro"), 0.6))
        for mk in (info.manos or ([mano] if mano.detectada else [])):
            if mk.centro_px is not None:
                p = r(mk.centro_px)
                ep.cuadro(capa, p[0], p[1], 6, c("azul_profundo"), tinta)
        if activo is not None:
            p = r(activo.centro_px)
            lado = 6 + 2 * (int(t * 6) % 2)
            ep.cuadro(capa, p[0], p[1], lado, c("rosa_neon"), tinta)
        ep.texto(capa, "MAPA", 8, 6, tinta, 1)
        ep.texto(capa, "N↑", rw - 8, 6, tinta, 1, alinear="der")
        img[y0:y0 + rh, x0:x0 + rw] = capa

    def _dibujar_anuncio(self, img, t: float) -> None:
        if self._anuncio is None:
            return
        titulo, sub, color, t_ini = self._anuncio
        dt = time.perf_counter() - t_ini
        if dt > cfg.DURACION_ANUNCIO:
            self._anuncio = None
            return
        H, W = img.shape[:2]
        dur = cfg.DURACION_ANUNCIO
        apertura = min(1.0, dt / 0.15, (dur - dt) / 0.2)
        alto = int(84 * max(0.0, apertura)) // 2 * 2
        yc = H // 2 - 70
        if alto > 0:
            y0, y1 = yc - alto // 2, yc + alto // 2
            img[y0:y1] = cv2.convertScaleAbs(img[y0:y1], alpha=0.3)
            ep.rect(img, 0, y0, W, y0 + 2, c(color))
            ep.rect(img, 0, y1 - 2, W, y1, c(color))
        if 0.1 < dt < dur - 0.15:
            degradado = ([c("vela"), c("oro"), c("naranja_ocaso"), c("rosa_neon")]
                         if color == "rosa_neon" else None)
            ep.texto(img, titulo, W // 2, yc - 26, c(color), 4, contorno=c("noche"),
                     sombra=ep.bgr((60, 10, 70)), alinear="centro", degradado=degradado)
            if sub:
                ep.texto(img, sub, W // 2, yc + 12, c("cian_neon"), 2, contorno=c("noche"), alinear="centro")

    # ------------------------------------------------------------------
    # Relicario (sprite pixel art)
    # ------------------------------------------------------------------
    def _relicario(self, img, contacto: ResultadoContacto, pixel: ResultadoPixelArt, info: InfoHUD,
                   t: float) -> None:
        vx, vy, lado = self.VITRINA
        vitrina = self._vitrina_base.copy()
        col_estado = c(_COLOR_ESTADO[contacto.estado])
        if pixel.sprite_rgba is not None:
            grande = rgba_a_bgra(escalar_sprite(pixel.sprite_rgba, lado - 16))
            sh, sw = grande.shape[:2]
            bob = int(round(3 * math.sin(t * 2.4))) * 2 if contacto.estado == EstadoContacto.ACTIVO else 0
            sx, sy = (lado - sw) // 2, (lado - sh) // 2 - 6 + bob
            # sombra pixel elíptica
            ancho_sombra = sw // 2 - abs(bob) * 2
            cv2.ellipse(vitrina, (lado // 2, lado - 14), (max(8, ancho_sombra), 6), 0, 0, 360,
                        (14, 10, 18), -1, cv2.LINE_8)
            ep.pegar_rgba(vitrina, grande, sx, sy)
        else:
            ep.texto(vitrina, "?", lado // 2, lado // 2 - 50, ep.escalar_color(c("hueso"), 0.35), 12,
                     alinear="centro")
            ep.texto(vitrina, "SIN RELIQUIA", lado // 2, lado - 50, c("hueso"), 2, alinear="centro",
                     contorno=c("noche"))
            ep.texto(vitrina, "SOSTÉN UN OBJETO", lado // 2, lado - 28, ep.escalar_color(c("hueso"), 0.7), 1,
                     alinear="centro")
        img[vy:vy + lado, vx:vx + lado] = vitrina
        intensidad = 0.75 + 0.25 * math.sin(t * 4) if contacto.estado == EstadoContacto.ACTIVO else 0.6
        ep.brillo_rect(img, vx - 2, vy - 2, vx + lado + 2, vy + lado + 2, col_estado, intensidad)

        # Placa bajo la vitrina
        py0, py1 = vy + lado + 8, vy + lado + 28
        img[py0:py1, vx:vx + lado] = ep.textura_pergamino(py1 - py0, lado, semilla=5)
        ep.rect_borde(img, vx, py0, vx + lado, py1, c("tinta"), 2)
        obj = contacto.objeto_activo or contacto.objeto_candidato
        placa = (f"ID #{obj.id_seguimiento} · CONF {obj.confianza * 100:.0f}%" if obj else "VITRINA VACÍA")
        ep.texto(img, placa, vx + lado // 2, py0 + 7, c("tinta"), 1, alinear="centro")

        # Columna de información
        x = self.INFO_X
        visual = pixel.metodo == "VISUAL" and pixel.origen == "BANCO"
        if visual:
            ep.texto(img, f"VISTO POR IA · YOLO DIJO: {pixel.clase_asociada}".upper(), x, 114,
                     ep.escalar_color(c("hueso"), 0.7), 1)
            nombre = (pixel.nombre_sprite or "—").upper()
        else:
            ep.texto(img, "CLASE", x, 114, ep.escalar_color(c("hueso"), 0.7), 1)
            nombre = ((obj.nombre_clase if obj else "") or pixel.clase_asociada or "—").upper()
        if nombre == "—":
            nombre = "NINGUNA"
        escala = 3 if ep.ancho_texto(nombre, 3) <= 228 else 2
        if ep.ancho_texto(nombre, escala) > 228:
            escala = 1
        ep.texto(img, nombre, x, 128, c("oro"), escala, contorno=c("noche"))
        # Insignia de origen
        origen = pixel.origen
        col_o = c(_COLOR_ORIGEN.get(origen, "hierro_claro"))
        txt_o = origen.replace("_", " ")
        w = ep.ancho_texto(txt_o, 2) + 16
        ep.rect(img, x, 160, x + w, 182, c("noche"))
        ep.rect_borde(img, x, 160, x + w, 182, col_o, 2)
        ep.texto(img, txt_o, x + 8, 165, col_o, 2)
        if pixel.origen == "BANCO" and pixel.coincidencias:
            # Resultados del buscador del banco
            fuente = (f"IA {pixel.certeza * 100:.0f}%" if pixel.metodo == "VISUAL"
                      else ("TU SPRITE" if pixel.metodo == "USUARIO" else "POR CLASE"))
            ep.texto(img, f"BANCO · {info.total_banco} SPRITES · {fuente}" if info.total_banco else "BANCO",
                     x, 194, ep.escalar_color(c("hueso"), 0.7), 1)
            nombre_sp = (pixel.nombre_sprite or "").upper()
            esc_n = 2 if ep.ancho_texto(nombre_sp, 2) <= 228 else 1
            ep.texto(img, nombre_sp, x, 206 + (0 if esc_n == 2 else 4), c("cian_neon"), esc_n)
            for k, (_, sp) in enumerate(pixel.coincidencias[:4]):
                fx, fy = x + k * 57, 228
                sel = k == pixel.alternativa % len(pixel.coincidencias)
                ep.rect(img, fx, fy, fx + 52, fy + 52, c("noche"))
                ep.rect_borde(img, fx, fy, fx + 52, fy + 52, c("oro") if sel else c("piedra_3"), 2)
                mini = rgba_a_bgra(cv2.resize(sp, (48, 48), interpolation=cv2.INTER_NEAREST))
                ep.pegar_rgba(img, mini, fx + 2, fy + 2)
            ep.texto(img, "N = OTRA OPCIÓN" if len(pixel.coincidencias) > 1 else "ÚNICA COINCIDENCIA",
                     x, 288, ep.escalar_color(c("hueso"), 0.6), 1)
        else:
            # Paleta
            ep.texto(img, "PALETA", x, 194, ep.escalar_color(c("hueso"), 0.7), 1)
            ep.texto(img, info.paleta_nombre.replace("_", " "), x, 206, c("cian_neon"), 2)
            colores = info.paleta_rgb
            n = len(colores)
            if n > 16:
                columnas, lado_s, paso = 16, 12, 14
            elif n > 4:
                columnas, lado_s, paso = 8, 24, 28
            else:
                columnas, lado_s, paso = 8, 48, 52
            if n == 0:
                ep.texto(img, "SE CALCULA POR OBJETO", x, 232, ep.escalar_color(c("hueso"), 0.6), 1)
            for i, col in enumerate(colores):
                fx, fy = x + (i % columnas) * paso, 226 + (i // columnas) * paso
                ep.rect(img, fx, fy, fx + lado_s, fy + lado_s, c("noche"))
                ep.rect(img, fx + 2, fy + 2, fx + lado_s - 2, fy + lado_s - 2, ep.bgr(col))
        # Insignias de configuración
        y = 344
        for etiqueta, activa in ((f"{info.resolucion}X{info.resolucion}", True),
                                 ("CONTORNO" if info.contorno else "SIN BORDE", info.contorno),
                                 (f"MODO {info.modo_pixel}", True)):
            w = ep.ancho_texto(etiqueta, 1) + 10
            col = c("musgo") if activa else c("hierro_claro")
            ep.rect(img, x, y, x + w, y + 14, c("noche"))
            ep.rect_borde(img, x, y, x + w, y + 14, col, 1)
            ep.texto(img, etiqueta, x + 5, y + 4, col, 1)
            x += w + 6
        ep.texto(img, "M = BANCO/VIVO · G = GUARDAR", self.INFO_X, 372, ep.escalar_color(c("hueso"), 0.6), 1)

    # ------------------------------------------------------------------
    # Bitácora de telemetría
    # ------------------------------------------------------------------
    @staticmethod
    def _valor(img, txt: str, x: int, y: int, color, ancho_max: int) -> None:
        escala = 2 if ep.ancho_texto(txt, 2) <= ancho_max else 1
        ep.texto(img, txt, x, y + (0 if escala == 2 else 4), color, escala)

    def _bitacora(self, img, mano: EstadoMano, contacto: ResultadoContacto, comando: ComandoServovisual,
                  info: InfoHUD, t: float) -> None:
        xl, xr = 836, 1086
        wl, wr = 1000 - xl, 1258 - xr
        filas = [452 + i * 22 for i in range(10)]
        estado = contacto.estado
        obj = contacto.objeto_activo or contacto.objeto_candidato
        self._valor(img, estado.value, xl, filas[0], c(_COLOR_ESTADO[estado]), wl)
        self._valor(img, f"{obj.nombre_clase} #{obj.id_seguimiento}".upper() if obj else "—", xl, filas[1],
                    c("oro"), wl)
        if obj:
            ep.barra(img, xl, filas[2] + 1, 100, 12, obj.confianza, c("musgo"))
            ep.texto(img, f"{obj.confianza:.2f}", xl + 108, filas[2], c("hueso"), 2)
        else:
            self._valor(img, "—", xl, filas[2], c("hierro_claro"), wl)
        n = contacto.landmarks_en_contacto if obj else 0
        for i in range(10):
            col = c("oro") if i < n else c("piedra_3")
            ep.rect(img, xl + i * 10, filas[3] + 1, xl + i * 10 + 8, filas[3] + 13, col)
        ep.texto(img, f"{n}/10", xl + 106, filas[3], c("hueso"), 2)
        coh = contacto.coherencia_movimiento if obj else False
        self._valor(img, "✓ SÍ" if coh else ("✗ NO" if obj else "—"), xl, filas[4],
                    c("musgo") if coh else (c("rojo_sangre") if obj else c("hierro_claro")), wl)
        self._valor(img, f"{contacto.distancia_normalizada:.3f}" if obj else "—", xl, filas[5], c("hueso"), wl)
        vo = contacto.velocidad_objeto_px
        self._valor(img, f"{vo[0]:+.0f} {vo[1]:+.0f}" if obj else "—", xl, filas[6], c("hueso"), wl)
        tiene = contacto.objeto_activo is not None
        self._valor(img, f"{comando.dx_px:+d} {comando.dy_px:+d}" if tiene else "—", xl, filas[7], c("oro"), wl)
        ex, ey = comando.error_norm
        self._valor(img, f"{ex:+.2f} {ey:+.2f}" if tiene else "—", xl, filas[8], c("oro"), wl)
        flecha = _FLECHA_DIR.get(comando.direccion, "·")
        col_dir = c("cian_neon") if comando.activo else c("hierro_claro")
        ep.texto(img, flecha, xl, filas[9], col_dir, 2)
        self._valor(img, comando.direccion, xl + 18, filas[9], col_dir, wl - 18)

        # Columna derecha (mano y actuador)
        if mano.detectada:
            lado = {"Right": "DERECHA", "Left": "IZQUIERDA"}.get(mano.lateralidad, "?")
            extra = f" +{len(info.manos) - 1}" if len(info.manos) > 1 else ""
            self._valor(img, f"{lado} {mano.confianza * 100:.0f}%{extra}", xr, filas[0], c("cian_neon"), wr)
            yaw, pitch, roll = mano.euler_grados
            for k, (v, col) in enumerate(((yaw, "eje_z"), (pitch, "eje_y"), (roll, "eje_x"))):
                self._valor(img, f"{v:+7.1f}°", xr, filas[1 + k], c(col), wr)
            vx, vy, vz = mano.velocidad_3d
            self._valor(img, f"{vx:+.0f} {vy:+.0f} PX/S", xr, filas[4], c("hueso"), wr)
            col_vz = c("musgo") if vz > 0.05 else (c("naranja_ocaso") if vz < -0.05 else c("hueso"))
            tag = "ACERCA" if vz > 0.05 else ("ALEJA" if vz < -0.05 else "")
            self._valor(img, f"{vz:+.2f}/S {tag}", xr, filas[5], col_vz, wr)
        else:
            self._valor(img, "NO DETECTADA", xr, filas[0], c("hierro_claro"), wr)
            for k in range(1, 6):
                self._valor(img, "—", xr, filas[k], c("hierro_claro"), wr)
        for k, (v, nombre) in enumerate(((comando.cmd_pan, "PAN"), (comando.cmd_tilt, "TILT"))):
            y = filas[6 + k]
            ep.barra_centrada(img, xr, y + 1, 110, 12, v, c("cian_neon"), c("rosa_neon"))
            ep.texto(img, f"{v:+.2f}", xr + 118, y, c("hueso"), 2)
        self._valor(img, f"P {info.servo_pan:5.1f}° T {info.servo_tilt:5.1f}°", xr, filas[8], c("oro"), wr)
        self._valor(img, info.salida, xr, filas[9], c("musgo"), wr)

        # Historial del error (ex rosa, ey cian)
        x0, y0, x1, y1 = 840, 674, 1256, 700
        ep.rect(img, x0, y0, x1, y1, c("noche"))
        ep.rect(img, x0, (y0 + y1) // 2, x1, (y0 + y1) // 2 + 1, c("piedra_3"))
        hist = list(self._historial)
        if len(hist) > 1:
            paso = (x1 - x0) / (self._historial.maxlen - 1)
            for k, col in ((0, c("rosa_neon")), (1, c("cian_neon"))):
                prev = None
                for i, e in enumerate(hist):
                    v = e[k]
                    if v != v:  # NaN
                        prev = None
                        continue
                    p = (int(x0 + i * paso), int((y0 + y1) / 2 - v * (y1 - y0) / 2 * 0.9))
                    if prev is not None:
                        ep.linea(img, prev, p, col, 1)
                    prev = p

    # ------------------------------------------------------------------
    def _cinta(self, img, info: InfoHUD, t: float) -> None:
        x0, y0, x1, y1 = self.CINTA
        ahora = time.perf_counter()
        if self._mensajes:
            msg, col, t_msg = self._mensajes[0]
            edad = ahora - t_msg
            destello = edad < 0.4 and int(edad * 15) % 2 == 0
            color = c(col) if not destello else c("rosa_neon")
            ep.texto(img, "»", x0 + 20, y0 + 10, c("rojo_sangre"), 2)
            ep.texto(img, msg.upper(), x0 + 40, y0 + 10, ep.escalar_color(color, 0.55) if not destello else color,
                     2 if ep.ancho_texto(msg, 2) < x1 - x0 - 60 else 1)
        detalle = (f"{info.fuente} · {info.modelo} · CLIP {info.reconocimiento} · FILTRO {info.filtro}"
                   f" · VISTA {'ROBOT' if info.vista_robot else 'ESCENA'}")
        ep.texto(img, detalle.upper(), x0 + 20, y1 - 15, c("tinta"), 1)


def _ejes_frame(mano: EstadoMano) -> list[tuple[float, float]]:
    """Extremos de los ejes 3D en coordenadas del frame (sección 5.1)."""
    from src.detector_mano import proyectar_ejes
    return proyectar_ejes(mano.centro_px, mano.matriz_rotacion)  # type: ignore[arg-type]
