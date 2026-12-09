"""Motor híbrido de pixel art y banco de sprites (RF-05, sección 5.3).

Este módulo es el *único* punto de conversión BGR <-> RGB <-> CIELAB (RNF-07).
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import configuracion as cfg
from src.modelos_datos import ModoPixelArt, ObjetoDetectado, ResultadoPixelArt

_CRUZ = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


# ---------------------------------------------------------------------------
# Conversiones de color (único punto del sistema)
# ---------------------------------------------------------------------------
def bgr_a_rgb(imagen: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)


def rgba_a_bgra(sprite: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(sprite, cv2.COLOR_RGBA2BGRA)


def bgra_a_rgba(sprite: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(sprite, cv2.COLOR_BGRA2RGBA)


def rgb_a_bgr_tupla(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return (int(color[2]), int(color[1]), int(color[0]))


def rgb_a_lab(rgb_float01: np.ndarray) -> np.ndarray:
    """RGB float32 en [0, 1] con forma (..., 3) -> CIELAB float32."""
    arr = np.ascontiguousarray(rgb_float01, dtype=np.float32)
    forma = arr.shape
    lab = cv2.cvtColor(arr.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB)
    return lab.reshape(forma)


class Paleta:
    """Paleta fija precalculada en CIELAB (una sola vez)."""

    def __init__(self, nombre: str, colores_rgb: tuple[tuple[int, int, int], ...]) -> None:
        self.nombre = nombre
        self.rgb = np.array(colores_rgb, dtype=np.uint8)
        self.lab = rgb_a_lab(self.rgb.astype(np.float32) / 255.0)
        self.indice_oscuro = int(np.argmin(self.lab[:, 0]))

    def cuantizar(self, rgb_float01: np.ndarray) -> np.ndarray:
        """Asigna a cada color el de la paleta con menor Delta E 76 (vectorizado)."""
        lab = rgb_a_lab(rgb_float01).reshape(-1, 1, 3)
        distancias = np.sum((lab - self.lab[None, :, :]) ** 2, axis=2)
        indices = np.argmin(distancias, axis=1)
        return self.rgb[indices].reshape(rgb_float01.shape[:-1] + (3,))


class PaletaAdaptativa:
    """Paleta propia de cada objeto: k-means en CIELAB con arranque en caliente.

    Conserva muchos más matices que una paleta fija de consola (aspecto "16 bits" en lugar
    de "8 bits") manteniendo un número acotado de colores, rasgo esencial del pixel art.
    Entre frames se reutilizan los centros anteriores para que los colores no parpadeen.
    """

    def __init__(self, nombre: str, k: int = cfg.COLORES_ADAPTATIVA) -> None:
        self.nombre = nombre
        self.k = k
        self.lab: Optional[np.ndarray] = None
        self.rgb = np.zeros((0, 3), np.uint8)
        self.indice_oscuro = 0

    def reiniciar(self) -> None:
        self.lab = None

    def ajustar(self, lab_pixeles: np.ndarray) -> None:
        datos = np.ascontiguousarray(lab_pixeles.reshape(-1, 3), dtype=np.float32)
        if datos.shape[0] == 0:
            return
        unicos = np.unique(np.round(datos), axis=0).shape[0]
        k = int(max(1, min(self.k, unicos)))
        criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 8, 0.5)
        cv2.setRNGSeed(7)
        if self.lab is not None and self.lab.shape[0] == k:
            etiquetas = np.argmin(((datos[:, None, :] - self.lab[None]) ** 2).sum(2), 1)
            _, _, centros = cv2.kmeans(datos, k, etiquetas.astype(np.int32).reshape(-1, 1),
                                       criterio, 1, cv2.KMEANS_USE_INITIAL_LABELS)
        else:
            _, _, centros = cv2.kmeans(datos, k, None, criterio, 2, cv2.KMEANS_PP_CENTERS)
        # Orden estable (por luminosidad) para que la muestra del HUD no salte.
        centros = centros[np.argsort(centros[:, 0])]
        self.lab = centros.astype(np.float32)
        rgb = cv2.cvtColor(self.lab.reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)
        self.rgb = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
        self.indice_oscuro = 0

    def cuantizar(self, rgb_float01: np.ndarray) -> np.ndarray:
        lab = rgb_a_lab(rgb_float01).reshape(-1, 3)
        if self.lab is None:
            self.ajustar(lab)
        d = ((lab[:, None, :] - self.lab[None]) ** 2).sum(2)  # type: ignore[index]
        return self.rgb[np.argmin(d, 1)].reshape(rgb_float01.shape[:-1] + (3,))


def realzar_saturacion(rgb01: np.ndarray, factor: float = cfg.REALCE_SATURACION) -> np.ndarray:
    """Aviva el color en CIELAB (escala a*, b*), típico de la estética pixel art."""
    if abs(factor - 1.0) < 1e-6 or rgb01.size == 0:
        return rgb01
    lab = rgb_a_lab(rgb01)
    lab[..., 1:] *= factor
    rgb = cv2.cvtColor(lab.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(rgb.reshape(rgb01.shape), 0.0, 1.0)


def limpiar_pixeles_sueltos(sprite: np.ndarray) -> np.ndarray:
    """Sustituye píxeles huérfanos (ningún vecino-4 del mismo color) por su vecino más parecido."""
    rgb = sprite[..., :3].astype(np.int32)
    vis = sprite[..., 3] > 0
    alto, ancho = vis.shape
    pad_rgb = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    pad_vis = np.pad(vis, 1)
    vecinos = [(pad_rgb[0:alto, 1:ancho + 1], pad_vis[0:alto, 1:ancho + 1]),
               (pad_rgb[2:, 1:ancho + 1], pad_vis[2:, 1:ancho + 1]),
               (pad_rgb[1:alto + 1, 0:ancho], pad_vis[1:alto + 1, 0:ancho]),
               (pad_rgb[1:alto + 1, 2:], pad_vis[1:alto + 1, 2:])]
    iguales = np.zeros(vis.shape, bool)
    n_vis = np.zeros(vis.shape, np.int32)
    mejor = np.full(vis.shape, np.iinfo(np.int32).max)
    reemplazo = rgb.copy()
    for col, v in vecinos:
        iguales |= v & (col == rgb).all(2)
        n_vis += v
        d = np.where(v, ((col - rgb) ** 2).sum(2), np.iinfo(np.int32).max)
        menor = d < mejor
        mejor = np.where(menor, d, mejor)
        reemplazo = np.where(menor[..., None], col, reemplazo)
    huerfano = vis & ~iguales & (n_vis >= 3)
    salida = sprite.copy()
    salida[huerfano, :3] = reemplazo[huerfano].astype(np.uint8)
    return salida


def contorno_selectivo(sprite: np.ndarray, mascara_s: np.ndarray, oscurecer: float = 0.35) -> np.ndarray:
    """Contorno exterior de 1 px con el color vecino oscurecido ("selout" de pixel art).

    Cada píxel del borde toma el color de un vecino interior (no un promedio), así el
    contorno añade como mucho un tono oscuro por color de la paleta.
    """
    borde = borde_exterior(mascara_s)
    if not borde.any():
        return sprite
    visibles = mascara_s.astype(bool)
    colores, inversa = np.unique(sprite[visibles, :3].reshape(-1, 3), axis=0, return_inverse=True)
    ids = np.zeros(mascara_s.shape, np.uint16)
    ids[visibles] = inversa.reshape(-1).astype(np.uint16) + 1
    vecino = cv2.dilate(ids, _CRUZ)[borde].astype(np.int64) - 1
    vecino = np.clip(vecino, 0, len(colores) - 1)
    lab = rgb_a_lab(colores.astype(np.float32)[None] / 255.0)[0]
    lab[:, 0] *= oscurecer
    lab[:, 1:] *= 0.8
    oscuros = cv2.cvtColor(lab.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    oscuros = np.clip(np.round(oscuros * 255), 0, 255).astype(np.uint8)
    salida = sprite.copy()
    salida[borde, :3] = oscuros[vecino]
    salida[borde, 3] = 255
    return salida


def nombre_archivo_clase(clase: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", clase.strip().lower()).strip("_") or "objeto"


# ---------------------------------------------------------------------------
# Etapas puras del pipeline
# ---------------------------------------------------------------------------
def recortar_cuadrado(imagen: np.ndarray, mascara: np.ndarray,
                      caja: Optional[tuple[int, int, int, int]] = None,
                      margen: float = cfg.MARGEN_RECORTE) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Aísla el objeto en un lienzo cuadrado L x L centrado; el relleno tiene M = 0."""
    alto, ancho = mascara.shape[:2]
    if caja is not None:
        x0c, y0c = max(0, caja[0] - 2), max(0, caja[1] - 2)
        x1c, y1c = min(ancho, caja[2] + 3), min(alto, caja[3] + 3)
        ys, xs = np.nonzero(mascara[y0c:y1c, x0c:x1c])
        xs, ys = xs + x0c, ys + y0c
    else:
        ys, xs = np.nonzero(mascara)
    if xs.size == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    w, h = x1 - x0, y1 - y0
    lado = int(round(max(w, h) * (1.0 + 2 * margen)))
    lado = max(lado, 2)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    ox, oy = int(round(cx - lado / 2.0)), int(round(cy - lado / 2.0))
    img_c = np.zeros((lado, lado, 3), dtype=imagen.dtype)
    msk_c = np.zeros((lado, lado), dtype=np.float32)
    sx0, sy0 = max(0, ox), max(0, oy)
    sx1, sy1 = min(ancho, ox + lado), min(alto, oy + lado)
    img_c[sy0 - oy:sy1 - oy, sx0 - ox:sx1 - ox] = imagen[sy0:sy1, sx0:sx1]
    msk_c[sy0 - oy:sy1 - oy, sx0 - ox:sx1 - ox] = mascara[sy0:sy1, sx0:sx1]
    return img_c, msk_c


def submuestrear_ponderado(rgb: np.ndarray, mascara: np.ndarray, s: int
                           ) -> tuple[np.ndarray, np.ndarray]:
    """I_S = A(I*M) / (A(M)+eps), alfa_S = A(M). Devuelve (I_S en [0,1], alfa_S)."""
    img = rgb.astype(np.float32) / 255.0
    m = mascara.astype(np.float32)
    num = cv2.resize(img * m[..., None], (s, s), interpolation=cv2.INTER_AREA)
    alfa = cv2.resize(m, (s, s), interpolation=cv2.INTER_AREA)
    color = num / (alfa[..., None] + cfg.EPSILON)
    return np.clip(color, 0.0, 1.0), alfa


def borde_exterior(mascara_s: np.ndarray) -> np.ndarray:
    """M_borde = (M_S dilatada con cruz 3x3) AND NOT M_S."""
    m = mascara_s.astype(np.uint8)
    return (cv2.dilate(m, _CRUZ) > 0) & (m == 0)


def componer_sprite(color01: np.ndarray, mascara_s: np.ndarray, paleta,
                    contorno: bool, limpiar: bool = False) -> np.ndarray:
    s = mascara_s.shape[0]
    sprite = np.zeros((s, s, 4), dtype=np.uint8)
    visibles = mascara_s.astype(bool)
    adaptativa = isinstance(paleta, PaletaAdaptativa)
    if visibles.any():
        pixeles = color01[visibles][None, ...]
        if adaptativa:
            pixeles = realzar_saturacion(pixeles)
            paleta.ajustar(rgb_a_lab(pixeles))
        sprite[visibles, :3] = paleta.cuantizar(pixeles)[0]
        sprite[visibles, 3] = 255
        if limpiar:
            sprite = limpiar_pixeles_sueltos(sprite)
    if contorno:
        if adaptativa:
            sprite = contorno_selectivo(sprite, mascara_s)
        else:
            borde = borde_exterior(mascara_s)
            sprite[borde, :3] = paleta.rgb[paleta.indice_oscuro]
            sprite[borde, 3] = 255
    return sprite


def escalar_sprite(sprite: np.ndarray, tamano: int = cfg.TAMANO_SPRITE_HUD) -> np.ndarray:
    """Escalado entero con vecino más cercano (RNF-04): píxeles cuadrados idénticos."""
    s = sprite.shape[0]
    factor = max(1, tamano // s)
    return cv2.resize(sprite, (s * factor, s * factor), interpolation=cv2.INTER_NEAREST)


# ---------------------------------------------------------------------------
# Banco de sprites
# ---------------------------------------------------------------------------
class BancoSprites:
    def __init__(self, directorio: Path = cfg.DIR_BANCO) -> None:
        self.directorio = Path(directorio)
        self.ruta_indice = self.directorio / cfg.ARCHIVO_INDICE_BANCO
        self._cache: dict[str, Optional[np.ndarray]] = {}
        self.indice = self._leer_indice()

    def _leer_indice(self) -> dict:
        if not self.ruta_indice.exists():
            return {"version": 1, "sprites": {}}
        try:
            datos = json.loads(self.ruta_indice.read_text(encoding="utf-8"))
            datos.setdefault("sprites", {})
            return datos
        except (json.JSONDecodeError, OSError):
            return {"version": 1, "sprites": {}}

    def clases(self) -> list[str]:
        return sorted(self.indice["sprites"])

    def cargar(self, clase: str) -> Optional[np.ndarray]:
        """Sprite RGBA de la clase o ``None`` si no está registrado / no existe."""
        if clase in self._cache:
            return self._cache[clase]
        entrada = self.indice["sprites"].get(clase)
        sprite = None
        if entrada:
            ruta = self.directorio / entrada["ruta"]
            leido = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
            if leido is not None and leido.ndim == 3 and leido.shape[2] == 4:
                sprite = bgra_a_rgba(leido)
        self._cache[clase] = sprite
        return sprite

    def guardar(self, sprite_rgba: np.ndarray, clase: str, paleta: str) -> Path:
        self.directorio.mkdir(parents=True, exist_ok=True)
        nombre = f"{nombre_archivo_clase(clase)}.png"
        ruta = self.directorio / nombre
        if not cv2.imwrite(str(ruta), rgba_a_bgra(sprite_rgba)):
            raise OSError(f"No se pudo escribir {ruta}")
        self.indice["sprites"][clase] = {
            "clase": clase,
            "ruta": nombre,
            "resolucion": int(sprite_rgba.shape[0]),
            "paleta": paleta,
            "fecha": datetime.now().isoformat(timespec="seconds"),
        }
        temporal = self.ruta_indice.with_suffix(".tmp")
        temporal.write_text(json.dumps(self.indice, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temporal, self.ruta_indice)
        self._cache[clase] = sprite_rgba.copy()
        return ruta


# ---------------------------------------------------------------------------
# Motor (patrón Strategy: VIVO / BANCO y paletas intercambiables)
# ---------------------------------------------------------------------------
class MotorPixelArt:
    """Estrategias: BANCO (busca un sprite del banco por clase) y VIVO (pixeliza la cámara)."""

    def __init__(self, resolucion: int = cfg.RESOLUCION_DEFECTO, paleta: str = cfg.PALETA_DEFECTO,
                 contorno: bool = True, modo: ModoPixelArt = ModoPixelArt.BANCO,
                 banco: Optional[BancoSprites] = None, suavizado: bool = True,
                 banco_masivo=None, reconocedor=None) -> None:
        self.paletas: dict = {cfg.PALETA_ADAPTATIVA: PaletaAdaptativa(cfg.PALETA_ADAPTATIVA)}
        self.paletas.update({n: Paleta(n, c) for n, c in cfg.PALETAS.items()})
        if paleta not in self.paletas:
            raise ValueError(f"Paleta desconocida '{paleta}'. Opciones: {', '.join(self.paletas)}")
        if resolucion not in cfg.RESOLUCIONES:
            raise ValueError(f"Resolución no soportada: {resolucion}. Opciones: {cfg.RESOLUCIONES}")
        self.resolucion = resolucion
        self.nombre_paleta = paleta
        self.contorno = contorno
        self.modo = modo
        self.banco = banco or BancoSprites()
        self.banco_masivo = banco_masivo
        self.reconocedor = reconocedor
        self.suavizado = suavizado
        self.alternativa = 0
        self._clase_alternativa = ""
        self._previo: Optional[tuple[int, int, np.ndarray]] = None
        self._banco_recolor: dict[tuple, np.ndarray] = {}
        self.ultimo: Optional[ResultadoPixelArt] = None

    # -- Controles en vivo -------------------------------------------------
    @property
    def paleta(self):
        return self.paletas[self.nombre_paleta]

    @property
    def adaptativa(self) -> bool:
        return isinstance(self.paleta, PaletaAdaptativa)

    def alternar_modo(self) -> ModoPixelArt:
        self.modo = ModoPixelArt.BANCO if self.modo == ModoPixelArt.VIVO else ModoPixelArt.VIVO
        return self.modo

    def rotar_paleta(self) -> str:
        nombres = list(self.paletas)
        self.nombre_paleta = nombres[(nombres.index(self.nombre_paleta) + 1) % len(nombres)]
        self._reiniciar_vivo()
        return self.nombre_paleta

    def rotar_resolucion(self) -> int:
        opciones = list(cfg.RESOLUCIONES)
        self.resolucion = opciones[(opciones.index(self.resolucion) + 1) % len(opciones)]
        self._reiniciar_vivo()
        return self.resolucion

    def alternar_contorno(self) -> bool:
        self.contorno = not self.contorno
        return self.contorno

    def siguiente_alternativa(self) -> int:
        """Cambia a la siguiente coincidencia del banco para la clase actual (tecla N)."""
        self.alternativa += 1
        return self.alternativa

    def _reiniciar_vivo(self) -> None:
        self._previo = None
        for p in self.paletas.values():
            if isinstance(p, PaletaAdaptativa):
                p.reiniciar()

    # -- Procesamiento -----------------------------------------------------
    def _vacio(self, clase: str = "") -> ResultadoPixelArt:
        return ResultadoPixelArt(None, "VACIO", self.nombre_paleta, self.resolucion, clase)

    def generar_vivo(self, frame_bgr: np.ndarray, objeto: ObjetoDetectado) -> Optional[np.ndarray]:
        recorte = recortar_cuadrado(frame_bgr, objeto.mascara_binaria, objeto.caja_xyxy)
        if recorte is None:
            return None
        img_c, msk_c = recorte
        rgb = bgr_a_rgb(img_c)
        s = self.resolucion
        color, alfa = submuestrear_ponderado(rgb, msk_c, s)
        mascara_s = (alfa >= cfg.UMBRAL_COBERTURA)
        ident = objeto.id_seguimiento if objeto.id_seguimiento is not None else -10**9
        if self.suavizado and self._previo is not None and self._previo[:2] == (ident, s):
            previo = self._previo[2]
            b = cfg.BETA_SUAVIZADO
            color = b * color + (1.0 - b) * previo
        elif self._previo is not None:
            self._reiniciar_vivo()
        self._previo = (ident, s, color)
        return componer_sprite(color, mascara_s, self.paleta, self.contorno,
                               limpiar=cfg.LIMPIAR_PIXELES_SUELTOS)

    def _recolorear(self, clave: tuple, sprite: np.ndarray) -> np.ndarray:
        """Sprites del banco: color original con paleta adaptativa; si no, a la paleta fija."""
        if self.adaptativa:
            return sprite
        clave = clave + (self.nombre_paleta,)
        if clave not in self._banco_recolor:
            visibles = sprite[..., 3] > 0
            recolor = sprite.copy()
            if visibles.any():
                rgb01 = sprite[visibles, :3].astype(np.float32)[None, ...] / 255.0
                recolor[visibles, :3] = self.paleta.cuantizar(rgb01)[0]
            self._banco_recolor[clave] = recolor
        return self._banco_recolor[clave]

    def _desde_banco(self, clase: str) -> Optional[np.ndarray]:
        sprite = self.banco.cargar(clase)
        return None if sprite is None else self._recolorear(("usuario", clase), sprite)

    def _desde_masivo(self, objeto: ObjetoDetectado) -> Optional[ResultadoPixelArt]:
        if self.banco_masivo is None or not self.banco_masivo.disponible:
            return None
        clase = objeto.nombre_clase
        metodo, certeza = "CLASE", 0.0
        visual = self.reconocedor.consultar(objeto.id_seguimiento) if self.reconocedor else None
        if visual is not None and visual[1] >= cfg.UMBRAL_RECONOCIMIENTO:
            indices, certeza = visual
            metodo = "VISUAL"
        else:
            indices = self.banco_masivo.buscar(clase)
        if not indices:
            return None
        clave = f"{objeto.id_seguimiento}|{clase}"
        if clave != self._clase_alternativa:
            self._clase_alternativa, self.alternativa = clave, 0
        k = self.alternativa % len(indices)
        idx = indices[k]
        sprite = self.banco_masivo.sprite(idx)
        if sprite is None:
            return None
        coincidencias = []
        for j in indices:
            sp = self.banco_masivo.sprite(j)
            if sp is not None:
                coincidencias.append((self.banco_masivo.nombre(j), self._recolorear(("masivo", j), sp)))
        return ResultadoPixelArt(self._recolorear(("masivo", idx), sprite), "BANCO", self.nombre_paleta,
                                 int(sprite.shape[0]), clase, self.banco_masivo.nombre(idx), idx, k,
                                 tuple(coincidencias), metodo, certeza)

    def procesar(self, frame_bgr: np.ndarray, objeto: Optional[ObjetoDetectado]) -> ResultadoPixelArt:
        if objeto is None:
            self._previo = None
            self.ultimo = self._vacio()
            return self.ultimo
        clase = objeto.nombre_clase
        if self.modo == ModoPixelArt.BANCO:
            sprite = self._desde_banco(clase)
            if sprite is not None:
                self.ultimo = ResultadoPixelArt(sprite, "BANCO", self.nombre_paleta,
                                                int(sprite.shape[0]), clase, clase, metodo="USUARIO")
                return self.ultimo
            masivo = self._desde_masivo(objeto)
            if masivo is not None:
                self.ultimo = masivo
                return self.ultimo
        sprite = self.generar_vivo(frame_bgr, objeto)
        if sprite is None:
            self.ultimo = self._vacio(clase)
            return self.ultimo
        origen = "VIVO" if self.modo == ModoPixelArt.VIVO else "FALLBACK_VIVO"
        self.ultimo = ResultadoPixelArt(sprite, origen, self.nombre_paleta, self.resolucion, clase, clase)
        return self.ultimo

    def guardar_actual(self) -> Optional[Path]:
        """Persiste el sprite visible (tecla G). Devuelve la ruta o ``None`` si no hay sprite."""
        if self.ultimo is None or self.ultimo.sprite_rgba is None:
            return None
        ruta = self.banco.guardar(self.ultimo.sprite_rgba, self.ultimo.clase_asociada,
                                  self.ultimo.paleta_activa)
        self._banco_recolor = {k: v for k, v in self._banco_recolor.items()
                               if k[:2] != ("usuario", self.ultimo.clase_asociada)}
        return ruta
