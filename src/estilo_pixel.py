"""Primitivas gráficas pixel art del tema "Neon Cripta" (fuente bitmap, paneles, iconos).

Todo se dibuja sin antialiasing para conservar bordes nítidos. Los colores del
tema se declaran en RGB en ``configuracion.TEMA`` y se convierten aquí a BGR.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional, Sequence

import cv2
import numpy as np

import configuracion as cfg

Color = tuple[int, int, int]


def c(nombre: str) -> Color:
    """Color del tema en BGR."""
    r, g, b = cfg.TEMA[nombre]
    return (b, g, r)


def bgr(rgb: Sequence[int]) -> Color:
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


def mezclar(a: Color, b: Color, t: float) -> Color:
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))  # type: ignore[return-value]


def escalar_color(a: Color, f: float) -> Color:
    return tuple(int(max(0, min(255, round(v * f)))) for v in a)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Fuente bitmap 5x7 (con 2 filas superiores para tildes)
# ---------------------------------------------------------------------------
_GLIFOS = {
    "A": ".###. #...# #...# ##### #...# #...# #...#",
    "B": "####. #...# #...# ####. #...# #...# ####.",
    "C": ".###. #...# #.... #.... #.... #...# .###.",
    "D": "####. #...# #...# #...# #...# #...# ####.",
    "E": "##### #.... #.... ####. #.... #.... #####",
    "F": "##### #.... #.... ####. #.... #.... #....",
    "G": ".###. #...# #.... #.### #...# #...# .####",
    "H": "#...# #...# #...# ##### #...# #...# #...#",
    "I": ".###. ..#.. ..#.. ..#.. ..#.. ..#.. .###.",
    "J": "..### ...#. ...#. ...#. ...#. #..#. .##..",
    "K": "#...# #..#. #.#.. ##... #.#.. #..#. #...#",
    "L": "#.... #.... #.... #.... #.... #.... #####",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#",
    "N": "#...# #...# ##..# #.#.# #..## #...# #...#",
    "O": ".###. #...# #...# #...# #...# #...# .###.",
    "P": "####. #...# #...# ####. #.... #.... #....",
    "Q": ".###. #...# #...# #...# #.#.# #..#. .##.#",
    "R": "####. #...# #...# ####. #.#.. #..#. #...#",
    "S": ".#### #.... #.... .###. ....# ....# ####.",
    "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "U": "#...# #...# #...# #...# #...# #...# .###.",
    "V": "#...# #...# #...# #...# #...# .#.#. ..#..",
    "W": "#...# #...# #...# #.#.# #.#.# #.#.# .#.#.",
    "X": "#...# #...# .#.#. ..#.. .#.#. #...# #...#",
    "Y": "#...# #...# .#.#. ..#.. ..#.. ..#.. ..#..",
    "Z": "##### ....# ...#. ..#.. .#... #.... #####",
    "0": ".###. #...# #..## #.#.# ##..# #...# .###.",
    "1": "..#.. .##.. ..#.. ..#.. ..#.. ..#.. .###.",
    "2": ".###. #...# ....# ...#. ..#.. .#... #####",
    "3": "####. ....# ....# .###. ....# ....# ####.",
    "4": "...#. ..##. .#.#. #..#. ##### ...#. ...#.",
    "5": "##### #.... ####. ....# ....# #...# .###.",
    "6": "..##. .#... #.... ####. #...# #...# .###.",
    "7": "##### ....# ...#. ..#.. .#... .#... .#...",
    "8": ".###. #...# #...# .###. #...# #...# .###.",
    "9": ".###. #...# #...# .#### ....# ...#. .##..",
    " ": "..... ..... ..... ..... ..... ..... .....",
    ".": "..... ..... ..... ..... ..... .##.. .##..",
    ",": "..... ..... ..... ..... .##.. ..#.. .#...",
    ":": "..... .##.. .##.. ..... .##.. .##.. .....",
    ";": "..... .##.. .##.. ..... .##.. ..#.. .#...",
    "!": "..#.. ..#.. ..#.. ..#.. ..#.. ..... ..#..",
    "¡": "..#.. ..... ..#.. ..#.. ..#.. ..#.. ..#..",
    "?": ".###. #...# ....# ...#. ..#.. ..... ..#..",
    "¿": "..#.. ..... ..#.. .#... #.... #...# .###.",
    "-": "..... ..... ..... .###. ..... ..... .....",
    "—": "..... ..... ..... ##### ..... ..... .....",
    "+": "..... ..#.. ..#.. ##### ..#.. ..#.. .....",
    "/": "....# ....# ...#. ..#.. .#... #.... #....",
    "\\": "#.... #.... .#... ..#.. ...#. ....# ....#",
    "(": "...#. ..#.. .#... .#... .#... ..#.. ...#.",
    ")": ".#... ..#.. ...#. ...#. ...#. ..#.. .#...",
    "[": ".###. .#... .#... .#... .#... .#... .###.",
    "]": ".###. ...#. ...#. ...#. ...#. ...#. .###.",
    "%": "##..# ##..# ...#. ..#.. .#... #..## #..##",
    "'": "..#.. ..#.. ..... ..... ..... ..... .....",
    '"': ".#.#. .#.#. ..... ..... ..... ..... .....",
    "_": "..... ..... ..... ..... ..... ..... #####",
    "=": "..... ..... ##### ..... ##### ..... .....",
    "<": "...#. ..#.. .#... #.... .#... ..#.. ...#.",
    ">": ".#... ..#.. ...#. ....# ...#. ..#.. .#...",
    "#": ".#.#. .#.#. ##### .#.#. ##### .#.#. .#.#.",
    "*": "..... #.#.# .###. ##### .###. #.#.# .....",
    "|": "..#.. ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "°": ".##.. #..#. #..#. .##.. ..... ..... .....",
    "&": ".##.. #..#. #.#.. .#... #.#.# #..#. .##.#",
    "@": ".###. #...# #.### #.#.# #.### #.... .###.",
    "^": "..#.. .#.#. #...# ..... ..... ..... .....",
    "~": "..... ..... .#... #.#.# ...#. ..... .....",
    "·": "..... ..... ..... .##.. .##.. ..... .....",
    "»": "..... #.#.. .#.#. ..#.# .#.#. #.#.. .....",
    "→": "..... ..#.. ...#. ##### ...#. ..#.. .....",
    "←": "..... ..#.. .#... ##### .#... ..#.. .....",
    "↑": "..#.. .###. #.#.# ..#.. ..#.. ..#.. .....",
    "↓": "..... ..#.. ..#.. ..#.. #.#.# .###. ..#..",
    "✓": "..... ....# ...## #.##. ###.. .#... .....",
    "✗": "#...# ##.## .###. ..#.. .###. ##.## #...#",
    "♥": "..... .#.#. ##### ##### .###. ..#.. .....",
    "☠": ".###. ##### #.#.# ##### .###. .#.#. .....",
    "★": "..#.. ..#.. ##### .###. .#.#. #...# .....",
    "●": "..... .###. ##### ##### ##### .###. .....",
    "■": "..... ##### ##### ##### ##### ##### .....",
    "◆": "..#.. .###. ##### ##### .###. ..#.. .....",
}
_TILDES = {
    "Á": ("A", "...#. ..#.."), "É": ("E", "...#. ..#.."), "Í": ("I", "...#. ..#.."),
    "Ó": ("O", "...#. ..#.."), "Ú": ("U", "...#. ..#.."), "Ñ": ("N", ".##.# #.##."),
    "Ü": ("U", "..... .#.#."),
}
_ALTO_GLIFO = 9   # 2 filas de tilde + 7 de cuerpo


def _compilar(cuerpo: str, tilde: str = "..... .....") -> np.ndarray:
    filas = tilde.split() + cuerpo.split()
    return np.array([[ch == "#" for ch in fila] for fila in filas], dtype=bool)


_FUENTE: dict[str, np.ndarray] = {k: _compilar(v) for k, v in _GLIFOS.items()}
for _k, (_base, _t) in _TILDES.items():
    _FUENTE[_k] = _compilar(_GLIFOS[_base], _t)
_DESCONOCIDO = _compilar("##### #...# ...#. ..#.. ..#.. ..... ..#..")


def _normalizar(texto: str) -> str:
    return texto.upper()


def ancho_texto(texto: str, escala: int = 2) -> int:
    n = len(texto)
    return 0 if n == 0 else (6 * n - 1) * escala


def alto_texto(escala: int = 2) -> int:
    return 7 * escala


@lru_cache(maxsize=4096)
def _mascara_texto(texto: str, escala: int) -> np.ndarray:
    texto = _normalizar(texto)
    if not texto:
        return np.zeros((_ALTO_GLIFO * escala, 0), dtype=bool)
    columnas = []
    for i, ch in enumerate(texto):
        columnas.append(_FUENTE.get(ch, _DESCONOCIDO))
        if i < len(texto) - 1:
            columnas.append(np.zeros((_ALTO_GLIFO, 1), dtype=bool))
    base = np.concatenate(columnas, axis=1)
    return np.repeat(np.repeat(base, escala, axis=0), escala, axis=1)


@lru_cache(maxsize=4096)
def _mascara_contorno(texto: str, escala: int, grosor: int) -> np.ndarray:
    m = _mascara_texto(texto, escala).astype(np.uint8)
    m = cv2.copyMakeBorder(m, grosor, grosor, grosor, grosor, cv2.BORDER_CONSTANT, value=0)
    k = np.ones((2 * grosor + 1, 2 * grosor + 1), np.uint8)
    return cv2.dilate(m, k).astype(bool)


def _pegar(img: np.ndarray, mascara: np.ndarray, x: int, y: int, color) -> None:
    h, w = mascara.shape
    H, W = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = mascara[y0 - y:y1 - y, x0 - x:x1 - x]
    region = img[y0:y1, x0:x1]
    if isinstance(color, np.ndarray):  # color por fila (degradado), forma (h, 3)
        colores = np.broadcast_to(color[y0 - y:y1 - y, None, :], region.shape)
        region[sub] = colores[sub]
    else:
        region[sub] = color


def texto(img: np.ndarray, cadena: str, x: int, y: int, color: Color, escala: int = 2,
          contorno: Optional[Color] = None, sombra: Optional[Color] = None,
          alinear: str = "izq", degradado: Optional[Sequence[Color]] = None,
          grosor_contorno: Optional[int] = None) -> int:
    """Dibuja texto pixel; ``y`` es la parte superior de las mayúsculas. Devuelve el ancho."""
    ancho = ancho_texto(cadena, escala)
    if alinear == "centro":
        x -= ancho // 2
    elif alinear == "der":
        x -= ancho
    y_m = y - 2 * escala
    g = grosor_contorno if grosor_contorno is not None else max(1, escala // 2 + (escala > 2))
    if sombra is not None:
        _pegar(img, _mascara_contorno(cadena, escala, g), x - g + escala, y_m - g + escala, sombra)
    if contorno is not None:
        _pegar(img, _mascara_contorno(cadena, escala, g), x - g, y_m - g, contorno)
    if degradado is not None:
        alto = _ALTO_GLIFO * escala
        colores = np.zeros((alto, 3), dtype=np.uint8)
        cuerpo0 = 2 * escala
        for fila in range(alto):
            t = max(0.0, (fila - cuerpo0)) / max(1, alto - cuerpo0 - 1)
            pos = t * (len(degradado) - 1)
            i = min(int(pos), len(degradado) - 2)
            colores[fila] = mezclar(degradado[i], degradado[i + 1], pos - i)
        _pegar(img, _mascara_texto(cadena, escala), x, y_m, colores)
    else:
        _pegar(img, _mascara_texto(cadena, escala), x, y_m, color)
    return ancho


# ---------------------------------------------------------------------------
# Rectángulos, texturas y marcos
# ---------------------------------------------------------------------------
def rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: Color) -> None:
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = color


def rect_borde(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: Color, g: int = 1) -> None:
    rect(img, x0, y0, x1, y0 + g, color)
    rect(img, x0, y1 - g, x1, y1, color)
    rect(img, x0, y0, x0 + g, y1, color)
    rect(img, x1 - g, y0, x1, y1, color)


_BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0


def bayer(alto: int, ancho: int, bloque: int = 2) -> np.ndarray:
    reps = (alto // (4 * bloque) + 1, ancho // (4 * bloque) + 1)
    m = np.repeat(np.repeat(_BAYER4, bloque, 0), bloque, 1)
    return np.tile(m, reps)[:alto, :ancho]


def textura_ruido(alto: int, ancho: int, colores: Sequence[Color], semilla: int,
                  bloque: int = 2, densidades: Optional[Sequence[float]] = None) -> np.ndarray:
    """Textura de bloques (piedra/madera) eligiendo colores por ruido aleatorio en bloques."""
    rng = np.random.default_rng(semilla)
    bh, bw = alto // bloque + 1, ancho // bloque + 1
    p = densidades or [1.0 / len(colores)] * len(colores)
    idx = rng.choice(len(colores), size=(bh, bw), p=p)
    idx = np.repeat(np.repeat(idx, bloque, 0), bloque, 1)[:alto, :ancho]
    pal = np.array(colores, dtype=np.uint8)
    return pal[idx]


def textura_piedra(alto: int, ancho: int, semilla: int = 7) -> np.ndarray:
    base = textura_ruido(alto, ancho, [c("piedra_1"), c("piedra_2"), c("piedra_1"), c("piedra_3")],
                         semilla, bloque=2, densidades=[0.45, 0.33, 0.12, 0.10])
    # Juntas de bloques de piedra
    for y in range(0, alto, 24):
        base[y:y + 2, :] = c("noche")
        desfase = 0 if (y // 24) % 2 == 0 else 24
        for x in range(desfase, ancho, 48):
            base[y:y + 24, x:x + 2] = c("noche")
    return base


def textura_madera(alto: int, ancho: int, semilla: int = 3, vertical: bool = False) -> np.ndarray:
    if vertical:
        return textura_madera(ancho, alto, semilla).transpose(1, 0, 2).copy()
    rng = np.random.default_rng(semilla)
    img = np.zeros((alto, ancho, 3), dtype=np.uint8)
    img[:] = c("madera")
    # vetas horizontales
    for y in range(alto):
        if rng.random() < 0.22:
            x = rng.integers(0, max(1, ancho))
            largo = rng.integers(ancho // 6 + 1, ancho // 2 + 2)
            img[y, x:x + largo] = c("madera_oscura") if rng.random() < 0.6 else c("madera_clara")
    img[0:1, :] = c("madera_clara")
    img[-1:, :] = c("madera_oscura")
    return img


def textura_pergamino(alto: int, ancho: int, semilla: int = 11) -> np.ndarray:
    img = textura_ruido(alto, ancho, [c("pergamino"), c("pergamino"), c("pergamino_oscuro")],
                        semilla, bloque=2, densidades=[0.55, 0.37, 0.08])
    # bordes envejecidos
    oscuro = np.array(c("pergamino_oscuro"), dtype=np.uint8)
    img[:2, :] = oscuro
    img[-2:, :] = oscuro
    img[:, :2] = oscuro
    img[:, -2:] = oscuro
    return img


def remache(img: np.ndarray, x: int, y: int) -> None:
    rect(img, x - 2, y - 2, x + 3, y + 3, c("noche"))
    rect(img, x - 1, y - 1, x + 2, y + 2, c("hierro_claro"))
    rect(img, x - 1, y - 1, x, y, c("hueso"))


def marco_madera(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, grosor: int = 10,
                 semilla: int = 5) -> None:
    """Marco de tablas de madera con escuadras de hierro y remaches en las esquinas."""
    g = grosor
    img[y0:y0 + g, x0:x1] = textura_madera(g, x1 - x0, semilla)
    img[y1 - g:y1, x0:x1] = textura_madera(g, x1 - x0, semilla + 1)
    img[y0:y1, x0:x0 + g] = textura_madera(y1 - y0, g, semilla + 2, vertical=True)
    img[y0:y1, x1 - g:x1] = textura_madera(y1 - y0, g, semilla + 3, vertical=True)
    rect_borde(img, x0, y0, x1, y1, c("noche"), 2)
    rect_borde(img, x0 + g - 2, y0 + g - 2, x1 - g + 2, y1 - g + 2, c("noche"), 2)
    tam = g + 12
    for (cx, cy, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        ax0, ax1 = sorted((cx, cx + sx * tam))
        ay0, ay1 = sorted((cy, cy + sy * g))
        rect(img, ax0, ay0, ax1, ay1, c("hierro"))
        bx0, bx1 = sorted((cx, cx + sx * g))
        by0, by1 = sorted((cy, cy + sy * tam))
        rect(img, bx0, by0, bx1, by1, c("hierro"))
        rect_borde(img, ax0, ay0, ax1, ay1, c("noche"), 1)
        rect_borde(img, bx0, by0, bx1, by1, c("noche"), 1)
        remache(img, cx + sx * (g // 2), cy + sy * (g // 2))
        remache(img, cx + sx * (tam - 5), cy + sy * (g // 2))
        remache(img, cx + sx * (g // 2), cy + sy * (tam - 5))


def cinta_titulo(img: np.ndarray, cx: int, y: int, titulo: str, escala: int = 2,
                 relleno: int = 14) -> tuple[int, int]:
    """Cinta de pergamino con colas recortadas y título en tinta. Devuelve (x0, x1)."""
    w = ancho_texto(titulo, escala) + 2 * relleno
    h = alto_texto(escala) + 10
    x0, x1 = cx - w // 2, cx + w // 2
    cola = 10
    # colas (más oscuras)
    for lado in (-1, 1):
        bx = x0 - cola if lado < 0 else x1
        rect(img, bx, y + 4, bx + cola, y + h + 4, c("pergamino_oscuro"))
        rect_borde(img, bx, y + 4, bx + cola, y + h + 4, c("tinta"), 2)
        muesca_x = bx if lado < 0 else bx + cola - 4
        rect(img, muesca_x, y + 4 + h // 2 - 2, muesca_x + 4, y + 4 + h // 2 + 3, c("noche"))
    img[y:y + h, x0:x1] = textura_pergamino(h, x1 - x0, semilla=len(titulo))
    rect_borde(img, x0, y, x1, y + h, c("tinta"), 2)
    texto(img, titulo, cx, y + 5, c("tinta"), escala, alinear="centro")
    return x0, x1


def brillo_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: Color,
                intensidad: float = 1.0, capas: int = 3) -> None:
    """Borde neón con resplandor escalonado (sin desenfoque, estilo pixel)."""
    for k in range(capas, 0, -1):
        f = intensidad * (0.18 + 0.82 * (1 - (k - 1) / capas)) if k > 1 else intensidad
        col = escalar_color(color, f * (0.5 if k > 1 else 1.0))
        rect_borde(img, x0 - (k - 1) * 2, y0 - (k - 1) * 2, x1 + (k - 1) * 2, y1 + (k - 1) * 2, col, 2)


def barra(img: np.ndarray, x: int, y: int, w: int, h: int, fraccion: float, color: Color,
          fondo: Color = (24, 18, 30)) -> None:
    rect(img, x, y, x + w, y + h, c("noche"))
    rect(img, x + 2, y + 2, x + w - 2, y + h - 2, fondo)
    lleno = int(round((w - 4) * max(0.0, min(1.0, fraccion))))
    lleno -= lleno % 2
    if lleno > 0:
        rect(img, x + 2, y + 2, x + 2 + lleno, y + h - 2, color)
        rect(img, x + 2, y + 2, x + 2 + lleno, y + 4, escalar_color(color, 1.35))
    for xx in range(x + 8, x + w - 4, 8):   # segmentos
        rect(img, xx, y + 2, xx + 1, y + h - 2, c("noche"))


def barra_centrada(img: np.ndarray, x: int, y: int, w: int, h: int, valor: float,
                   color_pos: Color, color_neg: Color) -> None:
    """Medidor bipolar en [-1, 1] con marca central."""
    rect(img, x, y, x + w, y + h, c("noche"))
    rect(img, x + 2, y + 2, x + w - 2, y + h - 2, (30, 22, 36))
    medio = x + w // 2
    largo = int(round((w // 2 - 2) * max(-1.0, min(1.0, valor))))
    largo -= largo % 2
    if largo > 0:
        rect(img, medio, y + 2, medio + largo, y + h - 2, color_pos)
    elif largo < 0:
        rect(img, medio + largo, y + 2, medio, y + h - 2, color_neg)
    rect(img, medio - 1, y, medio + 1, y + h, c("hueso"))


def linea(img: np.ndarray, p0, p1, color: Color, grosor: int = 2) -> None:
    cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), color, grosor, cv2.LINE_8)


def linea_discontinua(img: np.ndarray, p0, p1, color: Color, grosor: int = 2,
                      trazo: int = 8, hueco: int = 6, fase: float = 0.0) -> None:
    x0, y0 = p0
    x1, y1 = p1
    largo = math.hypot(x1 - x0, y1 - y0)
    if largo < 1:
        return
    ux, uy = (x1 - x0) / largo, (y1 - y0) / largo
    paso = trazo + hueco
    s = -(fase % paso)
    while s < largo:
        a, b = max(0.0, s), min(largo, s + trazo)
        if b > a:
            linea(img, (x0 + ux * a, y0 + uy * a), (x0 + ux * b, y0 + uy * b), color, grosor)
        s += paso


def flecha(img: np.ndarray, p0, p1, color: Color, grosor: int = 2, punta: int = 10) -> None:
    linea(img, p0, p1, color, grosor)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    for d in (0.5, -0.5):
        q = (p1[0] - punta * math.cos(ang + d), p1[1] - punta * math.sin(ang + d))
        linea(img, p1, q, color, grosor)


def cuadro(img: np.ndarray, x: int, y: int, lado: int, color: Color, borde: Optional[Color] = None) -> None:
    h = lado // 2
    if borde is not None:
        rect(img, x - h - 1, y - h - 1, x - h + lado + 1, y - h + lado + 1, borde)
    rect(img, x - h, y - h, x - h + lado, y - h + lado, color)


def esquinas(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: Color,
             largo: int = 18, g: int = 3) -> None:
    for (cx, cy, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        ax0, ax1 = sorted((cx, cx + sx * largo))
        rect(img, ax0, min(cy, cy + sy * g), ax1, max(cy, cy + sy * g), color)
        by0, by1 = sorted((cy, cy + sy * largo))
        rect(img, min(cx, cx + sx * g), by0, max(cx, cx + sx * g), by1, color)


def pegar_rgba(img: np.ndarray, sprite_bgra: np.ndarray, x: int, y: int) -> None:
    """Pega un sprite BGRA con alfa binaria (pixel art)."""
    h, w = sprite_bgra.shape[:2]
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = sprite_bgra[y0 - y:y1 - y, x0 - x:x1 - x]
    m = sub[..., 3] > 127
    img[y0:y1, x0:x1][m] = sub[..., :3][m]


def tablero(alto: int, ancho: int, celda: int, c1: Color, c2: Color) -> np.ndarray:
    yy, xx = np.mgrid[0:alto, 0:ancho]
    m = ((yy // celda) + (xx // celda)) % 2 == 0
    out = np.empty((alto, ancho, 3), dtype=np.uint8)
    out[m] = c1
    out[~m] = c2
    return out


# ---------------------------------------------------------------------------
# Iconos y siluetas
# ---------------------------------------------------------------------------
def vela(img: np.ndarray, x: int, y_base: int, encendida: bool, t: float, semilla: int = 0,
         brillo: float = 1.0, apagandose: bool = False) -> None:
    """Vela de cera de 12 px de ancho con llama animada (x = borde izquierdo)."""
    alto = 15
    tope = y_base - alto
    if encendida and not (apagandose and int(t * 12 + semilla) % 3 == 0):
        parpadeo = 0.5 + 0.5 * math.sin(t * 17 + semilla * 1.7) * math.sin(t * 7.3 + semilla)
        alto_llama = 10 + int(round(4 * parpadeo))
        cima = tope - 3 - alto_llama
        vaiven = int(round(math.sin(t * 9 + semilla * 2.1)))
        rect(img, x - 2, cima + 2, x + 14, tope + 2, escalar_color(c("llama"), 0.28 * brillo))
        rect(img, x + 2, cima + 5, x + 10, tope - 1, c("naranja_ocaso"))
        rect(img, x + 3 + vaiven, cima + 2, x + 9 + vaiven, tope - 2, c("llama"))
        rect(img, x + 4 + vaiven, cima, x + 8 + vaiven, tope - 4, escalar_color(c("vela"), brillo))
        rect(img, x + 5 + vaiven, cima + 4, x + 7 + vaiven, tope - 4, (255, 255, 255))
    elif not encendida:
        fase = int(t * 6 + semilla) % 3
        rect(img, x + 5 + fase - 1, tope - 10, x + 7 + fase - 1, tope - 8, c("hierro"))
        rect(img, x + 6 - fase, tope - 15, x + 8 - fase, tope - 13, escalar_color(c("hierro"), 0.7))
    rect(img, x, tope, x + 12, y_base, c("noche"))
    rect(img, x + 2, tope + 2, x + 10, y_base, c("hueso"))
    rect(img, x + 2, tope + 2, x + 4, y_base, c("pergamino"))
    rect(img, x + 8, tope + 2, x + 10, tope + 7, c("pergamino_oscuro"))
    rect(img, x + 5, tope - 3, x + 7, tope + 2, c("tinta"))


def murcielago(img: np.ndarray, x: int, y: int, fase: int, color: Color) -> None:
    alas = ["#.....#", ".#...#.", "..###.."] if fase % 2 == 0 else [".......", "###.###", "..###.."]
    for j, fila in enumerate(alas):
        for i, ch in enumerate(fila):
            if ch == "#":
                rect(img, x + 2 * i, y + 2 * j, x + 2 * i + 2, y + 2 * j + 2, color)


def palmera(img: np.ndarray, x: int, y_base: int, alto: int, color: Color, inclinacion: int = 1) -> None:
    """Silueta de palmera pixel (tronco curvo y frondas colgantes)."""
    for k in range(0, alto, 2):
        dx = int(inclinacion * (k / alto) ** 2 * 10)
        rect(img, x + dx, y_base - k - 2, x + dx + 4, y_base - k, color)
        if k % 6 == 0:  # anillos del tronco
            rect(img, x + dx - 1, y_base - k - 2, x + dx + 5, y_base - k - 1, color)
    cx = x + inclinacion * 10 + 2
    cy = y_base - alto
    for direccion in (-1, 1):
        for subida, largo in ((1.1, 14), (0.55, 18), (0.0, 16), (-0.45, 12)):
            for t in range(0, largo, 2):
                px = cx + direccion * t
                py = cy - int(subida * t) + int(t * t / 22)
                rect(img, px - 1, py - 1, px + 2, py + 1, color)
    rect(img, cx - 3, cy - 3, cx + 5, cy + 3, color)
    rect(img, cx - 1, cy + 2, cx + 3, cy + 5, color)  # cocos


def lapida(img: np.ndarray, x: int, y_base: int, color: Color, tipo: int = 0) -> None:
    if tipo == 0:   # lápida redondeada
        rect(img, x, y_base - 14, x + 12, y_base, color)
        rect(img, x + 2, y_base - 16, x + 10, y_base - 14, color)
    elif tipo == 1:  # cruz
        rect(img, x + 4, y_base - 20, x + 8, y_base, color)
        rect(img, x, y_base - 15, x + 12, y_base - 11, color)
    else:           # obelisco
        rect(img, x + 2, y_base - 22, x + 8, y_base, color)
        rect(img, x + 4, y_base - 26, x + 6, y_base - 22, color)
        rect(img, x, y_base - 3, x + 10, y_base, color)


def capilla(img: np.ndarray, x: int, y_base: int, color: Color, ventana: Color) -> None:
    rect(img, x, y_base - 26, x + 40, y_base, color)
    for k in range(0, 14, 2):  # tejado a dos aguas
        rect(img, x - 2 + k, y_base - 28 - k, x + 42 - k, y_base - 26 - k, color)
    rect(img, x + 26, y_base - 52, x + 36, y_base - 26, color)       # campanario
    rect(img, x + 30, y_base - 62, x + 32, y_base - 52, color)       # cruz
    rect(img, x + 27, y_base - 59, x + 35, y_base - 57, color)
    rect(img, x + 6, y_base - 18, x + 12, y_base - 8, ventana)       # vitrales encendidos
    rect(img, x + 16, y_base - 14, x + 24, y_base, ventana)
    rect(img, x + 29, y_base - 46, x + 33, y_base - 38, ventana)


def tecla(img: np.ndarray, x: int, y: int, letra: str, etiqueta: str, activa: bool = False) -> int:
    """Tecla de piedra con letra y etiqueta. Devuelve el ancho total."""
    w_tecla = 22
    rect(img, x, y, x + w_tecla, y + 24, c("noche"))
    rect(img, x + 2, y + 2, x + w_tecla - 2, y + 22, c("piedra_3"))
    rect(img, x + 2, y + 2, x + w_tecla - 2, y + 4, c("hierro_claro"))
    rect(img, x + 2, y + 18, x + w_tecla - 2, y + 22, c("piedra_1"))
    texto(img, letra, x + w_tecla // 2, y + 6, c("oro") if activa else c("hueso"), 2, alinear="centro")
    ancho = ancho_texto(etiqueta, 1)
    texto(img, etiqueta, x + w_tecla + 5, y + 9, c("hueso"), 1, sombra=c("noche"))
    return w_tecla + 5 + ancho
