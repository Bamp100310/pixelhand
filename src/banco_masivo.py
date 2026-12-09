"""Banco masivo de sprites pixel art + buscador por nombre de clase.

El banco se *genera localmente* a partir de la fuente de emoji a color del sistema
(Segoe UI Emoji en Windows): cada glifo se rasteriza, se pixeliza a 64x64 con paleta
adaptativa, limpieza de píxeles sueltos y contorno selectivo. Resultado: más de mil
sprites de objetos, animales, comida, vehículos, herramientas, etc.

Las imágenes no se distribuyen con el repositorio (la fuente es propiedad de su autor);
``scripts/construir_banco.py`` o el primer arranque de ``main.py`` las generan.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

import configuracion as cfg

# ---------------------------------------------------------------------------
# Clases COCO -> emoji preferidos (en orden). Lo que no aparece aquí se busca por texto.
# ---------------------------------------------------------------------------
MAPA_COCO: dict[str, tuple[str, ...]] = {
    "bicycle": ("🚲",), "car": ("🚗", "🚙", "🚕"), "motorcycle": ("🏍",), "airplane": ("✈", "🛩"),
    "bus": ("🚌",), "train": ("🚆", "🚂"), "truck": ("🚚", "🚛"), "boat": ("⛵", "🚤"),
    "traffic light": ("🚦", "🚥"), "stop sign": ("🛑",),
    "bench": ("🪑",), "bird": ("🐦", "🐤"), "cat": ("🐈", "🐱"),
    "dog": ("🐕", "🐶"), "horse": ("🐎",), "sheep": ("🐑",), "cow": ("🐄",), "elephant": ("🐘",),
    "bear": ("🐻",), "zebra": ("🦓",), "giraffe": ("🦒",), "backpack": ("🎒",),
    "umbrella": ("☂", "🌂"), "handbag": ("👜", "👛"), "tie": ("👔",), "suitcase": ("🧳", "💼"),
    "frisbee": ("🥏",), "skis": ("🎿",), "snowboard": ("🏂",), "sports ball": ("⚽", "🏀", "🏐"),
    "kite": ("🪁",), "baseball bat": ("🏏",), "baseball glove": ("🧤",), "skateboard": ("🛹",),
    "surfboard": ("🏄",), "tennis racket": ("🎾", "🏸"), "bottle": ("🧴", "🍾", "🍼"),
    "wine glass": ("🍷", "🥂"), "cup": ("☕", "🥤", "🍵", "🥛"), "fork": ("🍴",), "knife": ("🔪",),
    "spoon": ("🥄",), "bowl": ("🥣",), "banana": ("🍌",), "apple": ("🍎", "🍏"),
    "sandwich": ("🥪",), "orange": ("🍊",), "broccoli": ("🥦",), "carrot": ("🥕",),
    "hot dog": ("🌭",), "pizza": ("🍕",), "donut": ("🍩",), "cake": ("🎂", "🍰"),
    "chair": ("🪑",), "couch": ("🛋",), "potted plant": ("🪴",), "bed": ("🛏",),
    "dining table": ("🍽",), "toilet": ("🚽",), "tv": ("📺",), "laptop": ("💻",),
    "mouse": ("🖱",), "keyboard": ("⌨",), "cell phone": ("📱", "📲"),
    "book": ("📖", "📕", "📘", "📚"), "clock": ("⏰", "🕰"),
    "vase": ("🏺",), "scissors": ("✂",), "teddy bear": ("🧸",),
    "toothbrush": ("🪥",),
}

# Sinónimos sencillos para vocabularios abiertos (YOLOE, sprites guardados por el usuario…).
SINONIMOS: dict[str, str] = {
    "smartphone": "mobile phone", "phone": "mobile phone", "cellphone": "mobile phone",
    "celular": "mobile phone", "telefono": "mobile phone", "mug": "hot beverage",
    "coffee": "hot beverage", "controller": "video game", "gamepad": "video game",
    "game controller": "video game", "joystick": "joystick", "computer mouse": "computer mouse",
    "television": "television", "monitor": "desktop computer", "headphones": "headphone",
    "glasses": "glasses", "eyeglasses": "glasses", "pen": "pen", "pencil": "pencil",
    "water bottle": "lotion bottle", "plastic bottle": "lotion bottle",
    "dice": "game die", "die": "game die", "dado": "game die",
}


# Emoji que no son objetos (caras, personas, partes del cuerpo, gestos): fuera del reconocimiento
# visual, que si no confunde "mano sosteniendo algo" con "mano señalando".
_RANGOS_NO_OBJETO = ((0x1F600, 0x1F64F), (0x1F466, 0x1F487), (0x1F48F, 0x1F48F), (0x1F491, 0x1F491),
                     (0x1F440, 0x1F450), (0x1F590, 0x1F596), (0x1F918, 0x1F91F), (0x1F926, 0x1F937),
                     (0x1F9B5, 0x1F9BB), (0x1F9CD, 0x1F9DF), (0x1FAF0, 0x1FAF8), (0x1F574, 0x1F575),
                     (0x1F57A, 0x1F57A), (0x1F6B4, 0x1F6B6), (0x1F3C2, 0x1F3CC), (0x1F46A, 0x1F46D),
                     (0x1F170, 0x1F251), (0x1F550, 0x1F567), (0x2190, 0x21FF), (0x2648, 0x2653),
                     (0x1F493, 0x1F49F), (0x1F90C, 0x1F90F), (0x1F930, 0x1F93A), (0x1F47C, 0x1F47C),
                     (0x261D, 0x261D), (0x270A, 0x270D), (0x26F9, 0x26F9), (0x1F4AA, 0x1F4AA),
                     (0x1F3C3, 0x1F3C4), (0x1F6A3, 0x1F6A3), (0x1F6C0, 0x1F6C0), (0x1F6CC, 0x1F6CC))
_PALABRAS_NO_OBJETO = re.compile(
    r"\b(face|faces|hand|hands|finger|fingers|pointing|person|people|man|woman|men|women|boy|girl|"
    r"heart|hearts|sign|symbol|button|arrow|arrows|mark|flag|square|circle|triangle|kiss|couple|"
    r"family|gesture|selfie|o.clock|thirty|ideograph|blood type|keycap|letters|input|"
    r"moon|sun|star|cloud|sparkles|infinity|plus|minus|divide|multiply|circled)\b")


def es_objeto(emoji_ch: str, nombre: str) -> bool:
    cp = ord(base_emoji(emoji_ch)[0])
    if any(a <= cp <= b for a, b in _RANGOS_NO_OBJETO):
        return False
    return _PALABRAS_NO_OBJETO.search(normalizar(nombre)) is None


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(ch for ch in texto if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", texto).strip()


def tokens(texto: str) -> set[str]:
    salida = set()
    for t in normalizar(texto).split():
        salida.add(t)
        if len(t) > 3 and t.endswith("s"):
            salida.add(t[:-1])  # plural sencillo
    return salida


def base_emoji(cadena: str) -> str:
    """Emoji sin selectores de variación (U+FE0F)."""
    return cadena.replace("\ufe0f", "")


# ---------------------------------------------------------------------------
# Banco en disco + buscador
# ---------------------------------------------------------------------------
class BancoMasivo:
    def __init__(self, directorio: Path = cfg.DIR_BANCO_EMOJI) -> None:
        self.directorio = Path(directorio)
        self.entradas: list[dict] = []
        self._por_emoji: dict[str, int] = {}
        self._invertido: dict[str, set[int]] = {}
        self._tokens: list[set[str]] = []
        self._cache: dict[int, np.ndarray] = {}
        self._busquedas: dict[str, list[int]] = {}
        ruta = self.directorio / cfg.ARCHIVO_INDICE_BANCO
        if ruta.exists():
            try:
                self.entradas = json.loads(ruta.read_text(encoding="utf-8")).get("sprites", [])
            except (json.JSONDecodeError, OSError):
                self.entradas = []
        for i, e in enumerate(self.entradas):
            self._por_emoji[base_emoji(e["emoji"])] = i
            tk = tokens(e["nombre"]) | {t for c in e.get("claves", []) for t in tokens(c)}
            self._tokens.append(tk)
            for t in tk:
                self._invertido.setdefault(t, set()).add(i)

    def __len__(self) -> int:
        return len(self.entradas)

    @property
    def disponible(self) -> bool:
        return bool(self.entradas)

    def indices_objetos(self) -> list[int]:
        """Entradas que representan objetos (para el reconocimiento visual)."""
        return [i for i, e in enumerate(self.entradas) if es_objeto(e["emoji"], e["nombre"])]

    def nombre(self, indice: int) -> str:
        e = self.entradas[indice]
        return e.get("nombre_es") or e["nombre"]

    def sprite(self, indice: int) -> Optional[np.ndarray]:
        if indice in self._cache:
            return self._cache[indice]
        ruta = self.directorio / self.entradas[indice]["ruta"]
        leido = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
        if leido is None or leido.ndim != 3 or leido.shape[2] != 4:
            return None
        rgba = cv2.cvtColor(leido, cv2.COLOR_BGRA2RGBA)
        self._cache[indice] = rgba
        return rgba

    def buscar(self, clase: str, n: int = 4) -> list[int]:
        """Índices de las mejores coincidencias para un nombre de clase (con caché)."""
        clave = f"{clase}|{n}"
        if clave in self._busquedas:
            return self._busquedas[clave]
        resultado: list[int] = []
        for em in MAPA_COCO.get(clase.strip().lower(), ()):
            i = self._por_emoji.get(base_emoji(em))
            if i is not None and i not in resultado:
                resultado.append(i)
        consulta = SINONIMOS.get(normalizar(clase), clase)
        q = tokens(consulta)
        if q and len(resultado) < n:
            nombre_q = normalizar(consulta)
            candidatos = set().union(*(self._invertido.get(t, set()) for t in q))
            puntajes = []
            for i in candidatos:
                tk = self._tokens[i]
                comunes = len(q & tk)
                if normalizar(self.entradas[i]["nombre"]) == nombre_q:
                    p = 1.0
                elif q <= tk:
                    p = 0.75 + 0.2 * len(q) / max(len(tokens(self.entradas[i]["nombre"])), 1)
                else:
                    p = 0.7 * comunes / len(q | tk)
                if p >= cfg.UMBRAL_BUSQUEDA:
                    puntajes.append((p, -i, i))
            for _, _, i in sorted(puntajes, reverse=True):
                if i not in resultado:
                    resultado.append(i)
                if len(resultado) >= n:
                    break
        self._busquedas[clave] = resultado[:n]
        return self._busquedas[clave]


# ---------------------------------------------------------------------------
# Generación del banco
# ---------------------------------------------------------------------------
def _candidatos_emoji() -> list[tuple[str, str, list[str], str]]:
    """(emoji, nombre_en, claves, nombre_es) de emoji de un solo glifo (sin banderas/tonos)."""
    import emoji as libemoji

    salida = []
    for cadena, datos in libemoji.EMOJI_DATA.items():
        base = base_emoji(cadena)
        if len(base) != 1:
            continue  # secuencias ZWJ, tonos de piel, banderas, keycaps
        cp = ord(base)
        if 0x1F1E6 <= cp <= 0x1F1FF or 0x1F3FB <= cp <= 0x1F3FF:
            continue
        if datos.get("status", 2) > 2:  # sólo emoji totalmente calificados / componentes
            continue
        nombre = datos["en"].strip(":").replace("_", " ")
        claves = [a.strip(":").replace("_", " ") for a in datos.get("alias", [])]
        nombre_es = datos.get("es", "").strip(":").replace("_", " ")
        salida.append((base, nombre, claves, nombre_es))
    # Sin duplicados (algunas entradas difieren sólo en el selector de variación).
    vistos, unicos = set(), []
    for item in salida:
        if item[0] not in vistos:
            vistos.add(item[0])
            unicos.append(item)
    return unicos


def pixelizar_rgba(rgba: np.ndarray, s: int) -> Optional[np.ndarray]:
    """Glifo RGBA de alta resolución -> sprite pixel art S x S (paleta adaptativa + contorno)."""
    from src.motor_pixel_art import (PaletaAdaptativa, componer_sprite, recortar_cuadrado,
                                     submuestrear_ponderado)
    alfa = rgba[..., 3].astype(np.float32) / 255.0
    if (alfa > 0.5).sum() < 20:
        return None
    bgr = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2BGR)
    recorte = recortar_cuadrado(bgr, alfa, None, margen=0.0)
    if recorte is None:
        return None
    img_c, msk_c = recorte
    interior = s - 2  # deja 1 px por lado para el contorno
    color, a = submuestrear_ponderado(cv2.cvtColor(img_c, cv2.COLOR_BGR2RGB), msk_c, interior)
    mascara = a >= 0.5
    paleta = PaletaAdaptativa("BANCO", k=24)
    interior_sprite = componer_sprite(color, mascara, paleta, contorno=False, limpiar=True)
    sprite = np.zeros((s, s, 4), np.uint8)
    sprite[1:-1, 1:-1] = interior_sprite
    m = np.zeros((s, s), bool)
    m[1:-1, 1:-1] = mascara
    from src.motor_pixel_art import contorno_selectivo
    return contorno_selectivo(sprite, m)


def construir_banco(destino: Path = cfg.DIR_BANCO_EMOJI, fuente: Path = cfg.FUENTE_EMOJI,
                    resolucion: int = cfg.RESOLUCION_BANCO,
                    progreso: Optional[Callable[[int, int], None]] = None) -> int:
    """Genera el banco masivo. Devuelve el número de sprites escritos."""
    from PIL import Image, ImageDraw, ImageFont

    fuente = Path(fuente)
    if not fuente.exists():
        raise FileNotFoundError(f"No se encontró la fuente de emoji a color: {fuente}")
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    tipo = ImageFont.truetype(str(fuente), 109)  # tamaño nativo de los mapas de bits de color
    lienzo = 150

    def render(ch: str) -> np.ndarray:
        im = Image.new("RGBA", (lienzo, lienzo), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((lienzo // 2, lienzo // 2), ch, font=tipo, anchor="mm",
                                embedded_color=True)
        return np.array(im)

    tofu = render("\ue000")
    candidatos = _candidatos_emoji()
    entradas = []
    for k, (ch, nombre, claves, nombre_es) in enumerate(candidatos):
        if progreso:
            progreso(k, len(candidatos))
        rgba = render(ch)
        if rgba[..., 3].max() == 0 or np.array_equal(rgba, tofu):
            continue
        # Un glifo monocromo (sin color) indica que la fuente no lo tiene en color: se omite.
        visibles = rgba[..., 3] > 128
        if visibles.sum() < 40 or np.ptp(rgba[visibles][:, :3].astype(int), axis=0).max() < 8:
            continue
        sprite = pixelizar_rgba(rgba, resolucion)
        if sprite is None:
            continue
        archivo = f"{len(entradas):04d}_{re.sub(r'[^a-z0-9]+', '_', normalizar(nombre))[:40]}.png"
        cv2.imwrite(str(destino / archivo), cv2.cvtColor(sprite, cv2.COLOR_RGBA2BGRA))
        entradas.append({"emoji": ch, "nombre": nombre, "nombre_es": nombre_es,
                         "claves": claves, "ruta": archivo})
    indice = {"version": 1, "fuente": fuente.name, "resolucion": resolucion, "sprites": entradas}
    temporal = destino / (cfg.ARCHIVO_INDICE_BANCO + ".tmp")
    temporal.write_text(json.dumps(indice, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporal, destino / cfg.ARCHIVO_INDICE_BANCO)
    return len(entradas)
