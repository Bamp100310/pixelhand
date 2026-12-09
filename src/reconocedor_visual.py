"""Reconocimiento visual de objetos contra el banco de sprites (CLIP, vocabulario abierto).

YOLO sólo conoce 80 clases COCO: un control de videojuego sale como "hair drier" y un dado
como "cell phone". Este módulo mira el *recorte enmascarado* del objeto activo (sin fondo ni
mano) y lo compara con los nombres de los ~1000 objetos del banco usando CLIP ViT-B/32.
El resultado reordena la búsqueda del banco; la clase de YOLO sólo aporta un pequeño sesgo.

Corre en un hilo propio, sólo sobre el objeto activo y como mucho cada
``cfg.PERIODO_RECONOCIMIENTO`` segundos, así que no afecta a los FPS. Si CLIP no está
instalado o falla, el sistema sigue funcionando con la búsqueda por clase.
"""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import configuracion as cfg
from src.banco_masivo import MAPA_COCO, BancoMasivo, base_emoji

PLANTILLAS = ("a photo of a {}.", "a {} held in a hand.")
_GRIS_CLIP = (124, 116, 104)  # media de normalización de CLIP (RGB): fondo neutro


def recorte_enmascarado(frame_bgr: np.ndarray, mascara: np.ndarray,
                        caja: tuple[int, int, int, int], margen: float = 0.12) -> Optional[np.ndarray]:
    """Recorte cuadrado RGB del objeto con el fondo sustituido por gris neutro."""
    from src.motor_pixel_art import recortar_cuadrado

    rec = recortar_cuadrado(frame_bgr, mascara, caja, margen)
    if rec is None:
        return None
    img, m = rec
    m = cv2.GaussianBlur(m.astype(np.float32), (5, 5), 0)[..., None]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    fondo = np.array(_GRIS_CLIP, np.float32)
    return np.clip(rgb * m + fondo * (1 - m), 0, 255).astype(np.uint8)


def fusionar_con_yolo(prob: np.ndarray, posiciones: list[int], conf: float) -> np.ndarray:
    """Combina CLIP con la clase de YOLO multiplicando (no sumando) sus candidatos.

    Si CLIP ve claramente otra cosa (un dado con p = 0.6 frente a p = 0.05 de "teléfono"), el
    factor no alcanza para cambiar la decisión; si CLIP duda entre opciones parecidas
    (tarjeta 0.35 / teléfono 0.25), la clase de YOLO desempata.
    """
    prob = np.asarray(prob, np.float64).copy()
    if conf >= cfg.CONF_SESGO_YOLO and posiciones:
        prob[posiciones] *= 1.0 + cfg.SESGO_YOLO * conf
    return prob / prob.sum()


class ReconocedorVisual:
    def __init__(self, banco: BancoMasivo, dispositivo: str = "cuda",
                 cache: Optional[Path] = None) -> None:
        self.banco = banco
        self.dispositivo = dispositivo
        self.indices = banco.indices_objetos()
        self._cache_ruta = cache or (banco.directorio / "clip_vitb32.npz")
        self._cond = threading.Condition()
        self._pendiente: Optional[tuple[int, np.ndarray, str, float]] = None
        self._resultados: dict[int, tuple[np.ndarray, int]] = {}   # id -> (probabilidades EMA, n)
        self._ultimo_envio: dict[int, float] = {}
        self.listo = False
        self.error: Optional[str] = None
        self.latencia_ms = 0.0
        self._activo = True
        self._hilo = threading.Thread(target=self._bucle, name="clip", daemon=True)
        self._hilo.start()

    # -- Carga ---------------------------------------------------------------
    def _cargar(self) -> None:
        import torch
        import clip  # paquete openai-clip

        if self.dispositivo == "cuda" and getattr(torch.version, "hip", None):
            # ROCm: la ruta rápida de atención de PyTorch falla con hipErrorInvalidValue.
            torch.backends.mha.set_fastpath_enabled(False)
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            if cfg.ROCM_DESACTIVAR_MIOPEN:
                torch.backends.cudnn.enabled = False
        modelo, self._prep = clip.load("ViT-B/32", device=self.dispositivo)
        self._modelo = modelo.float().eval()
        self._torch, self._clip = torch, clip
        nombres = [self.banco.entradas[i]["nombre"] for i in self.indices]
        huella = hashlib.sha1("|".join(nombres + list(PLANTILLAS)).encode()).hexdigest()
        if self._cache_ruta.exists():
            datos = np.load(self._cache_ruta)
            if str(datos["huella"]) == huella:
                self._texto = torch.from_numpy(datos["texto"]).to(self.dispositivo)
                return
        with torch.no_grad():
            suma = 0
            for plantilla in PLANTILLAS:
                tok = clip.tokenize([plantilla.format(n) for n in nombres]).to(self.dispositivo)
                emb = torch.cat([self._modelo.encode_text(tok[i:i + 256]) for i in range(0, len(tok), 256)])
                suma = suma + emb / emb.norm(dim=-1, keepdim=True)
            texto = suma / suma.norm(dim=-1, keepdim=True)
        self._texto = texto.float()
        np.savez(self._cache_ruta, texto=self._texto.cpu().numpy(), huella=huella)

    def _calentar(self) -> None:
        """Primera inferencia de imagen (compila kernels) antes de declararse listo."""
        self._clasificar(np.full((64, 64, 3), 128, np.uint8), "", 0.0)

    def _bucle(self) -> None:
        try:
            self._cargar()
            self._calentar()
            self.listo = True
        except Exception as exc:  # sin CLIP: se usa sólo la búsqueda por clase
            self.error = f"{type(exc).__name__}: {exc}"
            return
        while True:
            with self._cond:
                while self._activo and self._pendiente is None:
                    self._cond.wait()
                if not self._activo:
                    return
                ident, rgb, clase, conf = self._pendiente
                self._pendiente = None
            try:
                t0 = time.perf_counter()
                prob = self._clasificar(rgb, clase, conf)
                self.latencia_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                continue
            with self._cond:
                previo = self._resultados.get(ident)
                if previo is None:
                    self._resultados[ident] = (prob, 1)
                else:  # promedio temporal: estable ante un frame malo
                    a = cfg.ALFA_RECONOCIMIENTO
                    self._resultados[ident] = (a * prob + (1 - a) * previo[0], previo[1] + 1)

    def _clasificar(self, rgb: np.ndarray, clase: str, conf: float) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        with torch.no_grad():
            x = self._prep(Image.fromarray(rgb)).unsqueeze(0).to(self.dispositivo)
            f = self._modelo.encode_image(x).float()
            f = f / f.norm(dim=-1, keepdim=True)
            prob = (100.0 * f @ self._texto.T).softmax(-1)[0].cpu().numpy()
        posiciones = []
        for em in MAPA_COCO.get(clase, ()):
            i = self.banco._por_emoji.get(base_emoji(em))
            if i is not None and i in self._pos:
                posiciones.append(self._pos[i])
        return fusionar_con_yolo(prob, posiciones, conf)

    @property
    def _pos(self) -> dict[int, int]:
        if not hasattr(self, "_pos_cache"):
            self._pos_cache = {idx: k for k, idx in enumerate(self.indices)}
        return self._pos_cache

    # -- API -----------------------------------------------------------------
    def solicitar(self, frame_bgr: np.ndarray, objeto) -> None:
        """Pide (sin bloquear) reconocer el objeto; limitado a una vez cada PERIODO por ID."""
        if not self.listo or objeto is None or objeto.id_seguimiento is None:
            return
        ahora = time.perf_counter()
        ident = objeto.id_seguimiento
        if ahora - self._ultimo_envio.get(ident, -1e9) < cfg.PERIODO_RECONOCIMIENTO:
            return
        rgb = recorte_enmascarado(frame_bgr, objeto.mascara_binaria, objeto.caja_xyxy)
        if rgb is None:
            return
        self._ultimo_envio[ident] = ahora
        with self._cond:
            self._pendiente = (ident, rgb, objeto.nombre_clase, objeto.confianza)
            self._cond.notify()

    def consultar(self, ident: Optional[int], n: int = 4) -> Optional[tuple[list[int], float]]:
        """(índices del banco ordenados, probabilidad del primero) o None si aún no hay."""
        if ident is None:
            return None
        with self._cond:
            r = self._resultados.get(ident)
        if r is None:
            return None
        prob = r[0]
        orden = np.argsort(-prob)[:n]
        return [self.indices[k] for k in orden], float(prob[orden[0]])

    def cerrar(self) -> None:
        with self._cond:
            self._activo = False
            self._cond.notify()
        self._hilo.join(timeout=1.0)
