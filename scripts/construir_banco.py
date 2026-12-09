"""Genera el banco masivo de sprites pixel art (más de mil objetos) a partir de la fuente
de emoji a color del sistema. Uso:

    python scripts/construir_banco.py [--muestra docs/banco_muestra.png] [--resolucion 64]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import configuracion as cfg  # noqa: E402
from src.banco_masivo import BancoMasivo, construir_banco  # noqa: E402


def muestra(banco: BancoMasivo, ruta: Path, columnas: int = 24, filas: int = 10, lado: int = 64) -> None:
    """Mosaico con una selección uniforme del banco sobre fondo oscuro."""
    n = min(len(banco), columnas * filas)
    indices = np.linspace(0, len(banco) - 1, n).astype(int)
    lienzo = np.full((filas * (lado + 8) + 8, columnas * (lado + 8) + 8, 3), (40, 22, 26), np.uint8)
    for k, i in enumerate(indices):
        sp = banco.sprite(int(i))
        if sp is None:
            continue
        x, y = 8 + (k % columnas) * (lado + 8), 8 + (k // columnas) * (lado + 8)
        sp = cv2.resize(sp, (lado, lado), interpolation=cv2.INTER_NEAREST)
        a = sp[..., 3:4].astype(np.float32) / 255.0
        zona = lienzo[y:y + lado, x:x + lado].astype(np.float32)
        lienzo[y:y + lado, x:x + lado] = (sp[..., 2::-1] * a + zona * (1 - a)).astype(np.uint8)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ruta), lienzo)
    print(f"Muestra guardada en {ruta}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--destino", type=Path, default=cfg.DIR_BANCO_EMOJI)
    p.add_argument("--fuente", type=Path, default=cfg.FUENTE_EMOJI)
    p.add_argument("--resolucion", type=int, default=cfg.RESOLUCION_BANCO)
    p.add_argument("--muestra", type=Path, help="Guarda un mosaico PNG con parte del banco.")
    a = p.parse_args()
    t0 = time.perf_counter()
    total = construir_banco(a.destino, a.fuente, a.resolucion,
                            progreso=lambda k, n: print(f"  {k}/{n}") if k % 200 == 0 else None)
    print(f"{total} sprites generados en {time.perf_counter() - t0:.1f} s -> {a.destino}")
    if a.muestra:
        muestra(BancoMasivo(a.destino), a.muestra)


if __name__ == "__main__":
    main()
