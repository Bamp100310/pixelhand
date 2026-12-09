"""Pruebas unitarias del núcleo matemático y algorítmico (sección 8.1). No requieren cámara."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import configuracion as cfg  # noqa: E402
from src.control_servovisual import (ActuadorSimulado, calcular_comando, formatear_trama,  # noqa: E402
                                     simular_convergencia)
from src.detector_mano import (FiltroVelocidad, base_palma, corregir_lateralidad,  # noqa: E402
                               escala_palma, euler_a_rotacion, proyectar_ejes, rotacion_a_euler,
                               signo_lateralidad)
from src.detector_objetos import mascaras_a_frame, orientacion_mascara  # noqa: E402
from src.modelos_datos import EstadoContacto, EstadoMano, ObjetoDetectado  # noqa: E402
from src.banco_masivo import BancoMasivo, tokens  # noqa: E402
from src.modelos_datos import ModoPixelArt  # noqa: E402
from src.motor_pixel_art import (BancoSprites, MotorPixelArt, Paleta, PaletaAdaptativa,  # noqa: E402
                                 borde_exterior, componer_sprite, contorno_selectivo,
                                 escalar_sprite, limpiar_pixeles_sueltos, submuestrear_ponderado)
from src.validador_contacto import (ValidadorContacto, coherencia_movimiento,  # noqa: E402
                                    contar_contacto, iou)

# ---------------------------------------------------------------------------
# Utilidades sintéticas
# ---------------------------------------------------------------------------
P0 = np.array([0.00, 0.05, 0.00])
P5 = np.array([0.03, -0.03, 0.01])
P17 = np.array([-0.035, -0.02, 0.005])
D = np.diag([-1.0, 1.0, 1.0])   # reflexión especular (mano derecha <-> izquierda)


def mano_sintetica(centro=(320, 240), escala=1.0, velocidad=(0.0, 0.0)) -> EstadoMano:
    """Mano con los 21 landmarks agrupados alrededor de ``centro``."""
    rng = np.random.default_rng(0)
    offs = rng.uniform(-30, 30, size=(21, 2)) * escala
    lm = (np.array(centro) + offs).astype(np.int32)
    return EstadoMano(True, "Right", tuple(centro), lm, None, np.eye(3, dtype=np.float32),
                      velocidad_3d=(velocidad[0], velocidad[1], 0.0), confianza=0.9)


def objeto_sintetico(ident, centro=(320, 240), radio=60, clase=41, nombre="cup", conf=0.9,
                     forma=(480, 640)) -> ObjetoDetectado:
    m = np.zeros(forma, np.uint8)
    cv2.circle(m, centro, radio, 1, -1)
    caja = (centro[0] - radio, centro[1] - radio, centro[0] + radio, centro[1] + radio)
    return ObjetoDetectado(ident, clase, nombre, conf, caja, centro, m, None)


def simular(validador, secuencia, dt, mano=None, forma=(480, 640)):
    """secuencia: lista de listas de objetos por frame. Devuelve estados."""
    mano = mano or mano_sintetica()
    estados = []
    for objetos in secuencia:
        estados.append(validador.actualizar(mano, objetos, dt, forma).estado)
    return estados


# ---------------------------------------------------------------------------
# 1. Pose 3D
# ---------------------------------------------------------------------------
def test_pose_rotacion_valida_y_euler_reconstruye():
    r = base_palma(P0, P5, P17, +1)
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-6)
    assert math.isclose(np.linalg.det(r), 1.0, abs_tol=1e-6)
    yaw, pitch, roll = rotacion_a_euler(r)
    assert np.allclose(euler_a_rotacion(yaw, pitch, roll), r, atol=1e-6)


@pytest.mark.parametrize("angulos", [(30.0, 20.0, -40.0), (-120.0, -70.0, 150.0), (5.0, 0.0, 0.0)])
def test_euler_ida_y_vuelta(angulos):
    r = euler_a_rotacion(*angulos)
    assert np.allclose(rotacion_a_euler(r), angulos, atol=1e-6)


@pytest.mark.parametrize("pitch", [90.0, -90.0])
def test_euler_bloqueo_cardan(pitch):
    r = euler_a_rotacion(25.0, pitch, 40.0)
    yaw, p, roll = rotacion_a_euler(r)
    assert roll == 0.0
    assert math.isclose(p, pitch, abs_tol=1e-6)
    assert np.allclose(euler_a_rotacion(yaw, p, roll), r, atol=1e-6)


def test_proyeccion_ejes():
    extremos = proyectar_ejes((100, 200), np.eye(3), 50)
    assert extremos == [(150, 200), (100, 250), (100, 200)]


# ---------------------------------------------------------------------------
# 2. Lateralidad
# ---------------------------------------------------------------------------
def test_lateralidad_palma_consistente():
    r_der = base_palma(P0, P5, P17, signo_lateralidad("Right"))
    r_izq = base_palma(D @ P0, D @ P5, D @ P17, signo_lateralidad("Left"))
    # u_z de la izquierda es el reflejo de u_z de la derecha: mismo lado de la palma
    assert np.allclose(r_izq[:, 2], D @ r_der[:, 2], atol=1e-6)
    assert math.isclose(np.linalg.det(r_der), 1.0, abs_tol=1e-6)
    assert math.isclose(np.linalg.det(r_izq), 1.0, abs_tol=1e-6)
    # Sin corrección de signo, u_z apuntaría al dorso
    r_sin = base_palma(D @ P0, D @ P5, D @ P17, +1)
    assert np.allclose(r_sin[:, 2], -(D @ r_der[:, 2]), atol=1e-6)


def test_correccion_etiquetas_por_espejado():
    assert corregir_lateralidad("Left", espejado=True) == "Left"
    assert corregir_lateralidad("Left", espejado=False) == "Right"
    assert corregir_lateralidad("Right", espejado=False) == "Left"
    # Backend con etiquetas invertidas (MediaPipe Tasks): la corrección se compone.
    assert corregir_lateralidad("Left", espejado=True, invertida=True) == "Right"
    assert corregir_lateralidad("Left", espejado=False, invertida=True) == "Left"


# ---------------------------------------------------------------------------
# 3. Indicador v_z
# ---------------------------------------------------------------------------
def _palma(escala):
    lm = np.zeros((21, 2), np.float64)
    lm[0], lm[5], lm[17] = (0, 0), (40 * escala, -60 * escala), (-30 * escala, -55 * escala)
    return lm


@pytest.mark.parametrize("factor,signo", [(1.05, 1), (0.95, -1)])
def test_vz_signo(factor, signo):
    filtro = FiltroVelocidad()
    escala = 1.0
    v = (0.0, 0.0, 0.0)
    for _ in range(10):
        v = filtro.actualizar(320, 240, escala_palma(_palma(escala)), 1 / 30)
        escala *= factor
    assert np.sign(v[2]) == signo
    assert abs(v[0]) < 1e-9 and abs(v[1]) < 1e-9


def test_filtro_reinicia_tras_perdida():
    filtro = FiltroVelocidad()
    filtro.actualizar(0, 0, 50, 1 / 30)
    filtro.actualizar(30, 0, 50, 1 / 30)
    assert filtro.velocidad[0] > 0
    for _ in range(12):
        filtro.perder(1 / 30)  # 0.4 s > 0.3 s
    assert np.allclose(filtro.velocidad, 0)
    v = filtro.actualizar(500, 0, 50, 1 / 30)   # reaparece lejos: sin pico espurio
    assert v == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# 4. Histéresis temporal (independiente de los FPS)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fps", [15, 30])
def test_histeresis_temporal(fps):
    dt = 1.0 / fps
    v = ValidadorContacto()
    obj = objeto_sintetico(1)
    estados = simular(v, [[obj]] * int(round(0.2 * fps)), dt)
    assert EstadoContacto.ACTIVO not in estados            # antes de T_act
    estados = simular(v, [[obj]] * int(round(0.1 * fps)), dt)
    assert estados[-1] == EstadoContacto.ACTIVO            # tras >= 0.25 s
    estados = simular(v, [[]] * int(round(0.4 * fps)), dt)  # pérdida < T_perd
    assert EstadoContacto.INACTIVO not in estados
    assert estados[-1] == EstadoContacto.RETENIENDO
    estados = simular(v, [[obj]], dt)
    assert estados[-1] == EstadoContacto.ACTIVO
    estados = simular(v, [[]] * int(round(0.6 * fps)), dt)  # pérdida > T_perd
    assert estados[-1] == EstadoContacto.INACTIVO


def test_histeresis_dt_variable():
    rng = np.random.default_rng(3)
    v = ValidadorContacto()
    obj = objeto_sintetico(1)
    mano = mano_sintetica()
    t = 0.0
    while True:
        dt = float(rng.uniform(0.02, 0.08))
        estado = v.actualizar(mano, [obj], dt, (480, 640)).estado
        t += dt
        if estado == EstadoContacto.ACTIVO:
            break
        assert t < cfg.T_ACTIVACION + 1e-9
    assert t >= cfg.T_ACTIVACION - 1e-9


def test_contacto_intermitente_no_activa():
    v = ValidadorContacto()
    obj = objeto_sintetico(1)
    secuencia = [[obj], [obj], []] * 10        # nunca 0.25 s seguidos a 30 FPS
    assert EstadoContacto.ACTIVO not in simular(v, secuencia, 1 / 30)


# ---------------------------------------------------------------------------
# 5. Identidad del objeto
# ---------------------------------------------------------------------------
def test_alternar_ids_nunca_activa():
    v = ValidadorContacto()
    a, b = objeto_sintetico(1), objeto_sintetico(2)
    assert EstadoContacto.ACTIVO not in simular(v, [[a], [b]] * 20, 1 / 30)


def test_recuperacion_por_iou_en_retencion():
    v = ValidadorContacto()
    a = objeto_sintetico(1)
    simular(v, [[a]] * 10, 1 / 30)
    assert v.estado == EstadoContacto.ACTIVO
    simular(v, [[]] * 3, 1 / 30)
    assert v.estado == EstadoContacto.RETENIENDO
    reasignado = objeto_sintetico(99, centro=(326, 244))   # nuevo ID, IoU alto
    res = v.actualizar(mano_sintetica(), [reasignado], 1 / 30, (480, 640))
    assert res.estado == EstadoContacto.ACTIVO
    assert res.objeto_activo.id_seguimiento == 1            # hereda id*
    res = v.actualizar(mano_sintetica(), [reasignado], 1 / 30, (480, 640))
    assert res.estado == EstadoContacto.ACTIVO and res.objeto_activo.id_seguimiento == 1


def test_id_none_se_asocia_por_iou():
    v = ValidadorContacto()
    a = objeto_sintetico(None)
    estados = simular(v, [[a]] * 10, 1 / 30)
    assert estados[-1] == EstadoContacto.ACTIVO


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert math.isclose(iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)


# ---------------------------------------------------------------------------
# 6. Coherencia de movimiento
# ---------------------------------------------------------------------------
def test_coherencia_movimiento_casos():
    assert not coherencia_movimiento((200.0, 0.0), (0.0, 0.0), historial=10)   # objeto inmóvil
    assert coherencia_movimiento((200.0, 50.0), (190.0, 55.0), historial=10)   # se mueven juntos
    assert coherencia_movimiento((10.0, 5.0), (0.0, 0.0), historial=0)         # mano quieta
    assert not coherencia_movimiento((200.0, 0.0), (200.0, 0.0), historial=1)  # sin historial


def test_mano_pasando_frente_a_objeto_fijo_no_activa():
    v = ValidadorContacto()
    obj = objeto_sintetico(5)   # inmóvil
    estados = []
    for k in range(20):
        mano = mano_sintetica(centro=(260 + 8 * k, 240), velocidad=(240.0, 0.0))
        estados.append(v.actualizar(mano, [obj], 1 / 30, (480, 640)).estado)
    assert EstadoContacto.ACTIVO not in estados


def test_mano_y_objeto_juntos_activa():
    v = ValidadorContacto()
    estados = []
    for k in range(20):
        c = (200 + 8 * k, 240)
        mano = mano_sintetica(centro=c, velocidad=(240.0, 0.0))
        estados.append(v.actualizar(mano, [objeto_sintetico(5, centro=c)], 1 / 30, (480, 640)).estado)
    assert estados[-1] == EstadoContacto.ACTIVO


def test_conteo_contacto_con_dilatacion():
    m = np.zeros((100, 100), np.uint8)
    m[40:60, 40:60] = 1
    lm = np.full((21, 2), 5, np.int32)
    lm[8] = (65, 50)   # 5 px fuera de la máscara -> dentro tras dilatar 12 px
    lm[4] = (95, 95)   # lejos
    assert contar_contacto(m, (40, 40, 59, 59), lm) == 1


# ---------------------------------------------------------------------------
# 7-8. Motor de pixel art
# ---------------------------------------------------------------------------
def _imagen_objeto(color_obj=(255, 0, 0), color_fondo=(0, 0, 255)):
    img = np.zeros((200, 200, 3), np.uint8)
    img[:] = color_fondo
    m = np.zeros((200, 200), np.uint8)
    cv2.circle(m, (100, 100), 50, 1, -1)
    img[m.astype(bool)] = color_obj
    return img, m


@pytest.mark.parametrize("s", cfg.RESOLUCIONES)
@pytest.mark.parametrize("paleta", list(cfg.PALETAS))
def test_sprite_forma_y_paleta(s, paleta, tmp_path):
    img, m = _imagen_objeto((200, 120, 40), (30, 200, 30))
    motor = MotorPixelArt(resolucion=s, paleta=paleta, contorno=True, modo=ModoPixelArt.VIVO,
                          banco=BancoSprites(tmp_path))
    obj = ObjetoDetectado(1, 41, "cup", 0.9, (50, 50, 150, 150), (100, 100), m, None)
    res = motor.procesar(img, obj)
    sprite = res.sprite_rgba
    assert sprite.shape == (s, s, 4) and sprite.dtype == np.uint8
    visibles = sprite[sprite[..., 3] > 0][:, :3]
    colores = {tuple(c) for c in np.array(cfg.PALETAS[paleta], np.uint8)}
    assert all(tuple(c) in colores for c in visibles)
    assert set(np.unique(sprite[..., 3])) <= {0, 255}


def test_contorno_solo_borde_exterior():
    m = np.zeros((16, 16), bool)
    m[5:11, 5:11] = True
    borde = borde_exterior(m)
    assert not (borde & m).any()
    dil = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))).astype(bool)
    assert np.array_equal(borde, dil & ~m)
    paleta = Paleta("PICO8_16", cfg.PALETAS["PICO8_16"])
    color = np.full((16, 16, 3), 0.5, np.float32)
    con = componer_sprite(color, m, paleta, True)
    sin = componer_sprite(color, m, paleta, False)
    nuevos = (con[..., 3] > 0) & (sin[..., 3] == 0)
    assert np.array_equal(nuevos, borde)
    assert (con[borde][:, :3] == paleta.rgb[paleta.indice_oscuro]).all()


@pytest.mark.parametrize("paleta", ["PICO8_16", cfg.PALETA_ADAPTATIVA])
def test_sin_contaminacion_del_fondo(paleta, tmp_path):
    img_bgr, m = _imagen_objeto((255, 40, 20), (0, 0, 255))   # azul (BGR) sobre rojo saturado
    motor = MotorPixelArt(resolucion=32, paleta=paleta, contorno=False, modo=ModoPixelArt.VIVO,
                          banco=BancoSprites(tmp_path))
    obj = ObjetoDetectado(1, 41, "cup", 0.9, (50, 50, 150, 150), (100, 100), m, None)
    sprite = motor.procesar(img_bgr, obj).sprite_rgba
    visibles = sprite[sprite[..., 3] > 0][:, :3].astype(int)
    rojizos = (visibles[:, 0] > 150) & (visibles[:, 1] < 120) & (visibles[:, 2] < 120)
    assert visibles.size > 0 and not rojizos.any()


def test_submuestreo_ponderado_promedia_solo_objeto():
    rgb = np.zeros((8, 8, 3), np.uint8)
    rgb[:, :4] = (0, 0, 255)
    rgb[:, 4:] = (255, 0, 0)
    m = np.zeros((8, 8), np.float32)
    m[:, :4] = 1
    color, alfa = submuestrear_ponderado(rgb, m, 1)
    assert np.allclose(color[0, 0], (0, 0, 1), atol=1e-4)
    assert math.isclose(float(alfa[0, 0]), 0.5, abs_tol=1e-6)


def test_escalado_vecino_mas_cercano():
    sprite = np.zeros((16, 16, 4), np.uint8)
    sprite[3, 4] = (10, 20, 30, 255)
    g = escalar_sprite(sprite, 256)
    assert g.shape == (256, 256, 4)
    assert set(np.unique(g[..., 3])) <= {0, 255}
    assert (g[48:64, 64:80] == (10, 20, 30, 255)).all()


# ---------------------------------------------------------------------------
# 9. Persistencia del banco
# ---------------------------------------------------------------------------
def test_banco_guardado_y_carga(tmp_path):
    banco = BancoSprites(tmp_path)
    sprite = np.zeros((32, 32, 4), np.uint8)
    sprite[10:20, 10:20] = (255, 0, 77, 255)
    ruta = banco.guardar(sprite, "cell phone", "PICO8_16")
    assert ruta.name == "cell_phone.png" and ruta.exists()
    leido = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    assert leido.shape == (32, 32, 4)
    indice = json.loads((tmp_path / cfg.ARCHIVO_INDICE_BANCO).read_text(encoding="utf-8"))
    entrada = indice["sprites"]["cell phone"]
    assert entrada["ruta"] == "cell_phone.png" and entrada["resolucion"] == 32
    assert entrada["paleta"] == "PICO8_16" and "fecha" in entrada
    nuevo = BancoSprites(tmp_path)
    assert np.array_equal(nuevo.cargar("cell phone"), sprite)


def test_modo_banco_con_respaldo_vivo(tmp_path):
    banco = BancoSprites(tmp_path)
    sprite = np.zeros((32, 32, 4), np.uint8)
    sprite[8:24, 8:24] = (0, 228, 54, 255)
    banco.guardar(sprite, "cup", "PICO8_16")
    motor = MotorPixelArt(banco=banco, modo=ModoPixelArt.BANCO)
    img, m = _imagen_objeto()
    cup = ObjetoDetectado(1, 41, "cup", 0.9, (50, 50, 150, 150), (100, 100), m, None)
    mouse = ObjetoDetectado(2, 64, "mouse", 0.9, (50, 50, 150, 150), (100, 100), m, None)
    assert motor.procesar(img, cup).origen == "BANCO"
    respaldo = motor.procesar(img, mouse)
    assert respaldo.origen == "FALLBACK_VIVO" and respaldo.sprite_rgba is not None


def test_paleta_adaptativa_acota_colores_y_conserva_matices(tmp_path):
    # Degradado suave: una paleta fija de 16 colores lo aplana; la adaptativa conserva matices.
    img = np.zeros((200, 200, 3), np.uint8)
    img[..., 0] = np.linspace(40, 220, 200, dtype=np.uint8)[None, :]
    img[..., 1] = 90
    img[..., 2] = np.linspace(200, 60, 200, dtype=np.uint8)[:, None]
    m = np.zeros((200, 200), np.uint8)
    m[20:180, 20:180] = 1
    obj = ObjetoDetectado(1, 41, "cup", 0.9, (20, 20, 180, 180), (100, 100), m, None)
    colores = {}
    for paleta in (cfg.PALETA_ADAPTATIVA, "PICO8_16"):
        motor = MotorPixelArt(resolucion=64, paleta=paleta, contorno=True, modo=ModoPixelArt.VIVO,
                              banco=BancoSprites(tmp_path))
        sp = motor.procesar(img, obj).sprite_rgba
        assert sp.shape == (64, 64, 4)
        interior = sp[sp[..., 3] > 0][:, :3]
        colores[paleta] = len({tuple(c) for c in interior})
    assert colores[cfg.PALETA_ADAPTATIVA] > colores["PICO8_16"]
    assert colores[cfg.PALETA_ADAPTATIVA] <= 2 * cfg.COLORES_ADAPTATIVA  # + tonos del contorno


def test_paleta_adaptativa_estable_entre_frames():
    rng = np.random.default_rng(1)
    datos = rng.uniform(0, 1, (500, 3)).astype(np.float32)
    p = PaletaAdaptativa("A", k=8)
    lab = cv2.cvtColor(datos.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    p.cuantizar(datos[None])
    p.ajustar(lab)
    antes = p.lab.copy()
    ruido = lab + rng.normal(0, 0.5, lab.shape).astype(np.float32)   # frame siguiente, casi igual
    p.ajustar(ruido)
    d = np.sqrt(((p.lab[:, None, :] - antes[None]) ** 2).sum(2)).min(1)
    assert d.max() < 3.0                         # arranque en caliente: sin saltos de color


def test_limpieza_de_pixeles_sueltos():
    sp = np.zeros((8, 8, 4), np.uint8)
    sp[..., 3] = 255
    sp[..., :3] = (100, 50, 20)
    sp[4, 4, :3] = (250, 250, 250)        # huérfano
    sp[0:2, 0:2, :3] = (0, 0, 200)        # bloque legítimo de 2x2
    limpio = limpiar_pixeles_sueltos(sp)
    assert tuple(limpio[4, 4, :3]) == (100, 50, 20)
    assert (limpio[0:2, 0:2, :3] == (0, 0, 200)).all()


def test_contorno_selectivo_mas_oscuro_que_el_vecino():
    m = np.zeros((16, 16), bool)
    m[4:12, 4:12] = True
    sp = np.zeros((16, 16, 4), np.uint8)
    sp[m] = (220, 80, 60, 255)
    con = contorno_selectivo(sp, m)
    borde = borde_exterior(m)
    assert (con[borde][:, 3] == 255).all() and (con[~(m | borde)][:, 3] == 0).all()
    assert con[borde][:, :3].astype(int).sum(1).max() < 220 + 80 + 60


def _banco_masivo_falso(tmp_path):
    entradas = []
    for k, (em, nombre, claves) in enumerate([("📱", "mobile phone", ["iphone"]),
                                              ("☕", "hot beverage", ["coffee"]),
                                              ("🎮", "video game", []),
                                              ("🐁", "mouse", []),
                                              ("🖱", "computer mouse", [])]):
        sp = np.zeros((64, 64, 4), np.uint8)
        sp[10:50, 10:50] = (20 * k, 100, 200, 255)
        ruta = f"{k:04d}.png"
        cv2.imwrite(str(tmp_path / ruta), cv2.cvtColor(sp, cv2.COLOR_RGBA2BGRA))
        entradas.append({"emoji": em, "nombre": nombre, "nombre_es": "", "claves": claves, "ruta": ruta})
    (tmp_path / cfg.ARCHIVO_INDICE_BANCO).write_text(
        json.dumps({"version": 1, "sprites": entradas}, ensure_ascii=False), encoding="utf-8")
    return BancoMasivo(tmp_path)


def test_buscador_del_banco(tmp_path):
    b = _banco_masivo_falso(tmp_path)
    assert len(b) == 5 and tokens("Cell Phones") >= {"cell", "phone"}
    nombre = lambda clase: [b.entradas[i]["nombre"] for i in b.buscar(clase)]  # noqa: E731
    assert nombre("cell phone")[0] == "mobile phone"       # mapa COCO
    assert nombre("cup")[0] == "hot beverage"
    assert nombre("mouse")[0] == "computer mouse"           # objeto, no el animal
    assert nombre("smartphone")[0] == "mobile phone"        # sinónimo
    assert nombre("game controller")[0] == "video game"
    assert nombre("coffee")[0] == "hot beverage"            # por alias
    assert b.buscar("giraffe") == []                         # sin coincidencia


def test_motor_banco_masivo_y_alternativas(tmp_path):
    (tmp_path / "masivo").mkdir()
    b = _banco_masivo_falso(tmp_path / "masivo")
    motor = MotorPixelArt(banco=BancoSprites(tmp_path / "usuario"), banco_masivo=b)
    assert motor.modo == ModoPixelArt.BANCO
    img, m = _imagen_objeto()
    raton = ObjetoDetectado(1, 64, "mouse", 0.9, (50, 50, 150, 150), (100, 100), m, None)
    r1 = motor.procesar(img, raton)
    assert r1.origen == "BANCO" and r1.nombre_sprite == "computer mouse" and len(r1.coincidencias) == 2
    motor.siguiente_alternativa()
    assert motor.procesar(img, raton).nombre_sprite == "mouse"
    jirafa = ObjetoDetectado(2, 23, "giraffe", 0.9, (50, 50, 150, 150), (100, 100), m, None)
    assert motor.procesar(img, jirafa).origen == "FALLBACK_VIVO"


def test_fusion_clip_yolo():
    from src.reconocedor_visual import fusionar_con_yolo
    # CLIP ve claramente un dado; YOLO insiste en "teléfono" (pos 1): gana el dado.
    p = fusionar_con_yolo(np.array([0.60, 0.05, 0.35]), [1], conf=0.62)
    assert int(np.argmax(p)) == 0 and math.isclose(p.sum(), 1.0)
    # CLIP duda entre tarjeta (0) y teléfono (1): YOLO desempata a favor del teléfono.
    p = fusionar_con_yolo(np.array([0.35, 0.25, 0.40]), [1], conf=0.9)
    assert int(np.argmax(p)) == 1
    # YOLO poco confiable: no influye.
    assert np.allclose(fusionar_con_yolo(np.array([0.5, 0.3, 0.2]), [1], conf=0.3), [0.5, 0.3, 0.2])


def test_filtro_de_objetos_del_banco():
    from src.banco_masivo import es_objeto
    assert es_objeto("🎮", "video game") and es_objeto("🎲", "game die") and es_objeto("🕹", "joystick")
    assert es_objeto("📱", "mobile phone") and es_objeto("🍼", "baby bottle")
    assert not es_objeto("😀", "grinning face") and not es_objeto("👉", "backhand index pointing right")
    assert not es_objeto("🔙", "BACK arrow") and not es_objeto("🧑", "person")


class _ReconocedorFalso:
    def __init__(self, resultado):
        self.resultado = resultado

    def consultar(self, ident, n=4):
        return self.resultado


def test_motor_prefiere_reconocimiento_visual(tmp_path):
    (tmp_path / "masivo").mkdir()
    b = _banco_masivo_falso(tmp_path / "masivo")      # 0 phone, 1 coffee, 2 video game, 3 mouse...
    img, m = _imagen_objeto()
    # YOLO dice "cell phone", pero CLIP ve un control de videojuego.
    tel = ObjetoDetectado(9, 67, "cell phone", 0.62, (50, 50, 150, 150), (100, 100), m, None)
    motor = MotorPixelArt(banco=BancoSprites(tmp_path / "u"), banco_masivo=b,
                          reconocedor=_ReconocedorFalso(([2, 0], 0.7)))
    r = motor.procesar(img, tel)
    assert r.nombre_sprite == "video game" and r.metodo == "VISUAL" and math.isclose(r.certeza, 0.7)
    # Reconocimiento poco seguro o aún no disponible: búsqueda por clase.
    for falso in (_ReconocedorFalso(([2], 0.05)), _ReconocedorFalso(None)):
        motor = MotorPixelArt(banco=BancoSprites(tmp_path / "u"), banco_masivo=b, reconocedor=falso)
        r = motor.procesar(img, tel)
        assert r.nombre_sprite == "mobile phone" and r.metodo == "CLASE"


def test_dos_manos_usa_la_que_toca():
    v = ValidadorContacto()
    lejos = mano_sintetica(centro=(560, 100))
    cerca = mano_sintetica(centro=(320, 240))
    obj = objeto_sintetico(1)
    for _ in range(10):
        res = v.actualizar([lejos, cerca], [obj], 1 / 30, (480, 640))
    assert res.estado == EstadoContacto.ACTIVO and res.indice_mano == 1


def test_mano_oculta_tras_el_objeto_conserva_activo():
    v = ValidadorContacto()
    obj = objeto_sintetico(1)
    simular(v, [[obj]] * 10, 1 / 30)
    assert v.estado == EstadoContacto.ACTIVO
    sin_mano = EstadoMano.no_detectada()
    for _ in range(int(2.0 * 30)):                    # 2 s sin mano, objeto visible
        res = v.actualizar(sin_mano, [obj], 1 / 30, (480, 640))
    assert res.estado == EstadoContacto.ACTIVO and res.mano_oculta
    for _ in range(int(cfg.T_SIN_MANO * 30)):         # demasiado tiempo: se libera
        res = v.actualizar([], [obj], 1 / 30, (480, 640))
    assert res.estado == EstadoContacto.INACTIVO


def test_sin_mano_desde_el_inicio_no_activa():
    v = ValidadorContacto()
    obj = objeto_sintetico(1)
    estados = [v.actualizar([], [obj], 1 / 30, (480, 640)).estado for _ in range(60)]
    assert set(estados) == {EstadoContacto.INACTIVO}


def test_validando_tolera_ocultamiento_breve():
    v = ValidadorContacto()
    obj = objeto_sintetico(1)
    simular(v, [[obj]] * 4, 1 / 30)                   # 0.13 s de contacto
    assert v.estado == EstadoContacto.VALIDANDO
    for _ in range(6):                                 # 0.2 s con la mano tapada
        v.actualizar([], [obj], 1 / 30, (480, 640))
    assert v.estado == EstadoContacto.ACTIVO


# ---------------------------------------------------------------------------
# 10. Control servovisual
# ---------------------------------------------------------------------------
VISTA = (0, 0, 640, 480)


def test_zona_muerta():
    cmd = calcular_comando((320 + 10, 240 - 5), VISTA, EstadoContacto.ACTIVO)
    assert cmd.cmd_pan == 0.0 and cmd.cmd_tilt == 0.0 and cmd.direccion == "CENTRADO"


def test_saturacion_y_signos():
    cmd = calcular_comando((640, 480), VISTA, EstadoContacto.ACTIVO, kp=(5.0, 5.0))
    assert cmd.cmd_pan == 1.0 and cmd.cmd_tilt == -1.0          # sigma_tilt = -1
    inv = calcular_comando((640, 480), VISTA, EstadoContacto.ACTIVO, kp=(5.0, 5.0), signos=(-1, 1))
    assert inv.cmd_pan == -1.0 and inv.cmd_tilt == 1.0
    cmd = calcular_comando((480, 240), VISTA, EstadoContacto.ACTIVO)
    assert math.isclose(cmd.cmd_pan, 0.4) and cmd.direccion == "DERECHA"
    assert cmd.dx_px == 160 and cmd.dy_px == 0


@pytest.mark.parametrize("estado", [EstadoContacto.RETENIENDO, EstadoContacto.INACTIVO,
                                    EstadoContacto.VALIDANDO])
def test_comando_nulo_fuera_de_activo(estado):
    cmd = calcular_comando((600, 400), VISTA, estado)
    assert cmd.cmd_pan == 0.0 and cmd.cmd_tilt == 0.0 and not cmd.activo
    sin_obj = calcular_comando(None, VISTA, estado)
    assert sin_obj.cmd_pan == 0.0 and sin_obj.direccion in ("ESPERANDO", "RETENIENDO")


def test_trama_serial():
    cmd = calcular_comando((480, 300), VISTA, EstadoContacto.ACTIVO)
    trama = formatear_trama(cmd)
    assert trama.startswith("PAN:+0.40,TILT:-0.20,ESTADO:SIGUIENDO") and trama.endswith("\n")


# ---------------------------------------------------------------------------
# 11. Convergencia de la cámara virtual
# ---------------------------------------------------------------------------
# Alcanzables: el centro de la ventana (0.6W x 0.6H) recorre x en [192, 448] e y en [144, 336].
@pytest.mark.parametrize("objetivo", [(440, 330), (200, 150), (420, 160), (330, 245)])
def test_convergencia_camara_virtual(objetivo):
    r = simular_convergencia(objetivo)
    assert r["tiempo_convergencia"] is not None and r["tiempo_convergencia"] <= 1.5
    assert r["sobreoscilacion"] <= 0.15
    errores = np.array([(abs(e[1]), abs(e[2])) for e in r["historia"]])
    assert errores[-1].max() < cfg.ZONA_MUERTA            # sin divergencia al final


def test_camara_virtual_limites():
    act = ActuadorSimulado(640, 480)
    cmd = calcular_comando((639, 479), act.vista_actual(), EstadoContacto.ACTIVO, kp=(5, 5))
    for _ in range(200):
        act.enviar_comando(cmd, 1 / 30)
    ox, oy, w, h = act.vista_actual()
    assert 0 <= ox <= 640 - w and 0 <= oy <= 480 - h


# ---------------------------------------------------------------------------
# Extras: orientación 2D y reescalado de máscaras
# ---------------------------------------------------------------------------
def test_orientacion_mascara():
    m = np.zeros((200, 200), np.uint8)
    cv2.ellipse(m, (100, 100), (60, 15), 30, 0, 360, 1, -1)
    ang, centro = orientacion_mascara(m)
    assert abs(ang - 30) < 2 and centro == (100, 100)
    c = np.zeros((200, 200), np.uint8)
    cv2.circle(c, (100, 100), 40, 1, -1)
    assert orientacion_mascara(c)[0] is None


def test_mascaras_letterbox_a_frame():
    datos = np.zeros((1, 480, 640), np.float32)     # 640x480 en tensor 640x480 (sin relleno)
    datos[0, 100:200, 300:400] = 1.0
    salida = mascaras_a_frame(datos, (480, 640))
    assert salida[0, 150, 350] == 1 and salida[0, 50, 50] == 0
    relleno = np.zeros((1, 320, 416), np.float32)   # 640x480 -> 416x312 + 4 px de relleno
    relleno[0, 4:316, 208:] = 1.0
    out = mascaras_a_frame(relleno, (480, 640))
    assert out[0, 240, 600] == 1 and out[0, 240, 100] == 0


# ---------------------------------------------------------------------------
# Extras: métricas del protocolo de evaluación (sección 8.3)
# ---------------------------------------------------------------------------
def test_metricas_evaluacion():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from etiquetar_video import intervalos_desde_etiquetas
    from evaluar_sistema import metricas

    fps = 10.0
    etiquetas = np.zeros(600, bool)
    etiquetas[100:200] = True
    estados = np.array(["INACTIVO"] * 600, dtype=object)
    estados[103:200] = "ACTIVO"          # latencia 0.3 s
    estados[150:153] = "INACTIVO"        # parpadeo (re-entrada < 1 s)
    estados[400:405] = "ACTIVO"          # falsa activación
    m = metricas(estados.astype(str), etiquetas, intervalos_desde_etiquetas(etiquetas), fps)
    assert math.isclose(m["latencia_s"], 0.3)
    assert m["falsas"] == 1 and m["parpadeos"] == 1
    assert m["tp"] == 94 and m["fp"] == 5 and m["fn"] == 6
    assert intervalos_desde_etiquetas(etiquetas) == [[100, 199]]
