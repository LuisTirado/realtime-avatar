"""Pruebas sin modelos ni cámara."""

import cv2
import numpy as np

from mika.detalle import Compositor
from mika.movimiento import Motor
from mika.seguimiento import MP203, Seguidor, rect

R = np.random.default_rng(0)
C = dict(expresion=1.0, cabeza=1.0, desplazamiento=1.0, acercamiento=1.0, parpado=1.0, suavizado=0.35)


def puntos(c, a):
    p = np.zeros((478, 2), np.float32)
    t = np.linspace(0, 6.28, 478)
    p[:, 0] = c[0] + a / 2 * np.cos(t)
    p[:, 1] = c[1] + a * 0.6 * np.sin(t)
    I = MP203
    for i, (x, y) in {
        0: (-0.35, -0.2),
        6: (-0.28, -0.24),
        12: (-0.2, -0.2),
        18: (-0.28, -0.16),
        24: (0.2, -0.2),
        30: (0.28, -0.24),
        36: (0.35, -0.2),
        42: (0.28, -0.16),
        48: (-0.18, 0.3),
        66: (0.18, 0.3),
    }.items():
        p[I[i]] = [c[0] + x * a, c[1] + y * a]
    return p


class Ojos:
    def __init__(s):
        s.r = None

    def __call__(s, f, t):
        return s.r


def test_cuadro_negro_no_ancla():
    o = Ojos()
    s = Seguidor(o)
    o.r = (puntos((900, 700), 900), {})
    assert s(np.zeros((480, 640, 3), np.uint8), 0.0) is None and s.estado == "sin imagen"
    f = R.integers(0, 255, (480, 640, 3), np.uint8)
    o.r = (puntos((320, 240), 130), {})
    g = s(f, 0.1)
    assert g and abs(g["s"] - rect(o.r[0][MP203])[1]) < 2


def test_salto_se_rechaza_y_se_recupera():
    o = Ojos()
    s = Seguidor(o)
    f = R.integers(0, 255, (480, 640, 3), np.uint8)
    o.r = (puntos((320, 240), 130), {})
    a = s(f, 0.0)
    o.r = (puntos((320, 240), 330), {})
    assert s(f, 0.03) is None
    for i in range(12):
        g = s(f, 0.06 + i / 30)
    assert g and g["s"] > 1.8 * a["s"]


def fuente():
    return dict(
        ang=np.array([3.0, -5.0, 2.0]),
        t=np.array([0.02, 0.05], np.float32),
        e=R.normal(0, 0.01, (21, 3)).astype(np.float32),
        s=1.4,
        k=R.uniform(-0.25, 0.25, (21, 3)).astype(np.float32),
    )


def g(c=(320, 240), s=300.0, l=0.01, o=0.3, b=0.1):
    return dict(c=np.array(c, float), s=s, lab=l, parp=(o, o), exp=dict(eyeBlinkLeft=b, eyeBlinkRight=b))


def d(a=(0, 0, 0), t=(0, 0), s=1.3, e=None):
    return dict(
        ang=np.array(a, np.float32),
        t=np.array(t, np.float32),
        s=s,
        e=np.zeros((21, 3), np.float32) if e is None else e,
        k=np.zeros((21, 3)),
    )


def ancla(m, **k):
    for i in range(30):
        m.paso(d(), g(**k), i / 30, 1 / 30, C)
    assert m.a0 is not None
    return 1.0


def test_neutro_es_la_referencia():
    m = Motor(fuente(), redes=False)
    t = ancla(m)
    assert np.abs(m.paso(d(), g(), t, 1 / 30, C) - m.xs).max() < 1e-4


def test_recorte_no_produce_zoom():
    """El recorte tiembla y cambia de tamaño, pero la cara no se mueve: MIKA no debe moverse."""
    m = Motor(fuente(), redes=False)
    t = ancla(m)
    mx = 0
    for i in range(60):
        s = 300 * (1 + 0.1 * np.sin(i))
        c = np.array([320 + 15 * np.sin(i * 1.7), 240.0])
        q = m.paso(d(t=2 * (np.array([320, 240]) - c) / s, s=1.3 * 300 / s), g(c, s), t + i / 30, 1 / 30, C)
        mx = max(mx, np.abs(q - m.xs).max())
    assert mx < 2e-3, mx


def test_acercarse_esta_limitado():
    m = Motor(fuente(), redes=False)
    t = ancla(m)
    for i in range(60):
        q = m.paso(d(), g(s=900.0), t + i / 30, 1 / 30, C)
    assert 1.05 < np.ptp(q[:, 0]) / np.ptp(m.xs[:, 0]) < 1.2


def test_giro_correcto_y_limitado():
    f = fuente()
    m = Motor(f, redes=False)
    t = ancla(m)
    for i in range(40):
        m.paso(d((0, 12, 0)), g(), t + i / 30, 1 / 30, C)
    assert 10 < m.ang[1] < 12.1 and abs(m.ang[0]) < 0.5
    for i in range(40):
        m.paso(d((0, 80, 0)), g(), t + 2 + i / 30, 1 / 30, C)
    assert m.ang[1] < 34.1


def test_no_ancla_con_boca_abierta_ni_girado():
    m = Motor(fuente(), redes=False)
    for i in range(30):
        m.paso(d(), g(l=0.4), m.t_cal + i / 30, 1 / 30, C)
    assert m.a0 is None and "boca" in m.aviso
    for i in range(30):
        m.paso(d((0, 30, 0)), g(), m.t_cal + 1 + i / 30, 1 / 30, C)
    assert m.a0 is None


def test_sin_cara_vuelve_a_la_foto():
    m = Motor(fuente(), redes=False)
    t = ancla(m)
    for i in range(20):
        m.paso(d((0, 15, 0)), g(), t + i / 30, 1 / 30, C)
    P = [m.kd.copy()] + [m.paso(None, None, t + 1 + i / 30, 1 / 30, C).copy() for i in range(30)]
    assert np.abs(P[-1] - m.xs).max() < 1e-5 and max(np.abs(a - b).max() for a, b in zip(P, P[1:])) < 0.03


def test_detalle_en_reposo_devuelve_la_foto():
    im = cv2.GaussianBlur(R.integers(0, 255, (1920, 1080, 3), np.uint8), (0, 0), 2)
    c, s = (540.0, 820.0), 1500.0
    k = 512 / s
    n = cv2.GaussianBlur(
        cv2.warpAffine(im, np.array([[k, 0, 256 - k * c[0]], [0, k, 256 - k * c[1]]]), (512, 512), flags=cv2.INTER_AREA), (0, 0), 1
    )
    C1 = Compositor(im, c, s, n)
    assert np.abs(C1(n).astype(int) - im).max() <= 2


def test_canal_entrega_lo_ultimo():
    from mika.procesos import Canal

    c = Canal((4,), np.float32)
    [c.pon(np.full(4, i), n=i) for i in range(4)]
    x, m = c.lee()
    assert m["n"] == 3 and x[0] == 3 and c.perdidos == 3
    c.pon(np.ones(4), fijo=True, ref="a")
    c.pon(np.ones(4), n=9)
    assert c.lee()[1].get("ref") == "a" and c.lee()[1]["n"] == 9
    c.suelta()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("✓", k, flush=True)
