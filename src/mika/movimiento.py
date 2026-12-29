"""De tu cara a los 21 puntos implícitos de MIKA. Trabaja siempre sobre diferencias respecto a tu pose neutra, con límites."""

import os
import sys
import time

import numpy as np

from .rutas import FLP, PRUEBA, pesos_flp
from .seguimiento import Euro

OJOS, LABIOS = [11, 13, 15, 16, 18], [6, 12, 14, 17, 19, 20]


def rot(p, y, r):
    a, b, c = np.radians([p, y, r])
    X = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return (Z @ Y @ X).T


class MLP:
    """Redes pequeñas de LivePortrait (cosido y párpados): microsegundos en CPU."""

    def __init__(self, f):
        z = np.load(f)
        n = sorted({int(k.split(".")[1]) for k in z.files if k.endswith(".weight")})
        self.L = [(z[f"layers.{i}.weight"].astype(np.float32), z[f"layers.{i}.bias"].astype(np.float32)) for i in n]

    def __call__(self, x):
        for i, (w, b) in enumerate(self.L):
            x = x @ w.T + b
            x = np.maximum(x, 0) if i < len(self.L) - 1 else x
        return x


class Extractor:
    """Motion Extractor y Appearance Extractor de tu FasterLivePortrait-MLX, usados en modo lectura."""

    def __init__(self):
        sys.dont_write_bytecode = True
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        sys.path.insert(0, str(FLP))
        q = pesos_flp()
        from src.models.mlx_motion_extractor_model import MlxMotionExtractorModel as M

        self.m = M(model_path=str(q / "motion_extractor.npz"), dtype="bf16")
        self.q = q

    def __call__(self, rgb):
        p, y, r, t, e, s, k = self.m.predict(rgb)
        f = lambda v: float(np.ravel(v)[0])
        return dict(
            ang=np.array([f(p), f(y), f(r)], np.float32),
            t=np.ravel(t)[:2].astype(np.float32),
            e=e.reshape(21, 3).astype(np.float32),
            s=f(s),
            k=k.reshape(21, 3).astype(np.float32),
        )

    def apariencia(self, rgb):
        from src.models.mlx_appearance_feature_extractor_model import MlxAppearanceFeatureExtractorModel as A

        return A(model_path=str(self.q / "appearance_feature_extractor.npz"), dtype="bf16").predict(rgb).astype(np.float32)


class ExtractorPrueba:
    """Solo para pruebas sin modelos: deduce una pose simple del propio recorte."""

    def __init__(self):
        self.i = 0
        r = np.random.default_rng(3)
        self.k = r.uniform(-0.25, 0.25, (21, 3)).astype(np.float32)

    def __call__(self, rgb):
        self.i += 1
        g = rgb[::4, ::4].mean(2)
        x = np.arange(64) - 31.5
        w = g + 1
        time.sleep(0.005)
        return dict(
            ang=np.array([(w.mean(1) @ x) / w.mean() / 60, (w.mean(0) @ x) / w.mean() / 60, 0], np.float32),
            t=np.zeros(2, np.float32),
            e=np.zeros((21, 3), np.float32),
            s=1.3,
            k=self.k,
        )

    def apariencia(self, rgb):
        return np.zeros((1, 32, 16, 64, 64), np.float32)


def extractor():
    return ExtractorPrueba() if PRUEBA else Extractor()


def suave(x, m):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x * (m * np.tanh(n / m) / (n + 1e-9))


class Motor:
    """Reproduce en la fuente la diferencia entre tu cuadro actual y tu pose neutra."""

    N = 12
    LIM = np.array([24.0, 34.0, 28.0])

    def __init__(self, fuente, parp_s=(0.3, 0.3), redes=True):
        self.f = fuente
        self.Rs = rot(*fuente["ang"])
        self.xs = self.puntos(self.Rs, fuente["e"], fuente["s"], fuente["t"])
        self.cose = self.cierre = None
        if redes:
            q = pesos_flp()
            self.cose = MLP(q / "stitching.npz")
            self.cierre = MLP(q / "stitching_eye.npz")(np.r_[self.xs.ravel(), parp_s, 0.0].astype(np.float32))[:63].reshape(21, 3)
        self.fa, self.fe, self.fp, self.fz = Euro(1.6, 0.06), Euro(2.2, 14.0), Euro(1.5, 6.0), Euro(1.2, 3.0)
        self.calibra()

    def puntos(self, R, e, s, t):
        x = s * (self.f["k"] @ R + e)
        x[:, :2] += t
        return x.astype(np.float32)

    def calibra(self):
        self.a0 = None
        self.B = []
        self.t_cal = time.time()
        self.aviso = "Mira a la cámara, cara relajada y boca cerrada"
        self.pres = 0.0
        self.kd = self.xs.copy()

    def _ancla(self, d, g, t):
        lento = t - self.t_cal > 5
        o = min(g["parp"])
        if abs(d["ang"][0]) > 22 or abs(d["ang"][1]) > 18:
            self.aviso = "Gira la cara hacia la cámara"
            return
        if g["lab"] > (0.12 if lento else 0.05):
            self.aviso = "Cierra la boca un momento"
            return
        if o < 0.14:
            self.aviso = "Abre los ojos con naturalidad"
            return
        self.B.append((d, g))
        self.aviso = "Quédate así un segundo"
        if len(self.B) < self.N:
            return
        med = lambda f: np.median([f(*x) for x in self.B], 0)
        c, s = med(lambda d, g: g["c"]), float(med(lambda d, g: g["s"]))
        e = np.median([x[0]["e"] for x in self.B], 0)
        if np.ptp([x[1]["s"] for x in self.B]) > 0.12 * s or np.linalg.norm(np.ptp([x[1]["c"] for x in self.B], 0)) > 0.15 * s:
            self.B = self.B[4:]
            self.aviso = "No te muevas, casi está"
            return
        self.a0 = dict(
            R=rot(*med(lambda d, g: d["ang"])),
            e=e,
            z=float(med(lambda d, g: d["s"])) * s,
            c=c,
            s=s,
            o=np.median([x[1]["parp"] for x in self.B], 0),
            b=float(med(lambda d, g: (g["exp"].get("eyeBlinkLeft", 0) + g["exp"].get("eyeBlinkRight", 0)) / 2)),
        )
        self.a0["t"] = self._pos(self.B[-1][0], self.B[-1][1])
        self.a0["t"] = med(lambda d, g: self._pos(d, g))
        self.B = []
        self.aviso = ""
        [f.reinicia() for f in (self.fa, self.fe, self.fp, self.fz)]

    def _pos(self, d, g):
        return (
            d["t"] * g["s"] / self.a0["s"] + 2 * (g["c"] - self.a0["c"]) / self.a0["s"]
        )  # posición en el recorte de anclaje: independiente de cómo se mueva el recorte

    def paso(self, d, g, t, dt, c):
        """d: extractor (None si no hay cara), g: seguidor. Devuelve los puntos de MIKA para este cuadro."""
        if d is not None and self.a0 is None:
            self._ancla(d, g, t)
        if d is None or self.a0 is None:
            self.pres = max(0.0, self.pres - dt / 0.5) if d is None else 0.0
            u = self.pres
            u = u * u * (3 - 2 * u)
            return self.xs + (self.kd - self.xs) * u  # sin cara: vuelve despacio a la fotografía
        a = self.a0
        self.pres = min(1.0, self.pres + dt / 0.25)
        k = 1 / max(0.3, c["suavizado"])
        for f in (self.fa, self.fe, self.fp, self.fz):
            f.k = k
        R = rot(*d["ang"]).astype(np.float64) @ a["R"].T
        ang = np.array(
            [
                np.degrees(np.arctan2(R[1, 2], R[2, 2])),
                np.degrees(np.arcsin(np.clip(-R[0, 2], -1, 1))),
                np.degrees(np.arctan2(R[0, 1], R[0, 0])),
            ]
        )
        ang = self.fa(ang * c["cabeza"], t)
        ang = self.LIM * np.tanh(ang / self.LIM)
        e = self.fe(d["e"] - a["e"], t) * c["expresion"]
        e = suave(e, 0.16)
        b = (g["exp"].get("eyeBlinkLeft", 0) + g["exp"].get("eyeBlinkRight", 0)) / 2
        q = np.mean(np.array(g["parp"]) / np.maximum(a["o"], 0.1))
        w = float(np.clip(max((b - a["b"] - 0.2) / 0.35, (0.52 - q) / 0.3), 0, 1))
        w = w * w * (3 - 2 * w) * c["parpado"] if self.cierre is not None else 0.0
        e[OJOS] *= 1 - w
        p = self.fp(self._pos(d, g) - a["t"], t) * c["desplazamiento"]
        p = 0.22 * np.tanh(p / 0.22)
        z = float(self.fz([np.log(d["s"] * g["s"] / a["z"])], t)[0]) * c["acercamiento"]
        z = np.exp(0.16 * np.tanh(z / 0.16))
        x = self.puntos(self._gira(ang), self.f["e"] + e, self.f["s"] * z, self.f["t"] + p)
        if w:
            x += self.cierre * w
        if self.cose is not None:
            v = self.cose(np.r_[self.xs.ravel(), x.ravel()])
            x = x + v[:63].reshape(21, 3)
            x[:, :2] += v[63:65]
        self.w = w
        self.ang = ang
        v = min(1.0, self.pres)
        self.kd = (self.xs + (x - self.xs) * v).astype(np.float32)
        return self.kd

    def _gira(self, a):
        return rot(*a) @ self.Rs
