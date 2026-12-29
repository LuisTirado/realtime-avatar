"""Webcam → recorte estable de tu cara. Corrige el fallo anterior: nada se fija con el primer cuadro.
1. Un cuadro negro, plano o sin cara se descarta; no puede anclar nada.
2. El recorte sigue a la cara en cada cuadro y se guarda su transformación exacta; el movimiento se devuelve a las coordenadas del recorte de anclaje, así que ni zoom ni temblor del recorte llegan a MIKA.
3. El anclaje es la mediana de varios cuadros buenos y se puede repetir cuando quieras."""

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from .rutas import tarea

MP203 = np.array(
    json.loads(Path(__file__).with_name("mp203_index.json").read_text())["idx"]
)  # equivalencia de puntos de Ampixa talkinghead (Apache-2.0)


def rect(p, escala=2.3, vy=-0.125, giro=False):
    """Centro y lado del recorte cuadrado con el mismo criterio que LivePortrait (203 puntos)."""
    o = (p[[0, 6, 12, 18]].mean(0) + p[[24, 30, 36, 42]].mean(0)) / 2
    b = (p[48] + p[66]) / 2
    u = b - o
    n = np.linalg.norm(u)
    u = u / n if n > 1e-3 else np.array([0.0, 1.0])
    x = np.array([u[1], -u[0]])
    M = np.stack([x, u])
    c0 = p.mean(0)
    r = (p - c0) @ M.T
    a, z = r.min(0), r.max(0)
    m = (a + z) / 2
    s = float((z - a).max()) * escala
    return c0 + x * m[0] + u * (m[1] + vy * s), s


class Euro:
    """Filtro One Euro: quita temblor en reposo sin retrasar el movimiento rápido."""

    def __init__(self, corte, beta, k=1.0):
        self.c, self.b, self.k = corte, beta, k
        self.x = None

    def reinicia(self):
        self.x = None

    def __call__(self, x, t):
        x = np.asarray(x, np.float32)
        if self.x is None or t - self.t > 0.5:
            self.x, self.d, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(1e-3, t - self.t)
        self.t = t
        a = lambda f: 1 / (1 + 1 / (2 * math.pi * f * dt))
        self.d += a(1.0) * ((x - self.x) / dt - self.d)
        self.x = self.x + a((self.c + self.b * np.abs(self.d)) * self.k) * (x - self.x)
        return self.x


class Ojos:
    """MediaPipe Face Landmarker en CPU: 478 puntos y expresiones. No usa la GPU que necesita el renderizador."""

    def __init__(self, video=True):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision as v

        self.mp = mp
        self.video = video
        self.t = 0
        self.l = v.FaceLandmarker.create_from_options(
            v.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(tarea())),
                running_mode=v.RunningMode.VIDEO if video else v.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=True,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )

    def __call__(self, bgr, t=None):
        im = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(bgr[..., ::-1]))
        if self.video:
            self.t = max(self.t + 1, int((t or time.time()) * 1000))
            r = self.l.detect_for_video(im, self.t)
        else:
            r = self.l.detect(im)
        if not r.face_landmarks:
            return None
        h, w = bgr.shape[:2]
        return np.array([[p.x * w, p.y * h] for p in r.face_landmarks[0]], np.float32), {
            b.category_name: b.score for b in r.face_blendshapes[0]
        } if r.face_blendshapes else {}

    def cierra(self):
        self.l.close()


def razon(p, a, b, c, d):
    return float(np.linalg.norm(p[a] - p[b]) / (np.linalg.norm(p[c] - p[d]) + 1e-6))


def parpados(p):
    return razon(p, 159, 145, 33, 133), razon(p, 386, 374, 362, 263)


def labios(p):
    return razon(p, 13, 14, 61, 291)


def motivo(bgr):
    m = cv2.resize(bgr, (64, 48), interpolation=cv2.INTER_AREA)
    return "sin imagen" if m.mean() < 6 or m.std() < 3 else None


class Seguidor:
    def __init__(self, ojos=None):
        self.o = ojos or Ojos()
        self.ult = None
        self.falla = 0
        self.fc, self.fs = Euro(3.0, 0.02), Euro(1.5, 0.004)
        self.rechazos = {}

    def _no(self, m):
        self.rechazos[m] = self.rechazos.get(m, 0) + 1
        self.falla += 1
        self.estado = m
        return None

    def __call__(self, bgr, t):
        m = motivo(bgr)
        if m:
            return self._no(m)
        r = self.o(bgr, t)
        if r is None:
            return self._no("no veo tu cara")
        p, b = r
        h, w = bgr.shape[:2]
        q = p[MP203]
        c, s = rect(q)
        an = float(np.ptp(q[:, 0]))
        if not np.isfinite(p).all() or an < 0.07 * w or s > 4 * max(w, h):
            return self._no("cara demasiado lejos")
        if ((q < -0.1 * w) | (q > [1.1 * w, 1.1 * h])).any(1).mean() > 0.2:
            return self._no("cara fuera de cuadro")
        if self.ult and self.falla < 5 and not 0.6 < s / self.ult[1] < 1.65 and t - self.ult[2] < 0.2:
            return self._no("salto del seguimiento")
        if self.falla > 8:
            self.fc.reinicia()
            self.fs.reinicia()
        self.falla = 0
        self.estado = "bien"
        self.ult = (c, s, t)
        c, s = self.fc(c, t), float(self.fs([s], t)[0])
        k = 256 / s
        M = np.array([[k, 0, 128 - k * c[0]], [0, k, 128 - k * c[1]]], np.float32)
        return dict(
            rec=cv2.warpAffine(bgr, M, (256, 256), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[
                ..., ::-1
            ].copy(),
            c=c,
            s=s,
            p=p,
            exp=b,
            parp=parpados(p),
            lab=labios(p),
        )
