"""Del recorte de 512 px al cuadro de 1080×1920 sin perder la piel de la fotografía.
El motor dibuja la referencia en reposo (N). Todo lo que la fotografía tiene y N no —poros, pecas, pestañas, pelo— se guarda una vez como detalle.
En cada cuadro se mide con flujo óptico cómo se movió N y el detalle se mueve igual. Donde la piel cambió de verdad (boca abierta, párpado cerrado) no se añade.
En reposo el resultado es la fotografía original."""

import cv2
import numpy as np

W, H, F = 1080, 1920, 256
gris = lambda x: cv2.cvtColor(cv2.resize(x, (F, F), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


class Compositor:
    def __init__(self, foto, c, s, neutro, detalle=1.0):
        """foto BGR 1080×1920, (c, s) centro y lado del recorte en la foto, neutro: 512 px BGR."""
        k = s / 512
        self.x0, self.y0 = c[0] - s / 2, c[1] - s / 2
        x, y = max(0, int(np.ceil(self.x0))), max(0, int(np.ceil(self.y0)))
        X, Y = min(W, int(self.x0 + s)), min(H, int(self.y0 + s))
        self.r = (x, y, X, Y)
        w, h = X - x, Y - y
        self.wh = (w, h)
        self.foto = foto.copy()
        f = foto[y:Y, x:X]
        self.M = np.array([[k, 0, self.x0 - x + (k - 1) / 2], [0, k, self.y0 - y + (k - 1) / 2]], np.float32)
        G = np.stack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), -1)
        self.G = G
        e = F / s
        self.MF = np.array([[1 / e, 0, self.x0 - x + (1 / e - 1) / 2], [0, 1 / e, self.y0 - y + (1 / e - 1) / 2]], np.float32)
        self.kf = 1 / e
        q = (G + [x - self.x0, y - self.y0]) / s
        m = np.minimum(np.minimum(q[..., 0], 1 - q[..., 0]) if w < W else 1.0, np.minimum(q[..., 1], 1 - q[..., 1]))
        bx = np.minimum(q[..., 0], 1 - q[..., 0])
        by = np.minimum(q[..., 1], 1 - q[..., 1])
        m = np.minimum(
            np.where(self.x0 > 1, bx, 1.0) if self.x0 > 1 or self.x0 + s < W - 1 else np.ones((h, w)),
            np.minimum(np.where(q[..., 1] < 0.5, by if self.y0 > 1 else 1.0, by if self.y0 + s < H - 1 else 1.0), 1.0),
        )
        m = np.clip(m / 0.07, 0, 1)
        m = m * m * (3 - 2 * m)
        self.a = None if m.min() > 0.999 else cv2.merge([(m * 255).astype(np.uint8)] * 3)
        self.f = f
        self.d = detalle
        self.n = gris(neutro)
        b = self._sube(neutro).astype(np.int16)
        self.hf = f.astype(np.int16) - b
        self.o = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.o.setUseSpatialPropagation(True)
        self.g0 = np.stack(np.meshgrid(np.arange(F, dtype=np.float32), np.arange(F, dtype=np.float32)), -1)
        self.fl = None
        self.w = None
        self.conf = 1.0

    def _sube(self, x):
        return cv2.warpAffine(x, self.M, self.wh, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def __call__(self, x):
        b = self._sube(x)
        if self.d > 0:
            g = gris(x)
            fl = self.o.calc(g, self.n, None if self.fl is None else self.fl.copy())
            fl = cv2.GaussianBlur(fl, (0, 0), 1.2)
            self.fl = fl
            r = cv2.absdiff(g, cv2.remap(self.n, self.g0 + fl, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            r = cv2.GaussianBlur(cv2.dilate(r, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 2.2)
            w = np.clip(1.25 - r / 13.0, 0, 1) * self.d
            self.w = w if self.w is None else np.minimum(w, self.w * 0.6 + w * 0.4)
            self.conf = float(self.w.mean())
            u = cv2.warpAffine(fl * self.kf, self.MF, self.wh, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            h = cv2.remap(self.hf, cv2.add(self.G, u), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            p = cv2.warpAffine(
                np.minimum(self.w, 1).astype(np.float32), self.MF, self.wh, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            b = cv2.add(b, cv2.multiply(h, cv2.merge([(p * 256).astype(np.int16)] * 3), scale=1 / 256), dtype=cv2.CV_8U)
        s = self.foto.copy()
        x0, y0, X, Y = self.r
        if self.a is not None:
            b = cv2.add(cv2.multiply(b, self.a, scale=1 / 255), cv2.multiply(self.f, 255 - self.a, scale=1 / 255))
        s[y0:Y, x0:X] = b
        return s


def rotulo(f, t):
    """Identificación visible de avatar virtual, abajo a la izquierda."""
    if not t:
        return f
    global _R
    if "_R" not in globals() or _R[0] != t:
        from PIL import Image, ImageDraw, ImageFont

        try:
            ft = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
        except OSError:
            ft = ImageFont.load_default(26)
        l, a, r, b = ImageDraw.Draw(Image.new("L", (9, 9))).textbbox((0, 0), t, font=ft)
        i = Image.new("L", (int(r - l) + 28, int(b - a) + 20), 0)
        ImageDraw.Draw(i).text((14 - l, 10 - a), t, fill=255, font=ft)
        _R = (t, np.array(i))
    m = _R[1]
    h, w = m.shape
    z = f[H - 60 - h : H - 60, 36 : 36 + w]
    q = cv2.convertScaleAbs(z, alpha=0.55)
    z[:] = cv2.add(q, cv2.merge([cv2.convertScaleAbs(m, alpha=0.9)] * 3))
    return f
