"""Cámara con cola de un solo cuadro: siempre se entrega el más reciente; los atrasados se descartan y se cuentan."""

import os
import threading
import time

os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")
if __name__ == "__main__":
    os.environ.pop("OPENCV_AVFOUNDATION_SKIP_AUTH")
import cv2

AV = getattr(cv2, "CAP_AVFOUNDATION", 0)


def abre(i, w=1280, h=720):
    c = cv2.VideoCapture(i, AV) if hasattr(cv2, "CAP_AVFOUNDATION") and __import__("sys").platform == "darwin" else cv2.VideoCapture(i)
    c.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    c.set(cv2.CAP_PROP_FPS, 30)
    c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return c


class Camara:
    """origen: número de cámara, -1 = primera que dé imagen, o ruta de un vídeo (se reproduce en bucle a su velocidad real)."""

    def __init__(self, origen):
        self.o = origen
        self.cv = threading.Condition()
        self.u = None
        self.n = 0
        self.on = True
        self.error = None
        self.fps = 0.0
        self.th = threading.Thread(target=self._corre, daemon=True)
        self.th.start()

    def _busca(self):
        for i in range(4):
            c = abre(i)
            if c.isOpened():
                for _ in range(25):
                    ok, f = c.read()
                    if ok and f is not None and f.std() > 6 and f.mean() > 10:
                        self.o = i
                        return c
            c.release()
        return None

    def _corre(self):
        arch = isinstance(self.o, str)
        c = cv2.VideoCapture(self.o) if arch else self._busca() if self.o < 0 else abre(self.o)
        if c is None or not c.isOpened():
            self.error = (
                "No pude abrir la cámara. Revisa Ajustes del Sistema → Privacidad y seguridad → Cámara → Terminal."
                if not arch
                else f"No pude abrir {self.o}"
            )
            self.on = False
            return
        T = 1 / (c.get(cv2.CAP_PROP_FPS) or 30) if arch else 0
        sig = time.time()
        m, t0, fallos = 0, time.time(), 0
        while self.on:
            ok, f = c.read()
            if not ok:
                if arch:
                    c.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                fallos += 1
                time.sleep(0.02)
                if fallos > 100:
                    self.error = "La cámara dejó de enviar imagen."
                    break
                continue
            fallos = 0
            if arch:
                sig = max(sig + T, time.time() - 0.5)
                time.sleep(max(0, sig - time.time()))
            t = time.time()
            m += 1
            if t - t0 > 2:
                self.fps = m / (t - t0)
                m, t0 = 0, t
            if f.shape[1] > 960:
                f = cv2.resize(f, (960, round(960 * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA)
            with self.cv:
                self.n += 1
                self.u = (self.n, t, f)
                self.cv.notify_all()
        c.release()
        self.on = False

    def lee(self, visto, espera=0.1):
        with self.cv:
            self.cv.wait_for(lambda: self.u is not None and self.u[0] > visto or not self.on, espera)
            return self.u if self.u and self.u[0] > visto else None

    def cierra(self):
        self.on = False
        self.th.join(2)


if __name__ == "__main__":
    # macOS solo muestra el permiso de cámara si se pide desde el hilo principal: se hace una vez, aquí
    import sys

    ok = False
    for i in range(3):
        c = abre(i)
        t = time.time()
        while c.isOpened() and time.time() - t < 3 and not ok:
            r, f = c.read()
            ok = bool(r and f is not None and f.std() > 6)
        c.release()
        if ok:
            print(f"✓ Cámara {i + 1} lista")
            break
    if not ok:
        print(
            "✗ La cámara no da imagen. Ajustes del Sistema → Privacidad y seguridad → Cámara → activa Terminal, cierra Terminal y repite."
        )
    sys.exit(not ok)
