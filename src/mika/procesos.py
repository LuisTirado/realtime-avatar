"""Cuatro procesos en cadena para que ninguna etapa espere a otra:
 sentido (cámara, cara, movimiento) → deforma → pinta → servidor (1080×1920, detalle, salida).
Entre etapas hay memoria compartida y solo cuenta el cuadro más reciente."""

import functools
import multiprocessing as mp
import os
import signal
import time
import traceback
from multiprocessing import shared_memory as sm

import cv2
import numpy as np

from .rutas import BASE, PRUEBA, REF, RES, conf

R = 5


class Canal:
    """Un productor y un consumidor. `lee` devuelve lo último y descarta lo atrasado; los avisos marcados «fijo» no se pierden."""

    def __init__(self, forma, tipo):
        self.f, self.t = forma, np.dtype(tipo)
        self.n = int(np.prod(forma)) * self.t.itemsize
        self.m = sm.SharedMemory(create=True, size=self.n * R)
        self.nombre = self.m.name
        self.r, self.w = mp.get_context("spawn").Pipe(False)
        self.i = 0
        self.perdidos = 0
        self._v()
        self.duena = True

    def _v(self):
        self.a = np.ndarray((R, *self.f), self.t, buffer=self.m.buf)

    def __getstate__(self):
        return dict(f=self.f, t=self.t, n=self.n, nombre=self.nombre, r=self.r, w=self.w)

    def __setstate__(self, d):
        self.__dict__.update(d)
        self.m = sm.SharedMemory(name=self.nombre)
        self.i = 0
        self.perdidos = 0
        self.duena = False
        self._v()

    def pon(self, x, **meta):
        self.i = (self.i + 1) % R
        if x is not None:
            self.a[self.i] = x
        self.w.send((self.i if x is not None else None, meta))

    def lee(self, espera=0.1):
        if not self.r.poll(espera):
            return None
        u = None
        f = []
        while self.r.poll(0):
            q = self.r.recv()
            if q[1].get("fijo"):
                f.append(q)
                break
            if u:
                self.perdidos += 1
            u = q
        u = f[0] if f else u
        return (None if u[0] is None else self.a[u[0]].copy(), u[1])

    def suelta(self):
        self.a = None
        self.m.close()
        if self.duena:
            try:
                self.m.unlink()
            except FileNotFoundError:
                pass


def _hijo(f):
    @functools.wraps(f)
    def g(*a, **k):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        pp = os.getppid()
        est = a[0]
        try:
            f(*a, **k, vive=lambda: os.getppid() == pp)
        except Exception as e:
            traceback.print_exc()
            est.send({"error": f"{f.__name__}: {type(e).__name__}: {e}"})

    return g


def referencia(nombre, ext, ojos):
    """Prepara una referencia aprobada: recorte, apariencia y pose. Queda en caché por huella."""
    import hashlib

    from .seguimiento import MP203, parpados, rect

    ap = {r["archivo"]: r["sha256"] for r in BASE["referencias"]}
    p = REF / nombre
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if ap.get(nombre) != h:
        raise ValueError(f"{nombre} no es una referencia aprobada (configuraciones/mika.json)")
    im = cv2.imread(str(p))
    k = max(1080 / im.shape[1], 1920 / im.shape[0])
    if im.shape[:2] != (1920, 1080):
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        y, x = (im.shape[0] - 1920) // 2, (im.shape[1] - 1080) // 2
        im = im[y : y + 1920, x : x + 1080].copy()
    r = ojos(im)
    if r is None:
        raise ValueError(f"no se ve una cara en {nombre}")
    c, s = rect(r[0][MP203])
    M = lambda n: np.array([[n / s, 0, n / 2 - n / s * c[0]], [0, n / s, n / 2 - n / s * c[1]]], np.float32)
    a = cv2.warpAffine(im, M(512), (512, 512), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    b = cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA)[..., ::-1].copy()
    d = ext(b)
    o = RES / f"ref_{h[:12]}.npz"
    np.savez(o, foto=im, c=c, s=s, f=ext.apariencia(b), base=a, parp=np.array(parpados(r[0])), **{"d_" + q: v for q, v in d.items()})
    return o


def carga_ref(o):
    z = np.load(o)
    d = {k[2:]: z[k] for k in z.files if k.startswith("d_")}
    d["s"] = float(d["s"])
    return z, d


@_hijo
def sentido(est, ctl, sal, prev, vive):
    from .camara import Camara
    from .movimiento import Motor, extractor
    from .seguimiento import Ojos, Seguidor

    ext = extractor()
    fijo = Ojos(video=False)
    c = conf()
    cam = None
    seg = None
    mot = None
    visto = 0
    ult = time.time()
    tp = 0
    cap = 0
    vel = []
    est.send({"listo": "sentido"})
    while vive():
        while ctl.poll(0 if cam else 0.05):
            q = ctl.recv()
            if "fin" in q:
                cam and cam.cierra()
                seg and seg.o.cierra()
                fijo.cierra()
                return
            if "conf" in q:
                if q["conf"].get("espejo", c["espejo"]) != c["espejo"] and mot:
                    mot.calibra()
                c.update(q["conf"])
            if "ref" in q:
                try:
                    o = referencia(q["ref"], ext, fijo)
                    z, d = carga_ref(o)
                    mot = Motor(d, tuple(z["parp"]), redes=not PRUEBA)
                    sal.pon(mot.xs, fijo=True, ref=str(o))
                    est.send({"ref": q["ref"]})
                except Exception as e:
                    traceback.print_exc()
                    est.send({"error": str(e)})
            if "camara" in q:
                if cam:
                    cam.cierra()
                    cam = None
                if q["camara"] is not None:
                    seg and seg.o.cierra()
                    seg = Seguidor()
                    cam = Camara(q["camara"])
                    visto = 0
                    mot and mot.calibra()
                est.send({"camara": q["camara"] is not None})
            if "calibra" in q and mot:
                mot.calibra()
        if cam is None or mot is None:
            time.sleep(0.01)
            continue
        if not cam.on:
            est.send({"error": cam.error or "cámara cerrada", "camara": False})
            cam = None
            continue
        u = cam.lee(visto)
        if u is None:
            continue
        n, t, f = u
        f = f[:, ::-1].copy() if c["espejo"] else f
        cap += n - visto - 1 if visto else 0
        visto = n
        a = time.perf_counter()
        g = seg(f, t)
        b = time.perf_counter()
        d = ext(g["rec"]) if g else None
        fin_mov = time.perf_counter()
        kd = mot.paso(d, g, t, t - ult, c)
        ult = t
        h = time.perf_counter()
        anc = mot.a0 is not None
        sal.pon(kd, n=n, t=t, ms=dict(cara=(b - a) * 1e3, movimiento=(fin_mov - b) * 1e3, puntos=(h - fin_mov) * 1e3), bien=g is not None)
        vel.append(t)
        vel = [x for x in vel if x > t - 2]
        if t - tp > 0.1:
            tp = t
            v = cv2.resize(f, (320, round(320 * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA)
            k = 320 / f.shape[1]
            if g:
                x, y, s = g["c"][0] * k, g["c"][1] * k, g["s"] * k / 2
                cv2.rectangle(v, (int(x - s), int(y - s)), (int(x + s), int(y + s)), (120, 220, 140) if anc else (90, 200, 255), 2)
            z = np.zeros((240, 320, 3), np.uint8)
            q = v[:240] if v.shape[0] >= 240 else v
            z[(240 - q.shape[0]) // 2 :][: q.shape[0]] = q
            prev.pon(
                z,
                estado=seg.estado,
                aviso=mot.aviso if g else seg.estado,
                calibrado=anc,
                fps_camara=round(cam.fps, 1),
                fps_seguimiento=round(len(vel) / 2, 1),
                descartados=cap,
                rechazos=dict(seg.rechazos),
                origen=cam.o,
                ang=[round(float(x), 1) for x in getattr(mot, "ang", [0, 0, 0])],
            )


@_hijo
def deforma(est, ent, sal, vive):
    from .renderizador import Deformador, DeformadorPrueba

    m = DeformadorPrueba() if PRUEBA else Deformador()
    est.send({"listo": "deforma", "unidad": m.u})
    ok = False
    while vive():
        u = ent.lee()
        if u is None:
            continue
        kd, q = u
        if q.get("fin"):
            sal.pon(None, fijo=True, fin=True)
            return
        if q.get("ref"):
            z, _ = carga_ref(q["ref"])
            m.fuente(z["f"], kd)
            x = m(kd)
            m(kd)
            sal.pon(x[0], fijo=True, ref=q["ref"])
            ok = True
            continue
        if not ok:
            continue
        a = time.perf_counter()
        x = m(kd)
        q["ms"]["deformar"] = (time.perf_counter() - a) * 1e3
        q["perd_deforma"] = ent.perdidos
        sal.pon(x[0], **q)


@_hijo
def pinta(est, ent, sal, vive):
    from .renderizador import Decodificador, DecodificadorPrueba

    m = DecodificadorPrueba() if PRUEBA else Decodificador()
    est.send({"listo": "pinta", "unidad": m.u, "pruebas": m.pruebas})
    ok = False
    while vive():
        u = ent.lee()
        if u is None:
            continue
        x, q = u
        if q.get("fin"):
            sal.pon(None, fijo=True, fin=True)
            return
        if q.get("ref"):
            if PRUEBA:
                m.base = carga_ref(q["ref"])[0]["base"]
            sal.pon(m(x[None]), fijo=True, ref=q["ref"])
            ok = True
            continue
        if not ok:
            continue
        a = time.perf_counter()
        y = m(x[None])
        q["ms"]["decodificar"] = (time.perf_counter() - a) * 1e3
        q["perd_pinta"] = ent.perdidos
        sal.pon(y, **q)


class Cadena:
    def __init__(self):
        x = mp.get_context("spawn")
        self.k = Canal((21, 3), np.float32)
        self.f = Canal((256, 64, 64), np.float32)
        self.i = Canal((512, 512, 3), np.uint8)
        self.v = Canal((240, 320, 3), np.uint8)
        self.er, ew = x.Pipe(False)
        cr, self.ctl = x.Pipe(False)
        self.P = []
        self.ews = []
        for f, a in ((sentido, (cr, self.k, self.v)), (deforma, (self.k, self.f)), (pinta, (self.f, self.i))):
            r, w = x.Pipe(False)
            self.ews.append(r)
            p = x.Process(target=f, args=(w, *a), daemon=True, name=f.__name__)
            p.start()
            self.P.append(p)

    def manda(self, **k):
        self.ctl.send(k)

    def avisos(self):
        L = []
        for r in self.ews:
            try:
                while r.poll(0):
                    L.append(r.recv())
            except (EOFError, OSError):
                pass
        return L

    def pids(self):
        return [p.pid for p in self.P if p.pid]

    def cierra(self):
        try:
            self.manda(fin=1)
            self.P[0].join(4)
            self.k.pon(None, fijo=True, fin=True)
            self.P[1].join(3)
            self.P[2].join(3)
        except Exception:
            pass
        for p in self.P:
            if p.is_alive():
                p.terminate()
                p.join(1)
        for c in (self.k, self.f, self.i, self.v):
            c.suelta()
