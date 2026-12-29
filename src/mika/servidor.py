"""Aplicación: panel en http://127.0.0.1:9940, salida para OBS en /obs. Solo escucha en este Mac."""

import asyncio
import collections
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse

from .detalle import Compositor, rotulo
from .procesos import Cadena, carga_ref
from .rutas import BASE, PRUEBA, RES, conf, guarda
from .sistema import estado

PUERTO = int(os.environ.get("MIKA_PUERTO", 9940))
UI = Path(__file__).parent / "ui"
CHROME = os.environ.get("MIKA_CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
pc = lambda L, p: round(float(np.percentile(L, p)), 1) if len(L) else None
FF = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


class Motor:
    def __init__(self):
        cv2.setNumThreads(4)
        self.c = conf()
        self.cad = Cadena()
        self.on = True
        self.cv = threading.Condition()
        self.sal = None
        self.ver = 0
        self.pj = b""
        self.pv = 0
        self.prev = {}
        self.listos = {}
        self.error = None
        self.comp = None
        self.camara = False
        self.ref = BASE["referencias"][0]["archivo"]
        self.cua = collections.deque(maxlen=200000)
        self.cli = collections.deque(maxlen=20000)
        self.pres = collections.deque(maxlen=200000)
        self.gr = None
        self.perd = 0
        self.sis = {}
        self.serie = []
        self.lock = threading.Lock()
        self.cad.manda(conf=self.c)
        self.cad.manda(ref=self.ref)
        [threading.Thread(target=f, daemon=True).start() for f in (self._recibe, self._previa, self._vigila)]

    def _recibe(self):
        i = self.cad.i
        while self.on:
            u = i.lee()
            if u is None:
                continue
            y, q = u
            if q.get("ref"):
                z, _ = carga_ref(q["ref"])
                self.comp = Compositor(z["foto"], z["c"], float(z["s"]), y, self.c["detalle"])
                f = rotulo(z["foto"].copy(), BASE["rotulo"] if self.c["rotulo"] else "")
                self._pub(f, 0, 0.0)
                continue
            if self.comp is None:
                continue
            a = time.perf_counter()
            f = rotulo(self.comp(y), BASE["rotulo"] if self.c["rotulo"] else "")
            b = time.perf_counter()
            self._pub(f, q["n"], q["t"])
            e = time.perf_counter()
            g = self.gr
            if g:
                g["q"].append((time.time(), f))
            q["ms"].update(componer=(b - a) * 1e3, codificar=(e - b) * 1e3)
            t = time.time()
            self.cua.append((t, t - q["t"], q["n"], q["ms"], self.comp.conf, q["bien"]))
            self.perd = q.get("perd_deforma", 0) + q.get("perd_pinta", 0) + i.perdidos

    def _pub(self, f, n, t):
        j = cv2.imencode(".jpg", f, [1, 90])[1].tobytes()
        with self.cv:
            self.sal = struct.pack("<dII", t * 1000, n, 0) + j
            self.ver += 1
            self.cv.notify_all()

    def _previa(self):
        while self.on:
            u = self.cad.v.lee(0.3)
            if u:
                self.prev = u[1]
                self.pj = cv2.imencode(".jpg", u[0], [1, 75])[1].tobytes()
                self.pv += 1

    def _vigila(self):
        k = 0
        while self.on:
            for a in self.cad.avisos():
                if "listo" in a:
                    self.listos[a["listo"]] = a.get("unidad", True)
                if "error" in a:
                    self.error = a["error"]
                    print("✗", a["error"], flush=True)
                if "camara" in a:
                    self.camara = a["camara"]
                if "ref" in a:
                    self.ref = a["ref"]
                    self.error = None
            for p in self.cad.P:
                if not p.is_alive() and self.on:
                    self.error = f"se cerró el proceso «{p.name}»; el detalle está en la ventana de Terminal"
            k += 1
            if k % 25 == 0:
                self.sis = estado([os.getpid(), *self.cad.pids()])
                self.camara and self.serie.append(dict(t=round(time.time(), 1), **self.sis, **self.resumen(5)))
            time.sleep(0.2)

    def resumen(self, seg=5, desde=None, hasta=None):
        h = hasta or time.time()
        d = desde or h - seg
        C = [x for x in list(self.cua) if d <= x[0] <= h]
        P = [x for x in list(self.pres) if d <= x[0] <= h]
        L = [x[1] * 1e3 for x in C]
        T = [x[1] for x in P]
        D = max(0.1, h - d)
        ks = ("cara", "movimiento", "puntos", "deformar", "decodificar", "componer", "codificar")
        return dict(
            fps_unicos=round(len({x[2] for x in C}) / D, 2),
            fps_presentados=round(len(P) / D, 2) if P else None,
            latencia_generado_ms={p: pc(L, p) for p in (50, 95, 99)},
            latencia_presentado_ms={p: pc(T, p) for p in (50, 95, 99)},
            etapas_ms={k: dict(p50=pc([x[3][k] for x in C if k in x[3]], 50), p95=pc([x[3][k] for x in C if k in x[3]], 95)) for k in ks},
            detalle=round(float(np.mean([x[4] for x in C])), 2) if C else None,
            sin_cara_pct=round(100 * float(np.mean([not x[5] for x in C])), 1) if C else None,
        )

    def estado(self):
        return dict(
            listos=self.listos,
            error=self.error,
            camara=self.camara,
            previa=self.prev,
            referencia=self.ref,
            referencias=[r["archivo"] for r in BASE["referencias"]],
            conf=self.c,
            medidas=self.resumen(3),
            perdidos=self.perd,
            sistema=self.sis,
            grabando=bool(self.gr),
            rotulo=BASE["rotulo"],
            prueba=PRUEBA,
            ultima=getattr(self, "ultima", None),
        )

    def orden(self, q):
        a = q.get("a")
        if a == "camara":
            self.error = None
            self.cad.manda(camara=q.get("origen", self.c["camara"]) if q.get("on") else None)
            q.get("origen") is not None and isinstance(q["origen"], int) and self.ajusta(camara=q["origen"])
        elif a == "calibra":
            self.cad.manda(calibra=1)
        elif a == "ref" and q["archivo"] in [r["archivo"] for r in BASE["referencias"]]:
            self.cad.manda(ref=q["archivo"])
        elif a == "conf":
            self.ajusta(**q["v"])
        elif a == "graba":
            threading.Thread(target=self.graba, args=(float(q.get("seg", 30)),), daemon=True).start()

    def ajusta(self, **v):
        v = {k: x for k, x in v.items() if k in self.c}
        self.c.update(v)
        guarda(**v)
        self.cad.manda(conf=v)
        self.comp and setattr(self.comp, "d", float(self.c["detalle"]))

    def graba(self, seg, nombre=None):
        """MP4 a 30 cuadros/s constantes. Si falta un cuadro se repite el anterior; el JSON dice cuántos son únicos."""
        if self.gr:
            return None
        o = RES / f"{nombre or 'MIKA_' + time.strftime('%Y%m%d-%H%M%S')}.mp4"
        p = subprocess.Popen(
            [
                FF,
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                "1080x1920",
                "-r",
                "30",
                "-i",
                "-",
                *(
                    ["-c:v", "h264_videotoolbox", "-b:v", "14M"]
                    if sys.platform == "darwin"
                    else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20"]
                ),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-metadata",
                "comment=Avatar virtual generado por IA (MIKA)",
                str(o),
            ],
            stdin=subprocess.PIPE,
        )
        g = {"q": collections.deque(maxlen=12)}
        self.gr = g
        t0 = time.time()
        n = u = 0
        f = None
        while time.time() - t0 < seg and self.on:
            while g["q"]:
                f = g["q"].popleft()[1]
                u += 1
            if f is not None and n < (time.time() - t0) * 30:
                p.stdin.write(f.tobytes())
                n += 1
            else:
                time.sleep(0.003)
        self.gr = None
        p.stdin.close()
        p.wait()
        r = dict(archivo=o.name, segundos=round(n / 30, 2), cuadros=n, cuadros_unicos=u, fps_unicos=round(u / seg, 2))
        o.with_suffix(".json").write_text(json.dumps(r, indent=1))
        self.ultima = r
        return r

    def cierra(self):
        if self.on:
            self.on = False
            time.sleep(0.3)
            self.cad.cierra()


S: Motor = None  # type: ignore[assignment]  # set at start-up
app = FastAPI(docs_url=None, redoc_url=None)


@app.middleware("http")
async def propio(r: Request, sig):
    if r.headers.get("host", "").split(":")[0] not in ("127.0.0.1", "localhost") or (
        r.headers.get("origin") and r.headers["origin"].split("//")[-1].split(":")[0] not in ("127.0.0.1", "localhost")
    ):
        return JSONResponse({"error": "solo local"}, 403)
    x = await sig(r)
    x.headers["Cache-Control"] = "no-store"
    return x


@app.get("/")
def panel():
    return FileResponse(UI / "panel.html")


@app.get("/obs")
def obs():
    return FileResponse(UI / "obs.html")


@app.get("/salida.js")
def js():
    return FileResponse(UI / "salida.js", media_type="text/javascript")


@app.get("/api/estado")
def est():
    return S.estado()


@app.post("/api/orden")
async def orden(r: Request):
    S.orden(await r.json())
    return {}


@app.post("/api/cliente")
async def cliente(r: Request):
    q = await r.json()
    S.cli.append({"t": time.time(), **{k: v for k, v in q.items() if k != "c"}})
    S.pres.extend((a / 1000, b) for a, b in q.get("c", []))
    return {}


def _ok(w):
    o = w.headers.get("origin", "")
    return o.split("//")[-1].split(":")[0] in ("127.0.0.1", "localhost", "")


@app.websocket("/ws/salida")
async def ws(w: WebSocket):
    if not _ok(w):
        await w.close()
        return
    await w.accept()
    v = 0

    def lee(v):
        with S.cv:
            S.cv.wait_for(lambda: S.ver != v or not S.on, 1)
            return S.ver, S.sal

    try:
        while S.on:
            n, b = await asyncio.to_thread(lee, v)
            if n != v and b:
                v = n
                await w.send_bytes(b)
                await w.receive_text()  # el cliente confirma: nunca se acumulan cuadros viejos
    except Exception:
        pass


@app.websocket("/ws/previa")
async def wp(w: WebSocket):
    if not _ok(w):
        await w.close()
        return
    await w.accept()
    v = 0
    try:
        while S.on:
            if S.pv != v:
                v = S.pv
                await w.send_bytes(S.pj)
            await asyncio.sleep(0.06)
    except Exception:
        pass


def abre(ruta="/", aparte=False):
    u = f"http://127.0.0.1:{PUERTO}{ruta}"
    if aparte and Path(CHROME).exists():
        return subprocess.Popen(
            [
                CHROME,
                f"--user-data-dir={RES / '.navegador'}",
                f"--app={u}",
                "--window-size=560,1000",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows",
                "--disable-sync",
                "--disable-component-update",
                "--disable-background-networking",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    subprocess.run(["open", u]) if sys.platform == "darwin" else None


def sirve():
    """Arranca el servidor en un hilo y espera a que esté listo."""
    global S
    import uvicorn

    S = Motor()
    s = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=PUERTO, log_level="warning", ws_max_size=2**24, timeout_graceful_shutdown=2)
    )
    s.install_signal_handlers = lambda: None
    threading.Thread(target=s.run, daemon=True).start()
    while not s.started:
        time.sleep(0.05)
    return S, s


def main():
    m, s = sirve()
    abre()
    print(
        f"MIKA lista en http://127.0.0.1:{PUERTO}\nOBS: fuente «Navegador» → http://127.0.0.1:{PUERTO}/obs (1080 × 1920)\nCtrl+C para cerrar.",
        flush=True,
    )
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        m.cierra()
        s.should_exit = True
        time.sleep(0.5)
        print("Cámara y motor cerrados.")


if __name__ == "__main__":
    main()
