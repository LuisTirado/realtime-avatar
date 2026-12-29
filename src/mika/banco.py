"""Evaluación: la misma secuencia de movimientos para todos los motores, medidas reales e informe.
python -m mika.banco secuencia | unidades | comparativa | vivo SEGUNDOS | informe"""

import csv
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

import cv2
import numpy as np

from .rutas import APP, BASE, COM, CONF, PRUEBA, RES, conf
from .servidor import FF, pc

SEC = RES / "secuencia.mp4"
PASOS = [
    ("Mira a la cámara, relajado y con la boca cerrada", 5),
    ("Sonríe", 4),
    ("Parpadea varias veces", 4),
    ("Habla normal: cuenta hasta diez", 6),
    ("Abre bien la boca y ciérrala", 4),
    ("Gira la cabeza a un lado y al otro", 6),
    ("Levanta las cejas", 4),
    ("Acércate y aléjate de la cámara", 6),
    ("Cara de sorpresa", 4),
    ("Mueve la cabeza rápido", 4),
]


def texto(im, t, y, tam=34, c=(255, 255, 255)):
    from PIL import Image, ImageDraw, ImageFont

    try:
        f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", tam)
    except OSError:
        f = ImageFont.load_default(tam)
    i = Image.fromarray(im)
    d = ImageDraw.Draw(i)
    w = d.textlength(t, font=f)
    d.text(((im.shape[1] - w) / 2, y), t, fill=c, font=f)
    im[:] = np.array(i)


def secuencia():
    """Graba tu webcam con instrucciones en pantalla. El archivo no sale de resultados/."""
    from .camara import Camara

    c = Camara(conf()["camara"])
    t0 = time.time()
    u = None
    while u is None and time.time() - t0 < 12 and c.on:
        u = c.lee(0, 0.5)
    if u is None:
        raise SystemExit("✗ " + (c.error or "La cámara no entrega imagen."))
    n = 0
    h, w = u[2].shape[:2]
    tmp = RES / "_secuencia.mp4"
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
            f"{w}x{h}",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            str(tmp),
        ],
        stdin=subprocess.PIPE,
    )
    esp = 4
    T = [0]
    [T.append(T[-1] + s) for _, s in PASOS]
    ini = time.time() + esp
    k = 0
    unicos = 0
    f = u[2]
    while True:
        u = c.lee(n, 0.05)
        if u:
            n, _, f = u
            unicos += time.time() >= ini
        t = time.time() - ini
        v = f[:, ::-1].copy()
        z = cv2.copyMakeBorder(v, 0, 130, 0, 0, cv2.BORDER_CONSTANT, value=(24, 22, 22))
        if t < 0:
            texto(z, f"Empezamos en {int(-t) + 1}", h + 20)
            texto(z, "Siéntate de frente, con luz en la cara", h + 72, 24, (190, 190, 190))
        else:
            i = next((j for j in range(len(PASOS)) if t < T[j + 1]), None)
            if i is None:
                break
            texto(z, PASOS[i][0], h + 20)
            texto(z, f"{i + 1} de {len(PASOS)}", h + 72, 24, (190, 190, 190))
            cv2.rectangle(z, (0, h), (int(w * t / T[-1]), h + 5), (164, 216, 201), -1)
            while k < t * 30:
                p.stdin.write(f.tobytes())
                k += 1
        cv2.imshow("MIKA - secuencia de prueba", z)
        if cv2.waitKey(1) & 255 == 27:
            c.cierra()
            p.stdin.close()
            p.wait()
            raise SystemExit("Grabación cancelada.")
    c.cierra()
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    p.stdin.close()
    p.wait()
    os.replace(tmp, SEC)
    (RES / "secuencia.json").write_text(
        json.dumps(
            dict(
                segundos=T[-1],
                pasos=[dict(paso=a, desde=T[i], hasta=T[i + 1]) for i, (a, _) in enumerate(PASOS)],
                fps_unicos_camara=round(unicos / T[-1], 2),
            ),
            ensure_ascii=False,
            indent=1,
        )
    )
    print(f"✓ Secuencia guardada ({T[-1]} s, cámara a {unicos / T[-1]:.1f} cuadros/s)")


# --- unidades de Core ML ---
def _mide(que, u, n, q, bar):
    try:
        from . import renderizador as r

        rng = np.random.default_rng(0)
        if que == "deformador":
            m = r.Deformador(u)
            ks = rng.uniform(-0.5, 0.5, (21, 3)).astype(np.float32)
            m.fuente(rng.standard_normal((1, 32, 16, 64, 64)).astype(np.float32), ks)
            f = lambda: m(ks + 0.02)
        else:
            m = r.Decodificador(u)
            x = rng.standard_normal((1, 256, 64, 64)).astype(np.float32)
            f = lambda: m(x)
        for _ in range(5):
            f()
        bar.wait(180)
        L = []
        t0 = time.time()
        while len(L) < n or time.time() - t0 < 4:
            a = time.perf_counter()
            f()
            L.append((time.perf_counter() - a) * 1e3)
        q.put((que, round(float(np.median(L)), 1), round(float(np.percentile(L, 95)), 1)))
    except Exception as e:
        bar.abort()
        q.put((que, None, f"{type(e).__name__}: {e}"[:200]))


def _par(L):
    x = mp.get_context("spawn")
    q = x.Queue()
    b = x.Barrier(len(L))
    P = [x.Process(target=_mide, args=(a, u, 40, q, b)) for a, u in L]
    [p.start() for p in P]
    R = {}
    for _ in P:
        a, m, e = q.get(timeout=400)
        R[a] = dict(ms=m, p95=e if m else None, error=None if m else e)
    [p.join(10) for p in P]
    return R


def unidades():
    U = ("ALL", "CPU_AND_GPU", "CPU_AND_NE")
    S = {}
    T = []
    for q in ("deformador", "decodificador"):
        for u in U:
            r = _par([(q, u)])[q]
            S[f"{q}:{u}"] = r
            print(f"  {q} solo en {u}: {r['ms'] or 'no válido'}{' ms' if r['ms'] else ' · ' + str(r['error'])}", flush=True)
    A = sorted((u for u in U if S[f"deformador:{u}"]["ms"]), key=lambda u: S[f"deformador:{u}"]["ms"])[:2]
    B = sorted((u for u in U if S[f"decodificador:{u}"]["ms"]), key=lambda u: S[f"decodificador:{u}"]["ms"])[:3]
    for a in A:
        for b in B:
            r = _par([("deformador", a), ("decodificador", b)])
            if r["deformador"]["ms"] and r["decodificador"]["ms"]:
                m = max(r["deformador"]["ms"], r["decodificador"]["ms"])
                T.append(
                    dict(
                        deformador=a,
                        decodificador=b,
                        ms_deformador=r["deformador"]["ms"],
                        ms_decodificador=r["decodificador"]["ms"],
                        etapa_lenta_ms=m,
                        fps_maximo=round(1000 / m, 1),
                        suma_ms=round(r["deformador"]["ms"] + r["decodificador"]["ms"], 1),
                    )
                )
                print(
                    f"  a la vez {a} + {b}: {T[-1]['ms_deformador']} y {T[-1]['ms_decodificador']} ms → hasta {T[-1]['fps_maximo']} cuadros/s",
                    flush=True,
                )
    if not T:
        raise SystemExit("✗ El motor ligero no funciona en ninguna unidad de este Mac.")
    m = min(T, key=lambda t: (max(t["etapa_lenta_ms"], 33), t["suma_ms"]))
    (CONF / "unidades.json").write_text(json.dumps({k: m[k] for k in ("deformador", "decodificador")}))
    (RES / "unidades.json").write_text(json.dumps(dict(solas=S, juntas=T, elegida=m), ensure_ascii=False, indent=1))
    print(f"✓ Elegida: {m['deformador']} + {m['decodificador']}")


# --- comparación sobre la misma secuencia ---
def comparativa(paso=2):
    from . import renderizador as r
    from .detalle import Compositor
    from .movimiento import Motor, extractor
    from .procesos import carga_ref, referencia
    from .seguimiento import Ojos, Seguidor

    ext = extractor()
    fijo = Ojos(video=False)
    o = referencia(BASE["referencias"][0]["archivo"], ext, fijo)
    z, d = carga_ref(o)
    c = {**conf(), "espejo": False}
    mot = Motor(d, tuple(z["parp"]), redes=not PRUEBA)
    seg = Seguidor()
    v = cv2.VideoCapture(str(SEC))
    fps = v.get(5) or 30
    K = []
    i = 0
    t0 = time.time()
    sin = 0
    while True:
        ok, f = v.read()
        if not ok:
            break
        t = t0 + i / fps
        g = seg(f, t)
        sin += g is None
        e = ext(g["rec"]) if g else None
        kd = mot.paso(e, g, t, 1 / fps, c)
        if i % paso == 0:
            K.append(
                dict(
                    i=i,
                    f=cv2.resize(f, (432, round(432 * f.shape[0] / f.shape[1]))),
                    kd=kd.copy(),
                    ang=getattr(mot, "ang", np.zeros(3)).copy(),
                    lab=g["lab"] if g else np.nan,
                    par=float(np.mean(g["parp"])) if g else np.nan,
                    anc=mot.a0 is not None,
                )
            )
        i += 1
    if not any(k["anc"] for k in K):
        raise SystemExit("✗ No se pudo calibrar con la secuencia. Repítela con: python -m mika.banco secuencia")
    ini = next(j for j, k in enumerate(K) if k["anc"])
    print(f"  {i} cuadros de entrada, {sin} sin cara, calibrado en {K[ini]['i'] / fps:.1f} s", flush=True)
    pas = json.loads((RES / "secuencia.json").read_text())["pasos"] if (RES / "secuencia.json").exists() else []

    class Ligero:
        def __init__(s):
            s.a, s.b = (r.DeformadorPrueba(), r.DecodificadorPrueba()) if PRUEBA else (r.Deformador(), r.Decodificador())
            s.b.base = z["base"]

        def fuente(s, f, k):
            s.a.fuente(f, k)

        def __call__(s, k):
            return s.b(s.a(k))

    V = {}
    R = {}
    for nom, cl in (("completo", None if PRUEBA else r.Completo), ("ligero", Ligero)):
        if cl is None:
            R[nom] = {"nota": "N/D en prueba"}
            continue
        try:
            m = cl()
            m.fuente(z["f"], mot.xs)
            m(mot.xs)
            N = m(mot.xs)
            C0 = Compositor(z["foto"], z["c"], float(z["s"]), N, 0.0)
            C1 = Compositor(z["foto"], z["c"], float(z["s"]), N, 1.0)
            L, A, B, Q = [], [], [], []
            for j, k in enumerate(K):
                a = time.perf_counter()
                x = m(k["kd"])
                L.append((time.perf_counter() - a) * 1e3)
                q = lambda y: cv2.resize(y, (432, 768), interpolation=cv2.INTER_AREA)
                A.append(q(C0(x)))
                if nom == "ligero":
                    y = C1(x)
                    B.append(q(y))
                    j in (ini + 5, len(K) // 3, len(K) // 2, 3 * len(K) // 4) and cv2.imwrite(
                        str(COM / f"ligero_detalle_{K[j]['i'] / fps:04.1f}s.png"), y
                    )
                Q.append(_calidad(x, ext, fijo, d, k))
                if j % 100 == 99:
                    print(f"  {nom}: {j + 1}/{len(K)}", flush=True)
            V[nom] = A
            R[nom] = {
                "cuadros": len(K),
                "ms_por_cuadro_p50": pc(L, 50),
                "ms_por_cuadro_p95": pc(L, 95),
                "fps_solo_reconstruccion": round(1000 / pc(L, 50), 2),
                **_resume(Q[ini:], K[ini:]),
            }
            if B:
                V["detalle"] = B
            del m
        except Exception as e:
            import traceback

            traceback.print_exc()
            R[nom] = {"error": f"{type(e).__name__}: {e}"}
    T = {"completo": "LivePortrait MLX", "ligero": "Motor ligero", "detalle": "Ligero + detalle"}
    cols = [n for n in ("completo", "ligero", "detalle") if n in V]
    W = 432 * (1 + len(cols))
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
            f"{W}x820",
            "-r",
            str(fps / paso),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(COM / "COMPARATIVA.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    hoja = []
    for j, k in enumerate(K):
        q = np.full((820, W, 3), 22, np.uint8)
        h = k["f"].shape[0]
        q[52 + (768 - h) // 2 :][:h, :432] = k["f"]
        s = k["i"] / fps
        paso = next((x["paso"] for x in pas if x["desde"] <= s < x["hasta"]), "")
        for n, m in enumerate(cols):
            q[52:, 432 * (n + 1) : 432 * (n + 2)] = V[m][j]
        for n, m in enumerate(["Entrada"] + [T[x] for x in cols]):
            b = q[:50, 432 * n : 432 * (n + 1)].copy()
            texto(b, m, 12, 24)
            q[:50, 432 * n : 432 * (n + 1)] = b
        b = q[770:, :432].copy()
        texto(b, paso, 8, 20, (200, 200, 200))
        q[770:, :432] = b
        p.stdin.write(q.tobytes())
        if pas and any(abs(s - (x["desde"] + x["hasta"]) / 2) < paso / fps / 2 for x in pas):
            hoja.append(cv2.resize(q, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    p.stdin.close()
    p.wait()
    if hoja:
        n = (len(hoja) + 1) // 2 * 2
        hoja += [np.zeros_like(hoja[0])] * (n - len(hoja))
        cv2.imwrite(str(COM / "HOJA.jpg"), np.hstack([np.vstack(hoja[: n // 2]), np.vstack(hoja[n // 2 :])]), [1, 88])
    (RES / "comparativa.json").write_text(
        json.dumps(dict(simulacion=PRUEBA, cuadros_entrada=i, sin_cara=sin, rechazos=seg.rechazos, motores=R), ensure_ascii=False, indent=1)
    )
    fijo.cierra()
    seg.o.cierra()
    print("✓ comparativas/COMPARATIVA.mp4")


def _calidad(x, ext, ojos, d, k):
    """¿Sigue siendo la misma cara y obedece? Se mide sobre la imagen generada, no sobre lo que se pidió."""
    from .seguimiento import labios, parpados

    e = ext(cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA)[..., ::-1].copy())
    r = ojos(x)
    a = e["k"] - e["k"].mean(0)
    b = d["k"] - d["k"].mean(0)
    return dict(
        id=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
        ang=e["ang"] - d["ang"],
        cara=r is not None,
        lab=labios(r[0]) if r else np.nan,
        par=float(np.mean(parpados(r[0]))) if r else np.nan,
    )


def _resume(Q, K):
    def cor(a, b):
        a, b = np.array(a, float), np.array(b, float)
        m = np.isfinite(a) & np.isfinite(b)
        return round(float(np.corrcoef(a[m], b[m])[0, 1]), 2) if m.sum() > 10 and a[m].std() > 1e-6 and b[m].std() > 1e-6 else None

    return {
        "cara_reconocible_pct": round(100 * float(np.mean([q["cara"] for q in Q])), 1),
        "deriva_identidad_p50": round(pc([q["id"] * 100 for q in Q], 50) / 100, 3),
        "deriva_identidad_p95": round(pc([q["id"] * 100 for q in Q], 95) / 100, 3),
        "sigue_giro_lateral": cor([q["ang"][1] for q in Q], [k["ang"][1] for k in K]),
        "sigue_boca": cor([q["lab"] for q in Q], [k["lab"] for k in K]),
        "sigue_parpados": cor([q["par"] for q in Q], [k["par"] for k in K]),
    }


# --- en vivo ---
def vivo(seg, origen=None):
    """La app completa, con ventana de salida abierta y la secuencia como si fuera la cámara, a velocidad real."""
    from . import servidor as s
    from .sistema import equipo

    m, u = s.sirve()
    nav = None
    try:
        t0 = time.time()
        while (len(m.listos) < 3 or not m.comp) and time.time() - t0 < 240:
            if m.error:
                raise RuntimeError(m.error)
            time.sleep(0.2)
        if not m.comp:
            raise RuntimeError("el motor no terminó de cargar")
        nav = s.abre("/obs", aparte=True)
        time.sleep(4)
        m.orden(dict(a="camara", on=True, origen=origen or str(SEC)))
        t0 = time.time()
        while not m.prev.get("calibrado") and time.time() - t0 < 60:
            if m.error:
                raise RuntimeError(m.error)
            time.sleep(0.2)
        time.sleep(4)
        ini = time.time()
        V = []
        g = m.graba(min(45, seg), "MIKA_EN_VIVO")
        print("  grabación:", json.dumps(g), flush=True)
        while time.time() - ini < seg:
            time.sleep(5)
            q = m.resumen(5)
            V.append(q)
            (len(V) % 12 == 0) and print(
                f"  {int(time.time() - ini)} s · {q['fps_unicos']} cuadros nuevos/s · {q['latencia_presentado_ms'][50]} ms", flush=True
            )
            if m.error:
                print("✗", m.error)
                break
        fin = time.time()
        T = m.resumen(desde=ini, hasta=fin)
        n = int((fin - ini) // 5)
        W = [m.resumen(desde=ini + 5 * j, hasta=ini + 5 * j + 5) for j in range(n)] if n < 2000 else V
        S = [x for x in m.serie if x["t"] >= ini]
        col = lambda k: [x[k] for x in S if x.get(k) is not None]
        F = [w["fps_unicos"] for w in W]
        P = [w["fps_presentados"] or 0 for w in W]
        L = T["latencia_presentado_ms"]
        r = dict(
            simulacion=PRUEBA,
            fecha=time.strftime("%F %T"),
            segundos=round(fin - ini, 1),
            equipo=equipo(),
            unidades=m.listos,
            fps_camara=m.prev.get("fps_camara"),
            fps_seguimiento=m.prev.get("fps_seguimiento"),
            **T,
            pct_ventanas_24=round(100 * float(np.mean([f >= 23.5 for f in P])), 1) if P else None,
            pct_ventanas_30=round(100 * float(np.mean([f >= 29.1 for f in P])), 1) if P else None,
            fps_unicos_min_5s=min(F) if F else None,
            descartados_entre_etapas=m.perd,
            descartados_camara=m.prev.get("descartados"),
            obs=any(x.get("obs") for x in m.cli),
            ventana_oculta=sum(bool(x.get("oculta")) for x in m.cli),
            ram_mb=dict(inicio=col("ram_mb")[0], max=max(col("ram_mb")), fin=col("ram_mb")[-1]) if col("ram_mb") else None,
            cpu_pct=pc(col("cpu_pct"), 50),
            gpu_pct=pc(col("gpu_pct"), 50),
            swap_mb=dict(inicio=col("swap_mb")[0], fin=col("swap_mb")[-1]) if col("swap_mb") else None,
            limite_cpu_min=min(col("limite_cpu"), default=None),
            grabacion=g,
            error=m.error,
        )
        r["metas"] = {
            "24 cuadros/s presentados (≥95 % de ventanas de 5 s)": None
            if not P or not T["fps_presentados"]
            else r["pct_ventanas_24"] >= 95,
            "30 cuadros/s presentados (≥95 % de ventanas)": None if not P or not T["fps_presentados"] else r["pct_ventanas_30"] >= 95,
            "latencia p95 < 150 ms": None if L[95] is None else L[95] < 150,
            "latencia p95 < 100 ms": None if L[95] is None else L[95] < 100,
        }
        (RES / f"vivo_{int(seg)}s.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
        with open(RES / f"vivo_{int(seg)}s.csv", "w", newline="", encoding="utf-8-sig") as h:
            w = csv.writer(h)
            w.writerow(["segundo", "fps_unicos", "fps_presentados", "latencia_p50", "latencia_p95", "deformar_p50", "decodificar_p50"])
            [
                w.writerow(
                    [
                        5 * j,
                        x["fps_unicos"],
                        x["fps_presentados"],
                        x["latencia_presentado_ms"][50],
                        x["latencia_presentado_ms"][95],
                        x["etapas_ms"]["deformar"]["p50"],
                        x["etapas_ms"]["decodificar"]["p50"],
                    ]
                )
                for j, x in enumerate(W)
            ]
        print(f"✓ {r['fps_unicos']} cuadros nuevos/s, {r['fps_presentados']} presentados, latencia p50 {L[50]} ms, p95 {L[95]} ms")
    finally:
        if nav:
            nav.terminate()
        m.cierra()
        u.should_exit = True
        time.sleep(0.5)


def informe():
    """BENCHMARKS.md con lo medido en este Mac. Lo que falte aparece como N/D."""
    J = lambda n: json.loads((RES / n).read_text()) if (RES / n).exists() else None
    f = lambda x: "N/D" if x is None else "sí" if x is True else "no" if x is False else str(x)
    c, u, V = J("comparativa.json"), J("unidades.json"), [json.loads(p.read_text()) for p in sorted(RES.glob("vivo_*.json"))]
    O = ["# Benchmarks", "", f"Generado en este Mac el {time.strftime('%F %T')}. N/D significa que no se midió.", ""]
    if PRUEBA or (c and c["simulacion"]):
        O += ["**PRUEBA SIN MODELOS: estos números no valen.**", ""]
    O += [
        "## En vivo",
        "",
        "La aplicación completa, con tu secuencia a velocidad real y la ventana de salida abierta. «Nuevos» cuenta cuadros reconstruidos distintos; los repetidos no cuentan. La latencia va desde que macOS entrega el cuadro de cámara hasta que la ventana dibuja el resultado: no incluye el sensor ni la pantalla.",
        "",
    ]
    if V:
        O += ["| Medida | " + " | ".join(f"{int(v['segundos'])} s" for v in V) + " |", "|---" * (len(V) + 1) + "|"]
        g = lambda v, *k: g(v[k[0]] if isinstance(v, dict) and k[0] in v else None, *k[1:]) if k else v
        for n, k in (
            ("Captura, cuadros/s", ("fps_camara",)),
            ("Seguimiento, cuadros/s", ("fps_seguimiento",)),
            ("Cuadros nuevos/s", ("fps_unicos",)),
            ("Mínimo en 5 s", ("fps_unicos_min_5s",)),
            ("Presentados/s", ("fps_presentados",)),
            ("Latencia p50 ms", ("latencia_presentado_ms", "50")),
            ("Latencia p95 ms", ("latencia_presentado_ms", "95")),
            ("Latencia p99 ms", ("latencia_presentado_ms", "99")),
            *[
                (f"{e.capitalize()} p50 ms", ("etapas_ms", e, "p50"))
                for e in ("cara", "movimiento", "deformar", "decodificar", "componer", "codificar")
            ],
            ("Descartados entre etapas", ("descartados_entre_etapas",)),
            ("CPU % (100 = un núcleo)", ("cpu_pct",)),
            ("GPU %", ("gpu_pct",)),
            ("Memoria máxima MB", ("ram_mb", "max")),
            ("Swap inicio MB", ("swap_mb", "inicio")),
            ("Swap final MB", ("swap_mb", "fin")),
            ("Límite térmico de CPU %", ("limite_cpu_min",)),
            ("Medido dentro de OBS", ("obs",)),
        ):
            O.append(f"| {n} | " + " | ".join(f(g(v, *k)) for v in V) + " |")
        O += ["", "| Objetivo | " + " | ".join(f"{int(v['segundos'])} s" for v in V) + " |", "|---" * (len(V) + 1) + "|"] + [
            f"| {k} | " + " | ".join(f(v["metas"].get(k)) for v in V) + " |" for k in V[0]["metas"]
        ]
    else:
        O.append("N/D")
    O += [
        "",
        "## Reconstrucción sobre la misma secuencia",
        "",
        "Fuera de línea, para comparar imagen. «Deriva de identidad» compara la forma de cara que el extractor ve en la imagen con la de la referencia (0 = igual). «Sigue» es la correlación entre tu gesto y el de MIKA (1 = perfecta).",
        "",
    ]
    if c:
        M = {k: v for k, v in c["motores"].items()}
        ks = list(dict.fromkeys(k for v in M.values() for k in v))
        O += ["| | " + " | ".join(M) + " |", "|---" * (len(M) + 1) + "|"] + [
            f"| {k.replace('_', ' ')} | " + " | ".join(f(v.get(k)) for v in M.values()) + " |" for k in ks
        ]
    else:
        O.append("N/D")
    O += ["", "## Core ML por unidad", ""]
    if u:
        O += (
            ["| Deformador | Decodificador | ms deformador | ms decodificador | máximo cuadros/s |", "|---|---|---|---|---|"]
            + [
                f"| {t['deformador']} | {t['decodificador']} | {t['ms_deformador']} | {t['ms_decodificador']} | {t['fps_maximo']} |"
                for t in u["juntas"]
            ]
            + [
                "",
                "Medidos a la vez, como trabajan en la aplicación. Descartadas: "
                + ("; ".join(f"{k} ({v['error']})" for k, v in u["solas"].items() if v["error"]) or "ninguna")
                + ".",
            ]
        )
    else:
        O.append("N/D")
    O += [
        "",
        "## Punto de partida (medido antes por ti)",
        "",
        "| FasterLivePortrait-MLX | |",
        "|---|---|",
        "| Calidad, webcam | 1,6–2,97 cuadros/s, unos 337 ms |",
        "| Turbo | unos 3 cuadros/s, deformaciones graves |",
        "| Ultra | 2,8–5,54 cuadros/s, deformaciones graves |",
        "| Deformación + SPADE, bf16 | 285 ms |",
        "",
        "## Sin medir",
        "",
        "- Rendimiento dentro de OBS, salvo que la tabla diga «sí».",
        "- Latencia óptica total (luz en la cámara → luz en la pantalla).",
        "- Consumo eléctrico: necesita permisos de administrador.",
    ]
    (APP / "BENCHMARKS.md").write_text("\n".join(O) + "\n")
    print("✓ BENCHMARKS.md")


if __name__ == "__main__":
    a = sys.argv[1:] or ["informe"]
    {"secuencia": secuencia, "unidades": unidades, "comparativa": comparativa, "informe": informe}.get(a[0], lambda: vivo(float(a[1])))()
