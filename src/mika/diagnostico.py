"""Qué hay y qué falta, con rutas exactas. No abre la cámara ni genera vídeo."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

from .rutas import APP, BASE, FLP, LOG, PRUEBA, REF, pesos_flp, tarea


def main():
    mal = 0

    def ve(n, f, grave=True):
        nonlocal mal
        try:
            d = f()
            ok = d is not False
        except Exception as e:
            d, ok = f"{type(e).__name__}: {e}", False
        mal += not ok and grave
        print(f"{'✓' if ok else '✗' if grave else '·'} {n}" + (f": {d}" if d not in (True, False, None) else ""), flush=True)

    for m in ("numpy", "cv2", "mediapipe", "fastapi", "uvicorn", "websockets", "PIL") + (() if PRUEBA else ("mlx.core", "coremltools")):
        ve(m, lambda m=m: getattr(importlib.import_module(m), "__version__", True))
    from .instalar import listo
    from .servidor import CHROME, FF

    ve("ffmpeg", lambda: FF if Path(FF).exists() else False)
    ve("Chrome para medir", lambda: Path(CHROME).exists(), False)
    ve("seguimiento facial", lambda: str(tarea()))
    ve("FasterLivePortrait-MLX", lambda: str(FLP) if (FLP / "src/models/mlx_motion_extractor_model.py").exists() else False, not PRUEBA)
    ve("pesos de LivePortrait", lambda: str(pesos_flp()), not PRUEBA)
    ve("motor ligero", lambda: listo() or False, not PRUEBA)
    import hashlib

    for r in BASE["referencias"]:
        ve(f"referencia {r['archivo']}", lambda r=r: hashlib.sha256((REF / r["archivo"]).read_bytes()).hexdigest() == r["sha256"])
    for t in sorted((APP / "src/pruebas").glob("test_*.py")):
        p = subprocess.run([sys.executable, str(t)], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(APP / "src")})
        (LOG / f"{t.stem}.log").write_text(p.stdout + p.stderr)
        ve(f"prueba {t.stem}", lambda p=p: p.returncode == 0)
    print("\n" + ("Todo listo." if not mal else f"Faltan {mal} cosas (✗)."))
    return min(1, mal)


if __name__ == "__main__":
    sys.exit(main())
