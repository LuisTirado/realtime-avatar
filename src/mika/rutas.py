"""Carpetas. Todo lo que se escribe queda dentro de esta carpeta; lo demás se abre solo para leer."""

import json
import os
from pathlib import Path

os.environ.setdefault(
    "OPENCV_AVFOUNDATION_SKIP_AUTH", "1"
)  # la cámara se lee en un hilo; el permiso se pide antes con «python -m mika.camara»
APP = Path(__file__).resolve().parents[2]
CONF, MOD, RES, COM, LOG, REF = (APP / x for x in ("configuraciones", "modelos", "resultados", "comparativas", "logs", "referencias"))
for d in (CONF, MOD, RES, COM, LOG, REF):
    d.mkdir(exist_ok=True)
FLP = Path(os.environ.get("MIKA_FLP") or APP / "FasterLivePortrait-MLX")
PRUEBA = bool(os.environ.get("MIKA_PRUEBA"))


def pesos_flp():
    """Pesos MLX que ya tienes descargados; no se copian ni se bajan otra vez."""
    for c in [
        FLP / "checkpoints/liveportrait_mlx",
        *sorted(
            (
                Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface")
                / "hub/models--ivanfioravanti--FasterLivePortrait-MLX-weights/snapshots"
            ).glob("*/liveportrait_mlx")
        ),
    ]:
        if (c / "motion_extractor.npz").exists():
            return c
    raise FileNotFoundError("No encuentro motion_extractor.npz de FasterLivePortrait-MLX en ~/.cache/huggingface")


def tarea():
    p = MOD / "face_landmarker.task"
    if p.exists():
        return p
    raise FileNotFoundError("Falta modelos/face_landmarker.task")


BASE = json.loads((CONF / "mika.json").read_text())


def conf():
    c = dict(BASE["ajustes"])
    try:
        c.update(json.loads((CONF / "usuario.json").read_text()))
    except Exception:
        pass
    return c


def guarda(**k):
    try:
        u = json.loads((CONF / "usuario.json").read_text())
    except Exception:
        u = {}
    u.update({a: b for a, b in k.items() if a in BASE["ajustes"]})
    (CONF / "usuario.json").write_text(json.dumps(u, ensure_ascii=False, indent=1))
