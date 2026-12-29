"""Motores de reconstrucción. Mismo contrato: volumen de apariencia + puntos fuente + puntos dirigidos → imagen 512×512.
ligero    Core ML: deformador y decodificador recortados de Ampixa talkinghead (Apache-2.0, derivado de Ditto y LivePortrait).
completo  FasterLivePortrait-MLX bf16, el que ya tenías. Es la referencia de calidad; en tu M5 midió unos 3 cuadros/s."""

import json
import os
import sys
import time

import numpy as np

from .rutas import CONF, FLP, MOD, pesos_flp

SLIM = MOD / "ligero/coreml"


def unidades():
    try:
        return json.loads((CONF / "unidades.json").read_text())
    except Exception:
        return {"deformador": "ALL", "decodificador": None}


def _ml(ruta, u):
    import coremltools as ct

    return ct.models.MLModel(str(ruta), compute_units=getattr(ct.ComputeUnit, u))


class Deformador:
    def __init__(self, u=None):
        self.u = u or unidades()["deformador"]
        self.m = _ml(SLIM / "warp.mlpackage", self.u)

    def fuente(self, f, ks):
        self.f, self.ks = f.astype(np.float32), ks[None].astype(np.float32)

    def __call__(self, kd):
        return next(iter(self.m.predict({"f_s": self.f, "kp_s": self.ks, "kp_d": kd[None].astype(np.float32)}).values())).astype(np.float32)


class Decodificador:
    """Elige la unidad más rápida cuyo resultado coincide con la referencia: en algunos chips el Neural Engine devuelve una imagen incorrecta."""

    def __init__(self, u=None):
        with np.load(SLIM / "decoder_ref.npz") as r:
            x = np.random.default_rng(int(r["seed"])).standard_normal((1, 256, 64, 64)).astype(np.float32)
            y = r["img"].astype(np.float32)
        self.pruebas = {}
        for q in [u] if u else [v for v in dict.fromkeys([unidades()["decodificador"], "CPU_AND_NE", "ALL", "CPU_AND_GPU"]) if v]:
            try:
                self.m = _ml(SLIM / "decoder.mlpackage", q)
                s = 10 * np.log10(1 / max(float(((self.crudo(x) - y) ** 2).mean()), 1e-12))
            except Exception as e:
                self.pruebas[q] = f"{type(e).__name__}: {e}"[:200]
                continue
            self.pruebas[q] = round(s, 1)
            if s >= 40:
                self.u = q
                return
        raise RuntimeError(f"ninguna unidad decodifica bien: {self.pruebas}")

    def crudo(self, x):
        return next(iter(self.m.predict({"feat": x}).values()))

    def __call__(self, x):
        return (np.clip(self.crudo(x)[0], 0, 1) * 255 + 0.5).astype(np.uint8).transpose(1, 2, 0)[..., ::-1]


class DeformadorPrueba:
    """Pruebas sin modelos: mueve y escala la fotografía. No es una reconstrucción facial."""

    u = "prueba"

    def fuente(self, f, ks):
        self.ks = ks

    def __call__(self, kd):
        time.sleep(0.012)
        d = kd - self.ks
        x = np.zeros((1, 256, 64, 64), np.float32)
        x[0, 0, 0, :3] = [d[:, 0].mean(), d[:, 1].mean(), np.ptp(kd[:, 0]) / np.ptp(self.ks[:, 0])]
        return x


class DecodificadorPrueba:
    u = "prueba"
    pruebas: dict = {}
    base = None

    def __call__(self, x):
        import cv2

        time.sleep(0.012)
        a, b, z = x[0, 0, 0, :3]
        M = np.array([[z, 0, 256 * (1 - z) + a * 256], [0, z, 256 * (1 - z) + b * 256]], np.float32)
        return cv2.GaussianBlur(cv2.warpAffine(self.base, M, (512, 512), borderMode=cv2.BORDER_REPLICATE), (0, 0), 1.2)


class Completo:
    def __init__(self):
        os.environ.update(
            {
                "FLP_MLX_2D_MASK": "1",
                "FLP_MLX_MASK_BACKEND": "packed2d",
                "FLP_MLX_COMPILE_HOURGLASS": "1",
                "FLP_MLX_COMPILE_SPADE": "1",
                "FLP_MLX_FUSED_UINT8": "1",
                "FLP_MLX_WARP_OUT_BACKEND": "direct",
                "FLP_MLX_SPADE_BF16_NATIVE_NORM": "1",
            }
        )
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(FLP))
        q = pesos_flp()
        from src.models.mlx_warping_spade_model import MlxWarpingSpadeModel as A

        self.m = A(model_path=[str(q / "warping_module.npz"), str(q / "spade_generator.npz")], dtype="bf16")

    def fuente(self, f, ks):
        self.f, self.ks = f, ks[None].astype(np.float32)

    def __call__(self, kd):
        return np.asarray(self.m.predict(self.f, self.ks, kd[None].astype(np.float32), return_numpy=True, return_uint8=True))[..., ::-1]
