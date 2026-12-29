"""Descarga el motor ligero (revisión fija) dentro de modelos/. Si ya está completo no baja nada."""

import shutil

from .rutas import MOD, pesos_flp, tarea

REPO, REV = "ampixa/talkinghead", "4b65dd2b5df7c69264302a086d09dd999f26a185"
P = ["MANIFEST.json", "LICENSE*", "NOTICE*", "README.md", "coreml/*"]


def listo():
    d = MOD / "ligero/coreml"
    return all((d / x).exists() for x in ("warp.mlpackage/Manifest.json", "decoder.mlpackage/Manifest.json", "decoder_ref.npz"))


def main():
    if not listo():
        if shutil.disk_usage(MOD).free < 3e9:
            raise SystemExit("✗ Hacen falta 3 GB libres.")
        from huggingface_hub import HfApi, snapshot_download

        n = sum(
            f.size or 0 for f in HfApi().model_info(REPO, revision=REV, files_metadata=True).siblings if f.rfilename.startswith("coreml/")
        )
        print(f"Descargo el motor ligero: {n / 1e6:.0f} MB, gratis, desde huggingface.co/{REPO}", flush=True)
        snapshot_download(REPO, revision=REV, allow_patterns=P, local_dir=MOD / "ligero")
    if not listo():
        raise SystemExit("✗ La descarga quedó incompleta. Repite: python -m mika.instalar")
    if not (MOD / "face_landmarker.task").exists():
        shutil.copy(tarea(), MOD / "face_landmarker.task")
    print("✓ Motor ligero en modelos/ligero\n✓ Pesos de LivePortrait que ya tenías:", pesos_flp())


if __name__ == "__main__":
    main()
