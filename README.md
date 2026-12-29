# Realtime avatar

[![CI](https://github.com/LuisTirado/realtime-avatar/actions/workflows/ci.yml/badge.svg)](https://github.com/LuisTirado/realtime-avatar/actions/workflows/ci.yml)

A webcam drives a portrait at 1080 × 1920 on Apple Silicon. Face tracking, motion extraction, warping and decoding run in four processes joined by shared memory. Each stage takes the newest frame and drops older ones.

**Status: prototype. It misses its performance goals.** On a MacBook Pro M5 it produced 13.65 new frames per second against a goal of 24, with 233.6 ms p95 latency against a goal of 150.

## Install

```bash
git clone https://github.com/LuisTirado/realtime-avatar.git && cd realtime-avatar
```

Needs an Apple Silicon Mac and Python 3.12.

```bash
uv venv -p 3.12 .venv && . .venv/bin/activate
uv pip install -e ".[dev]"
pytest                                          # no models or camera needed
python examples/calibration_without_camera.py
```

To run it you also need:

1. `modelos/face_landmarker.task` from the MediaPipe model page.
2. The FasterLivePortrait-MLX weights in the Hugging Face cache. Set `MIKA_FLP` to your clone of that project if it is elsewhere.
3. A portrait you have the rights to, in `referencias/`, with its name and SHA-256 in `configuraciones/mika.json`.
4. The renderer: `python -m mika.instalar`, then `python -m mika.diagnostico` to see what is missing

This setup path has not been tested on a clean machine.

## What is in here

| Module | Role |
|---|---|
| `seguimiento.py` | Face tracking, frame rejection, recovery |
| `movimiento.py` | Neutral pose, filtering, soft limits |
| `renderizador.py` | Core ML warping and decoding |
| `detalle.py` | Skin and hair detail carried over by optical flow |
| `procesos.py` | Processes and shared memory |
| `banco.py` | Benchmarks |

See the [architecture](docs/architecture.md), [benchmarks](docs/benchmarks.md) and [model card](MODEL_CARD.md). Identifiers and code comments are in Spanish.

## Responsible use

Only animate portraits you have permission to use, and keep the on-screen label that identifies the output as a virtual avatar.

## Credits

This code is MIT, except one landmark table copied from Ampixa talkinghead under Apache-2.0. The neural networks are third-party and are not included. Full attributions are in [NOTICE](NOTICE). Built with coding agents, Codex and Claude Code.
