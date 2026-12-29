# Architecture

```mermaid
flowchart LR
  subgraph P1[Process 1: sense]
    C[Camera] --> T[Face tracking<br/>MediaPipe, CPU] --> M[Motion extraction<br/>LivePortrait, MLX]
  end
  subgraph P2[Process 2]
    W[Warping<br/>Core ML, GPU]
  end
  subgraph P3[Process 3]
    D[Decoding<br/>Core ML, Neural Engine]
  end
  subgraph P4[Process 4: server]
    K[Detail and compositing<br/>1080 x 1920] --> O[Panel and OBS source]
  end
  M -->|21 keypoints| W -->|features| D -->|512 px image| K
```

Processes share memory. A reader always gets the newest frame, and replaced frames are counted as dropped. A slow stage lowers the frame rate without building delay.

| Module | Role |
|---|---|
| `seguimiento.py` | Tracking, rejection of dark or unstable frames, crop smoothing |
| `movimiento.py` | Neutral pose, soft limits, eyelid closing, stitching |
| `renderizador.py` | Two interchangeable renderers, `ligero` and `completo` |
| `detalle.py` | From 512 px to 1080 x 1920 |
| `procesos.py` | Processes and shared-memory channels |
| `servidor.py` | Local panel and OBS output |
| `banco.py` | Benchmarks |

## Decisions

- **Calibrate on the median of 12 accepted frames.** The upstream pipeline fixes the crop on the first webcam frame. With a black first frame the crop used was 1,051 px where 351 px was right.
- **Move differences, not absolute poses.** The portrait receives the change from the user's neutral pose, limited with a hyperbolic tangent.
- **Choose compute units by measurement.** At start-up the decoder is checked against a reference image, since a unit may run fast and return a wrong picture.
- **Carry photographic detail with optical flow.** Detail is withheld where the skin really changed.

## Ownership

The networks are third-party and none were trained here. Tracking, calibration, limits, process design, detail transfer and benchmarks belong to this project. See [NOTICE](../NOTICE).
