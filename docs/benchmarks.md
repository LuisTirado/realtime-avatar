# Benchmarks

MacBook Pro M5, 24 GB, on battery. 28 December 2026. One 60-second run with a recorded clip played at real speed. Averages include about ten seconds of start-up.

| Measure | Value |
|---|---|
| New frames per second | 13.65 |
| Presented frames per second, repeats included | 27.19 |
| Latency p50 / p95 / p99 | 197.2 / 233.6 / 247.9 ms |
| Peak memory | 1,318 MB |

| Goal | Met |
|---|---|
| 24 fps presented in 95% of windows | No |
| 30 fps presented in 95% of windows | No |
| p95 latency under 150 ms | No |
| p95 latency under 100 ms | No |

Latency runs from macOS delivering the frame to the window drawing the result. It excludes the sensor, OBS and the display.

## Core ML placement, both networks running

| Warping | Decoding | Warp ms | Decode ms | Max fps |
|---|---|---|---|---|
| GPU | Neural Engine | 49.4 | 20.8 | 20.2 |
| GPU | auto | 49.5 | 20.7 | 20.2 |
| GPU | GPU | 70.7 | 63.2 | 14.1 |
| auto | Neural Engine | 224.1 | 21.6 | 4.5 |
| auto | auto | 225.5 | 21.5 | 4.4 |
| auto | GPU | 219.6 | 24.7 | 4.6 |

Image quality was not scored. The offline comparison with full LivePortrait failed at calibration.
