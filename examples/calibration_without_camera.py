"""Shows frame rejection and smoothing with synthetic input. No camera or model is needed."""

import numpy as np

from mika.seguimiento import Euro, motivo

rng = np.random.default_rng(0)
print("Black frame:", motivo(np.zeros((480, 640, 3), np.uint8)))
print("Textured frame:", motivo(rng.integers(0, 255, (480, 640, 3), np.uint8)))

still = 100 + rng.normal(0, 1, 300)
smooth = Euro(1.5, 0.004)
out = np.array([float(smooth([x], i / 30)[0]) for i, x in enumerate(still)])
before, after = np.diff(still[30:]).std(), np.diff(out[30:]).std()
print(f"Jitter of a still face, frame to frame: {before:.2f} px -> {after:.2f} px")
assert after < before / 2
