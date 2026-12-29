# Model card

This repository contains no weights and trains no network. It describes a system built on third-party models.

| | |
|---|---|
| Models used | Ampixa talkinghead renderer, LivePortrait motion extractor through MLX, MediaPipe Face Landmarker |
| Input | Webcam video and one portrait |
| Output | 1080 x 1920 video of the portrait following the face |
| Intended use | Research, and avatars of people who agreed or of fictional characters |
| Not for | Impersonation, identity checks, or footage presented as real |

## Known limits

- No fidelity, identity or bias evaluation exists. Results across skin tones, ages, glasses and facial hair are unknown.
- The renderer's authors report lower fidelity than LivePortrait.
- Large head turns degrade the image.

Keep the on-screen label that identifies the output as a virtual avatar.
