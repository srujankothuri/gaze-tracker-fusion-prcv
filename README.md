# Improving Deep Gaze Estimation with Geometric Facial Cues

CS5330 final project: L2CS-Net (Gaze360 weights) + geometric cues from MediaPipe,
evaluated leave-one-person-out on normalized MPIIFaceGaze.

## Setup

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

Run everything from the repo root (`python -m src.<script>`). The MediaPipe
FaceLandmarker model downloads itself to `models/` on first use.

## Shared conventions (`src/utils.py`)

- Every per-image CSV is keyed by `participant, day, image_id` (strings: read with
  `read_keyed_csv`, or `0005` turns into `5` and merges drop rows).
- Angles in CSVs are **degrees**, MPIIGaze convention: pitch > 0 = up,
  yaw > 0 = toward image left. `pitchyaw_to_vector`, `angular_error_deg` and
  `draw_gaze_arrow` all use it.

## Geometric cues and hard subsets

```bash
python -m src.extract_cues --images data/jpegs --out outputs/cues.csv --landmarks outputs/landmarks.npz --workers 4
python -m src.check_cues   --images data/jpegs --cues outputs/cues.csv --gt outputs/gt.csv --landmarks outputs/landmarks.npz
python -m src.hard_subsets --cues outputs/cues.csv --gt outputs/gt.csv --out outputs/subsets.csv
```

`cues.csv` columns: head pose (`head_pitch/yaw_mat` from MediaPipe's face
transform, `head_pitch/yaw_pnp` from solvePnP), `head_roll`, iris position
(`iris_h_*`, `iris_v_*`), eye openness (`ear_r`, `ear_l`, `ear`), and two
condition signals for the gate: head rotation magnitude (`head_rot_mat`,
`head_rot_pnp`, degrees from frontal) and `ear_min` (the more closed eye).
Images with no detected face keep their row with `mp_ok = 0` and are also
listed in `cues_failures.csv`.
