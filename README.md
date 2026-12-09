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

## 1. Convert the dataset (`src/convert_mpii.py`)

Input: `MPIIFaceGaze_normalized.zip` (22.3 GB; 15 `pXX.mat` files, MATLAB 7.3 / HDF5,
3000 images of 448x448 per participant). Output: `<out>/pXX/NNNN.jpg` (upright,
unmirrored BGR JPEGs) and `<out>/gt.csv` (gaze and head pose in degrees, 6 landmarks).

On Colab (conversion is CPU work, about 5 min on a 12-core laptop; the GPU is only
needed later for L2CS-Net). Write the output to the VM's local disk, not to Drive:

```bash
git clone -b cues-and-subsets https://github.com/srujankothuri/gaze-tracker-fusion-prcv.git
cd gaze-tracker-fusion-prcv && pip install -r requirements.txt h5py
cp /content/drive/MyDrive/gaze/data/MPIIFaceGaze_normalized.zip /content/   # faster than reading through the mount
python -m src.convert_mpii --zip /content/MPIIFaceGaze_normalized.zip --out /content/mpiifacegaze_jpg
```

Then `image_id` is the image's index in its `.mat` file (`0000`-`2999`). Things we
found while checking the data:

- **Orientation.** The upright face is the MATLAB array rotated 90 degrees clockwise,
  then mirrored (`to_bgr_image`). Verified on all 15 participants: horizontal iris
  position vs `gaze_yaw` gives r = -0.75 to -0.93, and iris height vs `gaze_pitch`
  gives r = -0.41 to -0.82. Both signs are what the convention predicts; a
  mirrored image flips the first one.
- **No day information.** The `.mat` files do not say which day an image is from,
  so `day` is always `na`.
- **The head-pose label does not match the images.** Against MediaPipe's head pose
  it agrees only at r = 0.3-0.4 (MAE 8-9 deg), and on p11 the label says +-24 deg of
  yaw on clearly frontal faces. So the hard subsets use MediaPipe's head pose, not
  this label.

## 2. Geometric cues and hard subsets

```bash
python -m src.extract_cues --images data/mpiifacegaze_jpg --index data/mpiifacegaze_jpg/gt.csv --out outputs/cues.csv --landmarks data/derived/landmarks.npz --workers 8
python -m src.check_cues   --images data/mpiifacegaze_jpg --cues outputs/cues.csv --gt data/mpiifacegaze_jpg/gt.csv --landmarks data/derived/landmarks.npz
python -m src.hard_subsets --cues outputs/cues.csv --gt data/mpiifacegaze_jpg/gt.csv --out outputs/subsets.csv
```

`cues.csv` columns: head pose (`head_pitch/yaw_mat` from MediaPipe's face
transform, `head_pitch/yaw_pnp` from solvePnP), `head_roll`, iris position
(`iris_h_*`, `iris_v_*`), eye openness (`ear_r`, `ear_l`, `ear`), and two
condition signals for the gate: head rotation magnitude (`head_rot_mat`,
`head_rot_pnp`, degrees from frontal) and `ear_min` (the more closed eye).
Images with no detected face keep their row with `mp_ok = 0` and are also
listed in `cues_failures.csv`.

## Results already in `outputs/`

Computed from the full dataset (45,000 images), so the fusion work can merge them
with `gt.csv` on `participant, day, image_id` without rerunning MediaPipe:

| File | What it is |
|---|---|
| `cues.csv` | the cues above for every image; MediaPipe found a face in 44,985 / 45,000 |
| `cues_failures.csv` | the 15 images with no face found (p01, p08, p10, p12, p13) |
| `subsets.csv` / `.json` | default subsets: \|MediaPipe head yaw\| > 7.82 deg (top 10%), mean EAR < 0.232 (lowest 10%), MediaPipe failures |
| `subsets_rot.csv` / `.json` | same, but large head = rotation magnitude > 12.39 deg from frontal |
| `subsets_ear_pp.csv` / `.json` | same, but low EAR = lowest 10% within each participant (controls for eye shape) |

Which subset definition goes in the report is still open. Head rotation in this
dataset is small (median \|yaw\| 2.6 deg, 99th percentile 14.5 deg), and the global
low-EAR subset is dominated by p01 and p09 (about 1,200 images each), which is why
the per-participant variant exists.

## Data licence

MPIIFaceGaze is by Zhang, Sugano, Fritz and Bulling ("It's written all over your face:
Full-face appearance-based gaze estimation", CVPRW 2017) and is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The CSVs in
`outputs/` are derived from it and are shared under the same licence, for
non-commercial research use.
