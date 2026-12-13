# Improving Deep Gaze Estimation with Geometric Facial Cues

CS5330 final project: L2CS-Net (Gaze360 weights) + geometric cues from MediaPipe,
evaluated leave-one-person-out on normalized MPIIFaceGaze.

## Setup

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

Run everything from the repo root (`python -m src.<script>`). The MediaPipe
FaceLandmarker model downloads itself to `models/` on first use.

## Demo (quick start)

Run `python demo.py` after the setup above (or `.venv/bin/python demo.py`).

`demo.py` runs all five models (B0 DNN baseline, B1 calibrated baseline, M1_ridge, M1, M2)
on the six MPIIFaceGaze crops of participant p07 in `demo/images/`. CPU is enough; it uses
MPS/CUDA when available. It prints each model's (pitch, yaw) in degrees, the M2 gate, head
rotation and minimum EAR per image, then the angular error of every model against the ground
truth in `demo/images/gt.csv` and the mean per model.

It saves one annotated image per input and a contact sheet `demo/output/summary.jpg` (arrows:
B0 red, B1 orange, M1_ridge yellow, M1 green, M2 magenta, ground truth white). The fusion
models in `models/demo/` (about 11 KB, committed) were trained on participants p00-p14
**without p07**, so the demo images are an unseen person. Pipeline: face crop -> L2CS-Net ->
MediaPipe cues -> fusion models.

Own photos: `python demo.py --images path/to/photos --out my_output`. Images that are not
448x448 are treated as ordinary photos: MediaPipe finds the eyes and the photo is warped to
the training crop geometry first (`--mode photo` forces this, `--mode crop` skips it). No
ground truth is needed. The photo needs a visible face and a frontal-ish camera view.

Weights: the 96 MB L2CS-Net Gaze360 weights are not in the repo. If
`weights/L2CSNet_gaze360.pkl` is missing, `demo.py` downloads the same weights from
https://huggingface.co/py-feat/l2cs (`l2cs_gaze360_resnet50.safetensors`, a re-host of
`L2CSNet_gaze360.pkl`) and caches them as `weights/l2cs_gaze360_resnet50.pth`; use
`--weights` to point to your own copy. The MediaPipe FaceLandmarker model downloads on
first use too. Licences: L2CS-Net code is MIT; the Gaze360-trained weights fall under the
Gaze360 research licence (non-commercial use only). Demo images: MPIIFaceGaze, CC BY-NC-SA 4.0.

## Shared conventions (`src/utils.py`)

- Every per-image CSV is keyed by `participant, day, image_id` (strings: read with
  `read_keyed_csv`, or `0005` turns into `5` and merges drop rows).
- Angles in CSVs are **degrees**, MPIIGaze convention: pitch > 0 = up,
  yaw > 0 = toward image left. `pitchyaw_to_vector`, `angular_error_deg` and
  `draw_gaze_arrow` all use it.

## Convert the dataset (`src/convert_mpii.py`)

Input: `MPIIFaceGaze_normalized.zip` (22.3 GB; 15 `pXX.mat` files, MATLAB 7.3 / HDF5,
3000 images of 448x448 per participant). Output: `<out>/pXX/NNNN.jpg` (upright,
unmirrored BGR JPEGs) and `<out>/gt.csv` (gaze and head pose in degrees, 6 landmarks).

On Colab (conversion is CPU work, about 5 min on a 12-core laptop; the GPU is only
needed later for L2CS-Net). Write the output to the VM's local disk, not to Drive:

```bash
git clone https://github.com/srujankothuri/gaze-tracker-fusion-prcv.git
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

## Geometric cues and hard subsets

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
| `baseline_l2cs.csv` | B0 (L2CS-Net) predictions for every image; see "Baseline and fusion models" |
| `baseline_l2cs_per_participant.csv` | B0 mean error per participant |
| `baseline_l2cs_mapping.json` | the output-to-angle convention chosen for B0, with the candidates tried |

The evaluation includes the default definitions (`subsets.csv`) and the rotation
and per-participant EAR variants. Head rotation in this
dataset is small (median \|yaw\| 2.6 deg, 99th percentile 14.5 deg), and the global
low-EAR subset is dominated by p01 and p09 (about 1,200 images each), which is why
the per-participant variant exists.

## Baseline and fusion models

B0 (L2CS-Net on the raw face crops) runs on a GPU; features, fusion and evaluation run on a CPU.

### B0 on Colab (GPU)

1. Open `notebooks/colab_b0.ipynb` from GitHub in Colab, set the runtime to GPU (a T4 is fine), and choose Run all.
2. The notebook mounts Drive and clones this repo. It uses `MyDrive/gaze/data/mpiifacegaze_jpg.zip` if present; otherwise it converts `MyDrive/gaze/data/MPIIFaceGaze_normalized.zip` with `src.convert_mpii`.
3. It loads the weights from `MyDrive/gaze/weights/L2CSNet_gaze360.pkl`: L2CS-Net trained on Gaze360, from Py-Feat's Hugging Face re-host `py-feat/l2cs` (shipped there as `l2cs_gaze360_resnet50.safetensors`, converted from this `.pkl`). The L2CS-Net code is MIT, but the Gaze360-trained weights fall under the Gaze360 research licence (no commercial use).
4. It writes `baseline_l2cs.csv`, `baseline_l2cs_mapping.json` and `baseline_l2cs_per_participant.csv` to `MyDrive/gaze/outputs/`. Copy them into `outputs/` to commit them.

The same run from the command line:

```bash
python -m src.baseline_l2cs --root data/mpiifacegaze_jpg --weights weights/L2CSNet_gaze360.pkl --out outputs/baseline_l2cs.csv --viz 12
```

**Output convention.** Upstream L2CS-Net labels its two heads inconsistently, so `src.baseline_l2cs` searches 8 sign and swap candidates and keeps the best. The chosen mapping is **pitch = +b, yaw = +a**, where `a` and `b` are the first and second raw outputs. It beats the runner-up clearly (mean error 8.10 vs 18.19 deg on the mapping sample). Details are in `outputs/baseline_l2cs_mapping.json`.

### Local CPU steps

Set up the environment as in Setup. Put `gt.csv` (from the conversion step) at `data/gt.csv`, then from the repo root:

```bash
python -m src.features --gt data/gt.csv --baseline outputs/baseline_l2cs.csv --out outputs/features.parquet
python -m src.evaluate
```

`src.features` joins `gt.csv`, the B0 predictions and `cues.csv` into `outputs/features.parquet`. `src.evaluate` regenerates everything in `results/`. The first run takes about 2 minutes on a CPU. It caches the per-image predictions in `results/predictions.parquet` and the seed check in `results/seed_robustness.csv`. Delete these files to recompute them.

### What `results/` contains

| File | What it is |
|---|---|
| `main_table.md` / `.csv` | mean ± std of participant error per model, image-level mean, and improvement counts and Wilcoxon p-values against B0 and B1 |
| `per_participant.csv`, `per_participant_bars.png` | error for each held-out participant |
| `subset_table.csv`, `subset_bars.png` | error inside and outside each hard subset |
| `ablation_cues.csv` | fusion models with one cue group (head, iris, eye) removed |
| `ablation_gate.csv` | condition-aware model with one gate signal removed |
| `seed_robustness.csv` | MLP fusion models across several seeds |
| `gate_vs_head_rot.png`, `gate_vs_ear_min.png` | gate weight against head rotation and against eye openness |
| `predictions.parquet` | per-image predictions for every model (cache) |

### Main table

Leave-one-person-out results on all 15 participants (`results/main_table.md`):

| Model | mean±std | image mean | #impr vs B0 | p vs B0 | #impr vs B1 | p vs B1 |
|---|---|---|---|---|---|---|
| DNN baseline | 7.94 ± 1.89 | 7.94 | - | - | 4 | 0.1070 |
| calibrated baseline | 7.32 ± 1.28 | 7.32 | 11 | 0.1070 | - | - |
| simple fusion (ridge) | 5.89 ± 1.09 | 5.89 | 13 | 0.0006 | 15 | 0.0001 |
| simple fusion | 6.07 ± 1.49 | 6.07 | 13 | 0.0009 | 13 | 0.0012 |
| condition-aware fusion | 5.85 ± 1.37 | 5.85 | 14 | 0.0003 | 14 | 0.0003 |

15 images where MediaPipe found no face are excluded from every model (44,985 evaluated).

### Not committed

`data/` (including `gt.csv`), `outputs/features.parquet` and `weights/` are not committed. Obtain them from the dataset and the Colab setup above.

## Data licence

MPIIFaceGaze is by Zhang, Sugano, Fritz and Bulling ("It's written all over your face:
Full-face appearance-based gaze estimation", CVPRW 2017) and is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The CSVs in
`outputs/` are derived from it and are shared under the same licence, for
non-commercial research use.
