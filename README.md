# Lifting and squat posture classification

## Setup

Python 3.10. ffmpeg must be on PATH.

```
pip install -r requirements.txt
```

This installs the CPU build of torch. For GPU, install the CUDA build after it. The experiments were run with torch 2.11.0+cu128.

```
pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

## Run

Run from the repo folder. The keypoints are in the repo, so you can start from step 2.

```
# 1. make the keypoints again (downloads the public videos)
python scripts/p0_prepare_clips.py

# 2. all cross-validation runs in the report -> results/<run>.json
bash scripts/run_experiments.sh

# 3. table and figures -> results/summary.md, results/figures/
python scripts/p6_summary.py s0_mlp_raw_source_5seeds s6_gru_mirror_seq60

# 4. final model -> checkpoints/final.pth
python scripts/p5_cv.py --name final --feat norm_angle_vel --std --model gru --mirror --seq 60 --own train --final

# 5. test -> results/test/test_final.json, results/figures/cm_test_final.png
python scripts/p7_test.py --ckpt checkpoints/final.pth --name test_final

# 6. demo: writes the prediction and the skeleton on the video, saved as data/output/<name>_pred.mp4
python scripts/p4_predict.py --video <video file> --segments data/demo_segments.csv

# 7. 3d viewer: plays a keypoint file with the predicted class, open http://localhost:8080
python scripts/p8_view.py --npz data/test_keypoints/stoop_lift/13_11.npz
```

The original videos are not in the repo. Step 1 only makes the keypoint files that are missing. It downloads the public videos listed in `data/sources.csv` and cuts them by `data/segments.csv`. My own recordings (`P1-*`) have no source video here, so their keypoint files cannot be made again. Do not delete them.

The 1D-CNN runs (`s3_cnn_*`) give slightly different numbers on each GPU run. The other runs give the same result with the same seed.

In step 6, `--segments` is the table of true labels per section. With it the true label is also written on the video, without it only the prediction. `--start` and `--end` (seconds) select a part of the video.

Step 7 needs only the files in the repo. It prints the prediction of each 2 s window and then plays the keypoints in a loop until Ctrl+C. The class shown above the skeleton is the prediction of the last window that has ended. `data/test_keypoints/` has one file per test section, in a folder named after the true class. The provided viewer code prints port 4242, but the page is at the address in the viser box (8080, or the next free port).

The numbers of the provided code (`p2_create_dataset.py`, `p3_train_mlp.py`) in the report were measured with the 59 public clips only, before the `P1-*` keypoints were added.

## Results

Validation is 5-fold cross-validation split by source video on the public clips, 5 seeds. Test is one run on videos of a person who is not in the training data.

| | accuracy | macro-F1 |
|---|---|---|
| baseline MLP, raw coordinates (validation) | 0.596 ± 0.031 | 0.504 ± 0.028 |
| final GRU (validation) | 0.747 ± 0.016 | 0.685 ± 0.022 |
| final GRU (test) | 0.839 | 0.798 |

Test recall: bad_squat 0.74, good_squat 0.89, no_lift 0.88, squat_lift 0.66, stoop_lift 1.00.

All runs are in `results/summary.md`.
