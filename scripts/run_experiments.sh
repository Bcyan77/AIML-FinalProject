#!/bin/bash
# all cv runs in the report, in order. results go to results/<name>.json
# PY=/path/to/python bash scripts/run_experiments.sh
cd "$(dirname "$0")/.."
PY=${PY:-python}
R="$PY scripts/p5_cv.py"
S5="--seeds 0 1 2 3 4"

# step 0: baseline split of p2 (single split, by file)
$R --name s0_p2_seed42 --split p2 --seeds 42
$R --name s0_p2_5seeds --split p2 $S5

# step 1: 5-fold cv, grouped by clip vs by source video
$R --name s1_mlp_raw_file --split file
$R --name s1_mlp_raw_source --split source
$R --name s0_mlp_raw_source_5seeds $S5

# step 2: input features (mlp)
for f in raw norm angle angle_vel norm_angle; do
  $R --name s2_mlp_${f}_std --feat $f --std
done

# step 3: model capacity / structure
for f in norm angle_vel norm_angle_vel; do
  $R --name s3_mlp_${f} --feat $f --std --model mlp
  $R --name s3_mlpreg_${f} --feat $f --std --model mlp --dropout 0.5 --wd 1e-3
  $R --name s3_cnn_${f} --feat $f --std --model cnn
  $R --name s3_gru_${f} --feat $f --std --model gru
done

# step 4: window length (3 seeds)
for s in 45 60 90; do
  $R --name s4_mlpreg_seq$s --feat norm_angle_vel --std --seq $s --model mlp --dropout 0.5 --wd 1e-3
  $R --name s4_gru_seq$s --feat norm_angle_vel --std --seq $s --model gru
done

# step 5: bad_squat - class weight, mirror augmentation (5 seeds)
F="--feat norm_angle_vel --std $S5"
for m in "gru:--model gru" "mlpreg:--model mlp --dropout 0.5 --wd 1e-3"; do
  n=${m%%:*}; a=${m#*:}
  $R --name s5_${n}_ref $F $a
  $R --name s5_${n}_cw $F $a --cw
  $R --name s5_${n}_mirror $F $a --mirror
  $R --name s5_${n}_cw_mirror $F $a --cw --mirror
done

# step 6: window length / epochs again on the chosen setup (5 seeds)
G="$F --model gru --mirror"
$R --name s6_gru_mirror_seq45 $G --seq 45
$R --name s6_gru_mirror_seq60 $G --seq 60
$R --name s6_gru_mirror_ep10 $G --epochs 10
$R --name s6_mlp_raw_seq60 --seq 60 $S5

# step 7: savitzky-golay smoothing (0.2 s) before windows
$R --name s7_gru_mirror_seq60_smooth $G --seq 60 --smooth

# step 8: own recordings (P1-*) added to the train side of every fold, same validation folds
$R --name s8_gru_mirror_seq60_own $G --seq 60 --own train

# step 9: without the normalized coordinates (angles and their differences only)
O="--std --model gru --mirror --seq 60 --own train $S5"
$R --name s9_gru_mirror_seq60_own_anglevel --feat angle_vel $O

# step 10: frame order shuffled inside each window, at validation only or in training too
$R --name s10_shuffle_val_after $G --seq 60 --own train --shuffle_val after
$R --name s10_shuffle_val_before $G --seq 60 --own train --shuffle_val before
$R --name s10_shuffle_both_after $G --seq 60 --own train --shuffle_train after --shuffle_val after
$R --name s10_shuffle_both_before $G --seq 60 --own train --shuffle_train before --shuffle_val before

$PY scripts/p6_summary.py s0_mlp_raw_source_5seeds s6_gru_mirror_seq60
$PY scripts/p6_summary.py s6_gru_mirror_seq60 s8_gru_mirror_seq60_own
$PY scripts/p6_summary.py s3_mlp_norm_angle_vel s3_mlpreg_norm_angle_vel s3_gru_norm_angle_vel
$PY scripts/p6_summary.py s5_gru_ref s5_gru_mirror
