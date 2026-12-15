#!/bin/bash
# Two-stage training of the two-task RNN at one time step, then the analyses.
# Stage 1 learns the task under a weak activity penalty (1e-3, 5000 batches); stage 2
# starts from it and raises the penalty geometrically to 0.1 over 6000 batches, then
# holds it to batch 10000. Softplus, diagonal initialization, weight L2 1e-6, no noise,
# constant learning rate. Run from the repository root with the mpn environment active.
# usage: bash two_task_rnn/run_two_stage.sh SEED DT TAU
set -u
seed=$1; dt=$2; tau=$3
code=two_task_rnn                 # the study scripts
logs=twotasks_rnn/logs            # training and analysis logs (gitignored)
mkdir -p "$logs"
common="--activation softplus --rec-init diag --diag-scale 0.8 --reg 1e-6 --lr-step 1000000 --dt $dt --tau $tau"
s1="s1dt${dt}"; s2="rampdiagdt${dt}"
n1="delaygofamily_seed${seed}_rnn${s1}+hidden200"
n2="delaygofamily_seed${seed}_rnn${s2}+hidden200"

python -u $code/rnn_two_task_variant.py --seed "$seed" --tag "$s1" $common \
    --act-reg 1e-3 --n-datasets 5000 > "$logs/rnn_variant_${s1}_seed${seed}.log" 2>&1
echo "S1_EXIT=$?"
acc=$(grep -E '^Iter:' "$logs/rnn_variant_${s1}_seed${seed}.log" | tail -1 | sed -E 's/.*valid_acc:([0-9.]+).*/\1/')
echo "S1_VALID_ACC=${acc}"
python -c "import sys; sys.exit(0 if float('${acc:-0}') >= 0.9 else 1)" || { echo "S1_NOT_LEARNED"; exit 1; }

python -u $code/rnn_two_task_variant.py --seed "$seed" --tag "$s2" --init-from "$n1" $common \
    --act-reg 0.1 --act-reg-start 1e-3 --ramp 0 6000 --n-datasets 10000 \
    > "$logs/rnn_variant_${s2}_seed${seed}.log" 2>&1
rc=$?; echo "S2_EXIT=$rc"; test $rc -eq 0 || exit 1

label="softplus, diagonal init, activity ramped to 0.1, weight L2 1e-6, dt ${dt} ms, seed ${seed}"
CUDA_VISIBLE_DEVICES='' python -u $code/rnn_held_period_check.py "$n2" > "$logs/rnn_held_period_check_${s2}_seed${seed}.log" 2>&1
echo "HELD_EXIT=$?"
CUDA_VISIBLE_DEVICES='' python -u $code/rnn_inversion_stage.py "$n2" > "$logs/rnn_variant_${s2}_seed${seed}_analysis.log" 2>&1
echo "ANALYSIS_EXIT=$?"
CUDA_VISIBLE_DEVICES='' python -u $code/rnn_driscoll_view.py "$n2" "$label" >> "$logs/rnn_variant_${s2}_seed${seed}_analysis.log" 2>&1
echo "VIEW_EXIT=$?"
python -u $code/rnn_two_task_fixed_points.py "$n2" 1 "_${s2}" > "$logs/rnn_two_task_fixed_points_${s2}_seed${seed}.log" 2>&1
echo "FP_EXIT=$?"
CUDA_VISIBLE_DEVICES='' python -u $code/rnn_response_ring_check.py "$n2" > "$logs/rnn_response_ring_check_${s2}_seed${seed}.log" 2>&1
echo "RING_EXIT=$?"
