# Held-input check of the paper's Fig. 2 network

Part of the two-task RNN study ([docs/two_task_rnn.md](../docs/two_task_rnn.md)).
It runs the published MemoryPro / MemoryAnti network of Driscoll, Shenoy and
Sussillo (2024, Fig. 2) from its weights and asks whether the ring of fixed
points that Fig. 2f-i draw in the Memory and Response periods is a ring of
attracting states when the input of the period simply stays on.

| File | Contents |
|---|---|
| `paper_network.py` | The trained network in NumPy, from `hp.json` and `model_params.npz`: the noise-free update of the paper's `LeakyRNNCell`, the read-out, the test trials of `delaygo_` and the performance of `get_perf`. No TensorFlow, and nothing of the paper's code is imported. |
| `held_input_check.py` | The check: the copy against the published performance and the stored fixed points, the same-stimulus cosine of the two tasks, the held Memory and Response input (20 s to 1000 s), a multi-start Newton search for the fixed points of the Response input, and the fixed points stored with the paper (their q, position, eigenvalues, and where a Newton search and a simulation take them). |
| `held_input_figure.py` | Figure of the Response period: state space with the stored and the exact fixed points, and the ring over time. |
| `convert_to_project_rnn.py` | The same network written as a `VanillaRNN` of this project, so the fixed-point solver and the figures of the RNNs trained here run on it. It keeps the 7 inputs of the two-task layout and stops if the converted network does not reproduce the NumPy copy on the test trials. |

## Data

The network and its fixed points are in the public bucket named in the README
of the paper's code (`aind-trained-networks`, no credentials needed). Any
folder works; this checkout keeps them inside the untracked clone of the
paper's code, `flexible_multitask/data/fig2/<network>/`:

```bash
NET=LeakyRNN_softplus_diag_2_tasks_256_n_rnn_lr7.0l2_w6.0_h6.0_delaygo_delayanti_0
URL=https://aind-trained-networks.s3.amazonaws.com/multitask_processed/fig2/$NET
mkdir -p flexible_multitask/data/fig2/$NET && cd flexible_multitask/data/fig2/$NET
for f in hp.json log.json model_params.npz; do curl -s --fail -O $URL/$f; done
# fixed points of the Memory (delay1) and Response (go1) periods at the two ends of
# the rule-input interpolation: step 0 is MemoryAnti, step 19 is 95 % MemoryPro
SUB=interp_tasks_small_init_mov/delayanti_delaygo/tol_q_e_6.0
mkdir -p $SUB
for f in go1_go1 delay1_delay1; do for s in 0 19; do
    curl -s --fail -o $SUB/delayanti_delaygo_${f}_x180.0_x180.0_step_$s.npz \
        $URL/$SUB/delayanti_delaygo_${f}_x180.0_x180.0_step_$s.npz
done; done
```

## Run

From the repository root. The downloaded files are data, so Python runs
isolated (`-I`); NumPy and Matplotlib are the only requirements. Logs and
figures go to the gitignored `twotasks_rnn/paper_network/`.

```bash
NET=flexible_multitask/data/fig2/LeakyRNN_softplus_diag_2_tasks_256_n_rnn_lr7.0l2_w6.0_h6.0_delaygo_delayanti_0
OUT=twotasks_rnn/paper_network
mkdir -p $OUT
python -I paper_network/held_input_check.py $NET | tee $OUT/held_input_check.log
python -I paper_network/held_input_figure.py $NET --out $OUT
```

The check takes about 14 minutes on four cores and the figure 2 minutes;
`--skip-search` leaves out the Newton searches (parts D and E) and finishes
in half a minute.

The fixed points with this project's solver, and their paper figures
(`convert_to_project_rnn.py` needs PyTorch and the project's modules; the
solve takes 11 minutes on eight cores and the rule-cue sweep 3 minutes;
both scripts stop on a node without a GPU unless given `--allow-cpu`):

```bash
python -I paper_network/convert_to_project_rnn.py $NET | tee $OUT/convert_to_project_rnn.log
python -u two_task_rnn/rnn_two_task_fixed_points.py 'delaygofamily_seed0_rnndriscoll+hidden256' 1 _driscoll
python -u two_task_rnn/rnn_two_task_interp_fixed_points.py 'delaygofamily_seed0_rnndriscoll+hidden256' _driscoll
for F in twotask_driscoll_fixed_points twotask_driscoll_fixed_points_3d \
         twotask_driscoll_interp_alpha_fixed_points_2d twotask_driscoll_interp_alpha_fixed_points_3d; do
    python figures/paper_plot.py --only $F
done
```

The variance partition of its trial states, which the paper figures
`twotask_variance_partition_settings` and `twotask_variance_partition_periods`
draw beside the MPNs (under a minute on a CPU):

```bash
python two_task_rnn/rnn_variance_partition.py
```

## Result (2026-12-14)

With the Response input left on, the output keeps an amplitude of 1.02 and
the ring of the 80 trial states 98 to 100% of its size for 20 s; the states
then drift along the ring and end on one (MemoryPro) or two (MemoryAnti)
stable fixed points after 1000 s. The exact fixed points are one or two
stable points and as many saddles on the ring (time constants 6 to 21 s) and
one point with two unstable directions off it. The fixed points stored with
the paper (q below 4e-6) are slow states of this ring: about half of those on
the ring have a largest eigenvalue slightly above 1, and with their input
held they drift a median of 0.05 ring sizes in 2 s and 0.5 in 20 s. The
Memory ring has the same structure, and its centre has two weakly unstable
directions (1.009 to 1.010). Numbers and the comparison with the networks
trained here are in [docs/two_task_rnn.md](../docs/two_task_rnn.md#the-papers-own-network).
