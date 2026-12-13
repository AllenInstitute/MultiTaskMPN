# Paper figure panels and their sources

Which `paper_plot.py` figure (and which analysis cache) each panel of the
composed paper figures comes from, with the details the captions leave out.
Figure 1 is covered in [docs/biology.md](biology.md).

## Figure 2: the single-task MPN on MemoryPro

Run: `ONETASK_ANAME = delaygo_seed395_hidden200+batch128+angle` (200 hidden
units, λ = 0.9 from `m_time_scale = 400` ms, L2 = 1e-4, η **trained**, final
value 1.21), trained on `delaygo` (MemoryPro) alone by
`one_task/one_task.py`; every cache below is written by
`one_task/one_task_analysis.py` into `onetask/<run>/` and drawn by
`python figures/paper_plot.py one_task`. Its settings differ from the
two-task example network's and from the current single-task script's; see
[Training settings of the single-task and two-task example networks](#training-settings-of-the-single-task-and-two-task-example-networks).

| Panel | Figure(s) | Cache | Notes |
|---|---|---|---|
| a | `onetask_example_trial` (`_input.png`, `_output.png`) | example-trial pickle | Inputs: fixation, modality 1 cos/sin, modality 2 cos/sin, rule cues; outputs: fixation and response cos θ / sin θ with their targets. The network drawing between them is hand-drawn. |
| b | `onetask_modulation_snapshot_single` (`onetask_emodulation_snapshot_single.png`, `onetask_hidden_snapshot_single.png`, each with a `_cbar.png`) | `modulation_snapshot_<run>.pkl` | Stimulus 1 at the middle of the response period (`t_mid_resp`): the effective modulation W ⊙ M (hidden × input) and the hidden-state vector, each on a symmetric scale clipped at the 99th percentile of its own values (W ⊙ M: ±0.091; hidden: ±0.77). The raw M of the same step saturates at the bound ±1, so a ±0.77 bar belongs to the hidden strip, not to the matrix. |
| c | `onetask_d_combine` (left) and `onetask_pc_cumvar` (right) | `d_combine_<run>.pkl` (`cross_period_dimensionality`) | Left: for each pair of periods, the fraction of the "Test" period's variance captured by the top two PCs fitted on the "Fit" period (`top_k = 2` in the pickle; exact SVD of the period's states, no centering), for hidden activity and W ⊙ M. Right: each period's own cumulative variance curve over 1–11 PCs, period colors as in the trial bar. |
| e–h | `onetask_grad_fixed_points_3d` (`_hidden.png`, top row; `_emodulation.png`, bottom row) | `fixed_points_grad_<run>.pkl` (+ `.pca.npz` sidecar) | Fixed points M* = F(M*; x) solved by gradient descent (`core/grad_fixed_points.py`) under each period's constant input for 64 stimulus angles, drawn as hidden(M*) and W ⊙ M*. x–y: the two-PC basis fitted on the memory-period ("longdelay") fixed points; z: the target cos-output of the point's stimulus (0 outside Response). Points colored by stimulus; grey points carry no stimulus identity: the Context panel's own solve (one point, all seeds alike) plus its memory-seeded ring and naive-seeded probes, the Memory panel's fixation-trajectory and naive probes (`_GRAD_FP_3D_OVERLAY_PROBES`). Black path: the recorded within-period trajectory of stimulus 0, anchored at the previous period's fixed point (×) and ending at this period's (arrowhead). Dashed ring: strict fixed points joined in stimulus order. Every candidate is drawn solid (`ONETASK_GRAD_FP_3D_SOLID_CANDIDATES = True`, as in the two-task 3D figures); convergence is reported by `onetask_interp_fixed_points` (residual per angle) and `onetask_fixed_point_classification`. In this run all context, memory and response candidates and the memory-seeded ring are strict fixed points (leak-normalized residual ≤ 0.01), 20 of the 64 stimulus-period candidates are approximate (0.011–0.043) and the random-seeded probes do not converge (0.11). The hidden row's x–y content is rotated 90° (`_rotate_hidden_3d_content`). |
| color wheel | `onetask_stimulus_colorwheel` | none | The stimulus-direction colors (`stim_color`). |
| i | `onetask_show` | `show_<run>.pkl` (`plot_trajectory_by_index`) | Stimuli 5 and 2. Each trace is the cos-output readout row applied to the modulated layer's linear response to one input component, `y_cos · (W + W ⊙ M(t)) · W_input x_component(t)`: the fixation input (grey), the rule input plus the layer bias (orange) and their sum (blue). The drawing of the two input pathways is hand-drawn. |

Composition notes: the composed figure has no panel d. Its fixed-point
panels were rendered before `_period_display` mapped the pickles' "Delay"
period to "Memory"; the current figures title that period "Memory" and label
the basis "Memory PC", matching the trial bars and
[SCHEME.md](../SCHEME.md).

## Training settings of the single-task and two-task example networks

The single-task figures (`ONETASK_ANAME`, seed 395) and the two-task figures
(`TWOTASK_ANAME = delaygofamily_seed21_reg1e3+hidden200`) are drawn from
networks of one architecture trained with different settings. The values
below were read on 2026-12-12 from the two checkpoints (`savednet_<run>.pt`:
`net_params`, `train_params`, `state_dict`) and their parameter files.

| Setting | Single-task, seed 395 | Two-task, seed 21 |
|---|---|---|
| Tasks | `delaygo` (MemoryPro) | `delaygo` + `delayanti` (MemoryPro, MemoryAnti) |
| Layers | 6 inputs → 200 (linear, trainable, no bias) → 200 hidden (tanh, bias) → 3 outputs (no bias) | the same, with 7 inputs (one more rule cue) |
| Plasticity | multiplicative, `hebb_assoc`, M bounded to [−1, 1], `M_init` = 0 | the same |
| η | scalar, **trained** (`eta_train = True`), final value 1.207 | scalar, **fixed** at 1.0 |
| λ | **0.9** (`m_time_scale` = 400 ms), fixed | **0.99** (`m_time_scale` = 4000 ms), fixed |
| Weight L2 (`reg_lambda`) | **1e-4** | **1e-3** |
| Activity L2 | on, same coefficient (1e-4) | on, same coefficient (1e-3) |
| Training length (`n_datasets`) | 3000 | 6000 |
| Learning-rate schedule | ReduceLROnPlateau, factor 0.95, patience 30 | ReduceLROnPlateau, factor 0.5, patience 10 |

Shared by both: learning rate 1e-3, batch 128, gradient clip 10, MSE loss,
no input noise (`sigma_x` = 0), Δt = 40 ms.

- **Regularization.** `weight_reg = "L2"` adds `reg_lambda · Σ w² / 2` over
  the parameters with "W" in their name, and `activity_reg = "L2"` adds
  `reg_lambda · mean(h²)` (`net_helpers.compute_loss`). One coefficient
  drives both terms; the `L21e4` / `reg1e3` tag of a run name is that
  coefficient.
- **η of seed 395.** `one_task.py` set `eta_train = True` when seeds 395 and
  777 were trained (2026-06-04) and has set it to `False` since commit
  `531a665` (2026-06-19); every later single-task run has η fixed at 1.0. The
  README's statement that the single-task script keeps η fixed describes the
  current script, not the network the single-task figures are drawn from: a
  Methods text for Figure 2 has to say that η was learned, or the figures
  have to be redrawn from a fixed-η run.
- **Comparing the two.** Figures that exist for both networks (for example
  `onetask_d_combine` and `twotask_d_combine`, both the top two PCs without
  centering) differ in λ, L2 and η as well as in the number of tasks, so a
  difference between them cannot be attributed to the second task alone.

Saved single-task runs (`onetask/`; all 200 hidden units, λ = 0.9; the date
is that of the parameter file):

| Runs | Date | η | L2 | `n_datasets` | Analysis |
|---|---|---|---|---|---|
| seed 395 (no L2 tag) | 2026-06-04 | trained, 1.207 | 1e-4 | 3000 | complete; the paper figures |
| seed 777 (no L2 tag) | 2026-06-04 | trained, 1.185 | 1e-4 | 3000 | folder without the cross-period PCA cache |
| seed 865 (no L2 tag) | 2026-07-14 | fixed, 1.0 | 1e-4 | 500 | folder without the cross-period PCA cache |
| seeds 114, 153, 429 (`L21e3`) | 2026-07-15 to 16 | fixed, 1.0 | 1e-3 | 5000 | folders without the cross-period PCA cache |
| seeds 501, 569, 719 (`L21e2`) | 2026-07-15 to 16 | fixed, 1.0 | 1e-2 | 5000 | folders without the cross-period PCA cache |
| seeds 458, 825, 985 (`L21e4`, `+morestimulus`) | 2026-07-21 to 22 | fixed, 1.0 | 1e-4 | 10000 | none |

The three runs without an L2 tag are therefore not one cohort: only seed 777
shares seed 395's settings, and seed 865 has a fixed η and a sixth of the
training. No fixed-η run with seed 395's L2 and training length exists.

All twelve were trained when `one_task.py` still wrote the recorded states
(`param_<run>_result.npz`, 2 to 3 GB each).
`one_task/migrate_one_task_traces.py` rebuilt the network of each monitored
stage from them (`stages_<run>.pt`, 76 MB for the twelve), which is what
`one_task_analysis.py` reads now; the rebuilt networks reproduce the recorded
hidden activity and modulation to within 1e-5. The trace files were deleted
on 2026-12-12 after that check. Three points for a later review:

- **Test trials.** A checkpoint of that time holds no task seed, so the
  stages file of these runs carries the test trials the states were recorded
  on. A run trained from now on draws its test trials from its task seed.
- **η per stage of seeds 395 and 777.** The trace files did not record the
  learned η of each stage. It was solved from the first modulation update of
  the recorded trials (seed 395: 1.000, 0.999, 0.993, 1.036, 1.122, 1.207
  over the six stages).
- **Which network is "final".** The per-stage analyses, and every cache of
  Figure 2 except the fixed points, read the last snapshot, taken before the
  update of the last training dataset (η = 1.20722 for seed 395); the
  fixed-point sections read the final checkpoint (η = 1.20726). The two-task
  analysis reads the final checkpoint for both. The long-period trials
  (`long_fixed_points_<run>.pkl`) are now drawn from the run's seed; before,
  each analysis drew new ones.

Saved two-task runs (`twotasks/`): seeds 21 (2026-06-30), 593, 597, 613, 665
and 922 (2026-09-20) have identical parameter files (η fixed at 1.0,
λ = 0.99, L2 = 1e-3). Only seed 21 has been analyzed by
`two_task_analysis.py`; the other five hold the checkpoint and the stage
snapshots only. All six were trained when `two_task.py` still wrote a state
bundle; `two_task/migrate_two_task_bundles.py` rebuilt their stage snapshots
from it (`stages_*.pt`, with the bundle's test trials and its training loss
and accuracy at the monitored stages), which is what the analysis reads now.
The bundles were deleted on 2026-12-12, after the rebuilt networks were
checked against the states they recorded (largest difference 1.5e-5).

Seed 21's analysis caches (2026-09-20, the ones the two-task figures are
drawn from) predate this change and have not been regenerated. They took the
final-stage states from the last snapshot and the weights from the final
checkpoint, one update later; the current analysis takes both from the final
checkpoint. A rerun in a scratch folder moved a cell of the hidden
cross-period variance (`d_combine`) by at most 0.027 (4 of 64 cells by more
than 0.01, correlation between the two matrices 0.99985), a modulation cell
by at most 0.005 and a W ⊙ M cell by at most 0.020. With the last snapshot
in place of the final network, the same rerun reproduced the caches to float
precision.
