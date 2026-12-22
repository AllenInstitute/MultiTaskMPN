# Paper figure panels and their sources

Which `paper_plot.py` figure (and which analysis cache) each panel of the
composed paper figures comes from, with the details the captions leave out.
Figure 1 is covered in [docs/biology.md](biology.md). The composed figures
themselves are in `ready_figure/`;
[ready_figure/README.md](../ready_figure/README.md) links every panel of the
current ones (Figures 2 to 6) to its `paper_plot.py` function, its cache and
the network it was drawn from.

## Figure 2: the single-task MPN on MemoryPro

Run: `ONETASK_ANAME = delaygo_seed952_L21e3+hidden200+batch128+angle+twotasksetting`
(200 hidden units, λ = 0.99 from `m_time_scale = 4000` ms, L2 = 1e-3, η
fixed at 1.0), trained on `delaygo` (MemoryPro) alone by
`one_task/one_task.py --two-task-setting`; every cache below is written by
`one_task/one_task_analysis.py --fp-settle-ms 100000 --fp-plateau-window 5000`
into `onetask/<run>/` and drawn by `python figures/paper_plot.py one_task`.
Its training settings are those of the two-task example network. Until
2026-12-20 the constant named `delaygo_seed395_hidden200+batch128+angle`
(λ = 0.9, L2 = 1e-4, η trained), which the composed figure was assembled
from; see
[Training settings of the single-task and two-task example networks](#training-settings-of-the-single-task-and-two-task-example-networks)
for the two networks and
[the change of 2026-12-20](#the-single-task-paper-figures-since-2026-12-20)
for how seed 952 was chosen and what differs in its figures. The run's
example trial has Context to 600 ms, Stimulus to 2120 ms, Memory to 3280 ms
and Response to 3840 ms.

| Panel | Figure(s) | Cache | Notes |
|---|---|---|---|
| a | `onetask_example_trial` (`_input.png`, `_output.png`) | example-trial pickle | Inputs: fixation, modality 1 sin/cos, modality 2 sin/cos, rule cues; outputs: fixation and response sin θ / cos θ with their targets. The network drawing between them is hand-drawn. |
| b | `onetask_modulation_snapshot_single` (`onetask_emodulation_snapshot_single.png`, `onetask_hidden_snapshot_single.png`, each with a `_cbar.png`) | `modulation_snapshot_<run>.pkl` | Stimulus 1 at the middle of the response period (`t_mid_resp`): the effective modulation W ⊙ M (hidden × input) and the hidden-state vector, each on a symmetric scale clipped at the 99th percentile of its own values (W ⊙ M: ±0.065; hidden: ±0.65). The raw M of the same step has 7% of its entries at the bound ±1, so its own scale is ±1; a ±0.65 bar belongs to the hidden strip, not to the matrix. |
| c, d | `onetask_d_combine` (c) and `onetask_pc_cumvar` (d) | `d_combine_<run>.pkl` (`cross_period_dimensionality`) | c: for each pair of periods, the fraction of the "Test" period's variance captured by the top two PCs fitted on the "Fit" period (`top_k = 2` in the pickle; exact SVD of the period's states, no centering), for hidden activity and W ⊙ M. d: each period's own cumulative variance curve over 1–11 PCs, period colors as in the trial bar. |
| e–h | `onetask_grad_fixed_points_3d` (`_hidden.png`, top row; `_emodulation.png`, bottom row) | `fixed_points_grad_<run>.pkl` (+ `.pca.npz` sidecar) | Fixed points M* = F(M*; x) solved by gradient descent (`core/grad_fixed_points.py`) under each period's constant input for 64 stimulus angles, drawn as hidden(M*) and W ⊙ M*. x–y: the two-PC basis fitted on the memory-period ("longdelay") fixed points; z: the target cos-output of the point's stimulus (0 outside Response). Points colored by stimulus; grey points carry no stimulus identity: the Context panel's own solve (one point, all seeds alike) plus its memory-seeded ring and its trajectory- and naive-seeded probes, the Memory panel's fixation-trajectory and naive probes and the Response panel's own trajectory- and naive-seeded probes (`_GRAD_FP_3D_OVERLAY_PROBES`). Black path: the recorded within-period trajectory of stimulus 0, from the state the trial is in when the period begins (×, the last recorded frame of the previous period; the first panel starts at its own first frame) to this period's fixed point (arrowhead); a figure drawn before 2026-12-17 starts the path at the previous period's fixed point. Dashed ring: strict fixed points joined in stimulus order. Every candidate is drawn solid (`ONETASK_GRAD_FP_3D_SOLID_CANDIDATES = True`, as in the two-task 3D figures); convergence is reported by `onetask_interp_fixed_points` (residual per angle) and `onetask_fixed_point_classification`. In this run every candidate of the four periods and of the memory-seeded ring is a strict fixed point (leak-normalized residual at most 2e-7; the solve starts from settled states), and the trajectory- and naive-seeded probes do not converge (residual 0.04 to 0.66; one Response trajectory-seeded candidate of 64 does, to an unstable point). The 64 angles end in 64 distinct Stimulus points, 19 Memory points and 14 Response points, so the Memory panel shows 19 points and the Response panel 14 vertical columns: the candidates of a column share x–y and differ in z, which is the target of each candidate's stimulus, not the network's output. The hidden row's x–y content is rotated 90° (`_rotate_hidden_3d_content`). |
| color wheel | `onetask_stimulus_colorwheel` | none | The stimulus-direction colors (`stim_color`). |
| i | `onetask_show` | `show_<run>.pkl` (`plot_trajectory_by_index`) | Stimuli 5 (225°) and 2 (90°). Each trace is the sin θ readout row applied to the modulated layer's linear response to one input component, `y_sin · (W + W ⊙ M(t)) · W_input x_component(t)`: the fixation input (grey), the rule input plus the layer bias (orange) and their sum (blue). In this run the sum stays between +0.03 and +0.10 until the response period and is −0.79 (stimulus 5) and +1.16 (stimulus 2) in it. The drawing of the two input pathways is hand-drawn. |

Composition notes: the composed figure (`ready_figure/fig2.png` of 2026-12-21)
was assembled from the renders of seed 395, so its panels are not the ones
`paper_plot.py` draws now (seed 952; the run-specific numbers in the table
above are those of seed 952). What differs between the two, panel by panel,
is in [ready_figure/README.md](../ready_figure/README.md#figure-2-fig2png).

## Training settings of the single-task and two-task example networks

Until 2026-12-20 the single-task figures were drawn from seed 395
(`delaygo_seed395_hidden200+batch128+angle`), a network of the two-task
example network's architecture (`delaygofamily_seed21_reg1e3+hidden200`)
trained with different settings; the composed Figure 2 comes from it. The
table below compares those two networks; its values were read on 2026-12-12
from the two checkpoints (`savednet_<run>.pt`: `net_params`, `train_params`,
`state_dict`) and their parameter files. Since 2026-12-20 `ONETASK_ANAME`
names seed 952 of the
[single-task networks with the two-task settings](#single-task-networks-with-the-two-task-settings),
whose settings are those of the table's two-task column (its parameter file
gives `m_time_scale` = 4000 ms, L2 = 1e-3, 6000 datasets and 60 validation
batches, its checkpoint η = 1.0 and λ = 0.99), so the two example networks
now differ in the trained tasks and the seed only.

**Which network `paper_plot.py` draws now.** `TWOTASK_ANAME` and
`TWOTASK_ATTRACTOR_ANAME` name the standard network
`delaygofamily_seed21_reg1e3+hidden200` again since 2026-12-16, and
`python figures/paper_plot.py two_task` draws it. On 2026-12-15 and
2026-12-16 they named `delaygofamily_seed7_mpnw1e6a01+hidden200`: the
two-task MPN trained with the weight L2 at 1e-6 and the activity L2 at 0.1,
every other setting as in the two-task column of the table below
([docs/two_task_rnn.md](two_task_rnn.md#the-mpn-under-the-two-penalties-of-the-paper-setting-rnn)).
That network and seed 8 of its setting were deleted on 2026-12-19, and the
setting was trained again on the seeds of the ten standard networks, each
analyzed from settled states
([the cohort of ten](two_task_rnn.md#the-cohort-of-ten-solved-from-settled-states));
the two-task figures have not been drawn for one of the ten. With both
constants set to the seed 7 network the figures differed as follows:

- `twotask_d_combine_seeds` showed the two runs of its setting (seeds 7 and
  8), not the ten runs of the standard setting described
  [below](#the-cross-period-variance-across-the-two-task-runs-twotask_d_combine_seeds).
- `twotask_fixed_point_stability` was not drawn: it draws the strict fixed
  points of the dense solver, that network had none, and the figure stops
  with an error while the rest of the mode is drawn.
- `twotask_grad_fixed_points`, its 3D version and
  `twotask_fixed_point_classification` showed candidates that are not fixed
  points (the solve started at the end of the trial periods; the analysis
  rerun with `--fp-settle-ms` starts it from settled states, see the link
  below). The network's fixed points were those of the interpolation pass
  (`twotask_interp_fixed_points`, `twotask_interp_alpha_fixed_points_2d` and
  `_3d`); see
  [the record of the two deleted networks](two_task_rnn.md#fixed-points-of-seeds-7-and-8-deleted-networks).
  In the Response row of the 3D version the 64 candidates formed a vertical
  line: they lay on one point of the x-y plane, and z is the target cos θ of
  each candidate's stimulus, not the network's output. It was not a ring.
- `twotask_training_loss` was drawn for that network (the ten networks of
  the setting have the training history it reads); it is skipped for the
  standard runs, which have none
  ([below](#training-loss-of-the-two-task-network-twotask_training_loss)).

Since 2026-12-17 the dense fixed-point figures of seed 21
(`twotask_grad_fixed_points`, its 3D version,
`twotask_fixed_point_classification`, `twotask_fixed_point_stability`) are
drawn from a solve that starts at settled states
(`two_task_analysis.py --fp-settle-ms 100000`), see
[the rerun of 2026-12-17](#the-full-analysis-of-2026-12-17) below.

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
  current script, not seed 395: a Methods text for a Figure 2 built from
  seed 395 has to say that η was learned. The figures are drawn from a
  fixed-η run since 2026-12-20 (seed 952).
- **Comparing the two.** Figures that exist for both networks (for example
  `onetask_d_combine` and `twotask_d_combine`, both the top two PCs without
  centering) differed in λ, L2 and η as well as in the number of tasks while
  the single-task ones came from seed 395, so a difference between them
  could not be attributed to the second task alone. Five single-task
  networks trained with the two-task column's settings exist since
  2026-12-20 ([below](#single-task-networks-with-the-two-task-settings)),
  and the single-task figures are drawn from one of them, seed 952.

Saved single-task runs (`onetask/`; all 200 hidden units; λ = 0.9 except in
the last row, where it is 0.99; the date is that of the parameter file):

| Runs | Date | η | L2 | `n_datasets` | Analysis |
|---|---|---|---|---|---|
| seed 395 (no L2 tag) | 2026-06-04 | trained, 1.207 | 1e-4 | 3000 | complete; the paper figures until 2026-12-20 |
| seed 777 (no L2 tag) | 2026-06-04 | trained, 1.185 | 1e-4 | 3000 | folder without the cross-period PCA cache |
| seed 865 (no L2 tag) | 2026-07-14 | fixed, 1.0 | 1e-4 | 500 | folder without the cross-period PCA cache |
| seeds 114, 153, 429 (`L21e3`) | 2026-07-15 to 16 | fixed, 1.0 | 1e-3 | 5000 | folders without the cross-period PCA cache |
| seeds 501, 569, 719 (`L21e2`) | 2026-07-15 to 16 | fixed, 1.0 | 1e-2 | 5000 | folders without the cross-period PCA cache |
| seeds 458, 825, 985 (`L21e4`, `+morestimulus`) | 2026-07-21 to 22 | fixed, 1.0 | 1e-4 | 10000 | none |
| seeds 174, 181, 952, 974, 999 (`L21e3`, `+twotasksetting`) | 2026-12-20 | fixed, 1.0 | 1e-3 | 6000 | complete, fixed points solved from settled states; seed 952: the paper figures |

The three runs without an L2 tag are therefore not one cohort: only seed 777
shares seed 395's settings, and seed 865 has a fixed η and a sixth of the
training. No fixed-η run with seed 395's L2 and training length exists.

The twelve runs of the first six rows were trained when `one_task.py` still
wrote the recorded states (`param_<run>_result.npz`, 2 to 3 GB each).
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
and 922 (2026-09-20) and 353, 487, 591 and 800 (2026-12-13) have identical
parameter files (η fixed at 1.0, λ = 0.99, L2 = 1e-3). All ten have the
full analysis of `two_task_analysis.py` since 2026-12-17
([below](#the-full-analysis-of-2026-12-17)); until then seed 21 had it and
the other nine had been analyzed on 2026-12-13 with `--no-fixed-points`, so
their folders held every cache but the fixed points (the figure across
runs,
[`twotask_d_combine_seeds`](#the-cross-period-variance-across-the-two-task-runs-twotask_d_combine_seeds),
reads their `d_combine` caches). The six runs of June and September were
trained when `two_task.py` still wrote a state bundle;
`two_task/migrate_two_task_bundles.py` rebuilt their stage snapshots
from it (`stages_*.pt`, with the bundle's test trials and its training loss
and accuracy at the monitored stages), which is what the analysis reads now.
The bundles were deleted on 2026-12-12, after the rebuilt networks were
checked against the states they recorded (largest difference 1.5e-5). The
four runs of 2026-12-13 were trained by the current script
(`two_task.py --n-trials 4`, one process, so they share a task seed); it
saves the stage snapshots itself, and the analysis draws their test trials
from that task seed.

Seed 21's analysis caches other than the fixed points were regenerated on
2026-12-13 with the current analysis (`two_task_analysis.py --aname
delaygofamily_seed21_reg1e3+hidden200 --no-fixed-points`) and the two-task
figures were redrawn from them. The caches of 2026-09-20 that they replace
took the final-stage states from the last snapshot and the weights from the
final checkpoint, one update later; the current analysis takes both from the
final checkpoint. Before the rerun, a scratch run with the last snapshot in
place of the final network had reproduced the old caches to float precision,
so the differences below come from that choice. For a later review:

- **Size of the change.** A cell of the hidden cross-period variance
  (`d_combine`) moved by at most 0.027 (correlation between the old and the
  new matrix 0.99985), a modulation cell by at most 0.005 and a W ⊙ M cell
  by at most 0.020; the cumulative PC variance (`pc_cumvar`) by at most
  0.002; the PCA trajectories (`m_pca_normal`) by at most 2.5% of their
  largest coordinate (correlation at least 0.9999); the modulation magnitude
  by at most 0.4% of its largest mean. The weight-pruning accuracies
  (`w_hurt`) are identical.
- **Fixed points.** `fixed_points_grad_*` and `interp_fixed_points_*`
  stayed the solves of 2026-09-20 (about ten hours) until 2026-12-17; they
  read the final checkpoint and their own trials in the old and the new
  analysis.
  `fixed_point_classification_*` was rebuilt from them and is identical, and
  the eighteen fixed-point figures are pixel-identical to the previous ones.
- **"Diff Stim" curves of `attractor_first`.** Their trial pairs are drawn
  without a seed, so these two curves change with every run at every stage
  (here by up to 0.025 in the mean and in the standard deviation). The "Same
  Stim" and "Same Resp" curves are unchanged in the over-learning panel,
  where every stage is a snapshot, and moved by at most 0.003 in the
  post-training panel.
- **Files the rerun did not touch.** `m_pca_attractor_cycle_*` and
  `m_pca_ring_ALL_*` in the run folder (2026-09-20) come from a section that
  commit `e99e016` removed from the analysis; a `--no-fixed-points` run does
  not clear the folder, so they remained until the full rerun of 2026-12-17
  cleared it. No figure reads them.
- **dPCA.** The stimulus component of `dpca_*.pkl` changed sign (correlation
  −0.9999 with the old one); the sign of a component is arbitrary and no
  paper figure reads this cache.

### The full analysis of 2026-12-17

The ten runs were analyzed again in full on 2026-12-16 and 2026-12-17 with
the dense solver started from settled states (`two_task_analysis.py --aname
<run> --fp-settle-ms 100000`; results and timing in
[docs/two_task_rnn.md](two_task_rnn.md#the-ten-standard-networks-solved-from-settled-states)).
A full run clears the run's folder and rewrites every cache, and the
two-task figures were redrawn (`python figures/paper_plot.py two_task`).
These runs ran every synthesized-seed probe for all of its Adam steps; the
analysis now stops those probes on a loss plateau (`--fp-plateau-window`,
default 5000; 0 gives the setting of these runs), which found the same
fixed points on the three rules it was checked on (see the link above).
For seed 21:

- **Dense fixed points.** `fixed_points_grad_*` hold 64 of 64 strict fixed
  points in every period of both tasks, where the solve of 2026-09-20 from
  the period ends had 0 to 43. The nine figures drawn from them changed:
  every period point is a filled marker; the Memory and Response panels
  show the 15 and the 8 or 9 distinct points the 64 angles end in, where
  they showed a ring of 64 candidates; the Context point lies on the Memory
  ring, where the unconverged candidate of the old solve lay at its centre;
  the classification and stability figures count every period point as
  stable but 1 unstable (MemoryPro) and 4 marginal (MemoryAnti) Stimulus
  points. The files of 2026-09-20 are kept in
  `twotasks_rnn/dense_unsettled/`, the 36 two-task figures as they were
  before the rerun in its `paper_plot_before/`.
- **Start of the drawn paths.** The path of the exemplar stimulus in a
  panel of `twotask_grad_fixed_points` and `twotask_grad_fixed_points_3d`
  starts at the state the trial is in when the period begins (×, the last
  recorded frame of the period before) and ends at the period's own fixed
  point (arrowhead). It started at the fixed point of the period before
  until 2026-12-17, which the settled solve moved onto the Memory ring for
  the Context period, although the trial enters the Stimulus period at the
  centre of the ring (see
  [the record of the ten networks](two_task_rnn.md#the-ten-standard-networks-solved-from-settled-states)).
  The six figures and the two of the published network
  (`twotask_driscoll_fixed_points`, `_3d`) were redrawn with `--only`; the
  one-task figures of the same renderers were redrawn on 2026-12-20, from
  seed 952.
- **Interpolation pass.** `interp_fixed_points_*` was solved again and
  reproduces the solve of 2026-09-20: the same count of strict fixed points
  at every mixture and period, the points within 0.003 ring radii (Context:
  6e-4 of the norm). Its eight figures were redrawn from those points.
- **Other caches.** `cancel`, `d_combine`, `m_pca_normal`,
  `modulation_magnitude`, `pc_cumvar`, `w_gram_matrix`, `w_hurt` and
  `w_stim_corr` equal those of 2026-12-13 to a relative difference of at
  most 1e-5 (this run computed them on a GPU). As at every run, the "Diff
  Stim" curves of `attractor_first` and the random-direction control of
  `outputsubspace_cancel` (0.8%) were drawn anew; `dpca` moved by 0.4%.
  Of the 36 figures 11 are byte-identical to the previous ones.
- **Across runs.** The values of `twotask_d_combine_seeds` printed at the
  redraw are those of the table below.
- **Files removed.** The `m_pca_attractor_cycle_*` and `m_pca_ring_ALL_*`
  files of 2026-09-20 (copies in `twotasks_rnn/dense_unsettled/`).

### Single-task networks with the two-task settings

`one_task.py --two-task-setting` trains the single-task network (MemoryPro
alone) with the training settings of the two-task column of the table
above: λ = 0.99 (`m_time_scale` = 4000 ms), L2 = 1e-3, 6000 datasets, the
learning-rate schedule with factor 0.5 and patience 10, and 60 validation
batches. η is fixed at 1.0 in both scripts. A test
(`test/test_training_seed_growth.py`) compares the parameters the option
gives with those of `two_task.py`: they are equal but for the rule. The L2
tag is the only training setting in a single-task run name, so these runs
end in `+twotasksetting` and are not counted with seeds 114, 153 and 429
(`L21e3`, λ = 0.9).

Five networks were trained and analyzed on 2026-12-20 (seeds 174, 181, 952,
974 and 999, drawn at random; one GPU job per network, logs in
`log/one_task_two_task_setting/seed<S>.log`):

```bash
python one_task/one_task.py --two-task-setting --seed <S>
python one_task/one_task_analysis.py --fp-settle-ms 100000 --fp-plateau-window 5000 \
    --aname delaygo_seed<S>_L21e3+hidden200+batch128+angle+twotasksetting
```

- **Analysis options.** `--fp-settle-ms` and `--fp-plateau-window` were
  added to `one_task_analysis.py` for these runs. They are the solver's
  `settle_ms` and `plateau_window`, as in `two_task_analysis.py`. With
  λ = 0.99 the state at the end of a trial period is far from where the
  held input takes it: the two-task seed 21 had 0 to 43 of 64 strict fixed
  points a period in a solve from the period ends
  ([above](#the-full-analysis-of-2026-12-17)).
- **The settle time follows the run.** A full analysis clears the run's
  folder and solves again, and the scripts without `--aname` and the two
  pipeline scripts analyze runs without naming a settle time. So both
  analysis scripts choose it by the run's modulation time constant when
  `--fp-settle-ms` is not given (`resolve_settle_ms` in
  `core/grad_fixed_points.py`): 0 at 400 ms, the solve of the earlier
  single-task runs, and 100000 at 4000 ms, the solve of these runs and of
  the two-task runs. A run with another time constant is not analyzed
  without a value and keeps its folder. Until this change the default was
  0 in both scripts, and an analysis without the option would have
  replaced the settled fixed points of the five runs and of the twenty
  two-task runs with a solve from the period ends. `--fp-plateau-window`
  still defaults to 0 in `one_task_analysis.py` (5000 in
  `two_task_analysis.py`): without it the synthesized-seed probes of a
  single-task run take all 500,000 steps of `--fp-steps`; the probes
  seeded from the period states never use it.
- **Training.** In all five the validation accuracy is 1.00 at the first
  monitored point (batch 100) and at the last. One or two of the 60
  monitored points of a run lie below 1.00 (the lowest: 0.61, seed 999 at
  batch 3300). The validation loss at the last point is 6.4e-3 to 9.4e-3.
- **Fixed points.** Every period of every network has 64 of 64 strict fixed
  points, all of them stable, and so does the memory-seed probe of the
  Context input. The held input brings all 64 states to the criterion before
  the optimizer starts.
- **Discrete Memory and Response points.** The 64 angles end in 64 distinct
  points with the stimulus on, in 11 to 19 points in the Memory period and
  in 8 to 14 in the Response period (neighbours around the ring within 0.01
  ring radii count as one point, `distinct_points` of
  `two_task_rnn/mpn_fixed_point_comparison.py`). The ten two-task networks
  of the same settings have 13 to 23 and 8 to 16
  ([docs/two_task_rnn.md](two_task_rnn.md#the-ten-standard-networks-solved-from-settled-states)).
  Seed 395 has 41 and 20, but in a solve from the period ends (44 of its 64
  Stimulus candidates are strict fixed points), so that count is not
  comparable.
- **Synthesized-seed probes.** As in the two-task networks, few of their
  candidates are fixed points: 0 to 7 of 64 a probe, all unstable.
- **Timing.** Training took 20 min on an L40S and 40 to 41 min on an RTX
  8000, the analysis 13 min and 19 to 21 min (8 CPUs each).

#### The single-task paper figures since 2026-12-20

`ONETASK_ANAME` names seed 952 of these five since 2026-12-20, so
`python figures/paper_plot.py one_task` draws the single-task figures from a
network with the training settings of the two-task example network. For a
later review:

- **How seed 952 was chosen.** The single-task figures were rendered for
  each of the five networks
  (`log/one_task_two_task_setting/figure_check/seed<S>/`) and looked at. It
  is a pick for legibility, not a typical run: seed 952 has the most
  distinct fixed points to draw, spread around the whole ring in the hidden
  and in the W ⊙ M plane.

  | Seed | Memory points | Response points | Example trial: Stimulus, Memory, Response start (ms) | Sum of the two components of `onetask_show` before the response |
  |---|---|---|---|---|
  | 174 | 11 | 8 | 520, 1560, 2920 | −0.11 to +0.04 |
  | 181 | 19 | 9 | 440, 680, 1480 | −0.03 to +0.03 |
  | 952 | 19 | 14 | 600, 2120, 3280 | +0.03 to +0.10 |
  | 974 | 12 | 10 | 320, 1360, 1720 | −0.02 to +0.03 |
  | 999 | 17 | 12 | 560, 1720, 2800 | −0.01 to +0.02 |

  The price is in `onetask_show`: the sum of the fixation and the rule
  component sits slightly above zero until the response period, where seeds
  181, 974 and 999 hold it within 0.03 of zero. The test trials of a run are
  drawn from its task seed, so the period lengths of the example trial
  differ between the runs.
- **Fixed-point figures against those of seed 395.** Every candidate of the
  four periods is a strict fixed point (seed 395: 44 of the 64 Stimulus
  candidates), and the Memory and Response panels show 19 and 14 distinct
  points where seed 395 had 41 and 20 in its solve from the period ends. In
  the Response panel of the 3D figures the candidates of one point form a
  vertical column (row e–h of the
  [panel table](#figure-2-the-single-task-mpn-on-memorypro)).
- **Stability figure.** `onetask_fixed_point_stability` draws strict fixed
  points only, so its panels of the trajectory- and naive-seeded probes are
  empty but for the one Response trajectory-seeded point.
- **RNN control.** The mode run skipped `onetask_rnn_fixed_points_3d`: the
  fixed-point pickle of the single-task RNN had no PCA sidecar. The sidecar
  was written with `python core/fixed_point_pca.py <pickle>`, which leaves
  the pickle unchanged, and the figure drawn with `--only`.
- **Folder.** A mode run clears `paper_plot/`, so the 38 two-task figures of
  seed 21 that were in it are gone; `python figures/paper_plot.py two_task`
  draws them again. The 32 single-task figures were cleared in turn by the
  `multiple_tasks` run of 2026-12-21; `python figures/paper_plot.py one_task`
  draws them again.

## The cross-period variance across the two-task runs (`twotask_d_combine_seeds`)

`twotask_d_combine` shows one network, a heatmap each for the hidden
activity, the modulation M and the effective modulation W⊙M.
`twotask_d_combine_hidden_effmod` is that figure with the hidden and
effective-modulation panels only (the same pickle, color scale and cell
size; 5.6 in wide where the three panels take 8.4 in).

`twotask_d_combine_seeds` (mode
`two_task`) shows the same matrices over every run trained with the setting
of `TWOTASK_ANAME` that holds a `d_combine_<run>.pkl` cache, each run on its
own test trials, in the layout of `twotask_d_combine`: one heatmap per
representation. A cell is the share of the row period's variance held by
the top two PCs of the column period; it is colored by the mean over the
runs and holds two numbers, that mean and under it the standard deviation
over the runs (sample SD). The cells are 0.38 in wide to hold the numbers
(0.2 in in `twotask_d_combine`), which makes the figure 11.3 in wide.

Until 2026-12-19 the figure was a dot plot of three numbers per run, the
means of a run's matrix over the cells of three pair types with the
diagonal left out: the same task in another period (24 cells), the other
task in the same period (8 cells) and the other task in another period (24
cells). Those means are still printed when the figure is drawn, and the
table and the reading below are about them.

- **Which runs.** The cohort is found by name (`TWOTASK_ANAME` with any
  seed), so the figure, its file name and its values stay the same when the
  other two-task figures are pointed at another seed of that setting (a run
  of another setting brings its own cohort). A run without the cache is
  named in the log and left out;
  `two_task_analysis.py --aname <run> --no-fixed-points` writes the cache
  (about 15 minutes on four CPUs). The figure is not drawn when the caches
  do not list the same periods in the same order.
- **Values** (range of the ten runs of the standard setting, printed when
  the figure is drawn):

| Mean over the pair type | Hidden | Modulation | Eff. modulation |
|---|---|---|---|
| Same task, other period | 0.40 to 0.55 | 0.71 to 0.82 | 0.34 to 0.40 |
| Other task, same period | 0.59 to 0.66 | 0.01 to 0.07 | 0.08 to 0.16 |
| Other task, other period | 0.33 to 0.45 | 0.00 to 0.04 | 0.05 to 0.10 |
| Runs with "same task" above "same period" | 0 of 10 | 10 of 10 | 10 of 10 |

- **Reading.** In every run the hidden activity of a period is shared
  between the two tasks more than a task's hidden activity is shared between
  its periods, and the modulation is the reverse. The hidden difference is
  the small one (0.05 to 0.20; 0.05 in seed 665). Ten runs in one direction
  give p = 0.002 in an exact two-sided signed-rank test, the smallest value
  ten runs allow, in each representation; the figure carries no
  significance mark.
- **SD of a cell** (the ten runs on their own trials, printed when the
  figure is drawn). The median SD of the 64 cells is 0.049 in the hidden
  activity, 0.025 in the modulation and 0.033 in the effective modulation.
  It is above 0.1 in 7 hidden cells (largest 0.18: Pro Context in the Pro
  Response PCs), in 2 modulation cells (0.10: a task's Stimulus in its
  Context PCs) and in 4 effective-modulation cells (largest 0.13). Twelve
  of these 13 cells are in a Context row or column; the other is the hidden
  Pro Memory in the Pro Response PCs (0.12).
- **Signal-to-noise ratio of a cell** (`twotask_d_combine_seeds_snr`, mode
  `two_task`, from the same caches). One histogram per representation of
  the cells' ratio of the mean over the runs to the SD over the runs (the
  two numbers written in the cell), on a log axis of five bins per decade
  from 0.25 to 100, with the median over the counted cells in black. Ratios
  of 100 and above are counted in a bar right of the axis; in the ten
  standard runs these are the two Context periods in their own PCs in every
  representation (mean 1.00, SD below 1e-4, ratio above 10^4).
  - **Cells left out.** Only the cells with a mean of at least 0.05 are
    counted (`_TWOTASK_SNR_MIN_MEAN`; the panel gives their number). The
    share of variance cannot go below 0, so the SD of a cell near 0 is of
    the size of its mean and the ratio is near 1 whether or not the runs
    agree. Left out: 1 hidden cell (Pro Context in the Anti Response PCs,
    0.05 ± 0.08, ratio 0.64), 32 modulation cells (the cells between the
    two tasks, mean at most 0.034, ratio 0.86 to 1.13) and 15
    effective-modulation cells (ratio 0.38 to 1.05).
  - **Values** (printed when the figure is drawn). Hidden: 63 cells,
    median 8.4, 3 below 1, those below 100 from 0.59 to 87. Modulation: 32
    cells, median 26.1, none below 1, 6.1 to 48. Effective modulation: 49
    cells, median 6.6, 4 below 1, 0.74 to 20. Over all 64 cells the medians
    are 8.2, 3.6 and 5.7 and 4, 18 and 18 cells are below 1.
  - **The threshold.** The modulation has no cell with a mean between 0.04
    and 0.60, so any threshold in between leaves out the same 32 cells. The
    means of the other two representations have no such gap, and there the
    value is a choice: at 0.1 it would leave out 3 hidden and 17
    effective-modulation cells. The cells above 0.05 with a ratio below 2
    differ between runs in a value that is not near 0 in all of them, for
    example the hidden Pro Context in the Pro Response PCs (0.12 ± 0.18,
    0.01 to 0.49 over the runs) and the effective-modulation Pro Context in
    the Pro Stimulus PCs (0.14 ± 0.13, 0.01 to 0.36), so they are counted.

Single cells are less stable across runs than the pair-type means, which is
why the reading above rests on the means. That was first checked on
2026-12-13 with a scratch script (not cached), which computed the matrices
of every saved network with the
analysis' own function (`_cross_task_period_pca_series`: final checkpoint,
top two PCs, no centering); they equal the ten caches exactly. The runs
have three sets of test trials, which differ in timing: seed 21's (Context
of 7 steps of 40 ms), the one the five runs of 2026-09-20 share (16 steps)
and the one the four runs of 2026-12-13 share (9 steps). Seed 21 and the
four runs of 2026-12-13 were therefore also run on the trials of the five;
the numbers below are the ten networks on those trials. Between its own and
those trials a network's pair-type means move by at most 0.05, and "same
task" stays below "same period" in the hidden activity and above it in the
modulation and the effective modulation in every run, so the reading of the
figure holds on either.

| | Hidden | Modulation | Eff. modulation |
|---|---|---|---|
| Correlation between two runs' matrices (64 cells) | 0.90 to 0.996 | 0.991 to 0.9998 | 0.93 to 0.998 |
| Cells with an SD across runs above 0.1 | 6 | 0 | 3 |

- **What every run shows.** The two tasks share the hidden subspace of a
  period and keep their modulation apart; the effective modulation keeps the
  same separation at about half the within-task share. In the hidden
  activity the Response period shares little with the others (0.14 to 0.29
  as a run's mean; seed 21, 0.15, is at the low end).
- **What differs between runs.** The Context rows, which hold every cell of
  the table's last row. Hidden: the Anti Stimulus PCs hold 0.47 to 0.55 of
  the Anti Context variance in seeds 21 and 593 and 0.84 to 0.97 in the
  other eight. Effective modulation: the Anti Memory PCs hold 0.37 of the
  Anti Context variance in seed 21 and 0.03 to 0.18 in the other nine, so
  the Context-to-Memory share visible in seed 21's panel is not typical.
- **Trial timing.** The same Context cells move with the length of the
  Context period: for seed 21 the hidden cell above is 0.91 on its own
  trials and 0.55 on the shared ones. Seven networks were run on two trial
  sets (seeds 593 and 665 on seed 21's trials as well): a Context cell of
  the effective modulation moves by up to 0.33 and one of the hidden
  activity by up to 0.36; in the four runs of 2026-12-13, whose own Context
  is 9 steps, by up to 0.20 and 0.15. The raw modulation moves by at most
  0.11.
- **Training.** Seed 21 ends training at an accuracy of 0.976 (test MSE
  0.0013); the other nine reach 1.0 (test MSE 0.0001 to 0.0007).

## Gram matrix of the input projection (`twotask_w_gram_matrix`)

`twotask_w_gram_matrix_seed<S>` shows W_in^T W_in of the input projection
(`W_initial_linear`), not of the plastic weights W: for each pair of the
seven input channels (fixation, the sin and cos of the two stimulus
modalities, the two rule inputs) the inner product of the vectors the
projection gives them. The diagonal is the squared norm of a channel's
vector, an off-diagonal cell the overlap of two channels. It is read from the
`w_gram_matrix` pickle of `two_task_analysis.py`, at the final training
stage. The matrix is symmetric, so the figure draws its lower triangle with
the diagonal. The cells have the size of those of `twotask_d_combine`
(0.2 in) and carry no numbers; the save message lists the rows up to the
diagonal. The color map is coolwarm on a range symmetric about 0, whose
light-grey zero is distinct from the blank upper triangle, and the colorbar
has three ticks and no label (the values are inner products).

## Pruning the plastic weights of the two-task networks (`twotask_w_hurt`)

Test accuracy while the smallest entries of the plastic-layer weights W are
set to zero, from the `w_hurt` pickle `two_task_analysis.py` writes for every
run. Until 2026-12-21 the figure showed the network of seed 21 alone
(`twotask_w_hurt_seed21`); since then it shows the mean over the ten networks
of the standard setting (thick line) and each network (thin lines), each
tested on its own trials. Its panel, like the two of
`twotask_outputsubspace_cancel`, is as wide as one panel of
`twotask_ring_cosine_settings` and of `twotask_interp_alpha_fixed_points_2d`,
and half as tall. Its axis titles are 7 pt, as those of
`twotask_outputsubspace_cancel`: at the default 9 pt the y title is longer
than the half-height panel.

| Entries of W set to zero (%) | 0 to 90 | 95 | 98 | 99 | 99.9 |
|---|---|---|---|---|---|
| Accuracy, mean ± SD of ten networks (%) | 100 ± 0 | 99.3 ± 2.4 | 92.1 ± 13.8 | 54.5 ± 21.1 | 0.8 ± 2.6 |
| Lowest to highest network (%) | 100 | 92.5 to 100 | 65.0 to 100 | 13.3 to 82.5 | 0 to 8.3 |

Every network keeps full accuracy without 90% of its plastic weights. At 98%
six of the ten still answer every trial and two are below 70%, so the mean
there describes no single network; the thin lines show this.

## Cancellation along the output axis (`twotask_outputsubspace_cancel`)

The drive the fixation input gives the hidden layer in the second half of the
Memory period, (W + W⊙M) W_in x_fix, for the same stimulus in MemoryPro and
MemoryAnti (network of seed 21, eight stimuli). It is projected on the output
axis (the sin θ row of `W_output`), on its orthogonal complement and on
random directions. Upper panel: size of the projection of the sum of the two
tasks' states; lower panel: that of the MemoryPro state alone.

Of the two tasks' summed sizes, the sum keeps (median over the stimuli,
lowest to highest of the ten standard networks):

| Output axis | Orthogonal complement | Random directions |
|---|---|---|
| 0.5% to 4.7% | 78% to 81% | 68% to 73% |

The two tasks' states cancel almost completely along the output axis, and the
states as a whole do not. This does not say that nothing cancels elsewhere.
In the orthogonal complement 53% to 61% of a state's squared size is the same
for every stimulus, and this part is shared by the two tasks (cosine +0.95 to
+1.00). The part that changes with the stimulus is partly opposite there as
well (cosine −0.85 to −0.59 over the ten networks, against −1.00 on the
output axis, where the constant part is absent). The upper values of the
complement and of the random directions are therefore nearly equal for the
eight stimuli: they are mostly the shared constant part.

Until 2026-12-21 the upper panel showed |Pro| + |Anti| for the last two
categories, which cannot show a cancellation; the size of the sum is about 20%
and 30% lower. `two_task_analysis.py` (`output_subspace_projections`) computes
it for every run it analyzes, with random directions that are the same at
every run. The files of the ten standard networks were rewritten
on 2026-12-21 from the saved networks and their test trials, with the
unchanged values reproduced to 2e-7; those of the ten networks of the second
setting still hold the old values, which `paper_plot.py` refuses to draw.

## Example outputs of the two-task network (`twotask_example_output`)

`twotask_example_output` (mode `two_task`) shows five trials of the run
`TWOTASK_ANAME` names side by side, the two rules in turn (MemoryPro,
MemoryAnti, ...) and each trial at another stimulus direction (0°, 45°,
135°, 180° and 270°: the direction labels 0, 1, 3, 4 and 6 of the eight
trained ones). The upper row is the fixation output, the lower row the
response sin and cos; the target is the faded band under the network's
trace, and the strip above a column marks the trial periods. The column
title gives the stimulus direction in degrees, read from the stimulus input
of the trial.

It reads no analysis cache. It loads
`savednet_<run>.pt`, redraws the test set the run's analysis uses
(`core/evaluation_trials.py`: the set a migrated run carries in its stages
file, otherwise the one drawn from the run's task seed) and runs the network
on the five trials, so it needs torch and no pass of `two_task_analysis.py`.
The trials of a run are the same at every call.

## Training loss of the two-task network (`twotask_training_loss`)

`twotask_training_loss` (mode `two_task`) shows the loss of the run
`TWOTASK_ANAME` names against the training batches done, on a log axis:

| Curve | What it is |
|---|---|
| Total | loss of the validation batch at a monitored point |
| Task output | its output (MSE) term |
| Activity penalty | its activity term, coefficient × mean h² |
| Weight penalty | its weight term, coefficient × Σ W² / 2 |
| Total, training batch (dashed) | loss of the training batch of that update |

The first four belong to one batch, so the three terms add up to the total.
The training batch is another batch and has only its total. A point is
drawn every 100 training batches, from batch 100 on.

It reads `twotasks/<run>/training_history_<run>.json` and is skipped for a
run without that file. Only the runs of
`two_task_rnn/mpn_two_task_variant.py` have one: `two_task.py` keeps the
loss of a run as a figure (`loss_<run>.png`) and at the monitored stages of
its stages file, not as a curve, so the standard runs (seed 21 and the nine
others) are skipped. The files of the two runs of 2026-12-14 (seeds 7 and 8
of `mpnw1e6a01`, deleted on 2026-12-19) were converted from their training
logs by `two_task_rnn/mpn_training_history.py`; there the task term is the
total minus the two penalties, at the four digits the log prints. The
trainer writes the file itself for a run trained after 2026-12-15, as for
the ten runs of the setting trained on 2026-12-19
([their numbers](two_task_rnn.md#the-mpn-under-the-two-penalties-of-the-paper-setting-rnn):
the penalties are the larger part at 49 to 55 of the 60 points).

For the deleted seed 7, from which the figure was drawn on 2026-12-15, the
two penalties were the larger part of the total at 50 of the
60 points. The task term was the larger part at batches 100 and 200 and at
eight points of its spikes (600, 1200 and 1300, 2200 and 2300, 3700, 4100
and 4200; the highest were 8.6e-3 at batch 2200, 8.3e-3 at 600 and 6.1e-3
at 4100), which the total followed; after the spike of batch 4100 the
activity penalty rose from 8.9e-4 to 1.2e-3. At batch 6000 the validation
loss was 9.5e-4: activity penalty 6.8e-4, weight penalty 1.3e-4, task term
1.5e-4. The weight penalty stayed between 1.17e-4 and 1.30e-4.

## Fixed points under a second training setting

Two figures of mode `two_task` show that the arrangement of the two tasks'
fixed points depends on how the network is trained. They compare the MPN's
standard setting (both L2 coefficients 1e-3) with hidden-activity L2 0.1 and
weight L2 1e-6, every other setting equal; ten networks each, on the same ten
seeds.
The figures call the second setting "Strong activity penalty". It also has the
weaker weight penalty, so a difference between the settings cannot be
assigned to one of the two coefficients.

| Figure | File in `paper_plot/` | Networks |
|---|---|---|
| `twotask_interp_alpha_fixed_points_2d_strong_activity_penalty` | `..._seed353_hidden`, `..._seed353_emodulation` | seed 353 of the second setting (`TWOTASK_STRONG_PENALTY_ANAME`) |
| `twotask_ring_cosine_settings` | `twotask_ring_cosine_settings` | all ten of each setting, and the published RNN of Driscoll et al. 2024 |

**`twotask_interp_alpha_fixed_points_2d_strong_activity_penalty`** is
`twotask_interp_alpha_fixed_points_2d` (Figure 3c, drawn from the standard
network of seed 21) for a network of the second setting, in the MemoryAnti
Memory plane of that network. In the W⊙M Stimulus row the lines of the
standard network cross and end in the opposite order as α goes from 0 to 1;
here they move together and nearly keep their order. This holds in every
network: the rank correlation between the eight lines at α = 0 and at α = 1
is −1.00 to −0.93 over the ten standard networks and +0.76 to +1.00 over the
ten of the second setting. Seed 353 (+0.98) is the clearest of the ten in the
Memory period, not a typical one: its hidden Memory cosine (+0.14) is the
lowest. In its Response row 44 of the 88 points do not meet the
fixed-point criterion (standard network of seed 21: 5 of 88); they are drawn
solid like the others and counted in the save message.

**`twotask_ring_cosine_settings`** gives, for every network, the cosine
between the MemoryPro and the MemoryAnti fixed points of the same stimulus,
each ring centred on its own mean: the MemoryPro input (α = 1) against the
MemoryAnti input (α = 0) of the interpolation pass, eight directions. The
black dashes are medians over the ten networks of a setting. The published
RNN of Driscoll et al. 2024 is a single network (a diamond, no dash) and has
no modulation, so it is in the hidden panel only; its values come from the
same rule-cue sweep
([below](#fixed-points-of-the-published-two-task-rnn)):

| | MPN, standard | MPN, second setting | published RNN |
|---|---|---|---|
| Hidden, Stimulus | +0.98 | +0.87 | −0.38 |
| Hidden, Memory | +0.97 | +0.47 | −0.77 |
| Hidden, Response | 0.00 | 0.00 | −0.83 |
| W⊙M, Stimulus | −0.32 | +0.47 | |
| W⊙M, Memory | −0.45 | +0.07 | |
| W⊙M, Response | 0.00 | 0.00 | |

The negative cosines of the RNN say that a stimulus lies on one task's ring
towards where the other task's ring has the opposite stimulus, the one with
the same answer: partly so in the Stimulus period, mostly so in the Memory
and Response periods. The RNN differs from the MPNs in more than its training
setting (recurrent weights instead of modulation, 256 softplus units, 20 ms
steps, any stimulus angle), so its distance from them is not an effect of the
setting alone. All its points in the figure meet the solver's criterion.

The ranges of the two MPN settings do not overlap for the hidden Memory
cosine and for W⊙M in the Stimulus and Memory periods; the hidden Stimulus
ranges meet (standard 0.938 to 0.993, second setting 0.795 to 0.944). In the
Response period the two tasks use separate hidden units under both settings.
Many Response points of the second setting do not meet the
criterion in this pass (the save message counts them); the dense solve of the
same twenty networks, converged at 64 of 64 points per task, gives the same
Response cosine, 0. The ranges and the values per network are in
[the record of the ten networks](two_task_rnn.md#the-cohort-of-ten-solved-from-settled-states).

## Variance of the trial states by stimulus, rule and time (`twotask_variance_partition_settings`, `twotask_variance_partition_periods`)

`twotask_variance_partition_settings` (mode `two_task`) asks of the states a
trial visits what `twotask_ring_cosine_settings` asks of the fixed points: is
the stimulus held the same way under MemoryPro and MemoryAnti? It splits the
states of one trial per stimulus and rule, X(stimulus, rule, time), into the
part that depends on the stimulus alone, on the rule alone, on time alone, and
their interactions (`core/trial_variance_partition.py`; the split dPCA starts
from, Kobak et al. 2016). The seven parts are orthogonal, so their shares of
the variance add up to 100%. The figure groups a factor with its interaction
with time: Stimulus (a stimulus code the two rules share), Rule, Stimulus ×
rule (the part of the stimulus code that differs between the rules) and Time.
One panel for the hidden activity and one for W⊙M (all 40000 synapses); a
point is one network, the black dash the median of the ten networks of a
series. The hollow rings are the networks before their first update (the
first stage snapshot), on the same test trials. The two settings start from
the same ten initial networks (same seeds, identical weights), so there is one
untrained series: those networks on the test trials of the standard runs.
The published RNN of Driscoll et al. 2024 is one network (a diamond, no dash)
and has no modulation, so it is in the hidden panel only, as in
`twotask_ring_cosine_settings`; its states are those of the RNN study's test
trials (the trials of the standard run of seed 593, every step repeated for
its 20 ms step; `two_task_rnn/rnn_variance_partition.py`).
Every time step of the trial counts, so a share depends on how long the
periods of the network's test trials are (54 to 95 steps in all; the timing
is drawn per network). The W⊙M Stimulus × rule share of the second setting
stays within 19 to 22% over that range of trial lengths.

| Share of the variance (%), median (range) | Stimulus | Rule | Stimulus × rule | Time |
|---|---|---|---|---|
| Hidden, before training | 39 (36 to 43) | 45 (38 to 49) | 6 (5 to 6) | 10 (9 to 15) |
| Hidden, standard | 84 (81 to 87) | 2 (0 to 6) | 7 (6 to 9) | 6 (5 to 8) |
| Hidden, second setting | 72 (62 to 79) | 8 (5 to 12) | 14 (9 to 19) | 7 (5 to 10) |
| Hidden, published RNN (one network) | 24 | 5 | 48 | 23 |
| W⊙M, before training | 34 (30 to 38) | 41 (37 to 46) | 15 (14 to 17) | 10 (8 to 12) |
| W⊙M, standard | 26 (22 to 31) | 10 (8 to 11) | 62 (57 to 65) | 3 (2 to 6) |
| W⊙M, second setting | 53 (43 to 54) | 18 (16 to 27) | 20 (19 to 22) | 10 (7 to 13) |

Before training Rule is the largest group (medians 45% in the activity, 41%
in the synapses): the rule cue shifts the states as a whole. Both settings
remove most of that offset. An untrained network already has a Stimulus ×
rule share in W⊙M, 15%, as a Hebbian update would give it: the update is the
product of the activity, which the stimulus drives, and the input, which
holds the rule cue. Standard training raises the share to 62%; under the
second setting it ends at 20%, near where it started. On
the test trials of the second setting's runs (other trial timings) the same
untrained networks give a W⊙M Stimulus × rule share of 11% (2 to 14%) and a
hidden Rule share of 50% (44 to 56%).

In the standard networks the hidden activity holds the stimulus in a form the
two rules share, and the modulated synapses hold most of it in a form that
depends on the rule. Under the second setting the synapses hold most of it in
the shared form. The ranges of the two settings do not overlap in the W⊙M
Stimulus and Stimulus × rule shares; in the hidden activity they are close
(Stimulus 80.8 against 78.8, Stimulus × rule 9.2 against 9.4). This agrees
with the fixed-point cosines above (W⊙M: negative in the standard networks,
positive under the second setting).

A rule-dependent share says that the two rules' stimulus codes differ, not
how: an inverted code and a code on other synapses both count as Stimulus ×
rule. The cosines of `twotask_ring_cosine_settings` give the direction.

**`twotask_variance_partition_periods`** says when the stimulus is held in a
rule-dependent form. The same split is made within each trial period, on the
steps of the period alone (the mean is removed within the period, and the
four groups add up to 100% of that period's variance), and the figure gives
the Stimulus × rule share of the Stimulus, Memory and Response periods; the
Context period has no stimulus yet. Panels, series and marks are those of the
figure above. The periods are read from the test inputs (stimulus channels
on; fixation input dropped). The modulation of a period is read one step
after its inputs, because a recorded M is the state before its step's update
([SCHEME.md](../SCHEME.md)); the hidden activity is read at them.

| Stimulus × rule share of the period's variance (%), median (range) | Stimulus | Memory | Response |
|---|---|---|---|
| Hidden, before training | 6 (6 to 7) | 9 (7 to 10) | 5 (4 to 7) |
| Hidden, standard | 1 (0 to 2) | 1 (0 to 3) | 64 (58 to 72) |
| Hidden, second setting | 4 (1 to 7) | 23 (13 to 41) | 58 (54 to 62) |
| Hidden, published RNN (one network) | 41 | 86 | 70 |
| W⊙M, before training | 16 (15 to 18) | 17 (17 to 19) | 15 (13 to 16) |
| W⊙M, standard | 61 (52 to 65) | 64 (61 to 68) | 67 (63 to 69) |
| W⊙M, second setting | 20 (17 to 22) | 22 (20 to 24) | 25 (23 to 27) |

In the standard networks the hidden activity holds no rule-dependent
stimulus code until the Response period (1% in the Stimulus and Memory
periods, 64% in the Response period), while the modulated synapses hold one
from the Stimulus period on (61 to 67%). Under the second setting the Response
activity depends on the rule about as much (58%), but the synapses stay near
their untrained share throughout (20 to 25% against 15 to 17%). The two
settings so differ in where the stimulus and the rule are combined before
the response, not in the response itself.

The published RNN holds the stimulus in a rule-dependent form in its activity
from the Stimulus period on (41%, 86% and 70% of the three periods' variance,
48% of the whole trial's), as the modulated synapses of the standard MPN do
and its hidden activity does not before the Response period. This is the
picture of its fixed points on the states of the trial: two rings of equal
size at its Memory cosine of −0.77 would put (1 + 0.77) / 2 = 88% of the
stimulus variance in the interaction, and its Memory states have 86 of 99
points there. It is not a property of recurrent networks. The same script on
RNNs trained here ([two_task_rnn.md](two_task_rnn.md)) gives, for the two
with the settings of `two_task.py` (tanh, weight L2 1e-3: `rnnreg1e3` of seed
7, `rnnbase` of seed 8), 3% and 6% of the whole trial and 2 to 9% of every
period, the Response period included; for the two with softplus units, an
activity penalty of 0.1 and weight L2 1e-6 (`rnnsp01fixlrdiag`, seeds 7 and
8), 37% and 36% of the whole trial and 30 to 31%, 59% and 76% of the three
periods.
The share so follows how the RNN was trained, and the published network
differs from the MPNs in more than that (256 softplus units, 20 ms steps, a
state with its own time constant, any stimulus angle in training), so
neither its Stimulus × rule share nor its other groups (Time 23%) are an
effect of recurrence alone.

Three limits. A share is of its own period's variance, so shares of different
periods are not amounts that can be compared or added: the save message
gives, in brackets, how much of the whole trial's variance each period holds.
The Response period holds 9% (standard) and 14% (second setting) of the
hidden variance, and the Memory period of the second setting 10%; the three
periods of the RNN hold 48%, 21% and 14%. That
Memory share is the least certain value of the table: its range over the ten
networks is 13 to 41%, and in the same period the Rule group holds 33% (22 to
48%; `period_shares_pct` of the pickles), so the hidden Memory activity of
the second setting differs between the rules mostly as an offset. And, as
for the whole trial, a rule-dependent share does not say how the two rules'
codes differ.

The dPCA pickle of the same trials (`dpca_*.pkl`, key `exp_var_pct`) is not
this split: it holds the variance the fitted dPCA components capture, which
adds up to 72 to 91% over the seven marginalizations. Its Rule and Time
values equal the ones above within 1.2 points; its values of the four parts
that carry the stimulus (`s`, `st`, `sr`, `srt`) are lower by up to 12 points
each. The two agree on which setting has the larger median share in every
group.

`two_task_analysis.py` writes the split of a run as
`twotasks/{aname}/variance_partition_{aname}.pkl` (`shares_pct` of the trained
network over the whole trial; `period_shares_pct` and `period_variance_pct`
per period, with the steps of the periods in `period_windows`; the same with
the prefix `untrained_` for its first snapshot). The twenty networks were
analyzed before it did, so their files were written on 2026-12-22 by

```bash
python core/trial_variance_partition.py --aname <run> [<run> ...]
```

which records the final network and the untrained snapshot on the run's test
trials (the states the analysis uses; under a minute per network on a CPU)
and writes that file only. The RNN's file,
`twotasks_rnn/variance_partition_{name}.pkl`, has the same keys with the
hidden activity alone and no untrained network; without it the two figures
leave the RNN out and say so:

```bash
python two_task_rnn/rnn_variance_partition.py            # the published network
python two_task_rnn/rnn_variance_partition.py <name> ... # other RNNs of twotasks_rnn/
```

## Fixed points of the published two-task RNN

Four figures of mode `two_task` draw the hidden-state fixed points of the
MemoryPro / MemoryAnti RNN of Driscoll et al. 2024 (their Fig. 2 network,
from its published weights) with the renderers of the MPN figures, so each
can be laid beside its MPN counterpart:

| Figure | Renderer of | File in `paper_plot/` |
|---|---|---|
| `twotask_driscoll_fixed_points` | `twotask_grad_fixed_points` | `twotask_driscoll_fixed_points_stimpc_hidden` |
| `twotask_driscoll_fixed_points_3d` | `twotask_grad_fixed_points_3d` | `twotask_driscoll_fixed_points_3d_stimpc_hidden` |
| `twotask_driscoll_interp_alpha_fixed_points_2d` | `twotask_interp_alpha_fixed_points_2d` | `twotask_driscoll_interp_alpha_fixed_points_2d_hidden` |
| `twotask_driscoll_interp_alpha_fixed_points_3d` | `twotask_interp_alpha_fixed_points_3d` | `twotask_driscoll_interp_alpha_fixed_points_3d_hidden` |

An RNN has no modulation, so each is one figure where the MPN has three.
None depends on `TWOTASK_ANAME`.

**`twotask_driscoll_fixed_points_3d`** has the two rules in
columns, the Stimulus and Response periods in rows, x-y the first two PCs of
the MemoryAnti Stimulus fixed points, z the target cos θ of each point's
stimulus (0 outside the Response period; it is not the network's output),
every candidate drawn solid. The gray points of the Response row are the
candidates reached under the Response input from seeds that carry no
stimulus; the black path is the trial of stimulus 0.

**`twotask_driscoll_fixed_points`** shows the same candidates in the same
plane without the z axis: one row per rule, one panel per period (Context
and Memory included), with every probe of the solve drawn: the period's own
candidates as filled points in the stimulus colours, the Context candidates
seeded from the Memory states as open circles in those colours, and the
candidates from seeds that carry no stimulus in gray.

**`twotask_driscoll_interp_alpha_fixed_points_2d`** and **`_3d`** show the
candidates while the rule cue goes from MemoryAnti (α = 0) to MemoryPro
(α = 1): Stimulus and Response rows, one line per stimulus direction, in
the first two PCs of the MemoryAnti Memory fixed points (the plane of the
MPN's α figures), coloured by α.

Where the data comes from:

- `paper_network/convert_to_project_rnn.py` writes the published weights as
  a `VanillaRNN` of this project
  (`twotasks_rnn/savednet_delaygofamily_seed0_rnndriscoll+hidden256.pt`).
  The two networks have the same update (retention 0.8 per 20 ms step,
  softplus, zero initial state); 7 of the paper's 20 inputs are kept, the
  other 13 being the rule inputs of tasks this network was not trained on.
  On the paper's 80 test trials per rule the converted network's hidden
  states differ from the NumPy copy of `paper_network.py` by 6e-7 of the
  largest state, and it answers every trial.
- `two_task_rnn/rnn_two_task_fixed_points.py` solves it as it solves the
  RNNs trained here: 64 stimulus angles per rule on a trial of this
  project's task generator at the 20 ms step, each period's input held from
  the state at the end of that period, criterion ‖F(h) − h‖ / ‖h‖ ≤ 0.05
  (11 minutes on 8 CPU cores).
- `two_task_rnn/rnn_two_task_interp_fixed_points.py` solves the rule-cue
  sweep with the same solver and criterion: 8 directions, α = 0, 0.1, ..., 1
  as the weight of the MemoryPro trial in the mixed input, the trial run
  with the mixed cue and each period's input held from the state at the end
  of that period (3 minutes on 8 CPU cores). The MPN's sweep seeds from the
  end of 10 s periods; here the periods keep their trial length, as in the
  solve above.

The two fixed-point figures read
`twotasks_rnn/fixed_points_hidden_<run>_<rule>.pkl` of both rules with the
saved PCA basis of the MemoryAnti file, and are skipped when one of them is
missing. The two α figures read `twotasks_rnn/interp_fixed_points_<run>.pkl`
and the MemoryAnti file, and are skipped when either is missing.

What the fixed-point figures show
(`twotasks_rnn/logs/rnn_two_task_fixed_points_driscoll.log` and
`..._summary.log`):

- All 64 candidates of every period meet the criterion in both rules
  (median residual 4e-5 to 2.5e-4 in the Stimulus, Memory and Response
  periods, 2e-3 in the Context period).
- By the tolerance of the paper's stored fixed points
  (q = ½‖F(h) − h‖² ≤ 1e-6) the stimulus-coloured candidates of both rows
  are all within it (largest q 6.6e-8 in the Stimulus row, 3.5e-7 in the
  Response row). The gray candidates are partly above it: 24 and 14 of 64
  are within it in MemoryPro and 51 and 62 of 64 in MemoryAnti, the largest
  q being 1.3e-5.
- The Response candidates keep the ring: its radius is 0.69 in both tasks,
  against 0.62 and 0.63 in the Memory period, and the largest output is 1.03
  and 1.04. In the paper-setting RNN trained here (`ld3cold`, seed 7) the
  same solver gives 0.13 and 0.12 against 0.94 and 1.03.
- The 64 Response candidates are slow states of that ring, not 64 exact
  fixed points: a Newton search finds one or two stable points and as many
  saddles on it
  ([the paper's own network](two_task_rnn.md#the-papers-own-network)).
- The same stimulus sits at opposite places in the two tasks. The cosine
  between the two tasks' centred rings is −0.38 / −0.77 / −0.83 (Stimulus /
  Memory / Response) at the same stimulus and +0.63 / +0.99 / +0.99 at the
  stimulus 180° away (`ld3cold`, seed 7: −0.01 / −0.89 / −0.77 and +0.06 /
  +0.94 / +0.96).

What the α figures show
(`twotasks_rnn/logs/rnn_two_task_interp_fixed_points_driscoll.log` and
`..._summary.log`; the table is in
[the two-task RNN study](two_task_rnn.md#the-papers-own-network)):

- All 8 candidates meet the criterion at every α in every period.
- Each period keeps its ring across the sweep (radius 0.63 to 0.70 in the
  Stimulus period; 0.69 in the Response period, 0.55 at α = 0.5).
- In the Response row the lines are flat up to α = 0.3 and from α = 0.7 on
  and cross between: the cosine between the ring at α and the ring at α = 0
  is +1.00, +0.65, −0.04, −0.72, −0.83 at α = 0.3 to 0.7, and the answer
  read out along the stimulus direction goes from −1.01 (MemoryAnti's) to
  +1.02 (MemoryPro's) over the same range.
- In the Stimulus row the lines change over the whole sweep (cosine +0.96 at
  α = 0.2, +0.06 at 0.6, −0.38 at 1).
- The network was not trained on a mixed rule cue, and the candidates
  between the two ends are held less exactly: at α = 0.2 to 0.7, 3 to 8 of
  the 8 are within the paper's tolerance q ≤ 1e-6 (largest q 1.0e-5).
