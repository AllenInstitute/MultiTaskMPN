# Composed paper figures: which code draws which panel

The PNGs in this folder are the paper figures as assembled by hand. Almost
every panel is a figure of [`figures/paper_plot.py`](../figures/paper_plot.py);
a few illustrations are drawn by hand. This file links each panel to its
function, its data and the script that writes the data. The PNGs and this file
are tracked by git (the folder was called `uploaded/` until 2026-12-21).

| File | Figure | Version of | Checked against the code |
|---|---|---|---|
| `fig2.png` | [Figure 2](#figure-2-fig2png): the single-task MPN on MemoryPro | 2026-12-21 | 2026-12-21 |
| `fig3.png` | [Figure 3](#figure-3-fig3png): the MPN trained on MemoryPro and MemoryAnti | 2026-12-21 | 2026-12-21 |
| `fig4.png` | [Figure 4](#figure-4-fig4png): the MPN trained on 15 tasks | 2026-12-21 | 2026-12-21 |
| `fig5.png` | [Figure 5](#figure-5-fig5png): lesions of neuron and synapse clusters, and which neurons a synapse cluster connects | 2026-12-21 | 2026-12-21 |
| `fig6.png` | [Figure 6](#figure-6-fig6png): transfer from two pretrained tasks to MemoryAnti | 2026-12-21 | 2026-12-21 |

**Reading the tables**

- *Function* is in `figures/paper_plot.py`. `python figures/paper_plot.py
  --only <key>` draws it alone into `paper_plot/` without clearing the folder;
  a run of a whole mode (`one_task`, `multiple_tasks`, ...) clears it first.
- *Output* leaves out the `_n` that `paper_plot.py` adds to a file name when
  legends are on (the default).
- `<run>` is the name of the network. A panel may come from another network
  than the one `paper_plot.py` draws now. That is fine as long as both show
  the same result; each section names both networks and what differs.
- A *stimulus label* k is the direction 45°·k, as the stimulus wheel draws it.
  The two channels of a direction, in the stimulus input and in the response
  output, are (sin θ, cos θ) in this order (`add_x_loc` and `add_y_loc` in
  `core/mpn_tasks.py`).
- *By hand* lists what was added or retyped during assembly, so it is not in
  the output of the code.

**When a figure is added or replaced**: compare every panel with a render
of its function, then update its table, networks, differences and the dates
above.

## Figure 2 (`fig2.png`)

| Panel | Function (`--only` key) | Output | Data in `onetask/<run>/` |
|---|---|---|---|
| a, traces | `plot_onetask_example_trial` (`onetask_example_trial`) | `onetask_example_trial_input.png`, `onetask_example_trial_output.png` | `example_trial_<run>.pkl` |
| b | `plot_onetask_modulation_snapshot_single` (`onetask_modulation_snapshot_single`) | `onetask_emodulation_snapshot_single.png` (matrix, W ⊙ M), `onetask_hidden_snapshot_single.png` (strip), a `_cbar.png` for each | `modulation_snapshot_<run>.pkl` |
| c | `plot_onetask_d_combine` (`onetask_d_combine`) | `onetask_d_combine.png`, `onetask_d_combine_colorbar.png` | `d_combine_<run>.pkl` |
| d | `plot_onetask_pc_cumvar` (`onetask_pc_cumvar`) | `onetask_pc_cumvar.png` | `d_combine_<run>.pkl` (its `cumvar`) |
| e–h | `plot_onetask_grad_fixed_points_3d` (`onetask_grad_fixed_points_3d`) | `onetask_grad_fixed_points_3d_hidden.png` (top row), `onetask_grad_fixed_points_3d_emodulation.png` (bottom row) | `fixed_points_grad_<run>.pkl` |
| f and i, stimulus wheel | `plot_onetask_stimulus_colorwheel` (`onetask_stimulus_colorwheel`) | `onetask_stimulus_colorwheel.png` | none |
| i, traces | `plot_onetask_show` (`onetask_show`) | `onetask_show.png` (stimulus 5, 225°, left; stimulus 2, 90°, right) | `show_<run>.pkl` |

- **Data written by** `one_task/one_task_analysis.py --aname <run>`, from a
  network trained by `one_task/one_task.py`. The fixed points are solved by
  `core/grad_fixed_points.py`.
- **Network of the figure**: `delaygo_seed395_hidden200+batch128+angle`, in
  every panel (λ = 0.9, L2 = 1e-4, η trained).
- **Network drawn now**: `ONETASK_ANAME` =
  `delaygo_seed952_L21e3+hidden200+batch128+angle+twotasksetting` (λ = 0.99,
  L2 = 1e-3, η = 1.0), since 2026-12-20. To draw seed 395 again, set
  `ONETASK_ANAME` to its name.
- **By hand**: the network drawing of (a) with its connectors; the pathway
  drawing of (i); the boxes that mark a stimulus on the two wheels of (i); the
  key of (e) and its "Output null" labels; titles, most axis labels and the
  legend texts of (a) and (i).

**Same result in both networks**, checked panel by panel. What differs:

| Panel | Figure (seed 395) | `paper_plot.py` now (seed 952) |
|---|---|---|
| a, i | Stimulus, Memory and Response start at 400, 1920 and 2640 ms | 600, 2120 and 3280 ms |
| b | color scales ±0.091 (W ⊙ M) and ±0.77 (hidden) | ±0.065 and ±0.65 |
| c, d | | single values differ, same pattern |
| e | the black path stays at the center | the path runs to a point on the ring |
| g, h | 41 Memory and 20 Response points | 19 and 14 |
| i | the blue sum is slightly below zero before the response | slightly above zero |

- **Grey points of (g) and (h)** are searches started from states that carry no
  stimulus, 128 in each panel; 53 and 49 of them converged. Those of (e) are
  the Context fixed point, a ring of 64 fixed points and the 128 searches of
  (g).
- **Colors of (d).** The Stimulus and Memory curves are dark purple and dark
  green: the panel is a render from August 2026, when the code used `#8c62b4`
  and `#0e8122` for these periods (commit `544d550`, reverted in `6a6b3cc`).
  The code now draws them in the pastel period colors of the other panels,
  `#c3b1e1` and `#bbf7d0` ([SCHEME.md](../SCHEME.md)); the values are the
  same.

What each panel measures, and how the two networks were trained:
[docs/paper_figures.md](../docs/paper_figures.md#figure-2-the-single-task-mpn-on-memorypro).

## Figure 3 (`fig3.png`)

| Panel | Function (`--only` key) | Output | Data in `twotasks/<run>/` |
|---|---|---|---|
| a | `plot_two_task_d_combine_hidden_effmod` (`twotask_d_combine_hidden_effmod`) | `twotask_d_combine_hidden_effmod_seed21.png` | `d_combine_<run>.pkl` |
| b (MemoryPro), d (MemoryAnti) | `plot_two_task_grad_fixed_points_3d` (`twotask_grad_fixed_points_3d`) | `twotask_grad_fixed_points_3d_seed21_stimpc_hidden.png` (two upper rows), `twotask_grad_fixed_points_3d_seed21_stimpc_emodulation.png` (two lower rows); b is the left and d the right column of each | `fixed_points_grad_<run>_delaygo.pkl`, `fixed_points_grad_<run>_delayanti.pkl` |
| c | `plot_two_task_interp_alpha_fixed_points_2d` (`twotask_interp_alpha_fixed_points_2d`) | `twotask_interp_alpha_fixed_points_2d_seed21_hidden.png` (two upper rows), `twotask_interp_alpha_fixed_points_2d_seed21_emodulation.png` (two lower rows) | `interp_fixed_points_<run>.pkl`; the axis from `fixed_points_grad_<run>_delayanti.pkl` |
| c, α bar | `plot_two_task_alpha_colorscheme` (`twotask_alpha_colorscheme`) | `twotask_alpha_colorscheme.png` | the α values of `interp_fixed_points_<run>.pkl` |
| e | `plot_two_task_cancel` (`twotask_cancel`) | `twotask_cancel_seed21.png` | `cancel_seed21_reg1e3+hidden200.pkl` |
| e, stimulus wheel | `plot_onetask_stimulus_colorwheel` (`onetask_stimulus_colorwheel`) | `onetask_stimulus_colorwheel.png` | none |

- **Data written by** `two_task/two_task_analysis.py --aname <run>`, from a
  network trained by `two_task/two_task.py`. The fixed points are solved by
  `core/grad_fixed_points.py`.
- **Network**: `delaygofamily_seed21_reg1e3+hidden200` in every panel, the
  one `paper_plot.py` draws now (`TWOTASK_ANAME`).
- **Axes that differ between the panels.** (b) and (d) use the first two PCs
  of the MemoryAnti Stimulus fixed points. Their z axis is the cos θ the
  *target* output has, not the network's output: in the Response row the
  cosine of the required response direction (the stimulus direction in
  MemoryPro, the opposite one in MemoryAnti), in the Stimulus row 0. (c) uses
  the first PC of the MemoryAnti Memory fixed points.
- **Stimuli shown.** The black path of (b) and (d) is the stimulus at 0°. (e)
  shows stimulus 6 (270°, upper row) and 2 (90°, lower row).
- **By hand**: the key of (b); the wheels of (e) and their boxes; the color
  bar label of (a); titles, row names, most axis labels and the legend texts
  of (e).

**What the panels show** (numbers from the current caches of this network;
"ring cosine" compares the two tasks' fixed points at the same stimulus, each
ring centered, in the full state space):

- (a) Share of the row period's variance in the first two PCs of the column
  period. Hidden: the Context, Stimulus and Memory periods of both tasks share
  a subspace (0.37 to 0.99), and each Response has one of its own (0.63 and
  0.68 in its own PCs, at most 0.20 in any other). W ⊙ M is a checkerboard:
  the Stimulus, Memory and Response periods of one task share a subspace (0.42
  to 0.55), the two tasks hardly do (at most 0.22), and Context goes only
  partly with its own task (0.06 to 0.38).
- (b, d) Stimulus: the hidden ring is the same in both tasks (ring cosine
  +0.96), the W ⊙ M ring is not (−0.21; +0.51 with the opposite stimulus).
  Response: the two tasks use different hidden units (4 and 5 units, none
  shared), so both ring cosines are exactly 0. The 64 stimuli end in 8 and 9
  distinct points, drawn as vertical columns because z is each stimulus's
  target.
- (c) From α = 0 to 1 the hidden Stimulus ring stays (cosine with the ring at
  α = 0 from 1.00 to 0.96) while the W ⊙ M one turns over gradually (to
  −0.23). Both Response rings change between α = 0.3 and 0.7, from the points
  of one task to those of the other.
- (e) Until the response the fixation and the rule contribution to the sin θ
  output cancel. When the fixation input ends, the rule contribution is left:
  it has the sign of the stimulus in MemoryPro and the opposite one in
  MemoryAnti.

**Same network and same data as `paper_plot.py` draws now**; every panel
matches its render of 2026-12-21, (a) in every cell (largest difference 0.01).

- **Grey points of the Response row in (b) and (d)** are searches started from
  states that carry no stimulus (`longresponse_trajseed` and
  `longresponse_naiveseed`, 128 for each task). None of them converged, so
  they are not fixed points, although the key of (b) names a grey point
  "Fixed Points". All 64 colored points of every panel converged.
- **Unconverged points of (c)** are drawn solid like the others
  (`INTERP_ALPHA_FP_SOLID_CANDIDATES`): 1 of 88 in the Stimulus and 5 of 88 in
  the Response period, at α = 0.4 to 0.6.

More on the panels: [docs/paper_figures.md](../docs/paper_figures.md#the-full-analysis-of-2026-12-17)
(the fixed-point solves) and
[the ten networks of this setting](../docs/paper_figures.md#the-cross-period-variance-across-the-two-task-runs-twotask_d_combine_seeds)
(how typical (a) is).

## Figure 4 (`fig4.png`)

| Panel | Function (`--only` key) | Output | Data | Written by |
|---|---|---|---|---|
| a | `plot_clustered_input` (`input`) | `multitask_clustered_input_normalized_seed<S>.png` | `multiple_tasks_analysis/<run>/cluster_info_<run>.pkl` | `multiple_task/multiple_task_analysis.py` |
| b | `plot_clustered_hidden` (`hidden`) | `multitask_clustered_hidden_normalized_seed<S>.png` | the same file | the same script |
| c | `plot_clustered_modulation` (`modulation`) | `multitask_clustered_modulation_normalized_seed<S>.png` | `cluster_info_mod_<run>.pkl` in the same folder (`modulation_all_normalized`) | the same script |
| a–c, color bar | `plot_multitask_heatmap_colorbar` (`heatmap_colorbar`) | `multitask_heatmap_colorbar.png` | none | |
| d | `plot_multitask_delaypro_cue_interp_stacked` (`delaypro_cue_interp_stacked`) | `2inm_delaypro_cue_interp_long_response_endpoint_stacked_2d_seed<S>_seed<S>.png` (hidden, W ⊙ M) | `two_in_multiples/<run>/fdgo_cue_interp_long_response_endpoint_pc_projections_<run>.pkl` | `multiple_task/sibling_fixed_point_analysis.py` |
| d, α bar | `plot_sibling_alpha_colorscheme` (`sibling_alpha_colorscheme`) | `2inm_alpha_colorscheme.png` | the α values of the sweep caches | the same script |
| e | `plot_state_space_pca_stacked` (`state_space_pca_stacked`) | `state_space_pca_stacked_seed<S>.png` | `state_space/state_space_pca_<run>_noise0.01.pkl` | `multiple_task/state_space_shift.py` |
| f | `plot_state_space_category_vs_untrained_l2e4` (`state_space_category_vs_untrained_l2e4`) | `state_space_category_vs_untrained_l2e4.png` | `state_space/state_space_structure_results.pkl` | `multiple_task/state_space_structure.py` |

- **Networks of the figure**, all of the L2 = 1e-4 cohort
  (`everything_seed<S>_L21e4+hidden300+batch128+angle`):

  | Panel | Seed | Chosen by |
  |---|---|---|
  | a–c | 427 | `ANAME`, set by `_set_multitask_l2` |
  | d, hidden | 427 | the most legible sweep of the 25 cached runs (`_pro_anti_sweep_selection`, for each representation) |
  | d, W ⊙ M | 728 | the same rule |
  | e | 202 | the highest category separation S in W ⊙ M (`_load_best_state_space_trial`) |
  | f | 25 trained and 8 untrained networks | the whole cohort |

- **By hand**: the period and cluster legend above (a); titles and most axis
  labels; the red marks, which point to the Response rows of DelayPro and
  DelayAnti; the legend of (e); "Trained" in (f), where the code writes
  L2 = 1e-4.

**Same networks and same data as `paper_plot.py` draws now**; every panel
matches its render of 2026-12-21.

- **Legend of (e).** Green also holds ReactMatch2Sample and orange
  ReactNonMatch2Sample. The code's legend says so ("Pro Reaction / Match",
  "Anti Reaction / Non-match"); the retyped one leaves it out. S in (f) uses
  the same six groups.

More on the panels: [docs/multitask_analysis.md](../docs/multitask_analysis.md)
(a–c) and [docs/state_space.md](../docs/state_space.md) (d–f).

## Figure 5 (`fig5.png`)

| Panel | Function (`--only` key) | Output | Data | Written by |
|---|---|---|---|---|
| a, lower plot | `plot_synapse_lesion_schematic` in [`figures/cartoon.py`](../figures/cartoon.py) | `cartoon_plot/cartoon_synapse_lesion_schematic.png` | none (invented trace) | |
| b | `plot_lesion_heatmap` (`lesion_heatmap`) | `multitask_lesion_heatmap_unnorm_seed<S>.png`, `multitask_lesion_heatmap_unnorm_colorbar_seed<S>.png` | `multiple_tasks_norm/<run>/normalized_lesion_effects_<run>.pkl` | `multiple_task/lesion_plot.py`, from the lesions of `multiple_task/lesion.py` |
| c | `plot_causal_vs_activity` (`causal_vs_activity_tasks`) | `multitask_causal_vs_activity_tasks_hidden_seed<S>.png` | `causal_vs_activity_tasksim_hidden_<run>.pkl` in the same folder | `multiple_task/lesion_plot.py` |
| d | `plot_causal_vs_activity_seeds` (`causal_vs_activity_seeds`) | `multitask_causal_vs_activity_seeds.png`, `multitask_causal_vs_activity_seeds_legend.png` | the same file of every run, and its `_input_` and `_modulation_` counterparts | the same script |
| f | `plot_overmembership_examples` (`overmembership_examples`) | `multitask_overmembership_examples_circles_1_seed<S>.png`; the key from `multitask_overmembership_examples_circles_legend_om.png` and `..._legend_symbols.png` | `multiple_tasks_analysis/<run>/cluster_info_mod_<run>.pkl` (`global_assignment_fixed_k20` of the variance-weighted clustering) | `multiple_task/multiple_task_analysis.py` |
| g | `plot_overmembership_var_weighted` (`overmembership_var_weighted`) | `multitask_overmembership_var_weighted.png` | `multiple_tasks_analysis/<run>/modulation_all_var_weighted_prepost_belonging_<run>_unnormalized.pkl` | the same script |
| h | `plot_om_vs_lesion` (`om_vs_lesion`) | `multitask_om_vs_lesion_scatter_seed<S>.png`, left panel | `multiple_tasks_norm/<run>/om_vs_lesion_diff_var-weighted-unnormalized_combined_unnorm_<run>.pkl` | `multiple_task/lesion_plot.py` |

- **Networks of the figure**, all of the L2 = 1e-4 cohort
  (`everything_seed<S>_L21e4+hidden300+batch128+angle`):

  | Panel | Seed | Chosen by |
  |---|---|---|
  | b, f, h | 427 | `ANAME`, through `_om_example_run` |
  | c | 921 | `LESION_ANAME`, the lesion example |
  | d, g | 25 networks | the whole cohort |

- **Cluster numbers are per network** and, within a network, separate for
  hidden neurons and for synapses: C13 of the upper and of the lower heatmap of
  (b) are unrelated. The red box of (b), the map (f) and the dark red point of
  (h) are one synapse cluster, because the three panels show one network.
- **By hand**: the network drawings of (a); (e); the red box, the titles and
  the two captions at the color bar of (b); the texts of the keys of (d) and
  (f); titles and most axis labels.

**What the panels show**

- (a) A hidden cluster lesion sets all connections of the cluster's neurons to
  zero. A modulation (synapse) cluster lesion keeps the weights W of the
  cluster's synapses and holds their modulation at its initial value,
  M(t) ← M(0) = 0 (`freeze_M`). The curve of the lower plot is the effective
  weight W + W ⊙ M, which starts at W, although its axis says "Mod. Syn.".
- (b) Accuracy after lesions of random units of the same number minus accuracy
  after the cluster lesion, in percentage points; "chance" at the color bar is
  this random lesion, not chance accuracy. U is the class of unresponsive
  units. The median hidden cluster hurts over 10 points more than its random
  lesion in 3 of the 15 tasks, the median synapse cluster in 11. C13 hurts most
  in MemoryAnti (28), ReactCategoryAnti (23), MemoryPro (21) and
  ReactCategoryPro (18).
- (c) Each point is a pair of the 15 tasks: correlation of their hidden tuning
  profiles against correlation of their lesion effects over all input and
  hidden clusters (Spearman ρ = 0.56, task-label permutation p < 0.001). The
  network of (b) gives ρ = 0.48, also p < 0.001.
- (d) The ρ of (c) in every network. Hidden: median 0.58, significant in 24 of
  25. Input: median −0.03, in none. Modulation: median 0.17, in 2. Hidden
  against input: paired Wilcoxon p = 6e-08.
- (e) The two ways in which a pair of synapses can be related, counted in (g):
  they share a neuron (above), or their neurons are in the same neuron cluster
  (below).
- (f) Blocks (input cluster × hidden cluster) of synapse cluster C13: the ring
  is the expected number of synapses, drawn at one size, and the area of the
  disc is observed / expected, so over-membership OM = observed / expected − 1.
  Drawn are the input and hidden clusters of its three most enriched and three
  most depleted blocks expecting at least 5 synapses, and of its three most
  enriched blocks expecting 1 to 5 (dashed ring). 30 of these 36 blocks are
  drawn, with 20 % of the synapses of C13; the six empty places expect fewer
  than 1. The framed block (input C14 × hidden C11) has OM = 4.90.
- (g) Pairs of synapses that are in the same synapse cluster, counted by what
  else they share: observed / expected − 1, where the expected count comes from
  10,000 shuffles of the synapse cluster labels. Bars are the mean and the SEM
  over networks, each network with its own best number of clusters (k = 20 in
  the other panels). Same input neuron (Pre) 0.12, same hidden neuron (Post)
  0.12; neurons in the same input cluster 0.23, hidden cluster 0.25, both 0.54,
  neither −0.22. Each of these six has the same sign in all 25 networks. A pair
  counted in "Both cluster" also counts in "Pre cluster" and "Post cluster".
  Two different synapses cannot share both neurons (N/A).
- (h) Each point is a synapse cluster and a block expecting at least 3 of its
  synapses: OM against the distance between two lesion effects, that of the
  synapse cluster and that of the block's input and hidden cluster lesioned
  together (mean absolute difference over tasks; 1336 points, 18 clusters;
  Spearman ρ = −0.38, one-sided permutation p = 0.008). The black line is the
  binned median, the dark red point the framed block of (f). ρ is negative in
  all 25 networks and significant in 15.

**Same networks and same data as `paper_plot.py` draws now**; every panel
matches its render of 2026-12-21, (b) in every cell.

- **The lesion figures use two networks on purpose.** Until 2026-12-21 (b)
  also came from seed 921, where C13 is another synapse cluster than in (f).

More on the panels: [docs/multitask_analysis.md](../docs/multitask_analysis.md#figures).

## Figure 6 (`fig6.png`)

Every function takes `--pretraining-groups motifs`; without it
`paper_plot.py` adds the two single-task controls (`all`, the default).

| Panel | Function (`--only` key) | Output | Data in `pretraining_analysis/` |
|---|---|---|---|
| a | drawn by hand | | |
| b | `plot_learning_trajectory_linear` (`learning_trajectory_linear`) | `pretraining_learning_trajectory_linear.png` | `<ruleset>_dmpn_seed<S>_<feature>_result.pkl` (its `learning`) |
| c | `plot_rule_vectors` (`rule_vectors`) | `pretraining_rule_vectors.png` | `fdgo_delaygo_fdanti_delaygo_fdanti_fdgo_dmpn_<feature>_rule_vectors.pkl` |
| d | `plot_aggregate_cve_stimulus` (`aggregate_cve_stimulus`) | `pretraining_aggregate_cve_stimulus.png` | `<ruleset>_dmpn_<feature>_aggregate.pkl` |

- **Data written by** `pretrain/pretraining_analysis.py --feature L21e3`, from
  networks trained by `pretrain/pretraining.py`.
- **Networks**: 15 for each condition, `<feature>` =
  `+hidden200+L21e3+batch128+angle` (λ = 0.99, M in [-1, 1], L2 = 1e-3), the
  cohort `paper_plot.py` draws by default. *Relevant motif* is pretrained on
  DelayAnti and MemoryPro (`fdanti_delaygo`), *irrelevant motif* on DelayPro
  and MemoryPro (`fdgo_delaygo`); both then learn MemoryAnti.
- **Lines and bars.** Thin lines are networks and thick lines their mean. The
  error bars of (c) are the SD over networks.
- **By hand**: (a); the legend of (b), which also serves (c) and (d); the
  y label of (c) ("Cosine similarity" in the code); the title and the axis
  labels of (d).

**What the panels show**

- (a) In step 2 only the weights from the MemoryAnti rule input are trained.
  All other weights, the biases and the learning rate η of the modulation are
  frozen, while the modulation M keeps changing within each trial. In step 1
  the MemoryAnti rule input is drawn as trained like the others, but it is
  always 0 there, so only the L2 penalty acts on its weights.
- (b) Mean accuracy on MemoryAnti after 200, 1000 and 20000 iterations of
  step 2: 98, 100 and 100 % (relevant), 37, 75 and 87 % (irrelevant). The axis
  ends at a quarter of training: the irrelevant mean still rises, to 93 % at
  80000.
- (c) Cosine between the weights of the MemoryAnti rule input and those of a
  pretrained rule input: +0.32 ± 0.07 with DelayAnti, -0.13 ± 0.07 with
  DelayPro, and -0.11 ± 0.06 and -0.12 ± 0.08 with MemoryPro in the relevant
  and the irrelevant networks.
- (d) Share of the variance of the MemoryAnti stimulus period in the first PCs
  of the stimulus period of DelayAnti (relevant) or DelayPro (irrelevant),
  recorded at the end of step 1. Two PCs hold 0.84 against 0.57 in hidden
  activity and 0.45 against 0.03 in W ⊙ M. Black is MemoryAnti in its own PCs,
  in the relevant networks (0.97 and 0.85).

**Same networks and same data as `paper_plot.py` draws now**; (b), (c) and (d)
match their renders of 2026-12-21.

- **The black curve of (d) has no key** in the figure; the code's legend calls
  it "Self".

More on the experiment: [docs/pretraining.md](../docs/pretraining.md).
