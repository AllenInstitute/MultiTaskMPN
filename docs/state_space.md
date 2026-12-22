# State-space analyses

Context-end task geometry of the multi-task runs (`state_space_shift.py`,
`state_space_structure.py`), the sibling-task fixed-point geometry
(`sibling_fixed_point_analysis.py`) and the `state_space` figures of `paper_plot.py`.

```bash
# optional sibling-task geometry only (does not rerun clustering or lesions)
python multiple_task/sibling_fixed_point_analysis.py \
  --seed 921 --feature L21e4 --families delaydm1 --method gradient

# alternatively, run long-delay trials and keep each on its delay input until
# it settles to a fixed point (the gradient solver's residual criterion);
# --method long_delay_endpoint, the method's earlier name, is still accepted
python multiple_task/sibling_fixed_point_analysis.py \
  --seed 921 --feature L21e4 --families delaydm1 \
  --method settled_endpoint

# both methods end with a rule-cue interpolation sweep between the two sibling
# rules (11 alphas, fixed by SIBLING_CUE_INTERP_N_ALPHA)
python multiple_task/sibling_fixed_point_analysis.py \
  --seed 921 --feature L21e4 --families delaydm1 dmcgo \
  --method settled_endpoint
# MemoryPro / MemoryAnti (delaygo / delayanti), settled in the stimulus period
# (about two minutes per run on CPU, where the script needs --allow-cpu;
# settled endpoints only)
python multiple_task/sibling_fixed_point_analysis.py \
  --seed 921 --feature L21e4 --families delaygo --method settled_endpoint
# DelayPro / DelayAnti (fdgo / fdanti), settled in the response period
# (settled endpoints only)
python multiple_task/sibling_fixed_point_analysis.py \
  --seed 921 --feature L21e4 --families fdgo --method settled_endpoint
python figures/paper_plot.py --only sibling_cue_interp
# legend of the alpha ramp that the markers of every rule-cue sweep figure take
python figures/paper_plot.py --only sibling_alpha_colorscheme
# the same geometry over every cached run of the cohort, in the full state
# space, one statistic per figure
python multiple_task/sibling_cohort.py --feature L21e4
python figures/paper_plot.py --only sibling_cohort_translation
python figures/paper_plot.py --only sibling_cohort_alignment
python figures/paper_plot.py --only sibling_cohort_cue_transfer
python figures/paper_plot.py --only sibling_cohort_category_axis
python figures/paper_plot.py --only sibling_cohort_category_memory
# MemoryPro / MemoryAnti (after the delaygo family above and a rerun of
# sibling_cohort.py): the cohort statistic and one run's endpoints
python figures/paper_plot.py --only sibling_cohort_ring_cosine
python figures/paper_plot.py --only memory_stimulus_endpoints
python figures/paper_plot.py --only memory_cue_interp
python figures/paper_plot.py --only memory_cue_interp_stacked
# DelayPro / DelayAnti (after the fdgo family above and a rerun of
# sibling_cohort.py): the same four figures for the response period
python figures/paper_plot.py --only sibling_cohort_ring_cosine_delaypro
python figures/paper_plot.py --only delaypro_response_endpoints
python figures/paper_plot.py --only delaypro_cue_interp
python figures/paper_plot.py --only delaypro_cue_interp_stacked

# every state-space analysis below end to end, each in its own process: shift
# with the 5-step timecourse, the untrained controls, structure, the lesion
# link, the Context lengths 240 and 960 ms, the transplant experiment and the
# state_space figures (which clears paper_plot/ like every mode run);
# --stages resumes a subset, --dry-run lists the commands, --fresh moves an
# existing state_space/ aside first
python multiple_task/run_state_space_pipeline.py

# additional state-space analysis
python multiple_task/state_space_shift.py
# category structure and task-vector additivity of the saved task centroids
python multiple_task/state_space_structure.py
# context-end task distance vs lesion-profile similarity, for runs that also
# have current trial_time lesion_plot.py caches. Rerun this link after
# reclustering/lesion updates; the state-space trajectories can be reused.
python multiple_task/state_space_vs_lesion.py
python figures/paper_plot.py --only state_space_vs_lesion
python figures/paper_plot.py --only state_space_vs_lesion_seeds
# rank state-space seeds and plot the best example without clearing other figures
python figures/paper_plot.py --only state_space_combined
# the L2 = 1e-4 example alone, hidden state above effective modulation
python figures/paper_plot.py --only state_space_pca_stacked
# untrained controls (fresh weights, the config of the selected L2 = 1e-4
# example run or of any run of its setting; seed 202 on the 2026-10-23
# caches, printed by paper_plot when no run of the setting has one), one per
# seed, then rerun the structure analysis so their category tests are
# included; the PCA figures take their Untrained panel from the first seed
python multiple_task/state_space_shift.py --untrained \
  --checkpoint multiple_tasks/savednet_everything_seed202_L21e4+hidden300+batch128+angle.pt \
  --init-seed 0 1 2 3 4 5 6 7
python multiple_task/state_space_structure.py
python figures/paper_plot.py --only state_space_combined
python figures/paper_plot.py --only state_space_category_vs_untrained
python figures/paper_plot.py --only state_space_category_separation_schematic
python figures/paper_plot.py --only state_space_rdm
python figures/paper_plot.py --only state_space_rdm_stats
python figures/paper_plot.py --only state_space_rdm_stats_vs_l2
python figures/paper_plot.py --only state_space_rdm_example
# modulation transplant: the response-direction change that the Context-end M alone
# produces under one and the same input (seconds per network; the trained
# cohort, then the untrained networks of the example run's setting)
python multiple_task/state_space_transplant.py
python multiple_task/state_space_transplant.py --untrained \
  --checkpoint multiple_tasks/savednet_everything_seed202_L21e4+hidden300+batch128+angle.pt \
  --init-seed 0 1 2 3 4 5 6 7
python figures/paper_plot.py --only state_space_transplant_r_values
# the same on another draw of the evaluation trials, into its own results file
python multiple_task/state_space_transplant.py --evaluation-seed 7 \
  --checkpoint multiple_tasks/savednet_everything_seed202_L21e4+hidden300+batch128+angle.pt

```

Every figure of the `state_space` mode is saved as `state_space_<figure>.png`
(`STATE_SPACE_PREFIX` in `paper_plot.py`; with the `_n` suffix when legends
are on); they carried `multitask_state_space_` until 2026-12-12. The
`state_space_vs_lesion` figures belong to the `lesion` mode and keep the
`multitask_` prefix.

The three analysis entry points share a small set of helpers.
`multiple_task/state_space_evaluation.py` owns checkpoint selection, evaluation
settings, network/trial preparation and untrained file naming; shift and
transplant both call it. `core/state_space_geometry.distance_angle_statistics`
owns the common OLS fit, task-label permutation test and scatter metadata.
Each experiment retains its own task pairing and response definitions.
Structure reuses its task distance matrix for the category test.

The state-space workflow is `state_space_shift.py` -> `state_space_structure.py`
-> `paper_plot.py`, with `state_space_vs_lesion.py` after
`state_space_structure.py` for the runs that also have lesion caches (see
[docs/multitask_analysis.md](multitask_analysis.md)).
The analysis saves original-feature task centroids, trial counts and display
PCA together in `state_space/state_space_pca_<aname>_noise0.01.pkl`, alongside
the existing distance-angle results. Display PCA is fitted in batches; the
analysis otherwise retains its full-trajectory workflow and memory requirements.
Without `--skip-pca`, the batch analysis clears top-level files in `state_space/` before regenerating
the four standard L2 cohorts, so `state_space_structure.py` has to be rerun
after it; it rewrites the distance-angle results pickle after every run, so an
interrupted batch keeps what it finished.
`python multiple_task/state_space_shift.py --checkpoint multiple_tasks/savednet_<aname>.pt --out-dir DIR`
analyzes only the named checkpoints and merges their entries into the results
pickle of `DIR` (default `state_space/`) without clearing anything, which is
how one run is tested in a scratch directory.

**Stimulus modality of the evaluation trials (2026-11-15).** The tasks of
the go, matching and category families may show their stimulus on either
input ring. The "random" mode of the task generator, which the state-space
trials need for its one timing per task, drew ONE modality per task for all
50 trials, and with the common evaluation seed (42) the same one in every
network: DelayPro, DelayAnti, ReactAnti, MemoryAnti and DMCGo on ring 1,
ReactPro, MemoryPro, the two matching tasks and DMCNoGo on ring 2. The
Context-end states and their PCA do not depend on it (no stimulus has been
shown), but the first stimulus step does. In the 25 L2 = 1e-4 runs of the
caches made before this date (medians over the runs; the 66 pairs of the
twelve tasks with one ring), task pairs that drew different rings differ by
10 to 24 degrees more than pairs that drew the same one, at equal
Context-end distances:

| | angle, same ring (30 pairs) | angle, different rings (36 pairs) | distance, same / different |
|---|---|---|---|
| hidden | 18.7 | 28.1 | 1.98 / 2.08 |
| M | 50.4 | 74.4 | 82.0 / 82.4 |
| W ⊙ M | 46.7 | 65.6 | 4.31 / 4.50 |

That term has nothing to do with the tasks' initial conditions and does not
average out over networks, so it lowers the distance-angle correlation: r is
0.32 to 0.40 over all 105 task pairs and 0.81 to 0.84 over the 30 same-ring
pairs alone (a subset, not an estimate of the corrected value). Two remedies
were considered:

1. **Both modalities per task (implemented).**
   `state_space_evaluation.prepare_evaluation` passes
   `generate_trials_wrap(balanced_stimulus_modalities=True)`: every task with
   a free modality shows each ring on half of its trials, with the timing and
   the seed unchanged. A task pair's angle is then the average over same-ring
   and cross-ring trial pairs in fixed proportion, so no pair is favored by a
   draw. The angle still contains the cross-ring trial pairs, an input
   difference and not a state difference, now as a level common to the pairs
   of free-modality tasks.
2. **Angles between trials of one modality only (not implemented).** The
   distance-angle average already pairs trials by stimulus index; it would
   also require the same ring. That removes the cross-modal input difference
   from the angle of every pair of free-modality tasks and is the cleaner
   comparison. It changes the definition of the statistic, and pairs whose
   rules fix different rings (DelayDM1 with DelayDM2) have no same-ring
   trials and would need the cross-ring angle kept or their own treatment.

Every state-space analysis reads these trials (shift and its timecourse,
the Context-length sweep, structure, the lesion link, the transplant), so
all state-space caches made before 2026-11-15 came from the one-modality
trials; nothing marks or checks it. They were regenerated together on
2026-12-11 (`run_state_space_pipeline.py --fresh`: 56 trained and 8
untrained networks), and the old ones were deleted. With both modalities
per task, r over all 105 task pairs of the 25 L2 = 1e-4 runs is 0.54 to 0.89
for the hidden state (median 0.79), 0.57 to 0.84 for M (0.75) and 0.73 to
0.93 for W ⊙ M (0.84), with permutation p < 0.05 in every run, against
medians of 0.32 to 0.40 in the old caches; the old same-ring subset (0.81 to
0.84) was close to these values. The
transplant experiment holds the input fixed by construction, so its angles
never contained the modality term; only its trial set changes.
`modulation_feedback.py` balances the modalities since the same date, and
so does `rule_cue_ablation.py`, which draws the clustering analysis's own
evaluation trials. The clustering's trials also have per-trial timing since
2026-11-16 (see [multitask_analysis.md](multitask_analysis.md#evaluation-trials-of-the-clustering));
the state-space trials keep one timing per task, drawn with their fixed
seed, because the analysis reads aligned steps.

**Multi-step direction analysis.** To supplement aligned results without
recomputing PCA or deleting structure/lesion caches:

```bash
python multiple_task/state_space_shift.py --steps 5 --skip-pca
python multiple_task/state_space_shift.py --steps 5 --skip-pca --untrained \
  --checkpoint multiple_tasks/savednet_everything_seed202_L21e4+hidden300+batch128+angle.pt \
  --init-seed 0 1 2 3 4 5 6 7
python figures/paper_plot.py --only state_space_r_timecourse
```

`--steps 5` without `--skip-pca` computes the same timecourse from the full
trace in the one pass that also writes the PCA caches (the batch clears the
top-level files first); `run_state_space_pipeline.py` runs it that way.
The default remains `--steps 1`. With multiple steps, the results pickle gains
a `timecourse` field per network, including the time step and per-step scatter,
r and task-label permutation results. Its existing top-level fields and
`state_space_dist_angle(_n)` still describe step 1.

For each representation, the context-end distances and task-pair list are
fixed to their first-step values. Step k compares the local updates
`x[onset+k-1] - x[onset+k-2]`, not the cumulative displacement from context end.
The decay-removed update uses that step's immediate predecessor,
`x[t] - lam*x[t-1]`. Angles retain the original equal weighting over shared
stimulus labels and all valid cross-task trial pairs within each label.
If an entire pair has no defined angle at a later step, its angle and that
step's r are undefined, with the original pair list retained. Partial
zero-length updates are omitted within a pair as in the first-step analysis.

The short forward records Context + N + 1 inputs: the extra record is needed
to recover M after the Nth stimulus update. It skips full-trial accuracy.
The window is checked against every task's next epoch boundary and trial
length; a window crossing into another phase raises an error rather than
silently changing the analysis.

`state_space_r_timecourse(_n)` shows r(k), with untrained controls
and four L2 cohorts, for the same three representations as the original
scatter: hidden, effective modulation, and effective modulation with linear
decay removed. Lines are means across networks, shading is sample SD, and
the x axis is the time since stimulus onset in ms (40 ms per step for these
networks).
It uses one compatible untrained configuration without PCA ranking.
Old single-step entries are explicitly skipped. Different horizons are
truncated to their common length; different simulation time steps are rejected.
An undefined r in any network leaves a gap at that cohort/time point, keeping
the cohort fixed. No per-time significance stars are drawn; the saved
permutation p-values are pointwise and are not corrected for multiple time
points.

This tests whether the distance–direction association persists beyond onset.
The natural trajectories still have task-specific inputs, including rule
cues, so this remains correlational evidence. The separate M transplant
experiment and context-centroid structure analysis are unchanged.

**Context length sweep (`--context-ms`, 2026-11-04).** The evaluation trials
align every task's Context to `FIXED_FIXATION_MS` (480 ms, 12 steps; earlier
written as 500 ms, which rounds down to the same 12 steps). While that is
short against the modulation time constant (100 steps at λ = 0.99) the
Context-end M grows about linearly with it, so the distances, angles, slopes
and the decay term's share of the step all scale with the length, whereas r
need not. `--context-ms N` runs every analysis of `state_space_shift.py` on
trials with an N-ms Context (rounded down to whole steps) and writes to
`state_space/context<N>ms/` (`state_space_evaluation.context_dir_of`; the
default length keeps `state_space/`), a directory of the same layout with its
own results pickle, `untrained/` and diagnostic figures, so lengths never
share a pickle; `--out-dir` still overrides it. The stimuli and timings are
the same draws at every length (the alignment shifts the generated trial and
adds the input noise afterwards).

```bash
for ms in 240 960; do
  python multiple_task/state_space_shift.py --steps 5 --skip-pca --context-ms $ms
  python multiple_task/state_space_shift.py --steps 5 --skip-pca --context-ms $ms --untrained \
    --checkpoint multiple_tasks/savednet_everything_seed202_L21e4+hidden300+batch128+angle.pt \
    --init-seed 0 1 2 3 4 5 6 7
done
python figures/paper_plot.py --only state_space_r_vs_context
```

`state_space_r_vs_context(_n)` reads the default directory and
every `context*ms/` directory (the length from the entries'
`fixed_fixation_ms`; a directory with no current entry or with several
lengths is skipped with a message) and draws, in the layout of the timecourse
figure (Untrained, then the four L2 cohorts), the mean r over runs at each
length with the sample SD, one line per bar of `state_space_r_values`
(decay-removed steps dashed), on a log2 axis of the length. Each length's
Untrained panel uses its own `untrained/` results (one source config); a
length without them leaves a gap. The figure is skipped below two lengths.
`state_space_structure.py`, `state_space_vs_lesion.py`, the transplant
experiment and every other figure read the default directory only.

**Time alignment of M (schema 3, 2026-11-02).** The network records M before
each update (`core/mpn.py`: `network_step` runs `forward`, which logs the M
that processes x[t], and updates M afterwards), while the recorded hidden
state h[t] is the response to x[t]; the recorded M[t] is therefore the state
before the update x[t] drives, one step behind h. `_context_states` puts M
and W ⊙ M on the hidden state's clock (`align_modulation_to_hidden`:
index t becomes the state after x[t], the recorded M[t + 1]; the last
recorded step, which has no successor, is dropped from every
representation). So the context-end M is the state after the last Context
input and the first step of M is the update the first stimulus input
drives. Caches written before this (no `m_alignment` marker, results
schema 2) took both one step early: the modulation context states were
missing the last Context update and the "first step" was that last Context
update rather than the stimulus-driven one, which also makes their
distance-angle r for M and W ⊙ M suspect, since the step and the initial
condition were then both set by the rule-cue input. `state_space_structure.py`
and `paper_plot.py` skip such caches and entries with a message; regenerate
them with the batch run and the untrained command above. Already aligned
PCA and distance-angle caches do not need network evaluation again.
`m_alignment` is propagated to structure summaries/cohorts and lesion-link
results and checked by their readers. To refresh these derived files from
aligned PCA and existing lesion caches, run `state_space_structure.py` then
`state_space_vs_lesion.py`; neither evaluates a network. Source summaries and
paper distance-angle plots share the same schema/alignment checks.

`python multiple_task/state_space_structure.py` reads every PCA cache and
tests, for the hidden state, M and W ⊙ M of each run, two properties of the
full-dimensional task centroids (nothing is recomputed from network activity,
so it runs in seconds). (1) Category structure: the separation score S defined below
against a null that shuffles the six category labels over the 15 tasks
(10,000 permutations, seed 0, one-sided p), plus the 15 × 15 centroid distance
matrix and its average-linkage ordering. (2) Task-vector additivity: for the
task pairs differing in one factor (`core/state_space_geometry.py`
`TASK_FACTOR_PAIRS`: pro to anti, delay to memory, delay to reaction,
modality 1 to 2, context cue, match to category) the mean pairwise cosine of
the centroid-difference vectors and the share of their variance along one
direction, against a null that permutes which centroid belongs to which task
(one-sided p per factor and pooled over factors). Per L2 cohort it also
averages the runs' distance matrices after dividing each by its mean
task-pair distance, and gives the mean matrix its own tree and category test
plus the seed-to-seed Spearman correlation of the per-run matrices. Per-run
results with the null arrays go to
`state_space/state_space_structure_<aname>_noise0.01.pkl`; every run's
statistics and the cohort means to `state_space/state_space_structure_results.pkl`.
`paper_plot.py` draws them in `state_space` mode: `state_space_rdm` (the
lower triangle of the L2 = `STATE_SPACE_EXAMPLE_L2` cohort's mean W ⊙ M
matrix, ordered by its tree drawn above it, task labels on their category
color, the representation and run count in the legend, and the
"distance / mean distance" color scale as a separate
`state_space_rdm_colorbar_eff_mod` figure in the style of
`heatmap_colorbar`), `state_space_rdm_stats` (the statistics of that mean
matrix as two histograms, `state_space_rdm_stats_eff_mod`: the
label-permutation null of its category separation S with the observed S as
a black line and S and p in the title, and the Spearman correlation between
every two runs' matrices with the median as a black line; cohort means saved
without these arrays are skipped), `state_space_rdm_stats_vs_l2` (the same
two statistics for every L2 cohort, `state_space_rdm_stats_vs_l2_eff_mod`:
S of each cohort's mean matrix, filled when p < 0.05 with the p above it and
the null 95th percentile as a gray dash, and every run pair's Spearman
correlation with the cohort median; tick labels count the runs),
`state_space_rdm_example` (the same drawing of the
selected single run's W ⊙ M matrix in its own distance units,
`state_space_rdm_example_eff_mod` with its own colorbar figure),
and `state_space_category_vs_untrained` (every run's S for the hidden state
and W ⊙ M per L2 cohort beside the untrained networks, described below).
The task-vector
statistics are computed and cached but have no paper figure; raw M stays in
the caches.

Paper examples are selected within `STATE_SPACE_EXAMPLE_L2` (currently `1e-4`)
using full-dimensional effective-modulation task centers. Same-category task
distances are averaged equally across categories; different-category distances
are averaged equally across category pairs. The score is
`(between - within) / (between + within)`, with larger scores preferred.
Categories follow the six paper color groups. All valid seeds are ranked and
their scores printed when the figures render (the ranking was saved as
`paper_plot/multitask_state_space_centroid_scores.json` until 2026-11-09);
missing high-dimensional centers are reported, never replaced with a 2D score.
The best seed supplies all three PCA example panels, with names breaking ties.
Each of the three PCA figures
(`state_space_{hidden,mod,eff_mod}_seed<S>_seed<S>.png`, with the seeds of its
two trained runs; `--only state_space_combined`) has three panels: on the left the untrained
control (titled "Untrained", described below; without its cache the figure
holds the two trained panels and the command to build it is printed), in
the middle that selected L2 = 1e-4 run, on the right the run of the
L2 = 1e-2 cohort (`STATE_SPACE_STRONG_L2`), whose category structure is the
strongest, selected by the same criterion; that cohort's ranking is
printed too (formerly `multitask_state_space_centroid_scores_L21e2.json`). The
panels are separate PCA spaces with their own axes, the trained ones titled
by their L2, under one color key; a figure is skipped when either trained
cohort has no analyzed run.
`--only state_space_pca_stacked` draws a compact view of the selected
L2 = 1e-4 run alone, `state_space_pca_stacked_seed<S>.png`: its hidden-state panel
above its effective-modulation panel, at the panel size of the stacked
rule-cue sweep figures (1.586 in wide and together as tall,
`_PRO_ANTI_CUE_STACK_BOX_IN`; about one panel of those PCA figures, half
the height each), so it can stand beside them. The two are separate PCA spaces: each y
label names its representation, the PC1 label stands under the bottom panel
only, the ticks carry no numbers, and there is no color key (it is the one
of the PCA figures).

The Untrained panel of each PCA figure is the same context-end PCA of an
untrained network (hidden state, M or W ⊙ M), at the trained panels' size
and colors. The network has the architecture and config of the selected
L2 = 1e-4 example run but fresh random weights (seed `UNTRAINED_INIT_SEED`
= 0, η at its initial value 1.0); no trained weight is used, and the
training run's own initialization was never saved.
It runs on the same evaluation trials, so its task separation is what the
rule-cue inputs produce through random weights. L2 acts only during training,
so one untrained network serves every cohort. Generate the caches first, one
network per `--init-seed` (eight here; each takes about as long as one
trained run), from the checkpoint of the selected example run or of any run
of its training setting: an untrained network depends only on the setting's
`net_params` and the init seed (`core/network_loading.build_network`), so
the controls built from one run are the same networks for every run of the
setting. The example run is re-ranked whenever the cohort's caches change
(seed 921 among the first seven L2 = 1e-4 runs, seed 202 among the 25
analyzed on 2026-10-23 and again on the caches of 2026-12-11); the figures
with untrained networks read the
current run's own controls when it has them and otherwise those of the
first run of its setting in name order (`paper_plot._untrained_source`,
which prints the run it used), so re-ranking never requires rebuilding
them. When no run of the setting has controls, the skipped figures print
the command:
```bash
python multiple_task/state_space_shift.py --untrained \
  --checkpoint multiple_tasks/savednet_everything_seed202_L21e4+hidden300+batch128+angle.pt \
  --init-seed 0 1 2 3 4 5 6 7
python multiple_task/state_space_structure.py
```
This writes only to `state_space/untrained/`: per seed the PCA cache
`state_space_pca_<aname>_init<seed>_noise0.01.pkl` (marked `untrained`, with
`init_seed` and `config_source`) and its diagnostic figures, and the networks'
own distance-angle results, `initial_condition_distance_vs_angle_results.pkl`
keyed by `<aname>_init<seed>`, with the fields of a trained run's entry
(permutation test and decay-removed steps included), the same marks, and
`l2_info` None (the config's L2 kept as `config_l2_info`). This is the
no-learning control of the distance-angle relation: the rule cue is on for the
whole trial, so the decay-removed step carries the cue as well, and distinct cues
could tie M distance to step angle without any training. The subdirectory
keeps these files out of the trained runs' structure glob, seed rankings and
R-value cohorts, and the batch run's cleanup leaves it in place. The PCA
figures draw the network of `STATE_SPACE_UNTRAINED_INIT_SEED` (0); the
category separation S of every untrained network is in the category figure
below.

`state_space_structure.py` gives every untrained network the same category
and task-vector tests as a trained run (`state_space/untrained/state_space_structure_<aname>_init<seed>_noise0.01.pkl`)
and stores their summaries under `untrained` in
`state_space_structure_results.pkl`, apart from `runs` and the L2 `cohorts`,
which they never enter. `python figures/paper_plot.py --only state_space_category_vs_untrained`
draws `state_space_category_vs_untrained.png`: the category
separation S of every run of the four L2 cohorts for the hidden state and
W ⊙ M, one point per network, filled when its permutation p < 0.05, the range of the runs'
null 95th percentiles as a gray band and the median as a dash, with an
"Untrained" column of the example config's untrained networks to their
left, set apart by a gap and a dotted line, and above each trained column
the two-sided Mann-Whitney p of its runs' S against the untrained
networks' (also in the save message). It is skipped, with the
commands above, until the structure results hold an untrained network of
that training setting.
`--only state_space_category_vs_untrained_l2e4` draws a plain version for
the main cohort, `state_space_category_vs_untrained_l2e4.png`:
the untrained networks and the L2 = 1e-4 runs only, the hidden state above
the effective modulation, drawn in grey
(`_STATE_SPACE_STACK_POINT_COLOR`), one point per network and no summary line (until 2026-12-21
the median was drawn as a dash; the save message still gives it). The two
stacked panels share the column labels, the y axis and its label. They have
the rows of the stacked figures the figure stands beside
(`state_space_pca_stacked` and the stacked rule-cue sweeps): together
1.586 in tall (`_PRO_ANTI_CUE_STACK_BOX_IN`) with the same gap, so the rows
line up, and 1.0 in wide (`_STATE_SPACE_STACK_WIDTH_IN`). The panels carry
no name of their own (hidden state above, effective modulation below, as
the PCA stack's y labels say); until 2026-12-12 each named its
representation inside the axes and the stack was one PCA panel, 1.524 in,
in height and width. It shows no null band and marks no significance (no filled
points, no counts under the ticks, no p on the panel); the Mann-Whitney p
against the untrained networks is still printed in the save message.

`--only state_space_category_separation_schematic` draws a schematic of
what S measures, `state_space_category_separation_schematic.png`: the 15
task centers in their category colors in two invented state spaces, on the
left with positions unrelated to the category (S ≈ 0), on the right with
the tasks of one category together (S > 0), and a line between every two
centers of one category, so the lines are the within-category distances.
It is the one figure of the `state_space` mode that reads no run: the
positions are synthetic and far more separated than any measured network
(S = 0.65 on the right, against a median of 0.06 for the trained hidden
state), so it explains the score and must not be captioned as data; the S
of the drawn points, from `task_centroid_separation`, is printed in the
save message. `python figures/cartoon.py --figure separation` writes a
copy of it to `cartoon_plot/cartoon_category_separation.png`.

Distance-angle regression uses ordinary least squares with a fitted intercept:
`angle = intercept + slope * distance`. The existing `(r, slope, p)` tuples
remain unchanged in structure (`r` is Pearson correlation; that `p` is the
nominal OLS slope-test value, which assumes independent task pairs), while
`scatter[representation]` records the intercept (`regression`,
`through_origin=False`), the task names of every pair (`pair_rules`) and the
reported test, `permutation`: a two-sided task-label permutation (Mantel-type)
p of `r` from 10,000 relabelings of the 15 tasks
(`DISTANCE_ANGLE_N_PERMUTATIONS`, seed 0), because the 105 pairs share tasks.
Besides `hidden`, `mod` and `eff_mod`, whose first step is x[t] − x[t−1] with
every representation on the hidden state's clock (see the time alignment
above), each entry holds `mod_hebb` and `eff_mod_hebb`. The modulation update is
M[t] = λ M[t−1] + η post ⊗ pre, clamped to the M bounds, so the full step
contains −(1 − λ) M[t−1]: a component along the initial condition itself, which
ties the step angle to the initial-condition distance without any
task-dependent computation. The decay-removed step x[t] − λ x[t−1] takes it
out, with λ read from the checkpoint's `mp_layer1.lam` (saved as
`retention`). What remains is not the Hebbian outer product alone: the update
is clamped to the M bounds (and passed through the M activation), and those
corrections stay in the remainder; after a native step the transplant
diagnostics of the 2026-12-11 cohort put a median 5% of M entries at the
bounds at L2 = 1e-4 and 12% at L2 = 1e-5. The figures therefore name the step
by what is removed ("- decay", "decay removed"; earlier versions said
"Hebbian term only"), while the saved keys `mod_hebb`, `eff_mod_hebb` and
`hebbian_term` keep their names. `step_norms` records the mean trial norms of
the initial condition, the full step and, for the modulation representations,
its decay term and that remainder.
`paper_plot.py` draws saved values only: `state_space_dist_angle` shows three
panels of the selected run, the hidden state and W ⊙ M with the full first
step and W ⊙ M with the decay removed (the two W ⊙ M panels on one y
range), each with r and the permutation p; `state_space_r_values` shows one
bar per representation and L2 cohort, raw M included (decay-removed bars
hatched, one dot per run, filled when its permutation p < 0.05; above each
bar the cohort-level tests `paper_plot.py` computes from those r since
2026-11-10: asterisks for the two-sided Wilcoxon signed-rank test of the
cohort's r against zero and, one line up, daggers for the two-sided
Mann–Whitney U test against the same bar of the untrained networks, one to
three marks for BH q < 0.05, 0.01, 0.001 within each kind of test over the
figure's bars; the saved message lists every n, median and q, and a cohort
of six networks cannot reach a Wilcoxon p below 0.031), preceded by
an "Untrained" panel of the same bars when `state_space/untrained/` holds
distance-angle results of networks built from the selected example run's
config or from another run of its setting (one dot per init seed; without
them the four cohort panels are drawn and the command to add the control is
printed). Caches
without the permutation test or the decay-removed steps are skipped, never refitted;
regenerate them with `state_space_shift.py`.

**Modulation transplant (`state_space_transplant.py`, 2026-11-03).** The
distance-angle relation above pairs trials of two tasks by their stimulus
label only, so the two first steps it compares are responses to inputs that
differ in modality, exact direction, strength, a second stimulus and the
rule cue; part of the angle is an input difference. The transplant
experiment holds the input fixed and changes only the state. It reuses the
evaluation trials of `state_space_shift.py` (`state_space_evaluation.prepare_evaluation`: same
seed, trials, noise and Context alignment), runs every trial through its
Context period and clones the plastic layer's live M after the last
Context update (the aligned context-end state; the network has one plastic
layer and no hidden recurrence, so M is its whole memory). For an ordered
task pair (host A, donor B) the k-th trial of A hosts the k-th trial of B:
from M_A and from M_B the network takes one step under the host's onset
input. The response vectors are F(M) − M for M (the network's own update,
decay, M activation and clipping included), W ⊙ (F(M) − M) for W ⊙ M, and
h(M, x_on) − h(M, x_ctx) for the hidden state (the response to the onset
input minus the response to the host's last Context input, both read with
M frozen). The hidden vector is a frozen-M stimulus-response difference,
not the historical h[t] − h[t−1]. Each branch subtracts its own baseline and the jump
the transplant itself causes is not counted. The angle between the two
branches' response vectors is averaged over the paired trials and over both hosting
directions (both kept in `angles_deg_by_host`), the distance is
‖M_A − M_B‖ over the paired trials for every representation, and the 105
pairs give the same free-intercept OLS r and task-label permutation p as
above. The x axis is the M distance for every representation: the question
is how the response change follows the state change. Controls recorded
with every network: the self transplant (M_A into its own trials) must
reproduce the uninterrupted run's onset response and M to 1e-4
(`native_check`; the run aborts otherwise); same-task transplants (the
(k − 1)-th trial of the host's own task donates) give the angle that
Context input noise alone produces (`within_task_angle_deg`, a noise
baseline, not a guaranteed lower bound; drawn as a dotted line in the per-network
diagnostic scatter); `step_norms` keeps the mean norms of the start
state, of the native and transplanted steps and of the decay term
(1 − λ) M, and the share of M entries at the bounds after native and
transplanted steps. Zero-norm responses are skipped separately for each
representation, never given an angle. A task pair requires defined mean
angles in both hosting directions. Incomplete pair matrices retain their
descriptive r when defined but skip the permutation test with a recorded
reason. Empty or constant data produce an explicitly undefined r instead
of aborting the network batch. The paper r summary omits entries whose r
or permutation test is undefined, reporting the reason. On
the 2026-12-11 cohort the decay term is 4% of the native M step at
L2 = 1e-5, 3% at 1e-4, 5% at 1e-3 and 9% at 1e-2 (run means), and the median
share of M entries at the bounds after the native step is 12%, 5%, 3% and 1%
at L2 = 1e-5, 1e-4, 1e-3 and 1e-2 (the 2026-11-03 cohort, on the
one-modality trials, gave the same values within a point): neither is one
number across the cohorts, so report them per cohort. The M response's r has
a median of 0.91 to 0.95 in each L2 cohort and 0.65 in the eight untrained
networks. r
and p remain an association of two task-pair matrices: the intervention is
on M, but the correlation is not a test of a causal effect, and moving the
state does not show that a task's behavior or rule moves with it. The two
branches of one comparison see the same input tensor, but the inputs
themselves (stimuli, Context noise, hence M) depend on the evaluation
seed; `--evaluation-seed N` reruns everything on another draw into
`transplant_results_evalN.pkl`. Outputs go to `state_space/transplant/`,
which the batch cleanup of `state_space_shift.py` leaves alone:
`transplant_results.pkl` keyed by run name (schema 1, `experiment`
`modulation_transplant`, `evaluation_seed`, `rval_dict`, `scatter`,
`step_norms`, `native_check`) and one diagnostic scatter per network
(`transplant_<aname>.png`); without arguments the cohort is analyzed from
scratch, `--checkpoint` merges the named runs, and
`--untrained --checkpoint PATH --init-seed S ...` writes untrained
networks of that run's config to `state_space/transplant/untrained/`
with the marks of the distance-angle untrained entries (`untrained`,
`init_seed`, `config_source`, `l2_info` None). `python figures/paper_plot.py
--only state_space_transplant_r_values` draws
`state_space_transplant_r_values.png` like `state_space_r_values`:
one bar per representation (frozen-M hidden response, full M and W ⊙ M updates; no
decay-removed bar, the decay term's share is in `step_norms`)
and L2 cohort with one dot per run, filled when its permutation p < 0.05,
and the same cohort-level marks above each bar (against zero, and against
the untrained networks' transplant r),
preceded by an "Untrained" panel when `state_space/transplant/untrained/`
holds networks of a matching trained transplant configuration. Selection
uses the transplant results' own `config_source` metadata, prefers the
example L2 cohort, and uses one source so init seeds are not counted twice;
it does not require the natural-trajectory PCA ranking or caches. The
matched-stimulus figures above stay as the correlational counterpart.

Every figure of the `two_in_multiple` mode (the sibling-task figures of this
file) is saved with the prefix `2inm_` (`TWO_IN_MULTIPLE_PREFIX` in
`paper_plot.py`), which sets them apart from the `multitask_` figures of the
other multi-task modes; they carried `multitask_` until 2026-12-12.

`python figures/paper_plot.py --only sibling_cue_interp` draws the multi-task analog
of the two-task pro/anti interpolation for the DelayDM and DMC families (each
figure's run chosen automatically unless `DELAYDM_ANAME` / `DMCGO_ANAME` pin
one; see the end of this file):
`2inm_{delaydm,dmcgo}_cue_interp_{gradient,long_delay_endpoint}_{emodulation,hidden}_{2d,3d}_seed<S>.png`
and `2inm_{delaydm,dmcgo}_cue_interp_{gradient,long_delay_endpoint}_legend.png`.
`2d` draws one line per sweep trial against alpha for each PC of the plane
(square panels, alpha ticks on every panel, y limits hugging each panel's own
lines with 8% padding below and 25% above, so columns are not on a shared
scale) and `3d` the trial lines in the plane against alpha. The legend is a
separate figure per family and method,
holding the DMC cluster lines and, for the gradient method, the converged /
hollow markers (DelayDM endpoint sweeps need none). The alpha ramp of the
markers has its own legend, `2inm_alpha_colorscheme.png` (`--only
sibling_alpha_colorscheme`): the two-task `twotask_alpha_colorscheme` strip
drawn by the same renderer (`_draw_alpha_colorscheme`) with the alphas of the
cached sweeps, from "Own rule" (alpha = 0, the cue of the rule whose stimulus
is held) to "Sibling rule" (alpha = 1). Its ends carry no rule names, so it
serves the sweep figures of every family, including the MemoryPro /
MemoryAnti and DelayPro / DelayAnti ones below. By default the sweeps
draw one trial per stimulus direction instead of all of them, in `2d`, `3d`
and the `_cue_interp` endpoint overlays (`SIBLING_ONE_TRIAL_PER_STIMULUS`,
True; `--sibling-one-trial-per-stimulus` states it explicitly).
`python figures/paper_plot.py --no-sibling-one-trial-per-stimulus --only
sibling_cue_interp` draws every sweep trial instead; output names are the
same either way, so each run replaces the other's figures.
Each trial is chosen by two things at once, its stimulus magnitude and how
smoothly its endpoint follows the cue (`_one_trial_per_stimulus`): against a
target magnitude a trial costs its distance from the target plus, if it
switches attractor (score above 0.1), `_SIBLING_SMOOTHNESS_WEIGHT` (2) times
its attractor-switch score (below), the target is the trials' own magnitude
at which the costliest direction pays least for its cheapest trial (ties
toward 1.0), and each direction draws its cheapest trial. A jump just over a
tenth of a PC's span therefore weighs as much as a magnitude 0.2 off target.
A score at or below 0.1 is drift, not a jump, and costs nothing. Counting it
let the drift choose among exact matches on the magnitude grid, where every
direction has a trial at every level (a seed 42 test run drew 0.6 or 0.8 in
all four sweeps). Uncounted, the target leaves 1.0 only when a direction's
trial at 1.0 jumps: over the 100 DelayDM sweeps of the grid caches (25 runs,
two representations, two base rules) 28 draw 1.0, against 21 with the drift
counted, and the figure runs draw 0.8 and 0.6 (seed 62 hidden) and 1.0 and
0.8 (seed 42 e_modulation). DMC trials, all at magnitude 1 and not scored for
switches, simply deduplicate. The DelayDM trials need the score because their
settled endpoints are a discrete set of attractors, not a ring: on the seed
62 hidden sweep of the grid caches the 40 trials of a base rule land on 11-24
distinct endpoints per alpha (full 300-d hidden state, tolerance 0.01), and
28-82% of the trials share theirs with a trial of another direction; on the
pre-grid caches they had mostly collapsed onto them 2.4 s into the delay. As
the cue moves the basin boundaries, a trial near one hops to a neighboring
attractor between two alphas, which draws as a jump. The score
(`_cue_interp_attractor_switch_scores`) works in the six cached PCs: per
consecutive alpha pair, a trial's step minus the median step of all trials
(the common motion the cue gives every endpoint), per PC, over that PC's span
across the sweep; a trial whose largest value exceeds 0.1
(`_SIBLING_ATTRACTOR_SWITCH_FRACTION`) switches. The six-PC norm alone does not
work, since the common drift dominates it. On seed 62 the per-PC score flags
11/40 and 22/40 trials, which depart from the common motion by 0.08-0.29 in
the full hidden space (median 0.16-0.17) against a median of 0.05-0.08 for
the rest (pre-grid: 6/32 and 10/32, every one of them also hopping in the
full space). It also catches runs whose whole population changes attractor:
on seed 753 every hidden trial of both base rules switches, DelayDM1's
between alpha 0 and 0.5 and DelayDM2's mostly between alpha 0.8 and 1.0,
each at its own alpha and mostly along hidden PC4 or PC6. Each base rule
chooses its target on its own. On the seed 62 hidden sweep, where a DelayDM2
direction has no trial that stays, the magnitudes alone draw jumps of 0.21
and 0.24 (DelayDM1 and DelayDM2 bases), weight 1 draws 0.14 and 0.19, and 2
leaves DelayDM1 without a switching trial (largest score 0.09) and DelayDM2
at 0.19, every direction within 0.2 of its target. The saved message gives the
target magnitudes, the largest drawn score and how many drawn trials exceed
0.1. DMC sweeps are not scored (`_SIBLING_ATTRACTOR_SWITCH_FAMILIES`), since
their large step, taken by every trial at the same alpha, is the
response-cluster swap the figures show. This is a selection for legibility,
so the caption must state it, e.g. "one trial per stimulus direction, matched
in stimulus strength and preferring trials whose endpoint stays on one
attractor along the sweep".
`multiple_task/sibling_fixed_point_analysis.py` runs the sweep after each method's
base analysis: the stimulus is held at one base rule's trials while its
one-hot rule cue fades out and the sibling's fades in,
`x_alpha = x_base + alpha * (e_sibling - e_base)`, over the 11 alphas 0.0,
0.1, ..., 1.0 fixed by `SIBLING_CUE_INTERP_N_ALPHA` (no CLI option; the
two-task sweep uses the same grid). The two-task sweep mixed whole trials, which is a cue
mix only because pro and anti share their stimulus; the DelayDM rules present
their stimulus on different modalities, so only the cue channels move here and
both rules serve as base in turn (`SIBLING_CUE_INTERP_BASE_RULES`), whereas
DMCGo and DMCNoGo share one stimulus structure and DMCGo alone is swept. For
DelayDM, alpha = 1 is an input the network never saw in training (each rule
presents its stimulus on its own modality); for DMC it is an ordinary, trained
DMCNoGo input for the same stimulus, and its long-delay endpoint lands on
DMCNoGo's own endpoint. The `long_delay_endpoint` sweep draws the base
endpoints' long-delay trials again (for DelayDM every direction at each
magnitude level, for DMC random directions; see below), reruns the base
rule's trials at every alpha and keeps the settled endpoint; the `gradient` sweep reuses the per-rule dense-angle template
(`core.grad_fixed_points.build_dense_stimulus_template`, eight directions, the
DelayDM magnitudes) and solves the true delay fixed point at every alpha with
the per-rule budgets. Both are projected onto the method's joint delay basis
(`*_cue_interp_*pc_projections_*.pkl`). The sweep figures pick their plane
on the sweep's own fixed points (see the end of this file): for DelayDM the
plane in which they stay best separated by stimulus direction at every
alpha, for DMC a PC on which the response clusters keep their order (top
row) beside a PC on which they swap (bottom row). Colors follow the alpha
ramp of SCHEME family 5 (dark at alpha = 0, light at alpha = 1; filled = converged,
hollow = not, for both methods). In the DMC figures the connecting lines are
colored by the base trial's memory cluster at alpha = 0. The two clusters are
the category the
network must respond to: "respond to category 1" holds DMCGo trials whose
first stimulus is in category 1 (locations 0-3, below pi) together with
DMCNoGo trials whose first stimulus is in category 2 (locations 4-7), since
both respond to a category-1 second stimulus; "respond to category 2" is the
complement. This is the labeling the plane is picked to separate; whether
the state codes the category that way is the question of the
[cohort statistics](#sibling-task-cohort-statistics), which say it does
not (the two rules' category axes are orthogonal in the full space).
`python figures/paper_plot.py --only onetask_stimulus_colorwheel`
saves, beside the stimulus colorwheel, `onetask_stimulus_colorwheel_dmc_category`:
the eight DMC stimulus locations (0.05 pi to 1.80 pi, offset from the ring
directions so none lies on the boundary at 0 / pi) in their direction colors,
on a circle split into category 1 (upper half, blue) and category 2 (lower
half, green) in these cluster colors. The labels are read from the `group_labels` saved in the
projection cache or
derived from the stimulus for caches written before them, so the swap of the
two clusters under the sibling's cue is visible; DelayDM lines are colored by
their stimulus direction (the plain figure's clusters, SCHEME family 1), so
each direction's trials can be followed across alpha. The long-delay
endpoint figures (`2inm_{delaydm,dmcgo}_long_delay_endpoint_{emodulation,hidden}`)
use the same colors for their endpoints and trajectories, the stimulus
direction for DelayDM and the response category for DMC (blue "respond to
category 1", green "respond to category 2", listed in the DMC endpoint
legend), with marker shape and trajectory line style giving the task; the
gradient-method geometry figures
(`2inm_{delaydm,dmcgo}_fixed_point_geometry_{emodulation,hidden}`) color
their fixed points the same way, the DMC categories in their in-panel legend.
When the endpoint sweep is cached, the base endpoint figure is saved unchanged
and a second copy with the `_cue_interp` suffix
(`..._long_delay_endpoint_{emodulation,hidden}_cue_interp`, legend
`..._long_delay_endpoint_legend_cue_interp`) overlays each sweep trial's path
across alpha in the same two planes: hue follows the endpoints (the stimulus
direction for DelayDM, the trial's alpha = 0 cluster for DMC),
each path starts on its trial's own endpoint (the sweep reruns the base
rule's endpoint trials, and at alpha = 0 their input is unchanged, so the
start differs from that endpoint only by the slow drift between the two
settle times: the base endpoints settle both tasks together, the sweep each
base rule alone. On the grid caches that is at most 0.3% of the endpoint
range in the figure runs, 5% in the worst of the 25, so the start is not
marked again), and the alpha = 1 end takes
the sibling's marker, hollow, with dots at the intermediate alphas along a
dotted path; that legend gains one entry per sweep direction. The
sweep always runs together with the method's base
analysis, so rerunning a family regenerates its base artifacts from new random
trials as well.

**Long-delay endpoints are settled to fixed points.** The trials' own long
delay (DelayDM 5 s, DMC 10 s) is too short for the modulation to converge:
tau_M is 4 s at lambda = 0.99, and on seed 921 (2026-10-22, pre-grid) none
of the 64 endpoints per family met the gradient solver's criterion at the
end of the trial (median
normalized residual 0.24 for DelayDM, 0.04 for DMC). Run past that delay on
the same input, the DelayDM W⊙M endpoints still moved 67% of their spread and
the direction separation of the e_modulation endpoint plane fell from 1.18 to
0.13; DMC moved under 10% and kept its geometry. Both the base endpoints and
every alpha of the endpoint sweep therefore keep running on the delay's
constant input after the trial's delay until every trial's leak-normalized
one-step residual ||F(M) - M|| / (||M|| (1 - lambda)) is at most
`DEFAULT_REL_TOL_UNDAMPED` (1e-2), the gradient solver's criterion, with
`SIBLING_MAX_SETTLE_MS` (100 s) as the cap. The endpoint caches
record `settle_ms`, `endpoint_delay_ms`, each trial's `rel_step_undamped` and
`is_fixed`, and the projected trajectories run from delay onset to the
settled endpoint. A trial still above the criterion at the cap is drawn
hollow in the sweep figures and the PC-pair galleries (the automatic run
selection below skips such runs, so in `paper_plot.py` this happens only for a
pinned run); in the endpoint figure,
where hollow markers already mean the sweep's alpha = 1 end, its count is
printed with the saved figure instead. Endpoint caches written before
settling (endpoint version 2, sweep version 1) hold the unsettled end-of-trial
state; rerun the analysis to replace them.

**DelayDM long-delay trials sit on a fixed magnitude grid.** Each DelayDM rule
runs 40 long-delay trials: the eight directions, balanced, each at every level
of `DELAYDM_FP_STIM_MAGNITUDES` (0.6, 0.8, 1.0, 1.2, 1.4), the levels the
gradient solve uses (`SIBLING_STIM_MAGNITUDES`,
`_long_period_trials_per_rule`). The generator draws stim1's strength at random
(mean 0.8-1.2 plus or minus a coherence of 0.08, 0.16 or 0.32) and writes
strength * (sin θ, cos θ) on the rule's stimulus ring;
`_apply_stimulus_magnitudes` overwrites those two channels during
stim1 with level * (sin θ, cos θ), a direction's five trials taking the levels
in trial order, after checking that they held the generated strength. The
sibling rules share their generator state, so the k-th trial of both has the
same direction and level, and the rule-cue sweep draws the same trials again,
so its alpha = 0 reruns the base endpoints' trials. stim2 and the response, which a
settled delay1 endpoint never reaches, are left as generated. DMC keeps 32
trials per rule at random directions and magnitude 1
(`SIBLING_LONG_PERIOD_TRIALS_PER_RULE`). The caches record the levels
(`stimulus_magnitude_levels`; endpoint version 4, sweep version 3). Caches
written before the grid hold 32 trials per rule, four random magnitudes per
direction; the DelayDM caches of all 25 L2 = 1e-4 runs were rerun on the
grid on 2026-10-26 (the DMC caches are unchanged), and the DelayDM numbers in
this file come from them unless marked pre-grid or dated earlier. The ring
is read from the data
(`_stimulus_ring_channels`: the two channels on during stim1 and off during
fix1), which needs no channel layout.

**The gradient method anchors the stimulus ring after both fixation
channels.** `core.grad_fixed_points.detect_stimulus_channels`, which places
the dense-angle stimulus of the gradient solve and the gradient rule-cue sweep,
finds the strongest stimulus channel and pairs it from the layout, with the
rings starting after `n_fixate` fixation channels: 2 with `fixate_off`, as on
these networks, else 1. Until 2026-10-26 it counted the channels on during
fix1 instead, and the fixation-off channel, silent there, made it pair the ring
one channel early (DelayDM1 (1, 2) for the ring (2, 3)). No gradient sibling
cache was written before the fix; the one-task and two-task runs have one
fixation channel, so their solves are unchanged.

**The PC pair and the example runs are chosen by fixed-point separation.**
Every figure picks two of its six joint delay PCs ("Joint Memory 1 PC" on
the axes, after the period's name in the heatmaps) by how well they separate
the fixed points it draws, measured as the mean distance from each group's
centroid to the nearest other group's centroid divided by the mean distance
of the fixed points from their own group's centroid
(`core.sibling_geometry`). Each long-delay endpoint figure draws the default
PC1-PC2 plane beside the best pair of its endpoints
(`best_task_specific_pc_pair`), with both sibling tasks' fixed points pooled
and grouped by stimulus direction for DelayDM and by response category for
DMC ("respond to category 1 / 2", the memory clusters the sweep lines are
colored by), so the same stimulus or category of both tasks should cluster.
For DelayDM each task's mean endpoint is removed first (`remove_task_offsets`)
and the selected panel is drawn in those task-aligned coordinates (axis
labels "task-aligned"; trajectories and the overlaid sweep shifted with their
task), while PC1-PC2 stays raw. The two DelayDM tasks receive the stimulus on
different modalities and store it at places offset by a task-wide
translation: pooled raw, no run clusters the same direction across tasks in
W⊙M (best pair 0.48 of 25 runs on the grid caches, median 0.30; seed 42 0.04
in the full W⊙M space), while with the offset removed seed 42 reaches 1.50
(median 0.59; 0.75 in the full space). The aligned panel therefore shows a
shared direction geometry up to a translation, and the raw panel the
translation itself. Hidden states overlap across tasks more without it (best
raw pair 0.84, median 0.36), yet alignment still helps (seed 434, the hidden
endpoint run: 0.70 raw, 1.32 aligned). DMC needs no alignment, its
response categories already share an axis across tasks. The DelayDM rule-cue
sweep figures score the sweep's own fixed points instead
(`best_sweep_pc_pair`): the separation by stimulus direction
at every alpha of both base rules, taken at its minimum, so a plane in which
the directions merge anywhere along the sweep, or a trial hops to another
direction's attractor, is not chosen. The endpoints alone cannot judge the
sweep, whose middle and alpha = 1 end (an input never trained) they never
see. The DMC sweep figure shows the two response clusters swapping under
the sibling's cue (in the plane chosen for it; see the cohort statistics
below) and draws each PC on its own row, so a separable-at-every-
alpha score would select against it and a pair scored as a plane can hide a
row with no clusters at all (an axis that only adds little spread). It
instead pairs two PCs chosen on their own (`best_dmc_sweep_pc_pair`): on each
PC the clusters, labelled at alpha = 0, are separated at both ends of the
sweep along that PC alone, and the smaller of the two scores the PC as kept
when the clusters keep their order and as swapped when it reverses. The best
kept PC is the top row ("what was seen") and the best swapped PC the bottom
row ("what to respond to"); the pair scores the smaller of the two. The
middle of the sweep is not scored, so a run whose fixed points hop between
the clusters mid-sweep can still be chosen. `python figures/paper_plot.py
--sibling-dmc-keep-every-alpha --only sibling_cue_interp`
(`SIBLING_DMC_KEEP_AT_EVERY_ALPHA`) instead requires the kept PC to keep the
order at every alpha and scores it by its smallest separation over all of
them: a cleaner top row, though the separation ratio is relative to the
clusters' spread, so the chosen swap can be small next to the row's range.
The swapped PC is judged at the ends either way, since a swap has to cross
somewhere in between; the option changes the DMC sweep figures' plane and
run, not their names. The sibling figures are
illustrations, so with `DELAYDM_ANAME` / `DMCGO_ANAME` = None (the default)
each figure (endpoint or sweep, per representation) also takes its own run:
the cached run of the `SIBLING_L2` cohort (L2 = 1e-4) with the highest
best-pair score of that figure, ties to the lowest seed; a run name in
either constant pins every
figure of that family to one run instead. A DelayDM sweep figure weighs its
best-pair score by the trials it draws (every trial, or the one-trial view
above; `_cue_interp_drawn_legibility`): times
min(1, 0.1 / the largest drawn attractor-switch score), so a run whose lines
jump no further than the switch threshold keeps its score
(`_sibling_sweep_ranked_score`), and every run whose drawn direction means
span less than 5% of a `2d` panel's range (`_SIBLING_MIN_DIRECTION_SPREAD`;
per panel the median over alpha, smallest over panels) is ranked after all
the others. The separation ratio alone cannot catch that collapse: on the
pre-grid caches every seed 42 hidden sweep trial landed on one attractor, so
the directions spanned 0.001 of each panel and drew as one line, yet the
ratio of two near-zero distances still scored 0.74, and a ranking that took
the smoothest run first picked exactly that run, since trials on one
attractor never jump. On the grid caches the one-trial view leaves 5 hidden
runs (seeds 177, 42, 510, 753, 303; seed 42 now scores 0.12) and 12
e_modulation runs under 0.05; the weighed ranking picks seed 62 for hidden
(1.49, largest drawn switch score 0.19 in the one-trial view, spread 0.91)
and seed 42 for e_modulation (1.66, largest drawn score 0.09, spread 0.10),
in both views. DMC sweeps are ranked by their
score alone. The JSON rankings give each run's largest switch, direction
spread and weighed score. The endpoint figure's run also
serves its `_cue_interp` overlay (the overlaid sweep shares that run's
basis, so it can look rougher than the standalone sweep figure) and the
gradient-method geometry figures; the sweep figure's run serves its `2d` and
`3d` views. Figures of one family can therefore show different networks.
Runs with a missing endpoint or sweep cache, a cache written before
settling, or any point above the fixed-point criterion are skipped. Every
run's scores and each figure's ranking are printed when the figures first
need them (`paper_plot.py` writes figures only; the ranking file it saved
until 2026-11-16 is gone, and `paper_plot._sibling_run_ranking(family)`
returns the same report); with no scorable run the figures print their usual
"Skipped" messages. Because the plane and the run are both picked for
legibility on the drawn fixed points, the figures show the best case of the
cohort, not a typical run: on the grid caches the chosen DelayDM
e_modulation sweep keeps its directions 1.66 apart (separation ratio) at its
worst alpha, against a cohort median of 0.49, so in most runs the directions
merge somewhere along the sweep. The printed rankings give the spread across
runs, and the [cohort figures](#sibling-task-cohort-statistics) put every
run in the full state space. The endpoint figures' axis limits follow the
drawn points (`_adaptive_pc_limits`) for every run.

## MemoryPro / MemoryAnti in the stimulus period

The sibling analysis has a third family, `delaygo` (MemoryPro and MemoryAnti,
`delaygo` / `delayanti`), read in the stimulus period instead of the memory
delay (`SIBLING_FAMILY_PERIOD` in `sibling_fixed_point_analysis.py`). The two
rules see the same stimulus and differ only in the response it calls for
(its direction, or the opposite one), so the question is where a direction
is held while it is on: at the same place under both rules, or at the place
of the opposite direction, the one MemoryAnti will answer with.

```bash
python multiple_task/sibling_fixed_point_analysis.py \
  --seed 921 --feature L21e4 --families delaygo --method settled_endpoint
```

It runs like the delay families' settled-endpoint method, with the period
changed: the PCA bases are fitted on the `stim1` trajectories of 100 normal
trials per rule; 32 trials per rule then run with a 10 s stimulus
(`long_stimulus`) and keep stepping on the stimulus period's input until the
fixed-point criterion (`SIBLING_MAX_SETTLE_MS` caps it), and the rule-cue
sweep reruns the MemoryPro trials at 11 cue levels toward MemoryAnti's cue.
Three things differ from the delay families:

- **Directions.** The MemoryPro/MemoryAnti generator draws one continuous
  random direction per trial. The long-stimulus trials have it replaced by
  the eight native directions in turn at unit strength, four trials each
  (`_apply_balanced_stimulus_directions`), so the two rules hold matched
  conditions and every direction has its opposite among the trials. The
  generated stimulus is checked first (one constant unit vector per trial
  on a two-channel ring, at the angle its metadata names).
- **Modality.** The rules leave the input ring free, and the generator draws
  it once per batch. Since 2026-11-15 the analysis pins it: every stage of
  every run shows the stimulus on ring 1 (`SIBLING_STIMULUS_MODALITY`,
  written into the task parameters as `stimulus_modality` and recorded in
  the PCA, endpoint and sweep caches). Before, the two rules always shared a
  ring and so did the endpoints and the sweep, but the PCA bases come from a
  batch of another size (100 normal trials against 32 long ones), which
  drew its ring independently: in 14 of the 25 L2 = 1e-4 caches of
  2026-11-14 the bases were fitted on one ring and the endpoints settled on
  the other, and the six PCs then hold 4 to 21% of the W ⊙ M endpoints'
  direction variance instead of 55 to 75% (hidden: 58 to 82% instead of 86
  to 94%). The full-space cohort statistics do not use the bases and were
  not affected; the PC-plane illustrations of those runs were. The same pin
  applies to DMC, whose stages always agreed on a ring that differed from
  run to run (its generator draws the rings first), so its caches stay
  valid; DelayDM's rules fix their rings.
- **Method.** Only settled endpoints; `--method gradient` solves delay fixed
  points and is refused for this family.
- **File names.** A family's settled-endpoint files carry the name of its
  period (`settled_endpoint_tag`): `delaygo_long_stimulus_endpoints_<run>.pkl`,
  `delaygo_long_stimulus_endpoint_pc_projections[_delaygo_only]_<run>.pkl`,
  `delaygo_long_stimulus_endpoint_stimulus_trajectory_pca[_delaygo_only]_<run>.pkl`,
  `delaygo_cue_interp_long_stimulus_endpoint{s,_pc_projections}_<run>.pkl`
  and the `delaygo_stimulus_pc_gallery_*` figures. The delay families keep
  their `long_delay_endpoint` names, so their saved caches stay valid. The
  artifacts carry the window as `period`, `period_window`, `period_steps`,
  `period_ms` and `endpoint_period_ms`; the delay families' artifacts keep
  the `delay_*` names beside them.

The script was called `sibling_delay_analysis.py`, and its settled-endpoint
method `long_delay_endpoint`, until 2026-11-14, when the stimulus-period
family made both names too narrow.

`sibling_cohort.py` adds this family's statistics to every run that has its
caches (it is optional: a run without them keeps its DelayDM and DMC
statistics and records the reason under `optional_missing`). Per run and
representation, from the eight per-direction mean endpoints of each rule:

- `ring_cosine_same`: with each rule's mean removed, the cosine between the
  two rules' eight-point configurations matched by stimulus direction: 1 when
  a direction is held at the same place under both rules apart from a shift,
  -1 when it is held at the place of the opposite direction, 0 when the two
  rules code direction along orthogonal axes. `ring_cosine_opposite` matches
  by response direction instead.
- `translation_explained_same` / `_opposite`: the fraction of the mean squared
  cross-rule displacement that one shared vector accounts for under each
  matching, and `translation_to_ring`, the length of that vector over the
  root mean square radius of the rings.
- `separation_aligned_same` / `_opposite` and `alignment_gain_*`: the
  separation of the pooled endpoints by direction with the rule means removed,
  labelling MemoryAnti's endpoints by stimulus or by response direction.
- `cue_traversed`, `cue_end_residual`, `cue_end_nearer_sibling`: the rule-cue
  sweep against the shared vector and the MemoryAnti endpoint of the same
  stimulus, as for DelayDM (alpha = 1 is a trained MemoryAnti input).

Four paper figures of the `two_in_multiple` mode draw this family; each
skips with the commands to run until its caches exist.

- `2inm_sibling_cohort_ring_cosine`: `ring_cosine_same` of every cohort
  run that has the family, one column per representation (hidden, W ⊙ M), on
  an axis from -1 ("opposite direction", a response code) through 0
  ("orthogonal") to +1 ("same direction", a stimulus code). The saved
  message adds `ring_cosine_opposite`, `translation_to_ring`,
  `cue_end_residual` and the number of runs below 0. It needs at least two
  runs with the family in `sibling_cohort_results.pkl`, so rerun
  `sibling_cohort.py` after the family's batch.
- `2inm_memory_stimulus_endpoints`: the settled endpoints of one run,
  one panel per representation. Each rule has one point per direction (the
  mean of that direction's identical trials), colored by stimulus direction,
  squares for MemoryPro and triangles for MemoryAnti, with a grey line
  joining the two rules' points of one stimulus and the faint path from
  stimulus onset behind each point. The plane is the two of the six joint
  stimulus PCs along which the sixteen points vary most, so it is chosen for
  the spread of the endpoints and not for how the rules compare. The figure
  is an illustration, so it draws the most legible cached run, as the
  DelayDM and DMC figures do: the run with the largest ratio, in the drawn
  plane and for the less clear of its two panels, of the smallest distance
  between two stimulus directions to the largest distance between the two
  rules' points of one stimulus (`_pro_anti_endpoint_legibility`; runs with a
  point above the fixed-point criterion are not candidates). The saved
  message names the run, its score and the planes.
- `2inm_memory_cue_interp_long_stimulus_endpoint_{emodulation,hidden}_{2d,3d}`
  (`memory_cue_interp`): the rule-cue sweep, drawn by the
  renderers of `sibling_cue_interp`: a MemoryPro stimulus held while the cue
  moves from MemoryPro's (alpha = 0) to MemoryAnti's (alpha = 1), one trial
  per stimulus direction, markers on the alpha ramp. Unlike in the DelayDM
  sweep the lines do not show the stimulus: they are all drawn in the ramp's
  mid tone, as in `twotask_interp_alpha_fixed_points_{2d,3d}`, so color is
  alpha only (`_CUE_INTERP_PLAIN_LINE_FAMILIES`; MemoryPro / MemoryAnti and
  DelayPro / DelayAnti since 2026-12-21, the stimulus rainbow before). The
  plane is the rule PC (the joint stimulus PC along which
  the trials' common displacement from alpha = 0 to 1 is largest) and the
  other PC along which the alpha = 0 direction means vary most, so the `2d`
  rows read "the stimulus, held" and "the rule". Each representation draws
  the cached run whose drawn lines follow the cue most smoothly: the one
  with the smallest largest departure of a drawn trial from the drawn
  trials' common motion between two alphas, as a fraction of its panel
  (`_pro_anti_sweep_legibility`), so the two representations and the endpoint
  figure can come from different networks.
- `2inm_memory_cue_interp_long_stimulus_endpoint_stacked_2d`
  (`memory_cue_interp_stacked`): a compact view of the same sweep, two panels
  one under the other in the footprint of ONE panel of the `2d` figures (the
  same width, about half the height each): the hidden state's panel above
  W ⊙ M's, each the stimulus PC of that representation's `2d` figure (its top
  panel; `_PRO_ANTI_CUE_STACK_PANELS` selects the rule PC instead). Runs,
  planes and drawing are those of the `2d` figures, so a panel is the same
  data at another aspect; the y label names the representation and the PC.

On the 25 L2 = 1e-4 runs (caches and cohort summary of 2026-11-16, every
stage on ring 1; medians with quartiles) every endpoint settled and the
stimulus is held in stimulus coordinates in every run: `ring_cosine_same` is
0.95 [0.94, 0.96] for the hidden state and 0.73 [0.71, 0.77] for W ⊙ M,
above 0 in 25/25 runs (lowest 0.88 and 0.66), against `ring_cosine_opposite`
of -0.84 and -0.38. The two rings differ by a rule shift of 0.31
[0.25, 0.42] (hidden) and 0.42 [0.40, 0.45] (W ⊙ M) of the ring radius, and
the rule cue alone carries the state the whole way (`cue_traversed` 0.97 and
1.00; the alpha = 1 endpoint, a trained MemoryAnti input, lands on
MemoryAnti's own, `cue_end_residual` 0.00). These values are those of the
2026-11-14 caches to within 0.01 to 0.03, as expected of full-space
statistics that never used the PCA bases. What the pinned ring changed is the
bases: the six PCs now hold 85 to 95% of the hidden endpoints' direction
variance and 56 to 77% of the W ⊙ M one in all 25 runs, one group instead of
two. The illustrations draw the clearest runs of the 25: the endpoint figure
seed 101 (direction gap over rule gap 6.9; the cohort ranges from 1.8 to 6.9
with a median of 3.2, against 0.05 to 4.3 before), the sweep figures seed
434 for the hidden state and seed 101 for W ⊙ M (largest drawn departure
0.06 and 0.03 of a panel; cohort 0.06-0.79 and 0.03-0.34). In those planes
the two rules' points of a stimulus lie nearly on top of each other, while
the W ⊙ M cosine of 0.73 is the full-space value: part of the difference
between the rules lies outside the drawn plane, along the rule PC of the
sweep figures (joint stimulus PC5 for the hidden state and PC6 for W ⊙ M in
the drawn runs), where the stimulus PC stays flat along alpha and every
direction moves the same way. In other runs the sweeps are less smooth:
single directions step between two alphas.

The reservation of the DelayPro / DelayAnti section below applies here too:
the stimulus is on while these endpoints settle, so the input drive alone
puts a direction at nearly the same place under both rules, and a ring
cosine near +1 does not by itself show a stimulus code chosen over a
response code. This family's caches hold no readout references, so that
baseline is not measured here.

## DelayPro / DelayAnti in the response period

A fourth family, `fdgo` (DelayPro and DelayAnti, `fdgo` / `fdanti`), is read
in the response period (`go1`). In these rules the stimulus stays on to the
end of the trial: at response onset the fixation input turns off (and the
fixation-off input on) while the stimulus is still shown, and the network
answers with the stimulus direction (DelayPro) or the opposite one
(DelayAnti). During the response the two rules therefore receive the same
input apart from the rule cue and must give opposite outputs. The question
is the MemoryPro / MemoryAnti one, asked while the answer is given: is a
direction held at the same place under both rules (a stimulus code), or at
the place of the opposite direction (a response code)?

```bash
python multiple_task/sibling_fixed_point_analysis.py \
  --seed 921 --feature L21e4 --families fdgo --method settled_endpoint
```

It runs like the MemoryPro / MemoryAnti family with the period changed: the
PCA bases are fitted on the `go1` trajectories of 100 normal trials per rule
(a normal response lasts 300 to 700 ms, 7 to 17 steps, one length per
batch); 32 trials per rule then run with a 5 s response (`long_response`)
and keep stepping on the response input until the fixed-point criterion, and
the rule-cue sweep reruns the DelayPro trials at 11 cue levels toward
DelayAnti's cue. A run takes about two and a half minutes on CPU (with
`--allow-cpu`; the script stops on a node without a GPU otherwise) and its
caches about 230 MB.

- **Directions.** The eight native directions in turn at unit strength, four
  trials each, as for MemoryPro / MemoryAnti, but written from stimulus onset
  to the end of the response, because the stimulus stays on
  (`_apply_balanced_stimulus_directions` with the family's period). The
  generated stimulus is checked over that whole window first, so a period in
  which the stimulus is off raises instead of being overwritten.
- **Modality.** Ring 1 in every stage (`SIBLING_STIMULUS_MODALITY`). The
  DelayPro / DelayAnti generator draws its ring like MemoryPro / MemoryAnti's
  (once per batch, after one random number per trial), so without the pin
  the PCA stage and the endpoint stage would draw it independently.
- **Method.** Only settled endpoints; `--method gradient` is refused.
- **File names.** `fdgo_long_response_endpoints_<run>.pkl`,
  `fdgo_long_response_endpoint_pc_projections[_fdgo_only]_<run>.pkl`,
  `fdgo_long_response_endpoint_response_trajectory_pca[_fdgo_only]_<run>.pkl`,
  `fdgo_cue_interp_long_response_endpoint{s,_pc_projections}_<run>.pkl` and
  the `fdgo_response_pc_gallery_*` figures. Cleanup is per family, so running
  this family leaves the other families' caches alone, and the reverse.
- **What the endpoint is.** The fixed point of the response input. A trained
  response lasts 300 to 700 ms and tau_M is 4 s, so no trial reaches it: the
  endpoint shows where the answering dynamics head. The caches keep the path
  from response onset to it (51 frames in the six joint response PCs), drawn
  faintly behind each point of the endpoint figure.
- **Readout references.** The stimulus is still on while the network
  answers, and the hidden state is an instantaneous function of the input,
  so a direction lies at the same place under both rules before any
  plasticity: a ring cosine near +1 is what the input drive alone gives, not
  evidence for a stimulus code against a response code. The endpoint cache
  of this family therefore also saves (`_readout_reference_fields`) the
  hidden response to the same response input through the unmodulated
  weights (`unmodulated_hidden`: the state is reset, so M is at its start
  value, zero) and the network's readout (`readout_weight`, `readout_bias`,
  and `readout_response_outputs`, every output but the first, the fixation
  output). The other families' caches are not changed.

`sibling_cohort.py` reads the family as a second optional one, with the
statistics of MemoryPro / MemoryAnti above computed from its caches
(`pro_anti_statistics`); a run without them records the reason under
`optional_missing`. From the readout references its hidden-state statistics
gain three more (`readout_statistics`; W ⊙ M, which the readout does not
read, and caches without the fields get none):

- `ring_cosine_unmodulated`: `ring_cosine_same` of the unmodulated response,
  the value before any plasticity.
- `ring_cosine_readout`: `ring_cosine_same` of the settled endpoints within
  the readout plane, the hidden directions the response outputs read (the
  row space of their two readout rows); -1 when the two rules give opposite
  answers.
- `readout_share`: the fraction of the endpoints' direction-specific
  variance (the squared radii of both rules' rings) that lies in that plane.

Rerunning the script after the family's batch rewrites
`sibling_cohort_results.pkl` with the other families' values unchanged
(still schema 2).

Four figures of the `two_in_multiple` mode draw it. Each is the
MemoryPro / MemoryAnti figure of the same kind drawn from this family's
caches, with the same renderers, plane rules and run selection and the axes
named after the response period; each skips with the commands to run until
its caches exist.

- `2inm_sibling_cohort_ring_cosine_delaypro`
  (`sibling_cohort_ring_cosine_delaypro`): `ring_cosine_same` of every cohort
  run that has the family, from -1 (a response code) to +1 (a stimulus code).
  The hidden state stands between its two references: on its left the
  unmodulated response (`Hidden (M = 0)`), on its right the readout plane
  (`Hidden (readout)`), a run's three points joined; W ⊙ M follows behind
  the divider. The saved message adds the medians of the references and of
  `readout_share`. Results in which a run lacks the references draw the two
  plain columns of the MemoryPro / MemoryAnti figure.
- `2inm_delaypro_response_endpoints` (`delaypro_response_endpoints`): the
  settled endpoints of the most legible run, squares for DelayPro and
  triangles for DelayAnti, colored by stimulus direction.
- `2inm_delaypro_cue_interp_long_response_endpoint_{emodulation,hidden}_{2d,3d}`
  (`delaypro_cue_interp`): a DelayPro stimulus held while the cue moves from
  DelayPro's (alpha = 0) to DelayAnti's (alpha = 1), drawn as the
  MemoryPro / MemoryAnti sweep.
- `2inm_delaypro_cue_interp_long_response_endpoint_stacked_2d`
  (`delaypro_cue_interp_stacked`): the compact two-panel view of that sweep.

On the 25 L2 = 1e-4 runs (caches and script run of 2026-12-12; medians with
quartiles): every endpoint (64 per run) and sweep point (352 per run)
settled, the endpoints 12 to 32 s after the 5 s response, and trials of
normal length are answered at 0.89 to 1.00 per rule (1.00 for both rules in
19 runs). `ring_cosine_same` is 0.85 [0.84, 0.87] for the hidden state and
0.72 [0.68, 0.76] for W ⊙ M (`ring_cosine_opposite` -0.78 and -0.24), above
0 in 25/25 runs; the rule shift is 0.32 [0.30, 0.37] and 0.36 [0.31, 0.40]
of the ring radius; and the cue carries the state to DelayAnti's own
endpoint in every run (`cue_end_residual` at most 0.001 and 0.011). One
shared vector accounts for only 0.28 [0.24, 0.30] (hidden) and 0.19 [0.18,
0.20] (W ⊙ M) of the cross-rule displacement, so most of the difference
between the rules depends on the direction, and in the sweep figures the
rule PC is not one common shift: the directions move by different amounts.

The references say how to read the hidden value. Through the unmodulated
weights the two rules' rings coincide (`ring_cosine_unmodulated` 0.999, at
least 0.997 in every run), so the 0.85 of the settled state is the input
drive's default lowered by the plasticity, not a stimulus code the network
chose over a response code. Within the readout plane the rings are opposite
(`ring_cosine_readout` -0.94 [-0.96, -0.91], between -0.98 and -0.89), and
that plane holds 1.5% [1.4%, 1.9%] of the direction-specific variance
(`readout_share`, 0.9% to 2.9% over the runs). The hidden state keeps a
direction where the input puts it under both rules, and the opposite
answers are written in the small part of it that the response outputs read.

A check of the whole state along the response on three of the runs (seeds
101, 427 and 921; 2026-12-12, scratch results that were not kept) adds what
the caches do not hold. The unmodulated weights answer wrongly (output
angle error 55 to 67 degrees for DelayPro and 106 to 110 for DelayAnti);
240 ms into the response the answer is right (3 to 6 degrees) and it still
is at the settled endpoint (6 to 11 degrees, the DelayAnti output amplitude
down to 0.63 to 0.72), so the endpoint is an answering state. The hidden
ring has its settled shape within a response of normal length (cosine with
the settled ring 0.97 to 0.99 at 240 ms), the W ⊙ M ring does not (0.68 to
0.81 at 240 ms, 0.85 to 0.92 at 640 ms): the W ⊙ M endpoint shows where
the modulation heads, not what a trial of normal length reaches.

## Sibling-task cohort statistics

`python multiple_task/sibling_cohort.py --feature L21e4` asks what the
sibling illustrations show over every run of a cohort. It reads the settled
long-delay endpoint and rule-cue sweep caches of every
`two_in_multiples/everything_seed*_<feature>+hidden300+batch128+angle/` run
(the DelayDM and DMC families, every point at the fixed-point criterion; a run missing a
cache or holding an unsettled point is listed with the reason; the
MemoryPro / MemoryAnti and DelayPro / DelayAnti caches of the sections above
are read where a run has them) and
computes, in the full hidden-state and W ⊙ M spaces with no PC pair and no
run chosen, the statistics below per run, family and representation
(`core.sibling_geometry` holds the metrics). Nothing is
re-simulated; a cohort takes a few minutes, mostly reading the W ⊙ M
sweeps. It writes `two_in_multiples/sibling_cohort_results.pkl` (the
feature, the definitions, every run's statistics and the skipped runs),
which `paper_plot.py` draws in `two_in_multiple` mode, one statistic per
figure: every run a point in the statistics blue, a run's hidden-state and
W ⊙ M columns joined, the median over runs as a black dash with the
interquartile range and the run count in the legend; skipped below two
runs or when the file belongs to another cohort than `SIBLING_L2`. Rerun
the script after `sibling_fixed_point_analysis.py` rewrites any run's caches.

- `2inm_sibling_cohort_translation`: the two DelayDM rules' endpoints
  matched by (direction, magnitude), and the fraction of their mean squared
  cross-task displacement that one shared vector accounts for
  (`core.sibling_geometry.translation_metrics`; 1 is a pure translation).
- `2inm_sibling_cohort_alignment`: the separation of the pooled
  DelayDM endpoints by stimulus direction (`separation_score`) with each
  task's mean removed, over the raw separation, on a log axis with 1
  marked.
- `2inm_sibling_cohort_cue_transfer`: for DelayDM and DMC, the
  distance of each sweep trial's alpha = 1 endpoint (the base rule's
  stimulus under the sibling's cue) from the sibling task's endpoint of the
  same stimulus, as a fraction of the task distance (DelayDM: the matched
  endpoint and the translation's length; DMC: the DMCNoGo centroid of the
  trial's stimulus category and the Go-NoGo centroid distance of that
  category), median over the trials; 0 means it lands on the sibling's
  endpoint. The script also saves the fraction of the translation the
  DelayDM sweep traverses and the fraction of trials nearer the sibling's
  endpoint than their own.
- `2inm_sibling_cohort_category_axis`: the cosine between the two DMC
  rules' stimulus-category axes (within each task, the category-1 centroid
  minus the category-2 one; `category_axis_cosine`): +1 one shared code,
  -1 a code reversed between the tasks, as "respond to category 1 / 2"
  clusters common to both tasks would give, 0 a direction of its own per
  task. The separations by task, and by response and by stimulus category
  with the task means removed, are saved beside it.
- `2inm_sibling_cohort_category_memory`: whether each DMC rule holds
  the category at all: per rule (DMCGo, DMCNoGo) and representation, the
  separation of that rule's own endpoints by stimulus category
  (`separation_score`, full space), on a log axis from 1/8 to 64 with 1
  marked; a rule whose endpoints do not separate the categories, or whose
  trials of a category collapse onto one point (a separation in the
  thousands), is a hollow point at the edge. The script also saves, per
  rule, the largest separation any of
  the other 34 balanced four-against-four splits of the eight directions
  gives and whether the category split beats them all (the endpoints group
  by the category boundary, not by some other half of the ring), and the
  leave-one-out nearest-centroid accuracy of the category; the saved
  message reports them. The category-axis figure then asks how the two
  rules' codes relate; this one asks whether each rule has one.

On the 25 L2 = 1e-4 runs (DelayDM caches of 2026-10-26, DMC of 2026-10-22;
medians with quartiles from the script's run of 2026-10-29): the DelayDM
displacement is one translation
(explained fraction hidden 0.80 [0.73, 0.90], W ⊙ M 0.97 [0.94, 0.98]), the
same direction clusters across the tasks once it is removed (aligned over
raw separation 1.95x and 4.25x, above 1 in 25/25 runs) and the cue alone
carries the state the whole way (97-100% of the translation traversed; the
alpha = 1 endpoint, an input never trained, ends 0.20 [0.07, 0.36] of the
translation from the sibling's matched endpoint in the hidden state and
0.09 [0.05, 0.14] in W ⊙ M, nearer it than its own for about every
trial). The DMC alpha = 1 endpoint, a trained DMCNoGo input, lands on the
DMCNoGo endpoint of its stimulus (residual 5-6% of the Go-NoGo distance).
But the two DMC rules' category axes are nearly orthogonal (cosine median
0.04, negative in 4/25 hidden and 1/25 W ⊙ M runs, many at 0.00), while in
the plane the DMC sweep figure picks it is -0.64 (negative in 15-18 of 25);
with the task means removed, grouping by stimulus category beats grouping
by response category in 22-23 of 25 runs. The response-cluster swap of that
figure is therefore a property of the chosen plane, not of the state; what
the cohort supports is that the cue moves the delay state from the Go
endpoint to the NoGo endpoint of the same stimulus, each task coding the
category along its own direction. Whether each rule holds the category at
all differs between the two: DMCNoGo's endpoints separate by category in
25/25 runs (separation 3.78 [2.25, 6.69] hidden, 2.60 [2.26, 4.53] W ⊙ M;
nearest-centroid accuracy 1.00; the category split is the best of all 35
balanced splits in 20-21 of 25), while DMCGo's separate less (1.67 [0.99,
2.64] and 1.82 [1.05, 2.13], above 1 in 18 and 20 of 25; accuracy 0.84 and
0.91) and group by the category boundary rather than by some other half of
the ring in only 9 of 25 runs. The DMCGo delay state is therefore not a
clean category memory in most runs, which the DMC endpoint figure, drawn
in the plane that separates the response categories best, does not show.
