"""
Paper figure generation for the MultiTaskMPN project.

Each public function produces one publication-ready figure and saves it
to the `paper_plot/` directory (`paper_plot_<pool>/` when the lesion figures
are rendered from another lesion control pool, `--control-pool`). Run the
script directly to generate all figures, or import individual functions as
needed.

Figures are grouped into modes by the experiment they depend on:
    one_task         single-task training analyses
    multiple_tasks   multi-task clustering and network structure
    lesion           multi-task lesion effects and cluster comparisons
    state_space      multi-task state-space geometry analyses
    acc_plot         accuracy comparisons (L2, M bounds/retention, activation,
                     projection/hidden dims)
    two_in_multiple  sibling-task delay geometry and rule-cue sweeps in the multi-task
                     network, and their statistics over the cohort
    pretraining      pretraining → post-training transfer analyses
    two_task         two-task network (example outputs, training loss, cross-task /
                     cross-period PCA), the cross-period variance over the runs
                     of its setting, its fixed points against those of a second
                     training setting, and the fixed points of the published
                     two-task RNN of Driscoll et al. 2024

Usage:
    python figures/paper_plot.py                       # generate every mode
    python figures/paper_plot.py all                   # same as above
    python figures/paper_plot.py one_task              # only the one-task figures
    python figures/paper_plot.py multiple_tasks        # clustering and network structure
    python figures/paper_plot.py lesion                # only the lesion figures
    python figures/paper_plot.py --multitask-l2 1e3 multiple_tasks lesion
                                                        # both from the L2=1e-3 cohort
                                                        # (default cohort: MULTITASK_L2,
                                                        # the L2=1e-4 default setting)
    python figures/paper_plot.py lesion --control-pool responsive
                                                        # lesion figures from the
                                                        # activity-matched controls,
                                                        # into paper_plot_responsive/
    python figures/paper_plot.py state_space            # only the state-space figures
    python figures/paper_plot.py acc_plot              # only the accuracy figures
    python figures/paper_plot.py two_in_multiple       # only the two-in-multiple figures
    python figures/paper_plot.py pretraining           # only the pretraining figures
    python figures/paper_plot.py pretraining --pretraining-bound mod2
                                                        # pretraining with M in [-2, 2]
    python figures/paper_plot.py pretraining --pretraining-lambda 0.9
                                                        # the lam0.9 pretraining cohort
    python figures/paper_plot.py pretraining --pretraining-groups motifs
                                                        # Relevant / Irrelevant only
    python figures/paper_plot.py pretraining --pretraining-groups all
                                                        # also DelayAnti / DelayPro (default)
    python figures/paper_plot.py two_task              # only the two-task figures
    python figures/paper_plot.py --only input          # generate a single figure
                                                        # (other figures are kept;
                                                        # a mode run clears the folder)
"""
import json
import pickle
import re
from itertools import combinations

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
from scipy.cluster.hierarchy import dendrogram, fcluster

import _bootstrap  # noqa: F401  (puts the repository root on sys.path)
from core.sibling_geometry import (DELAYDM_METRIC_NAME, DMC_SWEEP_METRIC_NAME,
                                   DMC_SWEEP_KEEP_EVERY_ALPHA_METRIC_NAME,
                                   DMCGO_METRIC_NAME, SWEEP_METRIC_NAME,
                                   best_dmc_sweep_pc_pair, best_sweep_pc_pair,
                                   best_task_specific_pc_pair, task_offsets,
                                   translation_metrics)
from core.state_space_geometry import task_centroid_separation
from core.state_space_cache import (M_ALIGNMENT as STATE_SPACE_M_ALIGNMENT,
                                    DISTANCE_ANGLE_SCHEMA_VERSION as STATE_SPACE_RESULTS_SCHEMA,
                                    distance_angle_is_current, is_aligned, require_aligned)
from core.multitask_naming import architecture_tag, untrained_sharing_tag
from core.task_variance import (VARIANCE_METHOD, require_current_variance,
                                require_current_variance_result)
from core.lesion_cache import (CONTROL_POOLS, load_lesion_pickle, normalize_lesion_cache, norm_root,
                               resolve_lesion_cache_path)
from pretrain.pretraining_utils import variant_addon

# ─── Global style ────────────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ─── Global figure options ────────────────────────────────────────────────────
# Master toggle for legends across every figure. Set False to suppress all
# legends (useful for panels where the legend is documented in the caption).
# All figures route their legend calls through _legend(), so this one flag
# controls them uniformly.
SHOW_LEGEND = True


def _legend(ax, *args, **kwargs):
    """Draw a legend on `ax` only if the global SHOW_LEGEND flag is set.

    Drop-in replacement for ax.legend(...); returns the Legend or None. Any
    per-figure gating (e.g. a local show_legend) should be checked by the caller
    before calling this, so both conditions must hold for a legend to appear.
    """
    if not SHOW_LEGEND:
        return None
    return ax.legend(*args, **kwargs)


# ─── Shared label / IO helpers ────────────────────────────────────────────────

def _wrap(text, width=16):
    """Insert line breaks into `text` so no line exceeds ~`width` characters.

    Wraps on word boundaries (never mid-word), so long axis labels / tick labels
    stack onto multiple lines instead of running off the panel or overlapping a
    neighbor. Accepts a single string or an iterable of strings (returns a list
    for the latter). Non-string items pass through unchanged."""
    import textwrap
    if isinstance(text, str):
        return "\n".join(textwrap.wrap(text, width=width)) or text
    return [_wrap(t, width) if isinstance(t, str) else t for t in text]


def _save_fig(fig, out_path, extra=""):
    """Save `fig` at the standard dpi / tight bbox, close it, and print a line.
    `extra` appends to the "Saved: {out_path}" message (e.g. counts/params).

    When legends are enabled (SHOW_LEGEND), an `_n` suffix is appended to the
    filename stem so the legended figure does not overwrite the no-legend one
    (e.g. `foo.png` → `foo_n.png`)."""
    out_path = Path(out_path)
    if SHOW_LEGEND:
        out_path = out_path.with_name(f"{out_path.stem}_n{out_path.suffix}")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}{extra}")


def _save_standalone_colorbar(out_path, cmap, vmin=None, vmax=None, ticks=None,
                              ticklabels=None, label=None,
                              orientation="horizontal", figsize=(1.5, 0.45),
                              rect=(0.05, 0.5, 0.9, 0.35), labelsize=8,
                              label_fontsize=8, norm=None):
    """Save JUST a colorbar as its own small figure at `out_path`.

    For panels that share one color scale: drawing the bar once beside them beats
    repeating it inside each, and a standalone bar can be placed and sized in the
    manuscript independently of the panels. `rect` is the bar's axes rectangle
    within the figure, leaving room for the tick labels and `label`. The scale is
    linear over [vmin, vmax] unless a matplotlib `norm` (e.g. LogNorm) is given."""
    figc = plt.figure(figsize=figsize)
    axc = figc.add_axes(rect)                     # [left, bottom, width, height]
    if norm is None:
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = figc.colorbar(sm, cax=axc, orientation=orientation)
    if ticks is not None:
        cbar.set_ticks(ticks)
        if ticklabels is not None:
            cbar.set_ticklabels(ticklabels)
    if label:
        cbar.set_label(label, fontsize=label_fontsize)
    cbar.ax.tick_params(labelsize=labelsize)
    _save_fig(figc, out_path)


# One size and text style for every standalone vertical colorbar (lesion
# heatmap, OM examples), so the bars tile beside their panels identically: a
# slim 0.13 in bar with 10 pt tick labels and an 8 pt label.
_VERTICAL_COLORBAR_STYLE = dict(orientation="vertical", figsize=(0.7, 2.4),
                                rect=(0.3, 0.08, 0.18, 0.84), labelsize=10, label_fontsize=8)


def _load_pkl_or_skip(pkl_path, hint="", use_name=False):
    """Return the unpickled object at `pkl_path`, or None (with a "Skipped"
    message) if it does not exist. `hint` is appended to the message (e.g.
    "Run one_task_analysis.py first."); `use_name` prints only the filename."""
    if not pkl_path.exists():
        shown = pkl_path.name if use_name else pkl_path
        print(f"  Skipped: {shown} not found.{(' ' + hint) if hint else ''}")
        return None
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict) and pkl_path.name.startswith(("fixed_points_grad_", "fixed_points_hidden_")):
        data["_fixed_point_source"] = str(pkl_path)
    return data


def _load_twotask_glob_or_skip(pattern, aname=None):
    """Load the first pickle matching `pattern` under the run dir of `aname`
    (default: the configured two-task run), or return None (with a "Skipped"
    message) if none match."""
    run_dir = TWOTASKS_DIR / (aname or TWOTASK_ANAME)
    matches = sorted(run_dir.glob(pattern))
    if not matches:
        print(f"  Skipped: no {pattern} in {run_dir}. "
              f"Run two_task_analysis.py first.")
        return None
    return _load_pkl_or_skip(matches[0])


# ─── Paths & run identifiers ──────────────────────────────────────────────────
# All figure output goes here; the run identifiers ("aname") below select which
# trained run each mode's figures are drawn from. They are grouped by experiment
# family so a run can be swapped in one place.
_OUT_DIR_NAME = "paper_plot"
OUT_DIR = Path(_OUT_DIR_NAME)


# ── Multi-task (one full multi-task network) ──
# The `multiple_tasks` (clustering) and `lesion` figures read ONE L2 cohort of
# the multi-task runs, everything_seed{seed}_L2{l2}+hidden300+batch128+angle.
# MULTITASK_L2 is the control: change it here, or pass `--multitask-l2 1e3` on
# the command line. The default is 1e4, the training script's default setting
# (L21e4, the cohort the paper's multi-task figures describe; it was 1e3
# until 2026-11-17). Everything below follows it:
#   * the aggregate figures (overmembership, the `*_seeds` figures) summarize
#     every cached seed of that cohort (`_find_experiment_dirs`,
#     `_sibling_run_dirs`);
#   * the single-run figures use the cohort's designated seed from
#     MULTITASK_DESIGNATED_SEEDS when that seed has cached results, otherwise
#     the cached seed with the most complete caches (ties: lowest seed). Each
#     category resolves once, so related figures never mix runs, and a run
#     is never taken from another L2 cohort.
MULTITASK_L2 = "1e4"
MULTITASK_L2_CHOICES = ("1e3", "1e4")
_MULTITASK_RUN_SUFFIX = "+hidden300+batch128+angle"
MULTITASK_ANALYSIS_ROOT = Path("multiple_tasks_analysis")
LESION_PERF_ROOT = Path("multiple_tasks_perf")
# Random-control pool of the lesion caches the lesion figures read
# (`--control-pool`): "all" is lesion.py's every-unit controls, the
# historical results in multiple_tasks_norm/, and the default; "responsive"
# is lesion_controls.py's activity-matched pool, whose caches lesion_plot.py
# keeps in multiple_tasks_norm_responsive/. A pool other than all also moves
# OUT_DIR to paper_plot_<pool>/, so the two renders coexist under the same
# figure names (_set_lesion_control_pool).
LESION_CONTROL_POOL = "all"
LESION_NORM_ROOT = norm_root(LESION_CONTROL_POOL)
# Designated example seed per cohort and figure category; None means "the
# cached seed with the most complete caches, lowest seed on ties". For
# L2=1e-4, seed 427 is the clustering example and seed 921 the lesion example
# (chosen for a clear hidden-neuron tuning-vs-lesion relation; see the figure
# legends for the current statistics). Its lesion caches come from
#     python multiple_task/lesion_plot.py --seed 921 --feature L21e4
# The clustering example is an illustration chosen to agree with the
# MemoryPro / MemoryAnti fixed-point analysis (two_in_multiple mode): in seed
# 427 the stimulus rows of the two tasks share a row cluster in the input,
# hidden, modulation and |W|-weighted modulation heatmaps, and its
# OM-vs-lesion association is significant (Spearman rho -0.38, permutation
# p = 0.008). Both were rechecked on 2026-12-11 on the caches reclustered
# with multiple_task_analysis.generate_evaluation_trials (every task both
# stimulus modalities, every trial its own timing, every network its own
# seeded trials). On those caches the two tasks' stimulus rows share an input
# and a hidden row cluster in all 25 runs of the cohort, so only the
# modulation heatmaps set runs apart (19 of 25 share there), and seed 427's
# modulation cluster is no longer a tight one: it holds 14 rows, the two
# tasks' six beside four Delay and React rows and four Integration rows. In
# the caches clustered before 2026-11-15 the input and hidden sharing
# followed the stimulus modality the evaluation trials drew for each task
# (one draw per task and pipeline process), which is why seed 749, the
# example until 2026-11-14, separated the two tasks.
# EXCEPTION: the lesion heatmap, its cluster sizes and the OM-vs-lesion
# scatter are lesion figures drawn from the clustering example (seed 427), not
# the lesion example (seed 921), so that they share a network with the OM
# example panels: cluster numbers are per run, and "C13" must name one synapse
# cluster in all of them; see _om_example_run.
MULTITASK_DESIGNATED_SEEDS = {
    "1e4": {"multiple_tasks": 427, "lesion": 921},
    "1e3": {"multiple_tasks": None, "lesion": None},
}
# Cache roots whose per-run directories decide whether a seed is available.
_MULTITASK_CACHE_ROOTS = {
    "multiple_tasks": (MULTITASK_ANALYSIS_ROOT,),
    "lesion": (LESION_PERF_ROOT, LESION_NORM_ROOT),
}


def multitask_feature(l2=None):
    """Training-script feature tag of an L2 cohort (e.g. 'L21e3')."""
    return f"L2{MULTITASK_L2 if l2 is None else l2}"


def multitask_aname(seed, l2=None):
    """Run identifier of one multi-task run; `seed` may be '*' for a glob."""
    return f"everything_seed{seed}_{multitask_feature(l2)}{_MULTITASK_RUN_SUFFIX}"


def _cached_multitask_seeds(l2, roots):
    """Map each cohort seed with cached results to the roots that hold them.

    A run counts as cached under a root when its own directory there holds at
    least one pickle carrying its name (legacy spellings included); empty
    directories and pickles of other runs do not count.
    """

    seed_pattern = re.compile(
        r"everything_seed(\d+)_" + re.escape(f"{multitask_feature(l2)}{_MULTITASK_RUN_SUFFIX}"))
    cached = {}
    for root in roots:
        for directory in Path(root).glob(multitask_aname("*", l2)):
            match = seed_pattern.fullmatch(directory.name)
            if match is None or not directory.is_dir():
                continue
            if any(path.is_file() for path in directory.glob(f"*{directory.name}*.pkl")):
                cached.setdefault(int(match.group(1)), set()).add(Path(root))
    return cached


def _resolve_multitask_run(l2, category):
    """Pick the run one figure category reads from the selected L2 cohort.

    The designated seed wins when it has cached results. Otherwise the cached
    seed covering the most cache roots is used (ties: lowest seed) and the
    switch is printed. With no cached run at all the designated name, or the
    cohort name with seed 0, is kept so the per-figure "Skipped" messages fire.
    """
    if l2 not in MULTITASK_L2_CHOICES:
        raise ValueError(f"MULTITASK_L2 must be one of {MULTITASK_L2_CHOICES}, got {l2!r}")
    designated = MULTITASK_DESIGNATED_SEEDS[l2][category]
    cached = _cached_multitask_seeds(l2, _MULTITASK_CACHE_ROOTS[category])
    if designated is not None and designated in cached:
        return multitask_aname(designated, l2)
    if not cached:
        print(f"  {category}: no cached {multitask_feature(l2)} run found under "
              + ", ".join(str(root) for root in _MULTITASK_CACHE_ROOTS[category]) + ".")
        return multitask_aname(0 if designated is None else designated, l2)
    seed = min(cached, key=lambda candidate: (-len(cached[candidate]), candidate))
    if designated is not None:
        print(f"  {category}: designated run {multitask_aname(designated, l2)} has no "
              f"cached results; using seed {seed}.")
    return multitask_aname(seed, l2)


def multitask_cohort_of(aname):
    """Cohort tag of a multi-task run name ('L21e3' for
    everything_seed86_L21e3+hidden300+batch128+angle), or None when the name
    is not a run of this run family."""

    match = re.fullmatch(r"everything_seed\d+_(L2[^+]*)" + re.escape(_MULTITASK_RUN_SUFFIX),
                         str(aname))
    return match.group(1) if match else None


def _check_same_cohort(l2, **runs):
    """Raise unless every named run belongs to the `l2` cohort.

    The `multiple_tasks` and `lesion` figures must describe one set of
    experiments; this is the guard that keeps a hand-edited or stale run name
    from mixing, say, an L2=1e-3 clustering with L2=1e-4 lesions."""
    expected = multitask_feature(l2)
    mismatched = {name: aname for name, aname in runs.items()
                  if multitask_cohort_of(aname) != expected}
    if mismatched:
        raise RuntimeError(f"multi-task figure runs must all come from the {expected} "
                           f"cohort; got {mismatched}")


def _set_lesion_control_pool(pool):
    """Select the random-control pool of the lesion caches: the root the
    lesion figures read, the root that decides which seeds count as cached,
    and the output directory. Does not re-resolve the lesion run; call
    _set_multitask_l2 afterwards, as main() does."""
    global LESION_CONTROL_POOL, LESION_NORM_ROOT, OUT_DIR
    if pool not in CONTROL_POOLS:
        raise ValueError(f"control pool must be one of {CONTROL_POOLS}, got {pool!r}")
    LESION_CONTROL_POOL = pool
    LESION_NORM_ROOT = norm_root(pool)
    _MULTITASK_CACHE_ROOTS["lesion"] = (LESION_PERF_ROOT, LESION_NORM_ROOT)
    OUT_DIR = Path(_OUT_DIR_NAME if pool == "all" else f"{_OUT_DIR_NAME}_{pool}")


def _set_multitask_l2(l2):
    """Select the L2 cohort and re-resolve every multi-task run name and path.

    Called once at import with MULTITASK_L2 and again by `main()` when
    `--multitask-l2` is given, so imported plotting functions and the command
    line see the same run selection. Both categories are resolved from the
    same `l2` and verified to share its cohort before anything is assigned, so
    the `multiple_tasks` and `lesion` figures can never describe different
    experiment sets (their example seeds may differ, their cohort cannot).
    """
    global MULTITASK_L2, ANAME, DATA_DIR, LESION_ANAME, LESION_NORM_DIR
    clustering = _resolve_multitask_run(l2, "multiple_tasks")
    lesion = _resolve_multitask_run(l2, "lesion")
    _check_same_cohort(l2, multiple_tasks=clustering, lesion=lesion)
    MULTITASK_L2 = l2
    ANAME = clustering
    LESION_ANAME = lesion
    DATA_DIR = MULTITASK_ANALYSIS_ROOT / ANAME
    LESION_NORM_DIR = LESION_NORM_ROOT / LESION_ANAME


# Clustering run (`multiple_tasks` figures) and its analysis directory, and the
# lesion run of the single-run figures of the `lesion` mode (except those of
# _om_example_run) with its directory under LESION_NORM_ROOT (the lesion
# control pool's cache root, _set_lesion_control_pool). All four are assigned
# by _set_multitask_l2 from the cohort above.
ANAME = DATA_DIR = LESION_ANAME = LESION_NORM_DIR = None
_set_multitask_l2(MULTITASK_L2)
# State-space example figures automatically select one run from the tanh,
# projection-300, hidden-300, L2=1e-4 cohort. The selected run has the highest
# category-balanced separation of task centroids in full effective-modulation
# space; the two-dimensional PCA is used only for display.
# This remains independent of MULTITASK_L2, ANAME and LESION_ANAME, which select
# the clustering and lesion paper figures above. The R-value summary still shows
# all four L2 cohorts.
# DelayDM and DMCGo sibling-task probes (two_in_multiple mode) select their
# trained runs independently of each other and of the clustering figures.
# With None each figure (endpoint or rule-cue sweep, per representation) takes
# its own run automatically: the cached SIBLING_L2 run whose drawn fixed points
# separate best (`_select_sibling_runs`; these figures are illustrations, so the
# most legible run is shown and the whole ranking is printed). A run
# name pins every figure of that family to one run instead.
SIBLING_L2 = "1e4"
DELAYDM_ANAME = None
DMCGO_ANAME = None
# Rule-cue sweep figures (sibling_cue_interp and the `_cue_interp` endpoint
# overlays): draw every sweep trial (False), or one trial per stimulus
# direction (True, the default; see `_one_trial_per_stimulus`), at a
# magnitude matched across the directions and, for DelayDM, weighed against
# how far the trial's endpoint jumps along the sweep (jumps above
# _SIBLING_ATTRACTOR_SWITCH_FRACTION only). The settled DelayDM endpoints
# form a discrete set of attractors, and a trial near a basin boundary hops to a
# neighboring one as the cue moves, which draws as a jump; DMC sweeps are not
# scored, since their large step is the response-cluster swap the figures
# show. This is a selection for legibility, so the caption must say so.
# `--no-sibling-one-trial-per-stimulus` draws every trial instead.
SIBLING_ONE_TRIAL_PER_STIMULUS = True
# DMC rule-cue sweep figures: the top-row PC keeps the response clusters apart
# in the same order at both ends of the sweep (False), or at every alpha
# (True), which gives a cleaner top row but can leave a smaller swap on the
# bottom row (see `core.sibling_geometry.dmc_sweep_axis_scores`). It changes
# the DMC sweep figures' plane and run. `--sibling-dmc-keep-every-alpha` sets it.
SIBLING_DMC_KEEP_AT_EVERY_ALPHA = False
# Produced by multiple_task/sibling_fixed_point_analysis.py, which writes into
# two_in_multiples/{aname}/ the artifacts the sibling figures read. Gradient
# method:
#     fixed_points_grad_{aname}_{rule}.pkl   one per sibling rule
#     {family}_delay_pc_projections_{aname}.pkl
#                                             joint six-PC delay-trajectory
#                                             coordinates of the fixed points
#     {family}_cue_interp_delay_pc_projections_{aname}.pkl
#                                             the rule-cue sweep in that basis
# Long-delay endpoint method:
#     {family}_long_delay_endpoint_pc_projections_{aname}.pkl
#     {family}_cue_interp_long_delay_endpoint_pc_projections_{aname}.pkl
TWO_IN_MULTIPLES_DIR = Path("two_in_multiples")

# ── Two-task network ──
TWOTASKS_DIR = Path("twotasks")
# Cross-task / cross-period PCA figure (d_combine); data written by
# two_task_analysis.py into twotasks/{TWOTASK_ANAME}/d_combine_{TWOTASK_ANAME}.pkl.
TWOTASK_ANAME = "delaygofamily_seed21_reg1e3+hidden200"
# Attractor first-subplot figure (independent of TWOTASK_ANAME so it can come
# from a different seed/regularization).
TWOTASK_ATTRACTOR_ANAME = "delaygofamily_seed21_reg1e3+hidden200"
# Example network of the second training setting: hidden-activity L2 0.1 and
# weight L2 1e-6, where TWOTASK_ANAME's setting has both at 1e-3 (trained by
# two_task_rnn/mpn_two_task_variant.py, see docs/two_task_rnn.md). Seed 353 is
# the clearest of the setting's ten networks, not a typical one: its two tasks
# share the Memory ring least. twotask_ring_cosine_settings shows all ten.
TWOTASK_STRONG_PENALTY_ANAME = "delaygofamily_seed353_mpnw1e6a01+hidden200"

# ── Published two-task RNN of Driscoll et al. 2024 (their Fig. 2 network) ──
# Its weights are written as an RNN of this project by
# paper_network/convert_to_project_rnn.py and solved by
# two_task_rnn/rnn_two_task_fixed_points.py and
# rnn_two_task_interp_fixed_points.py, which write
# twotasks_rnn/fixed_points_hidden_{aname}_{rule}.pkl and
# interp_fixed_points_{aname}.pkl in the schema of the MPN's fixed_points_grad
# and interp_fixed_points pickles, so the two-task renderers draw them unchanged.
TWOTASK_RNN_DIR = Path("twotasks_rnn")
TWOTASK_DRISCOLL_ANAME = "delaygofamily_seed0_rnndriscoll+hidden256"

# ── Single-task network ──
ONETASK_DIR = Path("onetask")
# Default single-task run for the one-task figures (aname under onetask/{aname}/).
# Used by onetask_show, onetask_modulation_snapshot, onetask_long_fixed_points, etc.
# A run of `one_task.py --two-task-setting`, so it shares the training settings of
# TWOTASK_ANAME (docs/paper_figures.md says how it was chosen among the five).
ONETASK_ANAME = "delaygo_seed952_L21e3+hidden200+batch128+angle+twotasksetting"
# Runs used for the example-trial illustration. Set to ONETASK_ANAME so the
# input/output illustration comes from the SAME network as onetask_show; can be
# pointed at a different seed here if desired (they read separate example_trial
# pickles).
ONETASK_INPUT_ANAME = ONETASK_ANAME
ONETASK_OUTPUT_ANAME = ONETASK_ANAME

# ── Single-task vanilla RNN (the no-plasticity control) ──
# Trained by one_task/one_task_rnn.py and solved by one_task_rnn_analysis.py, which
# writes onetask_rnn/{aname}/fixed_points_hidden_{aname}.pkl in the SAME schema as
# the MPN's fixed_points_grad pickle — so the RNN 3D figure is rendered by the very
# same code, and any difference the reader sees is a difference in the networks,
# not in how the two were drawn.
ONETASK_RNN_DIR = Path("onetask_rnn")
ONETASK_RNN_ANAME = "delaygo_seed459_rnnL21e4+hidden200+batch128+angle"


def _seed_tag(*anames):
    """Seed substring of a run name (e.g. 'seed894'), for figure filenames;
    those of several runs are joined in the given order, a repeated one once
    ('seed427_seed728'). A name without a 'seed<N>' token is kept whole."""
    matches = [(re.search(r"seed\d+", aname), aname) for aname in anames]
    return "_".join(dict.fromkeys(m.group(0) if m else aname for m, aname in matches))


def _twotask_seed_tag():
    """Seed tag of TWOTASK_ANAME, for figure filenames."""
    return _seed_tag(TWOTASK_ANAME)


def _read_twotask_n_stim(default=8):
    """Trained ring-direction count (n_eachring) for the configured two-task run,
    read from its saved param json; used only for the dashed trained-direction
    guide lines in the interp / stability figures. Falls back to `default`."""
    try:
        p = TWOTASKS_DIR / TWOTASK_ANAME / f"param_{TWOTASK_ANAME}_param.json"
        if p.exists():
            cfg = json.loads(p.read_text())
            return int(cfg.get("task_params", {}).get("n_eachring", default))
    except Exception:
        pass
    return default


def _read_twotask_dt(default=40):
    """Simulation time step (ms) for the configured two-task run, read from its
    saved param json (see SCHEME.md); used to relabel step-index x-axes in ms.
    Falls back to `default`."""
    try:
        p = TWOTASKS_DIR / TWOTASK_ANAME / f"param_{TWOTASK_ANAME}_param.json"
        if p.exists():
            cfg = json.loads(p.read_text())
            return int(cfg.get("task_params", {}).get("dt", default))
    except Exception:
        pass
    return default


def _twotask_grad_fp_paths(aname=None):
    """(rule, path) for every gradient fixed-point pickle of the two-task run
    `aname` (default: the configured one) — one per task rule, written by
    two_task_analysis.py as twotasks/{aname}/fixed_points_grad_{aname}_{rule}.pkl.
    Sorted by rule name."""
    aname = aname or TWOTASK_ANAME
    run_dir = TWOTASKS_DIR / aname
    prefix = f"fixed_points_grad_{aname}_"
    out = []
    for p in sorted(run_dir.glob(f"{prefix}*.pkl")):
        rule = p.name[len(prefix):-len(".pkl")]
        out.append((rule, p))
    return out


TWOTASK_N_STIM = _read_twotask_n_stim()

# Categorical color cycle (matches multiple_task_analysis.py). Used for
# NON-stimulus categorical coloring (components, series, periods, tasks).
c_vals = [
    "#e53e3e", "#3182ce", "#38a169", "#d69e2e", "#d53f8c",
    "#4c51bf", "#dd6b20", "#0ea5e9", "#22c55e", "#a855f7",
    "#f43f5e", "#0f766e", "#b83280", "#ca8a04", "#2b6cb0",
] * 10

# Number of TRAINED ring stimulus directions (n_eachring in the task config) for
# the configured one-task run. Read from that run's saved param json so figures
# adapt to each experiment (e.g. the default 8 vs a `morestimulus` run's 1024),
# falling back to 8 if the json is unavailable. NB: this is the *trained*
# direction count — the dense fixed-point interpolation grid (n_interp) is
# separate and read per-figure from the pickle's own `stim`/`angles`.
def _read_onetask_n_stim(default=8):
    try:
        p = ONETASK_DIR / f"param_{ONETASK_ANAME}_param.json"
        if p.exists():
            cfg = json.loads(p.read_text())
            return int(cfg.get("task_params", {}).get("n_eachring", default))
    except Exception:
        pass
    return default


ONETASK_N_STIM = _read_onetask_n_stim()


def _read_onetask_dt(default=40):
    """Simulation time step (ms) for the configured one-task run, read from its
    saved param json (see SCHEME.md). Used to relabel step-index x-axes in ms for
    figures whose pickle predates the saved `dt` (e.g. the onetask_show traces)."""
    try:
        p = ONETASK_DIR / f"param_{ONETASK_ANAME}_param.json"
        if p.exists():
            cfg = json.loads(p.read_text())
            return int(cfg.get("task_params", {}).get("dt", default))
    except Exception:
        pass
    return default

# ─── Stimulus color scheme ────────────────────────────────────────────────────
# A continuous rainbow ramp from red to purple, used ONLY to color by stimulus
# direction (ring index). Stimulus k of N maps to a hue sweeping from red
# (hue 0) through the spectrum to purple, so adjacent stimuli are adjacent
# colors and the ring reads as a smooth gradient. Use stim_color(k, n).


def stim_color(k, n=ONETASK_N_STIM):
    """Color for stimulus index k of n, on a red→purple rainbow ramp."""
    n = max(int(n), 1)
    # Sweep hue from 0 (red) to ~0.83 (purple/violet) across the n stimuli.
    frac = (k % n) / max(n - 1, 1)
    hue = 0.83 * frac
    return mpl.colors.hsv_to_rgb((hue, 0.85, 0.9))


# ─── Sequential (dark → light) color scheme: interpolation level alpha ────────
# One sequential ramp, shared by every figure that traces fixed points across the
# pro<->anti interpolation level alpha (the task-interpolation figures). It
# deliberately replaces the stimulus rainbow there: in those figures the stimulus
# identity of an interpolated fixed point is not the claim — the DIRECTION of the
# sweep is — so a single universal dark(alpha=0) → light(alpha=1) scale carries the
# sweep and every stimulus line looks alike.
#
# A perceptually-uniform MULTI-HUE map (plasma: dark indigo → magenta → orange)
# rather than one hue's dark→light: it still lightens monotonically, so the sweep
# direction is unambiguous, but neighboring alphas are far easier to tell apart than
# in a monochrome ramp. The FULL plasma range is used, so alpha=1 lands on
# plasma's near-white yellow and the ramp spans the widest luminance it has
# (0.07 -> 0.91, against 0.08 -> 0.71 for the (0.03, 0.82) truncation used
# earlier). The known cost: a HOLLOW marker is an outline in the ramp color only,
# so near alpha=1 it is close to invisible on white. The two-task alpha figures
# draw every point solid (INTERP_ALPHA_FP_SOLID_CANDIDATES); the sibling cue
# sweeps still draw unconverged points hollow. If such points have to be read
# near alpha=1, give the hollow markers their own truncated stroke color rather
# than pulling this range back in — that keeps both.
_ALPHA_CMAP = "plasma"
_ALPHA_CMAP_RANGE = (0.0, 1.0)           # dark indigo (alpha=0) → yellow (alpha=1)


def _alpha_ramp_color(t):
    """Color at position `t` in [0, 1] along the alpha ramp (0 = dark, 1 = light)."""
    lo, hi = _ALPHA_CMAP_RANGE
    return mpl.colormaps[_ALPHA_CMAP](lo + (hi - lo) * float(np.clip(t, 0.0, 1.0)))


def _alpha_ramp_norm(alphas):
    """Map an alpha sweep to [0, 1] ramp positions (flat sweep → all 0)."""
    a = np.asarray(alphas, dtype=float)
    return (a - a.min()) / max(a.max() - a.min(), 1e-9)


def _fixed_point_mask(entry, n):
    """Boolean (n,) mask of which gradient fixed points converged.

    New analyses judge the leak-normalized residual. For an older modulation
    pickle that already saved ``rel_step_undamped`` (or raw ``rel_step`` plus
    ``leak``), apply the new 1e-2 criterion at render time rather than preserving
    the former, overly permissive raw mask. Truly old pickles fall back to their
    saved mask, then to all-converged for compatibility."""
    mask = entry.get("is_fixed_strict")
    if mask is None and entry.get("rel_step_undamped") is not None:
        tol = float(entry.get("rel_tol_undamped", 1e-2))
        mask = np.asarray(entry["rel_step_undamped"], dtype=float) <= tol
    if (mask is None and entry.get("rel_step") is not None
            and entry.get("leak") is not None):
        tol = float(entry.get("rel_tol_undamped", 1e-2))
        mask = (np.asarray(entry["rel_step"], dtype=float)
                / max(float(entry["leak"]), 1e-12)) <= tol
    if mask is None:
        mask = entry.get("is_fixed")
    if mask is None:
        return np.ones(int(n), dtype=bool)
    return np.asarray(mask, dtype=bool)


def _fixed_point_marginal_tol(entry):
    """Raw Jacobian tolerance, scaled from the normalized 0.05 default."""
    if entry.get("marginal_tol_undamped") is not None:
        return (float(entry["marginal_tol_undamped"])
                * max(float(entry.get("leak", 1.0)), 1e-12))
    if entry.get("leak") is not None:
        # Reinterpret legacy modulation pickles on the corrected scale.
        return 5e-2 * max(float(entry["leak"]), 1e-12)
    return float(entry.get("marginal_tol", 0.05))


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _ensure_out_dir():
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def _prefixed_out(prefix, name, anames):
    """OUT_DIR path of figure `name` with its family's prefix. A figure drawn
    from particular runs names them in `anames` and ends in their seeds, as
    the two-task figures do (`foo.png` -> `multitask_foo_seed427.png`), so
    renders of different networks never share a file name. Cohort figures,
    schematics, and color keys and scales that are the same for every run
    pass none."""
    path = OUT_DIR / f"{prefix}_{name}"
    return path.with_name(f"{path.stem}_{_seed_tag(*anames)}{path.suffix}") if anames else path


# Filename prefix for the MULTI-TASK figures, matching what the one-task and
# two-task families already do (onetask_*, twotask_*): every figure in the
# `multiple_tasks` mode is named through `_multitask_out`, so a listing of
# paper_plot/ groups by experiment family instead of scattering these among the
# others. Change the prefix here and every multi-task figure follows.
MULTITASK_PREFIX = "multitask"


def _multitask_out(name, *anames):
    """OUT_DIR path for a multi-task figure, with the shared `multitask_` prefix
    and the seeds of the runs `anames` it is drawn from (`_prefixed_out`)."""
    return _prefixed_out(MULTITASK_PREFIX, name, anames)


# The figures of the `two_in_multiple` mode (the sibling-task geometry inside
# the multi-task network) carry their own prefix, so a listing of paper_plot/
# sets them apart from the `multitask_` figures of the other multi-task modes
# (they shared that prefix until 2026-12-12). Every figure of the mode is
# named through `_two_in_multiple_out`; change the prefix here and they follow.
TWO_IN_MULTIPLE_PREFIX = "2inm"


def _two_in_multiple_out(name, *anames):
    """OUT_DIR path for a figure of the `two_in_multiple` mode, with the shared `2inm_` prefix
    and the seeds of the runs `anames` it is drawn from (`_prefixed_out`)."""
    return _prefixed_out(TWO_IN_MULTIPLE_PREFIX, name, anames)


# The same for the figures of the `state_space` mode: each is named through
# `_state_space_out` and starts with `state_space_` (`multitask_state_space_`
# until 2026-12-12). The `state_space_vs_lesion` figures belong to the
# `lesion` mode and keep the `multitask_` prefix.
STATE_SPACE_PREFIX = "state_space"


def _state_space_out(name, *anames):
    """OUT_DIR path for a figure of the `state_space` mode, with the shared `state_space_` prefix
    and the seeds of the runs `anames` it is drawn from (`_prefixed_out`)."""
    return _prefixed_out(STATE_SPACE_PREFIX, name, anames)


# The same for the PRETRAINING figures: every figure of the `pretraining` mode
# is named through `_pretraining_out`. The registry keys (`--only
# learning_trajectory`) carry no prefix, like the multi-task ones.
PRETRAINING_PREFIX = "pretraining"


def _pretraining_out(name):
    """OUT_DIR path for a pretraining figure, with the shared `pretraining_` prefix."""
    return OUT_DIR / f"{PRETRAINING_PREFIX}_{name}"


def _breaks(lbls):
    """Cluster boundary positions from an ordered label array."""
    idx = np.nonzero(np.diff(lbls))[0] + 1
    return idx.tolist()


# Task name → Driscoll et al. 2024 display name
_TASK_DISPLAY = {
    "fdgo": "DelayPro",
    "fdanti": "DelayAnti",
    "delaygo": "MemoryPro",
    "delayanti": "MemoryAnti",
    "reactgo": "ReactPro",
    "reactanti": "ReactAnti",
    "delaydm1": "IntegrationModality1",
    "delaydm2": "IntegrationModality2",
    "contextdelaydm1": "ContextIntModality1",
    "contextdelaydm2": "ContextIntModality2",
    "multidelaydm": "IntegrationMultimodal",
    "dmsgo": "ReactMatch2Sample",
    "dmsnogo": "ReactNonMatch2Sample",
    "dmcgo": "ReactCategoryPro",
    "dmcnogo": "ReactCategoryAnti",
}

# Task → computation-category motif and color. This table is the paper-side
# source of truth for motif colors: the state-space panels color from it too
# (the pickle's rule_motif_mapping supplies data, not colors), and
# state_space_shift.py mirrors these hexes for its own analysis-side figures.
# The dms pair keeps the go/anti pairing DELIBERATELY: ReactMatch2Sample
# (dmsgo) shares Pro Reaction's green and ReactNonMatch2Sample (dmsnogo)
# shares Anti Reaction's orange — match/non-match is a pro/anti response
# rule, so the label color carries that. Only the dmc pair takes
# Categorization's own deeppink. State-space panels and task-center scoring
# group by these colors, keeping the DMS match/non-match pairing consistent.
_RULE_MOTIF = {
    "fdgo":            ("Pro Delayed",    "#3182ce"),  # blue
    "fdanti":          ("Anti Delayed",   "#e53e3e"),  # red
    "delaygo":         ("Pro Delayed",    "#3182ce"),
    "delayanti":       ("Anti Delayed",   "#e53e3e"),
    "reactgo":         ("Pro Reaction",   "#38a169"),  # green
    "reactanti":       ("Anti Reaction",  "#dd6b20"),  # orange
    "contextdelaydm1": ("Pro Integration", "#805ad5"),  # purple
    "contextdelaydm2": ("Pro Integration", "#805ad5"),
    "delaydm1":        ("Pro Integration", "#805ad5"),
    "delaydm2":        ("Pro Integration", "#805ad5"),
    "multidelaydm":    ("Pro Integration", "#805ad5"),
    "dmsgo":           ("Categorization", "#38a169"),  # green, pairs reactgo
    "dmsnogo":         ("Categorization", "#dd6b20"),  # orange, pairs reactanti
    "dmcgo":           ("Categorization", "#ff1493"),  # deeppink
    "dmcnogo":         ("Categorization", "#ff1493"),
}


# Phase suffix → display name and background color
_PHASE_DISPLAY = {
    "stim1": "Stimulus 1",
    "stim2": "Stimulus 2",
    "delay1": "Memory 1",
    "delay2": "Memory 2",
    "go1": "Response",
}
_PHASE_COLORS = {
    "stim1": "#c3b1e1",   # light purple     (L* 75)
    "stim2": "#9c79d8",   # medium purple    (L* 58)
    "delay1": "#bbf7d0",  # light green      (L* 92)
    "delay2": "#4dcb79",  # medium green     (L* 73)
    "go1": "#d1d5db",     # light gray       (L* 85)
}
# The two stimulus epochs SHARE a hue and the two memory epochs share another, so a
# reader sees at a glance that Stimulus 2 is another *stimulus* epoch rather than a
# different kind of thing — which the original palette (stim2 light blue, delay2
# light orange) hid by giving every epoch an unrelated hue.
#
# EACH PAIR SPANS TWO BRIGHTNESS TIERS, darker = later: stim2/delay2 are the deep
# members (L* 58/73) under their pastel partners (L* 75/92). An earlier attempt put
# the pairs on two tiers by darkening stim1/delay1 instead; that was reverted,
# because stim1/delay1 are also the published one-task period-bar pastels (see NB
# below). Darkening the "2" epochs restores the separation without touching them:
#   * stim1 vs stim2 is 33 CIELAB and delay1 vs delay2 is 37 (up from 9.7 / 23 when
#     all five sat on one light tier), so each pair is told apart by color, not
#     just by position in the heatmap.
#   * both pairs now agree on direction — the second epoch is the darker one — so
#     "darker = later" carries from one pair to the other.
#
# The two constraints that DO still hold, and must keep holding: these colors are
# the background highlight behind black tick labels (_color_phase_ticklabels,
# _PERIOD_LABEL_COLORS), and every one clears 5:1 black-text contrast (the new dark
# members are the low ends at 6.1:1 stim2 and 10.1:1 delay2; the pastels sit at
# 10.7-17.3:1). And the cluster strip shares the figure, so each is kept >= ~26
# CIELAB from every `_CLUSTER_COLORS` entry (the closest is 39.9, delay1 vs the
# sand block) and from the stimulus rainbow (26.6 stim2, 29.9 delay2).
#
# NB stim1 and delay1 are also `_ONETASK_PERIOD_COLORS[1:3]`, the Stimulus and Memory
# blocks of the one-task / two-task period bars (and cartoon.py's period strip, which
# imports them) — one definition drives both, which is why the dark tier lives on
# stim2/delay2 and stim1/delay1 must stay on the published pastels.

# Period colorbar palette for the one-task / two-task period strip, ordered
# Context → Stimulus → Memory → Response. Stimulus/Memory/Response reuse the
# multi-task heatmap phase colors (_PHASE_COLORS stim1/delay1/go1) so the period
# bar is color-consistent with those figures; Context has no heatmap
# counterpart, so it gets a new pastel yellow in the same soft-pastel family.
_ONETASK_PERIOD_COLORS = [
    "#fef08a",                  # Context — new (pale yellow)
    _PHASE_COLORS["stim1"],     # Stimulus — matches heatmap Stimulus 1 (light purple)
    _PHASE_COLORS["delay1"],    # Memory   — matches heatmap Memory 1 (light green)
    _PHASE_COLORS["go1"],       # Response — matches heatmap Response (light gray)
]

# Trial-period display vocabulary: the FIRST epoch is called "Context", never
# "Fixation" — it is where the rule cue establishes which computation the trial
# demands, and naming it after the incidental fixation signal describes the wrong
# thing. The canonical order is Context → Stimulus → Memory (Delay) → Response.
#
# This renames PERIODS ONLY. The input/output channel called "Fixation" (the
# fixation cue itself, `_IO_FIXATION`, the fixon trace, the readout's fixation
# channel) keeps its name: it is a signal, not an epoch. Internal keys are
# untouched too ("longfixation", "fix1", the "fixation" dict keys), because they
# index saved pickles — which is exactly why the mapping happens at DISPLAY time:
# pickles solved before this convention still carry period_title="Fixation", and
# `_period_display` normalizes them on the way to the axes.
# The third period is "Memory" in the same vocabulary (SCHEME.md: Memory, not
# Delay); the fixed-point pickles title it "Delay" and key it "longdelay", and
# both render as Memory here, so the period titles and the "Memory PC" axes of
# the fixed-point figures match the trial bars and the cross-period heatmaps.
_PERIOD_DISPLAY_RENAMES = {
    "fixation": "Context",
    "longfixation": "Context",
    "delay": "Memory",
    "longdelay": "Memory",
}


def _period_display(name):
    """Display name for a trial period, in the project's period vocabulary.

    Pass anything that is about to become a title / legend entry / tick label for
    a PERIOD; non-period strings and already-correct names pass through unchanged.
    A note in parentheses is kept: "Fixation (memory seed)" -> "Context (memory seed)".
    """
    if not isinstance(name, str):
        return name
    period, note_start, note = name.partition(" (")
    period = _PERIOD_DISPLAY_RENAMES.get(period.strip().lower(), period)
    return period + note_start + note


def _period_key_display(key):
    """Display name of a saved period key: "longdelay" -> "Memory"."""
    return _period_display(str(key).removeprefix("long").capitalize())


# ─── Input / output channel colors ────────────────────────────────────────────
# Colors for the example-trial input and output traces. A muted qualitative set,
# deliberately distinct from the vivid stimulus rainbow (stim_color) and the pale
# period-bar pastels (_ONETASK_PERIOD_COLORS). A direction θ takes two channels,
# (sin θ, cos θ) in this order (core/mpn_tasks.py: add_x_loc, add_y_loc), which
# share a hue as a (dark, light) pair. Fixation↔Fixation shares a color
# across the input and output figures. The response sin/cos get their OWN hue
# (purple), deliberately distinct from the stimulus modalities so the readout is
# not confused with an input modality.
_IO_FIXATION = "#555555"              # dark gray
_IO_FIXATION2 = "#aaaaaa"             # light gray = fixation-off (pairs with above)
# Mod1 and Mod2 share the SAME green sin/cos pair, so sin↔sin and cos↔cos match
# across the two stimulus modalities (they are the same physical channel, just a
# different modality).
_IO_MOD2 = ("#1b9e77", "#6fceae")     # green  (sin dark, cos light) = stimulus sin/cos
_IO_MOD1 = _IO_MOD2                   # Modality 1 shares Modality 2's sin/cos colors
_IO_TASK = "#d95f02"                  # orange (single channel)
_IO_TASK2 = "#fdae6b"                 # light orange = second (inactive) task cue
_IO_RESPONSE = ("#7e3ff2", "#c4a3f5")  # purple (sin dark, cos light) = readout
# Sum of the component traces in the cancellation figures (onetask_show,
# twotask_cancel). A deep blue: the classic high-contrast partner of the orange
# task cue, and far from the grays (fixation), the green (stimulus) and the
# purple (readout), so the emphasized "Combine" line never reads as a component.
_IO_COMBINE = "#2166ac"               # deep blue = Fix + Task (+ bias) sum


def _lighten(color, frac=0.55):
    """Blend a color toward white by `frac` (for the faded target shadow)."""
    r, g, b = mpl.colors.to_rgb(color)
    return (r + (1 - r) * frac, g + (1 - g) * frac, b + (1 - b) * frac)

# ─── Statistics-overlay style (association scatters) ─────────────────────────
# Every x-y scatter that reports a saved association (state-space distance vs
# angle, cluster tuning vs lesion, OM vs lesion, causal vs activity) and the
# per-run `_seeds` dot plots draw their points and trend / median overlay with
# these two colors, defined once so the figures agree (SCHEME.md family 4):
# points in c_vals' blue (grey in the lesion-mode figures, _LESION_POINT_COLOR
# below), the overlay in black, darker than every point it crosses.
_SCATTER_POINT_COLOR = c_vals[1]          # "#3182ce"
_TREND_LINE_COLOR = "black"
# The lesion-mode scatters (cluster tuning vs lesion, OM vs lesion, causal vs
# activity, state space vs lesion, plasticity share) and their `_seeds` and
# cohort plots, the task-specificity `_seeds`, threshold `_seeds` and size
# plots, and the task-sharing cohort plot draw their points in grey instead,
# significant and not alike (filled vs hollow grey ring). The grey is light
# enough for the black overlay to stand out from it.
_LESION_POINT_COLOR = "0.6"
# The dots have no outline: a black edge only darkens dense clouds.
_SCATTER_POINT_STYLE = dict(color=_SCATTER_POINT_COLOR, edgecolors="none", linewidths=0,
                            s=22, alpha=0.75, zorder=3)
_TREND_LINE_STYLE = dict(color=_TREND_LINE_COLOR, linewidth=1.2, zorder=4)
# Dense scatters (hundreds of points, e.g. OM vs lesion) fade their dots.
_DENSE_SCATTER_ALPHA = 0.45
# Small panels keep a few ticks per axis: at most this many tick intervals.
# Five, not four, so a 0 to 0.9 axis can take the 0.2 step (0, 0.2, ..., 0.8)
# instead of falling back to 0 and 0.5 only once 0.25-type steps are barred.
_STAT_SCATTER_MAX_TICKS = 5
# Tick labels of these scatters and of the lesion `_seeds` dot plots, one
# point above paper_plot's 7 pt default so they read at the 2.5 in panel size.
_STAT_SCATTER_TICK_FONTSIZE = 8


def _short_tick(value, _position=None):
    """Tick label with at most two decimals and no trailing zeros: 0.4, 0.8, 1."""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _invisible_legend_handle():
    """A zero-size, fully transparent legend handle, for text-only legends."""
    return mpl.patches.Patch(facecolor="none", edgecolor="none", linewidth=0)


def _stat_scatter(ax, x, y, legend_text, *, trend_line=None, xlabel="", ylabel="",
                  legend_handles=None, point_alpha=None, label_fontsize=8,
                  point_color=None):
    """Draw one association scatter the way every such figure draws it.

    Points in _SCATTER_POINT_STYLE (optionally faded with `point_alpha`, and
    in `point_color` instead of its blue, e.g. _LESION_POINT_COLOR), the
    saved OLS guide `trend_line` ({"slope", "intercept"}) in _TREND_LINE_STYLE
    spanning the data, and the statistics text as a frameless legend above the
    axes - the only place a 2.5 in panel can hold it without hiding points. With
    `legend_handles` (e.g. a median connector) the text becomes the legend
    title and the handles its entries. Spines, label sizes, tick counts and a
    square axes box (set_box_aspect(1): the data ranges differ between axes,
    so the box, not the data, is kept square, and panels with legends of
    different heights still line up) are set here so the figures cannot drift
    apart; axis limits are left to the caller.
    """
    style = dict(_SCATTER_POINT_STYLE)
    if point_alpha is not None:
        style["alpha"] = point_alpha
    if point_color is not None:
        style["color"] = point_color
    ax.scatter(x, y, **style)
    if trend_line is not None:
        positions = np.linspace(float(np.min(x)), float(np.max(x)), 100)
        ax.plot(positions, trend_line["intercept"] + trend_line["slope"] * positions,
                **_TREND_LINE_STYLE)
    placement = dict(loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.0,
                     fontsize=6, frameon=False)
    if legend_handles:
        _legend(ax, handles=legend_handles, title=legend_text, title_fontsize=6, **placement)
    else:
        _legend(ax, [_invisible_legend_handle()], [legend_text], handlelength=0,
                handletextpad=0, **placement)
    _style_stat_scatter_axes(ax, xlabel, ylabel, label_fontsize)


def _style_stat_scatter_axes(ax, xlabel="", ylabel="", label_fontsize=8):
    """Axes of an association scatter (_stat_scatter): no top or right
    spine, a square box, the shared label and tick sizes and a few round
    ticks. Also used by scatters that color their points by category."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_box_aspect(1)
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.set_ylabel(ylabel, fontsize=label_fontsize)
    ax.tick_params(labelsize=_STAT_SCATTER_TICK_FONTSIZE)
    # Round tick steps only (1, 2, 5 x a power of ten: 0.2, 0.5, 2 ...), never
    # the 0.25-type steps that put 0.75 on a correlation axis, and labels with
    # trailing zeros dropped (0.4, 0.8, 1).
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(mticker.MaxNLocator(_STAT_SCATTER_MAX_TICKS, steps=[1, 2, 5, 10]))
        axis.set_major_formatter(mticker.FuncFormatter(_short_tick))


def _relabel_tb_name(name):
    """Convert '{rule}-{phase}' to '{DisplayRule}-{DisplayPhase}'."""
    for phase, disp in _PHASE_DISPLAY.items():
        if name.endswith(f"-{phase}"):
            rule = name[: -(len(phase) + 1)]
            rule_disp = _TASK_DISPLAY.get(rule, rule)
            return f"{rule_disp}-{disp}"
    return name


def _phase_of(name):
    """Return the phase suffix of a '{rule}-{phase}' label, or None."""
    for phase in _PHASE_DISPLAY:
        if name.endswith(f"-{phase}"):
            return phase
    return None


def _task_display_name(name):
    """Task-only display label for a '{rule}-{phase}' tick.

    Drops the phase/session suffix (e.g. 'Response', 'Memory1') and returns
    just the task display name (e.g. 'DelayPro'). Falls back to the full
    relabeled name if no phase suffix is present.
    """
    phase = _phase_of(name)
    if phase is not None:
        rule = name[: -(len(phase) + 1)]
        return _TASK_DISPLAY.get(rule, rule)
    return _relabel_tb_name(name)


def _color_phase_ticklabels(ax, ordered_names, axis="y"):
    """Set a background highlight on each tick label based on its phase."""
    labels = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for lab, name in zip(labels, ordered_names):
        phase = _phase_of(name)
        if phase is not None:
            lab.set_bbox(dict(facecolor=_PHASE_COLORS[phase], edgecolor="none",
                              boxstyle="round,pad=0.15", alpha=0.8))


# Trial-period name -> period-bar color, keyed by the period word that ends a
# "{task} {period}" tick label. Covers both the one-task period names
# (Context/Stimulus/Memory/Response) and the abbreviated two-task ones
# (Context/Stim/Delay/Resp), so a tick labeled e.g. "Anti Stim" gets the same
# color as the Stimulus block of the input/output illustration's period strip.
_PERIOD_LABEL_COLORS = {
    "fixation": _ONETASK_PERIOD_COLORS[0],
    "context": _ONETASK_PERIOD_COLORS[0],
    "stimulus": _ONETASK_PERIOD_COLORS[1],
    "stim": _ONETASK_PERIOD_COLORS[1],
    "memory": _ONETASK_PERIOD_COLORS[2],
    "delay": _ONETASK_PERIOD_COLORS[2],
    "response": _ONETASK_PERIOD_COLORS[3],
    "resp": _ONETASK_PERIOD_COLORS[3],
    "go": _ONETASK_PERIOD_COLORS[3],
}


def _period_label_color(label):
    """Period-bar color for a '{task} {period}' tick label (None if unknown)."""
    word = str(label).replace("\n", " ").strip().split(" ")[-1].lower()
    return _PERIOD_LABEL_COLORS.get(word)


def _color_period_ticklabels(ax, labels, axis="y"):
    """Highlight each tick label with its trial period's color.

    Same background-bbox treatment as `_color_phase_ticklabels`, but keyed on
    the period word of a '{task} {period}' label (e.g. "Pro Stim") and using the
    period-bar palette shared with the input/output illustration figure.
    """
    texts = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for text, label in zip(texts, labels):
        color = _period_label_color(label)
        if color is not None:
            text.set_bbox(dict(facecolor=color, edgecolor="none",
                               boxstyle="round,pad=0.15", alpha=0.8))


def _color_motif_ticklabels(ax, task_names, axis="y"):
    """Set a background highlight on each tick label based on its task's
    computation-category motif (see _RULE_MOTIF). `task_names` is the list of
    raw rule names in tick order."""
    labels = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for lab, task in zip(labels, task_names):
        color = _RULE_MOTIF.get(task, (None, None))[1]
        if color is not None:
            lab.set_bbox(dict(facecolor=color, edgecolor="none",
                              boxstyle="round,pad=0.15", alpha=0.5))


def _load_cluster_info():
    """Load the cluster_info pickle for the target model."""
    pkl_path = DATA_DIR / f"cluster_info_{ANAME}.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"Cluster info not found: {pkl_path}")
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)
    require_current_variance(payload, pkl_path)
    return payload


# ─── Figure: Clustered variance matrix ───────────────────────────────────────

def _recut_labels(linkage, k, original_labels, unresponsive_mask=None):
    """
    Re-cut a dendrogram at a different k.

    The linkage matrix was built on the "active" subset (excluding any
    unresponsive neurons marked with label = original_k + 1). This
    function cuts the linkage at the new k, then maps back to the full
    label array, giving the unresponsive neurons label k + 1.

    `unresponsive_mask` is the per-neuron flag the clustering saves
    (`result["col_unresponsive_mask"]`). Results saved before it existed are
    recognized by their length: the full label array is longer than the
    number of dendrogram leaves exactly when unresponsive neurons were held
    out, and those neurons carry the largest label.
    """
    n_active = linkage.shape[0] + 1     # leaves of the dendrogram
    original_labels = np.asarray(original_labels)

    if unresponsive_mask is not None:
        unres_mask = np.asarray(unresponsive_mask, dtype=bool)
        if unres_mask.shape != original_labels.shape:
            raise ValueError("unresponsive_mask must align with original_labels")
    elif len(original_labels) > n_active:
        unres_mask = original_labels == original_labels.max()
    else:
        unres_mask = np.zeros(len(original_labels), dtype=bool)
    if int((~unres_mask).sum()) != n_active:
        raise ValueError(f"{int((~unres_mask).sum())} active labels but the linkage has "
                         f"{n_active} leaves")

    new_active_labels = fcluster(linkage, t=k, criterion="maxclust")

    full_labels = np.zeros(len(original_labels), dtype=int)
    full_labels[~unres_mask] = new_active_labels
    if unres_mask.any():
        full_labels[unres_mask] = k + 1

    return full_labels


def _compute_order_from_labels(linkage, labels):
    """
    Compute a display order that groups neurons by cluster label,
    with within-cluster ordering derived from the dendrogram leaf order.
    """
    from scipy.cluster.hierarchy import leaves_list
    leaf_order = leaves_list(linkage)

    labels = np.asarray(labels)
    unique_labels = np.unique(labels)

    # Build order: group by cluster, within each cluster use dendrogram order
    ordered = []
    for lab in sorted(unique_labels):
        members = set(np.where(labels == lab)[0])
        # Keep dendrogram order among members
        for idx in leaf_order:
            if idx in members:
                ordered.append(idx)
        # Any members not in leaf_order (e.g. unresponsive) appended at end
        remaining = members - set(ordered)
        ordered.extend(sorted(remaining))

    return np.array(ordered, dtype=int)


# ─── Multi-task heatmap color scale ───────────────────────────────────────────
# The input / hidden / normalized-modulation task-variance heatmaps all show the
# SAME quantity on the SAME scale, so the scale is defined once here and the
# colorbar is a figure of its own (`plot_multitask_heatmap_colorbar`) rather than
# a strip repeated inside each panel — the same split the one-task modulation
# snapshots use (_plot_onetask_snapshot_single + _onetask_hcbar). Change the scale
# here and the heatmaps and their colorbar move together. The one exception is
# the |W|*Var(M) heatmap (`plot_clustered_modulation_abs_weighted`), whose
# unnormalized values need a data-driven log scale and so export their own bar;
# it shares only the colormap.
_MULTITASK_HEATMAP_CMAP = "viridis"
_MULTITASK_HEATMAP_VLIM = (0.0, 1.0)
_MULTITASK_HEATMAP_CLABEL = "Normalized variance"


# ─── Cluster (neuron-class) strip colors ──────────────────────────────────────
# The multi-task heatmaps mark each contiguous row/column cluster with a barcode
# block. Two alternating tones are enough to show every boundary and keep
# categorical color from competing with the heatmap's quantitative scale.
#
# The tones are a light/dark BROWN pair (ColorBrewer BrBG ends), not gray: the
# Response tick labels sit on the light gray `_PHASE_COLORS["go1"]`, and the
# earlier light-gray block (#bdbdbd) was only 12 CIELAB from that label as
# drawn, so a gray block read as "Response". Brown is a hue nothing else in these
# figures uses (phase labels are purple/green/gray, the heatmap is viridis):
#   * sand is >= 39.9 CIELAB from every phase color (delay1), brown >= 70.0 (go1);
#   * >= 49.7 from every viridis color, so a block never reads as a heatmap cell;
#   * the pair is 44.1 apart, as far as the two grays were (43.9).
_CLUSTER_COLORS = [
    "#dfc27d",   # sand
    "#8c510a",   # dark brown
]


def _cluster_color(ci):
    """Color for cluster index `ci`, cycling `_CLUSTER_COLORS`."""
    return _CLUSTER_COLORS[ci % len(_CLUSTER_COLORS)]


def _add_col_cluster_strip(ax, cl_ordered, cbreaks):
    """Add a thin colored strip below the heatmap, one color per column cluster,
    to visually group the x-axis columns by their cluster assignment."""
    n_cols = len(cl_ordered)
    # Cluster boundaries as [start, end) spans
    bounds = [0] + list(cbreaks) + [n_cols]
    n_clusters = len(bounds) - 1

    strip = ax.inset_axes([0, -0.06, 1, 0.04], transform=ax.transAxes)
    for ci in range(n_clusters):
        start, end = bounds[ci], bounds[ci + 1]
        strip.axvspan(start, end, color=_cluster_color(ci), lw=0)
    strip.set_xlim(0, n_cols)
    strip.set_ylim(0, 1)
    strip.set_xticks([])
    strip.set_yticks([])
    for s in strip.spines.values():
        s.set_visible(False)
    return strip


def _add_row_cluster_strip(ax, rl_ordered, rbreaks):
    """Add a thin colored strip to the right of the heatmap, one color per row
    cluster, to visually group the y-axis rows by their cluster assignment."""
    n_rows = len(rl_ordered)
    bounds = [0] + list(rbreaks) + [n_rows]
    n_clusters = len(bounds) - 1

    strip = ax.inset_axes([1.01, 0, 0.025, 1], transform=ax.transAxes)
    for ci in range(n_clusters):
        start, end = bounds[ci], bounds[ci + 1]
        strip.axhspan(start, end, color=_cluster_color(ci), lw=0)
    # Heatmap rows increase downward; match that orientation
    strip.set_ylim(n_rows, 0)
    strip.set_xlim(0, 1)
    strip.set_xticks([])
    strip.set_yticks([])
    for s in strip.spines.values():
        s.set_visible(False)
    return strip


def _add_period_strip(ax, spans, xmax, height=0.05, pad=0.02):
    """Add a thin colored strip above `ax` marking trial periods, matching the
    cluster-strip style used in the multi-task heatmaps (colors only, no text).

    `spans` is a list of (start, end, color, ...) tuples in the parent axis's
    data-x coordinates; a trailing `end` of None runs to `xmax`. The strip is an
    inset axis placed just above the parent, spanning its full x-range so the
    period boundaries line up with the traces below.
    """
    strip = ax.inset_axes([0, 1.0 + pad, 1, height], transform=ax.transAxes)
    for span in spans:
        start, end, color = span[0], span[1], span[2]
        end = xmax if end is None else min(end, xmax)
        strip.axvspan(start, end, color=color, lw=0)
    strip.set_xlim(0, xmax)
    strip.set_ylim(0, 1)
    strip.set_xticks([])
    strip.set_yticks([])
    for s in strip.spines.values():
        s.set_visible(False)
    return strip


def _decorate_clustered_heatmap(ax, ordered_names, rl, cl, rbreaks, cbreaks):
    """Everything the clustered task-variance heatmaps draw around the cells,
    shared by the input/hidden and the modulation figures: cluster boundary
    lines, the task-period row labels on their phase colors, no column ticks,
    and the column and row cluster strips. `ordered_names` are the row names
    in drawn order; `rl` / `cl` the row / column cluster labels in that order
    and `rbreaks` / `cbreaks` their boundaries."""
    for rb in rbreaks:
        ax.axhline(rb, color="0.6", lw=0.5, zorder=3, alpha=0.6)
    for cb in cbreaks:
        ax.axvline(cb, color="0.6", lw=0.5, zorder=3, alpha=0.6)

    display_names = [_task_display_name(nm) for nm in ordered_names]
    ax.set_yticks(np.arange(len(ordered_names)) + 0.5)
    ax.set_yticklabels(display_names, rotation=0, ha="right", va="center", fontsize=6)
    _color_phase_ticklabels(ax, ordered_names, axis="y")

    ax.set_xticks([])

    # Column-cluster grouping strip beneath the x-axis
    _add_col_cluster_strip(ax, cl, cbreaks)
    # Row-cluster grouping strip to the right of the y-axis
    _add_row_cluster_strip(ax, rl, rbreaks)


def _plot_clustered_variance(
    cell_vars, result, tb_break_name,
    cmap=_MULTITASK_HEATMAP_CMAP,
    vmin=_MULTITASK_HEATMAP_VLIM[0], vmax=_MULTITASK_HEATMAP_VLIM[1],
    figsize=(8.4, 7),          # 5% wider than the original 8 in
    row_k_override=None,
    col_k_override=None,
):
    """
    Create a single-panel figure of the clustered task-variance matrix
    with cluster boundaries.

    Parameters
    ----------
    row_k_override : int, optional
        Override the number of row (session) clusters by re-cutting the
        stored dendrogram at this k.
    col_k_override : int, optional
        Override the number of col (neuron) clusters by re-cutting the
        stored dendrogram at this k.

    Returns (fig, ax).
    """
    # Determine row labels and order
    if row_k_override is not None:
        rl_full = _recut_labels(result["row_linkage"], row_k_override, result["row_tol_labels"],
                                result.get("row_unresponsive_mask"))
        row_order = _compute_order_from_labels(result["row_linkage"], rl_full)
    else:
        rl_full = np.asarray(result["row_tol_labels"])
        row_order = result["row_order"]

    # Determine col labels and order
    if col_k_override is not None:
        cl_full = _recut_labels(result["col_linkage"], col_k_override, result["col_tol_labels"],
                                result.get("col_unresponsive_mask"))
        col_order = _compute_order_from_labels(result["col_linkage"], cl_full)
    else:
        cl_full = np.asarray(result["col_tol_labels"])
        col_order = result["col_order"]

    ordered = cell_vars[np.ix_(row_order, col_order)]

    rl = rl_full[row_order]
    cl = cl_full[col_order]
    rbreaks = _breaks(rl)
    cbreaks = _breaks(cl)

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # No colorbar: all three heatmaps share one scale, so it is published once as
    # its own figure (plot_multitask_heatmap_colorbar) instead of three times here.
    sns.heatmap(ordered, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, cbar=False)

    _decorate_clustered_heatmap(ax, tb_break_name[row_order], rl, cl, rbreaks, cbreaks)

    fig.tight_layout()
    return fig, ax


def plot_clustered_input():
    """
    Figure: Clustered normalized task-variance matrix for the INPUT layer.
    """
    _ensure_out_dir()
    cluster_info = _load_cluster_info()
    data = cluster_info["input_normalized"]

    fig, _ = _plot_clustered_variance(
        cell_vars=data["cell_vars_rules_sorted_norm"],
        result=data["result"],
        tb_break_name=data["tb_break_name"],
    )

    out_path = _multitask_out("clustered_input_normalized.png", ANAME)
    _save_fig(fig, out_path)


def plot_clustered_hidden(col_k_override=20):
    """
    Figure: Clustered normalized task-variance matrix for the HIDDEN layer.
    """
    _ensure_out_dir()
    cluster_info = _load_cluster_info()
    data = cluster_info["hidden_normalized"]

    fig, _ = _plot_clustered_variance(
        cell_vars=data["cell_vars_rules_sorted_norm"],
        result=data["result"],
        tb_break_name=data["tb_break_name"],
        col_k_override=col_k_override,
    )

    out_path = _multitask_out("clustered_hidden_normalized.png", ANAME)
    _save_fig(fig, out_path)


# ─── Figure: Clustered modulation variance matrix ────────────────────────────

def _load_cluster_info_mod():
    """Load the modulation cluster_info pickle for the target model, or None if
    it has not been produced yet (callers print their own "Skipped" message)."""
    pkl_path = DATA_DIR / f"cluster_info_mod_{ANAME}.pkl"
    if not pkl_path.exists():
        return None
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)
    try:
        require_current_variance(payload, pkl_path)
    except ValueError as exc:
        print(f"  Skipped: {exc}")
        return None
    return payload


# Color floor of the log-scaled |W|*Var(M) heatmap: the same 1e-4 the analysis
# script uses for its own unnormalized modulation heatmaps (LogNorm(vmin=1e-4)).
_ABS_WEIGHTED_MOD_KEY = "modulation_all_abs_weighted_unnormalized"
_ABS_WEIGHTED_HEATMAP_FLOOR = 1e-4


def _load_modulation_variant(mod_key):
    """The saved clustering entry of one modulation variant, or None with a
    "Skipped" message when the cache or the variant is missing."""
    mod_info = _load_cluster_info_mod()
    if mod_info is None:
        print(f"  Skipped: cluster_info_mod_{ANAME}.pkl not found. "
              "Run multiple_task_analysis.py first.")
        return None
    mod_data = mod_info.get(mod_key)
    if mod_data is None:
        print(f"  Skipped: {mod_key} not in cluster_info_mod_{ANAME}.pkl "
              "(older caches lack it); rerun multiple_task_analysis.py.")
    return mod_data


def _draw_clustered_modulation(mod_data, G_index, norm, out_filename):
    """Shared layout of the clustered modulation task-variance heatmaps.

    `norm` maps the saved feature values to colors: the fixed linear
    `_MULTITASK_HEATMAP_VLIM` scale for the normalized variant, a data-driven
    log scale for the unnormalized ones. Values below `norm.vmin` are floored
    so that a log scale never masks silent (zero) synapses. No colorbar is drawn
    in the panel; callers export the matching bar as its own figure.
    """
    cell_vars = mod_data["cell_vars_rules_sorted_norm"]
    tb_break_name = mod_data["tb_break_name"]
    result = mod_data["result_all_lst"][G_index]

    row_order = result["row_order"]
    col_order = result["col_order"]
    ordered = np.maximum(cell_vars[np.ix_(row_order, col_order)], norm.vmin)

    rl = np.asarray(result["row_tol_labels"])[row_order]
    cl = np.asarray(result["col_tol_labels"])[col_order]
    rbreaks = _breaks(rl)
    cbreaks = _breaks(cl)

    fig, ax = plt.subplots(1, 1, figsize=(16, 7))

    # No colorbar here — see plot_multitask_heatmap_colorbar and the
    # abs_weighted colorbar exported by plot_clustered_modulation_abs_weighted.
    sns.heatmap(ordered, ax=ax, cmap=_MULTITASK_HEATMAP_CMAP, norm=norm, cbar=False)

    _decorate_clustered_heatmap(ax, tb_break_name[row_order], rl, cl, rbreaks, cbreaks)

    fig.tight_layout()
    _save_fig(fig, _multitask_out(out_filename, ANAME))


def plot_clustered_modulation(G_index=1):
    """
    Figure: Clustered normalized task-variance matrix for MODULATION synapses.

    Uses the G=300 KMeans pre-grouping result (index 1 in result_all_lst).
    The figure is 2x wider than input/hidden figures to accommodate the
    90,000 synapse columns. Colors follow the shared normalized scale of
    plot_multitask_heatmap_colorbar.
    """
    _ensure_out_dir()
    mod_data = _load_modulation_variant("modulation_all_normalized")
    if mod_data is None:
        return
    _draw_clustered_modulation(
        mod_data, G_index, mpl.colors.Normalize(*_MULTITASK_HEATMAP_VLIM),
        "clustered_modulation_normalized.png")


def plot_clustered_modulation_abs_weighted(G_index=1):
    """
    Figure: Clustered |W|*Var(M) task-variance matrix for MODULATION synapses.

    The abs_weighted counterpart of plot_clustered_modulation: same layout, same
    G=300 pre-grouping index, but rows/columns follow the abs_weighted
    clustering and the cells show the unnormalized feature |W|*Var(M). Because
    these values span orders of magnitude and are not on the shared [0, 1]
    scale, colors are log-scaled from the 1e-4 floor the analysis script uses
    to the run's maximum, and the matching colorbar is exported separately as
    clustered_modulation_abs_weighted_colorbar_{seed}.png. Runs analyzed before the
    abs_weighted variant existed have no entry and are skipped.
    """
    _ensure_out_dir()
    mod_data = _load_modulation_variant(_ABS_WEIGHTED_MOD_KEY)
    if mod_data is None:
        return
    cell_vars = np.asarray(mod_data["cell_vars_rules_sorted_norm"], dtype=float)
    vmax = float(np.nanmax(cell_vars))
    if not np.isfinite(vmax) or vmax <= _ABS_WEIGHTED_HEATMAP_FLOOR:
        raise ValueError(f"abs_weighted modulation features must exceed the "
                         f"{_ABS_WEIGHTED_HEATMAP_FLOOR:g} color floor (max {vmax:g})")
    norm = mpl.colors.LogNorm(vmin=_ABS_WEIGHTED_HEATMAP_FLOOR, vmax=vmax)
    _draw_clustered_modulation(mod_data, G_index, norm,
                               "clustered_modulation_abs_weighted.png")
    _save_standalone_colorbar(
        _multitask_out("clustered_modulation_abs_weighted_colorbar.png", ANAME),
        cmap=_MULTITASK_HEATMAP_CMAP, norm=norm,
        label=r"$|W|\,\mathrm{Var}(M)$",
        orientation="horizontal", figsize=(1.9, 0.62),
        rect=(0.05, 0.62, 0.90, 0.24), labelsize=8, label_fontsize=8)


def plot_multitask_heatmap_colorbar():
    """
    The colorbar for the multi-task task-variance heatmaps (input, hidden and
    normalized modulation), as its own figure.

    Those three panels show the same quantity on the same scale
    (`_MULTITASK_HEATMAP_CMAP` over `_MULTITASK_HEATMAP_VLIM`), so none of them
    draws a colorbar: one bar published once serves all three, is not repeated
    three times at three different panel widths, and can be placed and sized in the
    manuscript independently of the panels. Reads no data — the scale is fixed.
    The |W|*Var(M) heatmap is log-scaled and exports its own colorbar instead
    (`plot_clustered_modulation_abs_weighted`).
    """
    _ensure_out_dir()
    vmin, vmax = _MULTITASK_HEATMAP_VLIM
    _save_standalone_colorbar(
        _multitask_out("heatmap_colorbar.png"),
        cmap=_MULTITASK_HEATMAP_CMAP, vmin=vmin, vmax=vmax,
        ticks=[vmin, vmax], ticklabels=[f"{vmin:.0f}", f"{vmax:.0f}"],
        label=_MULTITASK_HEATMAP_CLABEL,
        # Horizontal: the bar sits in the upper part of the figure, leaving the
        # space below it for the tick labels and then the axis label.
        orientation="horizontal", figsize=(1.9, 0.62),
        rect=(0.05, 0.62, 0.90, 0.24), labelsize=8, label_fontsize=8)


# ─── Figure: L2 vs Accuracy ──────────────────────────────────────────────────

PERF_RESULT_PATH = Path("multiple_tasks_perf") / "performance_results.json"
ACTIVATION_DIAGNOSIS_PATH = (
    Path("multiple_task") / "activation_function_diagnosis_results.json"
)
MODULATION_BOUND_L2_STRENGTHS = (1e-5, 1e-4, 1e-3, 1e-2)
# The M retention of the regular multi-task cohorts: m_time_scale 4000 ms,
# lambda = 0.99 per 40 ms step (SCHEME.md). Runs trained at another retention
# carry a lambda tag (L21e4lam0.9, 400 ms) and are a separate cohort, so the
# readers that select runs by configuration rather than by feature tag check
# this value too. core/mpn.py has no default for a missing m_time_scale (it
# falls back to lam_clamp), so a config without it is skipped, not pooled.
MULTITASK_M_TIME_SCALE_MS = 4000
_MODULATION_BOUND_SPECS = (
    ("mb1", (-1.0, 1.0), r"$M \in [-1, 1]$ (mb1)", "#0072B2"),
    ("mb2", (-2.0, 2.0), r"$M \in [-2, 2]$ (mb2)", "#D55E00"),
)


def _performance_feature_tag(model_name, result):
    """Return a performance entry's full feature tag, with legacy fallback."""

    feature = result.get("feature")
    if feature is not None:
        return feature
    match = re.search(r"_(L2[^+]*)\+hidden\d+", model_name)
    return match.group(1) if match else None


# ─── Accuracy figures: cohort tests against the default setting ─────────────

# The default multi-task setting is the `L21e4` cohort: L2 = 1e-4, Tanh,
# M in [-1, 1], 4000 ms retention, 300-dimensional projection and hidden
# layer. Every accuracy figure tests its other columns against the column of
# that cohort (the modulation-bound figure, whose panels each hold one L2,
# against the default bound of the same L2).
_ACCURACY_REFERENCE_L2 = 1e-4
_ACCURACY_REFERENCE_BOUNDS = (-1.0, 1.0)
_ACCURACY_REFERENCE_WIDTH = 300
# Runs each cohort needs before the Mann-Whitney U test between them is run.
_MANN_WHITNEY_MIN_RUNS = 2


def _mann_whitney_p(first, second):
    """Two-sided Mann-Whitney U p value between two groups of per-run values,
    NaN when either holds fewer than _MANN_WHITNEY_MIN_RUNS runs."""
    from scipy.stats import mannwhitneyu

    if min(len(first), len(second)) < _MANN_WHITNEY_MIN_RUNS:
        return float("nan")
    return float(mannwhitneyu(first, second, alternative="two-sided").pvalue)


def _holm_adjusted(p_values):
    """Holm step-down adjusted p values (family-wise error over the finite
    entries); NaN entries stay NaN and do not count toward the family."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(p_values))
    order = finite[np.argsort(p_values[finite])]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (order.size - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def _reference_column_tests(panels, reference):
    """Two-sided Mann-Whitney U test of every column against the column at
    index `reference`, in every panel of one figure.

    `panels` maps a panel key to its columns' value lists. Returns panel key
    -> (raw p, Holm p), arrays over the columns that are NaN at the
    reference and where a group has fewer than _MANN_WHITNEY_MIN_RUNS runs.
    Holm correction covers all valid tests of the figure jointly.
    """
    raw = {key: np.array([np.nan if index == reference
                          else _mann_whitney_p(values, columns[reference])
                          for index, values in enumerate(columns)], dtype=float)
           for key, columns in panels.items()}
    if not raw:
        return {}
    adjusted = _holm_adjusted(np.concatenate(list(raw.values())))
    bounds = np.cumsum([0] + [p_values.size for p_values in raw.values()])
    return {key: (p_values, adjusted[start:stop])
            for (key, p_values), start, stop in zip(raw.items(), bounds, bounds[1:])}


def _print_reference_tests(tests, column_names, reference, panel_names=None):
    """Print the raw and Holm p of every test that was run; `panel_names`
    maps the panel keys of a multi-panel figure to their printed names."""
    for key, (raw, adjusted) in tests.items():
        prefix = f"{panel_names[key]}, " if panel_names else ""
        for name, p_raw, p_adj in zip(column_names, raw, adjusted):
            if np.isfinite(p_adj):
                print(f"  {prefix}{name} vs {column_names[reference]}: "
                      f"Mann-Whitney p={p_raw:.3g}, Holm-adjusted p={p_adj:.3g}")


def _annotate_significance(ax, x, y, p_value, xycoords="data", lift=0.0):
    """Significance mark of one adjusted p value, centred just above (x, y):
    one to three asterisks or a small grey "n.s." (_significance_marks), in
    the style of the other cohort-test marks; nothing for a test that was
    not run. `lift` (points) moves it, e.g. down onto a bracket. Returns the
    annotation or None."""
    text = _significance_marks(p_value, "*")
    if not text:
        return None
    significant = text != "n.s."
    # An asterisk sits high in its line, so the smaller "n.s." is raised to
    # put the ink of both about 4 pt above the anchor.
    # annotation_clip off: a column topping out at the axis limit keeps its mark.
    return ax.annotate(text, (x, y), xycoords=xycoords,
                       xytext=(0, lift + (0 if significant else 3)),
                       textcoords="offset points", ha="center", va="bottom",
                       annotation_clip=False,
                       fontsize=7 if significant else 5,
                       color="k" if significant else "0.45")


def _reference_test_legend_handles(tests, reference_label, wrap=False):
    """Legend entry naming the marks of _reference_column_tests results, or
    no entry when no test was run; `wrap` breaks the label for a narrow
    panel."""
    if not any(np.isfinite(adjusted).any() for _, adjusted in tests.values()):
        return []
    return [mpl.lines.Line2D(
        [], [], linestyle="none", marker="$*$", color="k", markersize=5,
        label=("Holm p < 0.05 / 0.01 / 0.001" + ("\n" if wrap else " ")
               + f"vs {reference_label} (Mann\u2013Whitney)"))]


def _mark_reference_tests(ax, x_positions, columns, reference, column_names, tops=None):
    """Test every column of a one-panel accuracy figure against the column
    at index `reference` and mark the result over each tested column, at its
    highest value or at its entry of `tops` (_annotate_significance). The
    exact p values are printed. `reference` None (the default cohort has no
    runs) draws nothing. Returns the tests (_reference_column_tests)."""
    if reference is None:
        return {}
    tests = _reference_column_tests({None: columns}, reference)
    _print_reference_tests(tests, column_names, reference)
    for index, (x, values, p_adjusted) in enumerate(zip(x_positions, columns, tests[None][1])):
        if len(values):
            _annotate_significance(ax, x, np.max(values) if tops is None else tops[index],
                                   p_adjusted)
    return tests


# The accuracy dot figures follow the per-run `_seeds` figures: 2.6 in tall
# panels, a few ticks, runs as blue dots and the summary over runs in the
# overlay's black (SCHEME.md family 4).
_ACCURACY_PANEL_HEIGHT_IN = 2.6
# Sideways spread of a column's runs and half-width of its median dash, in
# column units.
_ACCURACY_POINT_SPREAD = 0.1
_ACCURACY_DASH_HALF_WIDTH = 0.24
# The mean with its sample SD, beside the column's dots so that it does not
# hide the median: a grey diamond, apart from the black median overlay.
_ACCURACY_MEAN_OFFSET = 0.27
_ACCURACY_MEAN_STYLE = dict(color="0.5", marker="D", markerfacecolor="white",
                            markeredgewidth=0.8, markersize=3.5, linewidth=0.9)


def _mean_sd(values):
    """Mean and sample SD of one column (SD 0 for a single run)."""
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if values.size > 1 else 0.0


def _accuracy_figsize(n_columns):
    """Size of a one-panel accuracy figure: as wide as its columns need."""
    return (0.9 + 0.38 * n_columns, _ACCURACY_PANEL_HEIGHT_IN)


def _median_iqr(ax, x, values, half_width=_ACCURACY_DASH_HALF_WIDTH):
    """Median dash and interquartile bar of one column, as in the `_seeds`
    figures."""
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    ax.vlines(x, q25, q75, color=_TREND_LINE_COLOR, linewidth=1.0, zorder=4)
    ax.hlines(median, x - half_width, x + half_width, color=_TREND_LINE_COLOR,
              linewidth=1.8, zorder=4)


def _draw_run_columns(ax, positions, columns, *, colors=None, connect=False, mean_sd=False):
    """One column of dots per group: every run a dot in _SCATTER_POINT_STYLE
    (in the column's entry of `colors` when given), spread sideways in run
    order, and the summary over runs in black: with `connect` (a sweep) the
    medians joined across the columns, otherwise each column's median dash
    and interquartile bar. With `mean_sd` each column also carries its mean
    as a diamond with the sample SD as an error bar, just right of the dots
    (_ACCURACY_MEAN_STYLE). Empty columns are skipped. Returns the legend
    handles of the summaries."""
    medians, drawn = [], []
    for index, (position, values) in enumerate(zip(positions, columns)):
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            continue
        spread = (np.linspace(-_ACCURACY_POINT_SPREAD, _ACCURACY_POINT_SPREAD, values.size)
                  if values.size > 1 else np.zeros(1))
        style = dict(_SCATTER_POINT_STYLE)
        if colors is not None:
            style["color"] = colors[index]
        ax.scatter(position + spread, values, **style)
        medians.append((position, float(np.median(values))))
        drawn.append((position, values))
        if not connect:
            _median_iqr(ax, position, values)
    if connect:
        connector = dict(marker="o", markersize=3.5, **_TREND_LINE_STYLE)
        if medians:
            ax.plot(*zip(*medians), **connector)
        handles = [mpl.lines.Line2D([], [], label="median", **connector)]
    else:
        handles = [mpl.lines.Line2D([], [], color=_TREND_LINE_COLOR, linewidth=1.8,
                                    label="median, IQR")]
    if mean_sd:
        # After the dots and the median, so the diamonds stay on top.
        for position, values in drawn:
            mean, spread = _mean_sd(values)
            ax.errorbar(position + _ACCURACY_MEAN_OFFSET, mean, yerr=spread or None,
                        capsize=2, zorder=5, **_ACCURACY_MEAN_STYLE)
        handles.append(mpl.lines.Line2D([], [], label="mean \u00b1 SD", **_ACCURACY_MEAN_STYLE))
    return handles


def _set_accuracy_ylim(ax, values, max_ticks=_STAT_SCATTER_MAX_TICKS):
    """Adaptive accuracy axis: the observed span padded below to a multiple
    of 5 and above by the room the significance marks need, with a few round
    ticks that never pass 100 %."""
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    span = high - low
    top = high + max(0.12 * span, 3.0)
    ax.set_ylim(np.floor(max(0.0, low - max(0.08 * span, 2.0)) / 5.0) * 5.0, top)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(max_ticks, steps=[1, 2, 5, 10]))
    ax.set_yticks([tick for tick in ax.get_yticks()
                   if ax.get_ylim()[0] <= tick <= min(100.0, top)])


def _accuracy_legend(ax, handles, tests, reference_label):
    """Legend of a one-panel accuracy figure, above the axes like every
    `_seeds` legend: `handles` and the entry naming the test marks."""
    _legend(ax, handles=list(handles) + _reference_test_legend_handles(
                tests, reference_label, wrap=True),
            loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.0, frameon=False,
            fontsize=6, handletextpad=0.4, labelspacing=0.3)


def _plot_accuracy_columns(columns, tick_labels, xlabel, *, reference, column_names,
                           reference_label, colors=None, connect=True, rotation=0,
                           ylabel="Test accuracy (%)"):
    """The one-panel accuracy figure every comparison shares: one column of
    runs per group with its median and its mean and SD (_draw_run_columns),
    each column but the one at index `reference` marked with its test
    against it (_mark_reference_tests), the legend above the axes and the
    shared axis style. Returns the figure for the caller to save."""
    columns = [np.asarray(values, dtype=float) for values in columns]
    positions = np.arange(len(columns), dtype=float)
    fig, ax = plt.subplots(1, 1, figsize=_accuracy_figsize(len(columns)))
    summaries = _draw_run_columns(ax, positions, columns, colors=colors, connect=connect,
                                  mean_sd=True)
    # The marks and the axis clear the SD whiskers as well as the networks.
    whiskers = [(mean - spread, mean + spread)
                for mean, spread in (_mean_sd(values) if values.size else (np.nan, 0.0)
                                     for values in columns)]
    tops = [max(values.max(), high) if values.size else np.nan
            for values, (_, high) in zip(columns, whiskers)]
    tests = _mark_reference_tests(ax, positions, columns, reference, column_names, tops=tops)
    _accuracy_legend(ax, summaries, tests, reference_label)
    _set_accuracy_ylim(ax, np.concatenate(columns + [np.ravel(whiskers)]))
    ax.set_xticks(positions)
    # Six columns of labels need the smaller default size to stay apart.
    ax.set_xticklabels(tick_labels, rotation=rotation, ha="right" if rotation else "center",
                       fontsize=_STAT_SCATTER_TICK_FONTSIZE if len(columns) <= 5 else 7)
    ax.set_xlim(-0.6, len(columns) - 0.4)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(axis="y", labelsize=_STAT_SCATTER_TICK_FONTSIZE)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def _l2_tick_label(strength):
    """Tick label of an L2 strength: a power of ten when it is one."""
    exponent = np.log10(strength)
    if np.isclose(exponent, round(exponent)):
        return rf"$10^{{{int(round(exponent))}}}$"
    return f"{strength:g}"


def _task_reference_tests(groups, reference_key, column_names, reference_label):
    """Per-task tests of the task-grid figures: every column of `groups`
    (column key -> task -> accuracy list) against the `reference_key`
    column, Holm-adjusted jointly over all tasks and columns, printed.
    Returns the `column_p` and `legend_handles` arguments of
    _plot_task_accuracy_columns (empty without the reference column)."""
    keys = list(groups)
    if reference_key not in keys:
        return {}
    reference = keys.index(reference_key)
    tests = _reference_column_tests(
        {task: [groups[key].get(task, []) for key in keys] for task in _TASK_DISPLAY}, reference)
    _print_reference_tests(tests, column_names, reference, _TASK_DISPLAY)
    return {"column_p": {task: adjusted for task, (_, adjusted) in tests.items()},
            "legend_handles": _reference_test_legend_handles(tests, reference_label)}


def _figure_top_legend(fig, handles, ncol=1):
    """Frameless legend across the top of a subplots_adjust figure, gated by
    SHOW_LEGEND; returns whether one was drawn (the caller lowers `top`)."""
    if not (SHOW_LEGEND and handles):
        return False
    fig.legend(handles=list(handles), loc="upper center", frameon=False, fontsize=6,
               handletextpad=0.4, columnspacing=1.5, ncol=ncol, bbox_to_anchor=(0.5, 1.0))
    return True


def _l2_accuracy_groups(result_dict, *, per_task=False):
    """Group the Tanh runs' accuracies (%) by L2 strength, weakest first:
    strength -> accuracy list, or with per_task strength -> task -> list.

    A bare L2 tag denotes the default Tanh activation. Exact matching
    deliberately excludes activation experiments such as L21e4relu and
    L21e4sigmoid, and every other tagged cohort, from the
    regularization-strength comparison. Missing or invalid task scores are
    left out rather than replaced (_task_accuracies_percent).
    """

    groups = {}
    for model_name, result in result_dict.items():
        if not re.fullmatch(r"L2\d+(?:\.\d+)?e\d+",
                             _performance_feature_tag(model_name, result) or ""):
            continue
        strength = float(result["l2_info"])
        if not per_task:
            groups.setdefault(strength, []).append(float(result["acc"]) * 100.0)
            continue
        tasks = groups.setdefault(strength, {})
        for task, value in (_task_accuracies_percent(model_name, result) or {}).items():
            tasks.setdefault(task, []).append(value)
    return dict(sorted(groups.items()))


def _load_l2_accuracy_groups(per_task):
    """The L2 groups of the saved performance results, with the default
    strength's key (None when it has no runs) and the printed column names;
    None, with the reason printed, when there is nothing to plot."""

    _ensure_out_dir()
    if not PERF_RESULT_PATH.exists():
        print(f"  Skipped: {PERF_RESULT_PATH} not found. Run multiple_task_performance.py first.")
        return None
    with open(PERF_RESULT_PATH) as f:
        groups = _l2_accuracy_groups(json.load(f), per_task=per_task)
    if not any(groups.values()):
        print("  Skipped: no Tanh performance results with a bare L2 feature tag.")
        return None
    reference = next((strength for strength in groups
                      if np.isclose(strength, _ACCURACY_REFERENCE_L2, rtol=1e-9, atol=0)), None)
    return groups, reference, [f"L2={strength:g}" for strength in groups]


_L2_REFERENCE_LABEL = "L2 = $10^{-4}$"


def plot_l2_vs_accuracy():
    """Figure: Tanh-model test accuracy (%) vs L2 regularization strength.

    One dot per network and the medians joined in black; each strength is
    tested against the default L2 = 1e-4 (_plot_accuracy_columns)."""
    loaded = _load_l2_accuracy_groups(per_task=False)
    if loaded is None:
        return
    groups, reference, names = loaded
    # The strengths are decades apart, so index positions are a log axis.
    strengths = list(groups)
    fig = _plot_accuracy_columns(
        list(groups.values()), [_l2_tick_label(strength) for strength in strengths],
        "L2 regularization strength",
        reference=None if reference is None else strengths.index(reference),
        column_names=names, reference_label=_L2_REFERENCE_LABEL)
    n_runs = sum(len(values) for values in groups.values())
    _save_fig(fig, _multitask_out("l2_vs_accuracy.png"), extra=f" (Tanh n={n_runs})")


def plot_l2_task_accuracy():
    """Per-task accuracy at every L2 strength, in the grid of fifteen task
    panels (_plot_task_accuracy_columns): the companion of
    plot_l2_vs_accuracy, as the width sweeps and the retention comparison
    have theirs. Each strength of a panel is tested against the default
    L2 = 1e-4, Holm-adjusted jointly over all tasks and strengths
    (_task_reference_tests)."""
    loaded = _load_l2_accuracy_groups(per_task=True)
    if loaded is None:
        return
    groups, reference, names = loaded
    _plot_task_accuracy_columns(
        groups, [_l2_tick_label(strength) for strength in groups],
        "L2 regularization strength", "l2_task_accuracy.png",
        **_task_reference_tests(groups, reference, names, _L2_REFERENCE_LABEL))


def _regular_multitask_config(config):
    """The L2 strength, M bounds and M retention of a regular multi-task run's
    saved config, or None when the config is not one.

    A regular run trains the ``everything`` ruleset with one 300-unit hidden
    layer behind a 300-dimensional learned input projection (``dmpn`` with
    ``input_layer_add``), Tanh activation, L2 weight regularization and the
    standard batch-128 setup. Older mb1 configs omit ``m_bounds`` because
    (-1, 1) is the model default. ``m_time_scale`` is returned as saved and is
    None when absent: core/mpn.py then falls back to ``lam_clamp``, so a
    missing value is not the 4000 ms default.
    """
    task_params = config["task_params"]
    train_params = config["train_params"]
    net_params = config["net_params"]
    hidden_dims = net_params["n_neurons"][1:-1]
    if (task_params.get("ruleset") != "everything"
            or len(hidden_dims) != 1 or hidden_dims[0] != 300
            or net_params.get("linear_embed", 300) != 300
            or net_params.get("activation") != "tanh"
            or net_params.get("net_type") != "dmpn"
            or not net_params.get("input_layer_add", False)
            or train_params.get("weight_reg") != "L2"
            or train_params.get("batch_size") != 128
            or train_params.get("n_batches") != 128):
        return None
    ml_params = net_params.get("ml_params", {})
    bounds = tuple(float(value) for value in ml_params.get("m_bounds", (-1.0, 1.0)))
    m_time_scale = ml_params.get("m_time_scale")
    return {
        "l2": float(train_params["reg_lambda"]),
        "bounds": bounds,
        "m_time_scale": None if m_time_scale is None else float(m_time_scale),
    }


def _modulation_bound_accuracy_groups(
        result_dict, config_dir=Path("multiple_tasks")):
    """Collect matched regular-run overall accuracies by L2 and M bound.

    A regular run (_regular_multitask_config) has the unadorned ``L21eX``
    feature (historical mb1) or only the ``mb2`` suffix.
    """

    groups = {
        strength: {
            bound_name: []
            for bound_name, _, _, _ in _MODULATION_BOUND_SPECS
        }
        for strength in MODULATION_BOUND_L2_STRENGTHS
    }
    bounds_to_name = {
        bounds: bound_name
        for bound_name, bounds, _, _ in _MODULATION_BOUND_SPECS
    }

    for model_name, result in result_dict.items():
        feature = _performance_feature_tag(model_name, result) or ""
        match = re.fullmatch(r"L21e([2345])(mb2)?", feature)
        if match is None:
            continue
        config_path = config_dir / f"param_{model_name}_param.json"
        try:
            with config_path.open() as handle:
                config = json.load(handle)
            regular = _regular_multitask_config(config)
            if regular is None:
                continue

            matched_l2 = next(
                (strength for strength in MODULATION_BOUND_L2_STRENGTHS
                 if np.isclose(regular["l2"], strength, rtol=1e-9, atol=0)),
                None,
            )
            if matched_l2 is None:
                continue
            bounds = regular["bounds"]
            bound_name = bounds_to_name.get(bounds)
            expected_bound_name = "mb2" if match.group(2) else "mb1"
            if bound_name is None or bound_name != expected_bound_name:
                raise ValueError(
                    f"feature {feature!r} disagrees with m_bounds={bounds}")

            accuracy = float(result["acc"])
            if not np.isfinite(accuracy) or not 0 <= accuracy <= 1:
                raise ValueError(f"invalid overall accuracy: {accuracy!r}")
            groups[matched_l2][bound_name].append(accuracy * 100.0)
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"  Note: skipped {model_name}: invalid or missing matched "
                  f"mb1/mb2 metadata/result ({error}).")
    return groups


# Sideways offset of the two bounds around their L2 position.
_MODULATION_BOUND_OFFSET = 0.2


def plot_modulation_bound_accuracy():
    """Matched mb1/mb2 overall accuracy at every L2 strength, in one panel.

    At each strength the default bound mb1 (filled dots) and mb2 (hollow)
    sit side by side with their median dashes and interquartile bars in black.
    A bracket over each pair carries the mark of the two-sided Mann-Whitney U
    test of mb2 against mb1 at that strength, Holm-adjusted over the
    strengths; the exact p values are printed."""

    _ensure_out_dir()
    if not PERF_RESULT_PATH.exists():
        print(f"  Skipped: {PERF_RESULT_PATH} not found. Run "
              "multiple_task_performance.py first.")
        return
    with PERF_RESULT_PATH.open() as handle:
        result_dict = json.load(handle)
    groups = _modulation_bound_accuracy_groups(result_dict)
    if not any(
            values
            for l2_groups in groups.values()
            for values in l2_groups.values()):
        print("  Skipped: no metadata-matched regular mb1/mb2 accuracies.")
        return

    bound_names = [bound_name for bound_name, _, _, _ in _MODULATION_BOUND_SPECS]
    reference = next(index for index, (_, bounds, _, _) in enumerate(_MODULATION_BOUND_SPECS)
                     if bounds == _ACCURACY_REFERENCE_BOUNDS)
    tests = _reference_column_tests(
        {strength: [groups[strength][bound_name] for bound_name in bound_names]
         for strength in MODULATION_BOUND_L2_STRENGTHS}, reference)
    _print_reference_tests(tests, bound_names, reference,
                           {strength: f"L2={strength:g}"
                            for strength in MODULATION_BOUND_L2_STRENGTHS})

    fig, ax = plt.subplots(1, 1, figsize=_accuracy_figsize(len(MODULATION_BOUND_L2_STRENGTHS) + 1))
    offsets = (np.arange(len(bound_names)) - (len(bound_names) - 1) / 2) * 2 * _MODULATION_BOUND_OFFSET
    all_values, missing_features, count_summary, brackets = [], [], [], []
    for position, strength in enumerate(MODULATION_BOUND_L2_STRENGTHS):
        exponent = int(round(-np.log10(strength)))
        tops = []
        for index, (offset, bound_name) in enumerate(zip(offsets, bound_names)):
            values = np.asarray(groups[strength][bound_name], dtype=float)
            feature = f"L21e{exponent}{'mb2' if bound_name == 'mb2' else ''}"
            count_summary.append(f"{feature} n={values.size}")
            if values.size == 0:
                missing_features.append(feature)
                continue
            all_values.extend(values.tolist())
            tops.append(values.max())
            spread = (np.linspace(-0.07, 0.07, values.size) if values.size > 1 else np.zeros(1))
            style = dict(_SCATTER_POINT_STYLE)
            if index != reference:
                style.update(color="white", edgecolors=_SCATTER_POINT_COLOR, linewidths=0.8)
            ax.scatter(position + offset + spread, values, **style)
            _median_iqr(ax, position + offset, values, half_width=0.14)
        p_adjusted = tests[strength][1][1 - reference]
        if np.isfinite(p_adjusted):
            brackets.append((position, max(tops), p_adjusted))
    _set_accuracy_ylim(ax, all_values)
    # The bracket joins the two bounds over their higher network.
    span = np.ptp(ax.get_ylim())
    for position, top, p_adjusted in brackets:
        y, tip = top + 0.03 * span, 0.015 * span
        ax.plot([position + offsets[0], position + offsets[0],
                 position + offsets[-1], position + offsets[-1]],
                [y, y + tip, y + tip, y], color="0.3", linewidth=0.5, clip_on=False)
        _annotate_significance(ax, position, y + tip, p_adjusted, lift=-2.5)
    ax.set_ylim(top=max(ax.get_ylim()[1], max(all_values) + 0.14 * span))

    positions = np.arange(len(MODULATION_BOUND_L2_STRENGTHS))
    ax.set_xticks(positions)
    ax.set_xticklabels([_l2_tick_label(strength) for strength in MODULATION_BOUND_L2_STRENGTHS],
                       fontsize=_STAT_SCATTER_TICK_FONTSIZE)
    ax.set_xlim(-0.6, len(positions) - 0.4)
    ax.set_xlabel("L2 regularization strength", fontsize=8)
    ax.set_ylabel("Test accuracy (%)", fontsize=8)
    ax.tick_params(axis="y", labelsize=_STAT_SCATTER_TICK_FONTSIZE)
    ax.spines[["top", "right"]].set_visible(False)
    marker = dict(marker="o", linestyle="none", markersize=4.5, markeredgewidth=0.8,
                  markeredgecolor=_SCATTER_POINT_COLOR)
    handles = [
        mpl.lines.Line2D([], [], label=label, **marker,
                         markerfacecolor=_SCATTER_POINT_COLOR if index == reference else "white")
        for index, (_, _, label, _) in enumerate(_MODULATION_BOUND_SPECS)
    ] + [mpl.lines.Line2D([], [], color=_TREND_LINE_COLOR, linewidth=1.8, label="median, IQR")]
    _accuracy_legend(ax, handles, tests, "mb1 at the same L2")
    fig.tight_layout()

    if missing_features:
        mb2_missing = [feature for feature in missing_features
                       if feature.endswith("mb2")]
        print("  Note: missing matched performance data for "
              + ", ".join(missing_features) + ".")
        if mb2_missing:
            feature_args = " ".join(
                f"--feature {feature}" for feature in mb2_missing)
            print("  Evaluate available mb2 checkpoints with: python "
                  "multiple_task/multiple_task_performance.py --merge "
                  f"{feature_args}")

    _save_fig(
        fig, _multitask_out("modulation_bound_accuracy.png"),
        extra=" (" + ", ".join(count_summary) + ")")


# ─── Figure: L2=1e-4 activation comparison ──────────────────────────────────

def plot_l2e4_activation_accuracy():
    """Figure: Test accuracy at L2=1e-4 for every trained activation function.

    Compares linear, ReLU, softplus, sigmoid, and the default Tanh, one dot
    per network with the median and interquartile range in black.  The full
    feature tag is read from each result's ``feature`` field when available and
    otherwise inferred from its model identifier.  The unadorned ``L21e4`` tag
    denotes the default Tanh activation, against which every other
    activation is tested (_plot_accuracy_columns).
    """
    _ensure_out_dir()
    if not PERF_RESULT_PATH.exists():
        print(f"  Skipped: {PERF_RESULT_PATH} not found. Run multiple_task_performance.py first.")
        return

    with open(PERF_RESULT_PATH) as f:
        result_dict = json.load(f)

    # Categorical distinction → c_vals (SCHEME.md); Tanh keeps the same blue
    # as the tanh points in plot_l2_vs_accuracy (c_vals[1]).
    group_specs = [
        ("L21e4linear", "Linear", c_vals[2]),
        ("L21e4relu", "ReLU", c_vals[6]),
        ("L21e4softplus", "Softplus", c_vals[3]),
        ("L21e4sigmoid", "Sigmoid", c_vals[9]),
        ("L21e4", "Tanh", c_vals[1]),
    ]
    accuracies = {feature: [] for feature, _, _ in group_specs}

    for model_name, result in result_dict.items():
        feature = _performance_feature_tag(model_name, result)
        if feature in accuracies:
            accuracies[feature].append(float(result["acc"]) * 100.0)

    # Drop activations with no evaluated checkpoints instead of skipping the
    # whole figure, so a partially populated database still plots.
    missing = [feature for feature, _, _ in group_specs if not accuracies[feature]]
    if missing:
        print(f"  Note: no performance results for {', '.join(missing)}; omitted.")
        group_specs = [spec for spec in group_specs if spec[0] not in missing]
    if not group_specs:
        print("  Skipped: no L2=1e-4 activation results found.")
        return

    labels = [label for _, label, _ in group_specs]
    features = [feature for feature, _, _ in group_specs]
    # Categories, not a sweep: a median dash per activation, no connector;
    # the color stays per activation function.
    fig = _plot_accuracy_columns(
        [accuracies[feature] for feature in features], labels, "Activation function",
        reference=features.index("L21e4") if "L21e4" in features else None,
        column_names=labels, reference_label="Tanh",
        colors=[color for _, _, color in group_specs], connect=False, rotation=45)
    counts = ", ".join(
        f"{label} n={len(accuracies[feature])}"
        for feature, label, _ in group_specs
    )
    _save_fig(fig, _multitask_out("l2e4_activation_accuracy.png"), extra=f" ({counts})")


# ─── Figures: L2=1e-4 activation-function diagnosis ─────────────────────────

# Same order and colors as plot_l2e4_activation_accuracy, so the diagnosis
# panels read as companions of the accuracy panel. ReLU and Linear are the
# controls: ReLU is positive-only and mostly zero-derivative yet trains best,
# so the panels below isolate the embedding offset and its effect on M rather
# than sign or saturation.
_ACTIVATION_DIAGNOSIS_SPECS = (
    ("linear", "Linear", c_vals[2]),
    ("relu", "ReLU", c_vals[6]),
    ("softplus", "Softplus", c_vals[3]),
    ("sigmoid", "Sigmoid", c_vals[9]),
    ("tanh", "Tanh", c_vals[1]),
)


def _load_activation_diagnosis_records():
    """Load per-checkpoint records produced by activation_function_diagnosis."""

    if not ACTIVATION_DIAGNOSIS_PATH.exists():
        print(
            f"  Skipped: {ACTIVATION_DIAGNOSIS_PATH} not found. Run: python "
            "multiple_task/activation_function_diagnosis.py"
        )
        return None
    with ACTIVATION_DIAGNOSIS_PATH.open() as stream:
        data = json.load(stream)
    records = data.get("records", [])
    if not records:
        print(f"  Skipped: no model records in {ACTIVATION_DIAGNOSIS_PATH}.")
        return None
    return records


def _diagnosis_record_value(record, path):
    """Read a dot-separated scalar metric from one diagnosis record."""
    value = record
    for key in path.split("."):
        value = value[key]
    return float(value)


def _plot_activation_diagnosis_metric(metric_path, ylabel, filename,
                                      percentage=True):
    """Draw a seed-level activation comparison for one diagnosis metric, in
    the columns of plot_l2e4_activation_accuracy (_draw_run_columns).

    ``percentage=True`` scales a fractional metric to percent and keeps the
    axis inside [0, 100]; otherwise the raw value is plotted from zero.
    """
    _ensure_out_dir()
    records = _load_activation_diagnosis_records()
    if records is None:
        return

    scale = 100.0 if percentage else 1.0
    # Same size and columns as plot_l2e4_activation_accuracy.
    fig, ax = plt.subplots(
        1, 1, figsize=_accuracy_figsize(len(_ACTIVATION_DIAGNOSIS_SPECS)))
    plotted = []
    for x, (activation, label, color) in enumerate(
            _ACTIVATION_DIAGNOSIS_SPECS):
        values = np.asarray([
            scale * _diagnosis_record_value(record, metric_path)
            for record in records
            if record.get("activation") == activation
        ], dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        plotted.append((x, label, values))
        summaries = _draw_run_columns(ax, [x], [values], colors=[color])

    if not plotted:
        plt.close(fig)
        print(f"  Skipped: metric {metric_path!r} has no finite values.")
        return
    ax.set_xticks([entry[0] for entry in plotted])
    ax.set_xticklabels([entry[1] for entry in plotted], rotation=45, ha="right",
                       fontsize=_STAT_SCATTER_TICK_FONTSIZE)
    ax.set_xlim(-0.6, len(_ACTIVATION_DIAGNOSIS_SPECS) - 0.4)
    ax.set_xlabel("Activation function", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(axis="y", labelsize=_STAT_SCATTER_TICK_FONTSIZE)
    _accuracy_legend(ax, summaries, {}, "")
    all_values = np.concatenate([entry[2] for entry in plotted])
    if percentage:
        value_span = max(float(np.ptp(all_values)), 1.0)
        padding = max(2.5, 0.03 * value_span)
        # Keep zero inside the panel with a small negative margin, so the
        # near-zero Tanh points and their median dash are not clipped
        # against the bottom spine.
        lower = min(-2.5, float(all_values.min()) - padding)
        upper = min(100.0, float(all_values.max()) + padding)
        ax.set_ylim(lower, upper)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(25))
    else:
        padding = max(0.05 * float(all_values.max()), 0.5)
        ax.set_ylim(0.0, float(all_values.max()) + padding)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(5, integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    counts = ", ".join(
        f"{label} n={values.size}" for _, label, values in plotted)
    _save_fig(fig, _multitask_out(filename), extra=f" ({counts})")


def plot_l2e4_activation_embedding_offset():
    """Figure B: constant background (offset) energy in the plastic layer's
    presynaptic embedding. Softplus and sigmoid output ln 2 and 0.5 at zero
    input, so their embedding is mostly a constant vector; ReLU, linear and
    tanh output zero at zero input and sit near 0 %."""
    _plot_activation_diagnosis_metric(
        "embedding.offset_energy_fraction",
        "Input embedding\noffset energy (%)",
        "l2e4_activation_embedding_offset.png",
    )


def plot_l2e4_activation_modulation_dimension():
    """Figure C: trial-specific capacity of the final modulation M.

    Participation ratio of the end-of-trial M across trials. A constant
    presynaptic background makes the Hebbian outer product grow in one shared
    direction on every trial, so softplus / sigmoid collapse to a few
    dimensions while ReLU, linear and tanh keep an order of magnitude more.
    This replaces an earlier hidden-saturation panel: ReLU is as
    zero-derivative as sigmoid yet trains best, so saturation is not the
    explanatory variable.
    """
    _plot_activation_diagnosis_metric(
        "final_modulation.trial_effective_dimension",
        "Trial-specific dimension\nof final modulation",
        "l2e4_activation_modulation_dimension.png",
        percentage=False,
    )


def plot_l2e4_activation_modulation_common_accuracy():
    """Figure D: accuracy versus common-across-trial modulation energy.

    One dot per network in its activation's color, drawn like the other
    association scatters (_SCATTER_POINT_STYLE dots without outline, the
    axes of _style_stat_scatter_axes, the legend above the panel). It
    reports no statistic: the activations form two separate groups."""
    _ensure_out_dir()
    records = _load_activation_diagnosis_records()
    if records is None:
        return

    fig, ax = plt.subplots(1, 1, figsize=_LESION_SCATTER_FIGSIZE)
    all_x, all_y = [], []
    counts, handles = [], []
    for activation, label, color in _ACTIVATION_DIAGNOSIS_SPECS:
        selected = [
            record for record in records
            if record.get("activation") == activation
        ]
        x = np.asarray([
            100.0 * _diagnosis_record_value(
                record,
                "final_modulation.common_across_trials_energy_fraction",
            )
            for record in selected
        ], dtype=float)
        y = np.asarray([
            100.0 * _diagnosis_record_value(record, "database_accuracy")
            for record in selected
        ], dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        x, y = x[finite], y[finite]
        if x.size == 0:
            continue
        ax.scatter(x, y, **{**_SCATTER_POINT_STYLE, "color": color})
        handles.append(mpl.lines.Line2D(
            [], [], marker="o", linestyle="none", markersize=4, markerfacecolor=color,
            markeredgecolor="none", alpha=_SCATTER_POINT_STYLE["alpha"],
            label=f"{label} ({x.size})"))
        all_x.extend(x.tolist())
        all_y.extend(y.tolist())
        counts.append(f"{label} n={x.size}")

    all_x = np.asarray(all_x, dtype=float)
    all_y = np.asarray(all_y, dtype=float)
    if all_x.size == 0:
        plt.close(fig)
        print("  Skipped: no finite modulation/accuracy pairs.")
        return

    ax.set_xlim(0.0, 105.0)
    y_pad = max(2.0, 0.08 * (all_y.max() - all_y.min()))
    ax.set_ylim(max(0.0, all_y.min() - y_pad),
                min(100.0, all_y.max() + y_pad))
    _style_stat_scatter_axes(ax, "Common-across-trial\nmodulation energy (%)",
                             "Mean accuracy\nacross tasks (%)")
    # A percent axis in quarters, like the embedding-offset companion.
    ax.xaxis.set_major_locator(mticker.MultipleLocator(25))
    # Two legend columns: a wider legend would make tight_layout shrink the
    # square axes (_seeds_legend).
    _legend(ax, handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0),
            borderaxespad=0.0, ncol=2, columnspacing=0.8, handletextpad=0.1, fontsize=6,
            frameon=False, title=f"{all_x.size} networks", title_fontsize=6)
    fig.tight_layout()
    _save_fig(
        fig,
        _multitask_out("l2e4_activation_modulation_common_accuracy.png"),
        extra=" (" + ", ".join(counts) + ")",
    )


# ─── Figure: L2=1e-4 projection-dimension comparison ─────────────────────────

def _task_accuracies_percent(model_name, result):
    """The valid per-task accuracies (%) of one performance entry, or None
    when the entry predates per-task scoring. Missing or invalid task scores
    are reported and left out rather than replaced by zero."""
    task_scores = result.get("acc_per_task")
    if not isinstance(task_scores, dict):
        print(f"  Note: {model_name} has no acc_per_task; rerun multiple_task_performance.py.")
        return None
    valid = {}
    for task, score in task_scores.items():
        if score is None:
            continue
        try:
            value = float(score)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("task accuracy must be finite and in [0, 1]")
        except (ValueError, TypeError) as error:
            print(f"  Note: skipped {model_name}/{task}: {error}.")
            continue
        valid[task] = value * 100.0
    return valid


def _projection_accuracy_groups(result_dict, config_dir=Path("multiple_tasks"), *, vary_hidden=False,
                                per_task=False):
    """Group saved widths at Tanh/L2=1e-4/4000 ms retention, fixing the other width to 300.

    By default vary projection at hidden300; vary_hidden selects hidden widths
    at projection300. Only single-hidden-layer configurations trained at the
    regular M retention (MULTITASK_M_TIME_SCALE_MS) with the default M bounds
    are included, so a lambda cohort such as L21e4lam0.9 or the wider-bound
    L21e4mb2 never joins the 300-wide group: that group is the default
    cohort the other widths are tested against.
    Model identifiers locate configuration files only; feature tags and cached
    filename-derived dimensions are not used to select or group runs.
    per_task returns dimension -> task name -> accuracy list; missing or invalid
    task scores are omitted rather than replaced by overall accuracy or zero.
    """

    accuracies = {}
    for model_name, result in result_dict.items():
        config_path = config_dir / f"param_{model_name}_param.json"
        try:
            with config_path.open() as handle:
                config = json.load(handle)
            net_params = config["net_params"]
            train_params = config["train_params"]
            hidden_dims = net_params["n_neurons"][1:-1]
            if (len(hidden_dims) != 1
                    or net_params["activation"] != "tanh"
                    or train_params["weight_reg"] != "L2"
                    or not np.isclose(float(train_params["reg_lambda"]), 1e-4,
                                      rtol=1e-9, atol=0)):
                continue
            m_time_scale = float(net_params["ml_params"]["m_time_scale"])
            if not np.isclose(m_time_scale, MULTITASK_M_TIME_SCALE_MS, rtol=1e-9, atol=0):
                continue
            # Older default-bound configs omit m_bounds (the model default).
            bounds = tuple(float(value) for value in net_params["ml_params"].get(
                "m_bounds", _ACCURACY_REFERENCE_BOUNDS))
            if bounds != _ACCURACY_REFERENCE_BOUNDS:
                continue
            if not net_params["input_layer_add"]:
                continue
            dimension = net_params["linear_embed"]
            if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
                raise ValueError("linear_embed must be a positive integer")
            hidden_dim = hidden_dims[0]
            if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0:
                raise ValueError("hidden dimension must be a positive integer")
            if vary_hidden:
                if dimension != 300:
                    continue
                dimension = hidden_dim
            elif hidden_dim != 300:
                continue
            accuracy = float(result["acc"])
            if not np.isfinite(accuracy) or not 0 <= accuracy <= 1:
                raise ValueError("accuracy must be finite and in [0, 1]")
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"  Note: skipped {model_name}: invalid or missing metadata/result ({error}).")
            continue
        if per_task:
            task_groups = accuracies.setdefault(dimension, {})
            task_scores = _task_accuracies_percent(model_name, result)
            if task_scores is None:
                continue
            for task, value in task_scores.items():
                task_groups.setdefault(task, []).append(value)
        else:
            accuracies.setdefault(dimension, []).append(accuracy * 100.0)
    return dict(sorted(accuracies.items()))


def plot_projection_dim_accuracy():
    """Plot accuracy vs metadata projection width at hidden300/Tanh/L2=1e-4.

    Read each evaluated run's configuration JSON and include all matching widths,
    regardless of feature naming. Use evenly spaced positions labeled by width.
    """
    _plot_dimension_accuracy(vary_hidden=False)


def plot_hidden_dim_accuracy():
    """Plot accuracy vs saved hidden width at projection300/Tanh/L2=1e-4."""
    _plot_dimension_accuracy(vary_hidden=True)


def plot_projection_dim_task_accuracy():
    """Plot the grid of task panels vs projection width at hidden300/Tanh/L2=1e-4."""
    _plot_dimension_task_accuracy(vary_hidden=False)


def plot_hidden_dim_task_accuracy():
    """Plot the grid of task panels vs hidden width at projection300/Tanh/L2=1e-4."""
    _plot_dimension_task_accuracy(vary_hidden=True)


# The per-task accuracy figures: fifteen small panels, three per row.
_TASK_ACCURACY_GRID = (5, 3)
_TASK_ACCURACY_FIGSIZE = (6.8, 5.7)


def _plot_task_accuracy_columns(groups, column_labels, xlabel, out_name, *,
                                column_p=None, legend_handles=()):
    """Fifteen task panels in a grid, one column per group: every run a dot,
    the across-run medians joined in black and, beside the dots, the mean as a
    diamond with the sample SD as an error bar (as in _draw_run_columns),
    titled with the paper task names in their order (row by row). `groups`
    maps each column's key, in column order, to task -> accuracy list (%);
    `column_labels` are the columns' tick labels. Each panel has an adaptive y range; a task without
    any score keeps an empty panel rather than disappearing. `column_p` maps
    a task to one adjusted p value per column (NaN for a column without a
    test), drawn over the panel as significance marks
    (_annotate_significance) that `legend_handles` name in a legend across
    the top. Shared by the width sweeps and the retention comparison."""
    has_statistics = any(np.isfinite(p_values).any() for p_values in (column_p or {}).values())
    width, height = _TASK_ACCURACY_FIGSIZE
    fig, axes = plt.subplots(*_TASK_ACCURACY_GRID, figsize=(width, height), sharex=True)
    positions = np.arange(len(groups))
    connector = dict(_TREND_LINE_STYLE, linewidth=1.0, marker="o", markersize=2.5)
    # The mean and SD of the one-panel figures, scaled to the small panels.
    mean_style = dict(_ACCURACY_MEAN_STYLE, markersize=2.5, markeredgewidth=0.6, linewidth=0.7)
    for ax, (task, display_name) in zip(axes.ravel(), _TASK_DISPLAY.items()):
        entries = [tasks.get(task, []) for tasks in groups.values()]
        medians = [float(np.median(values)) if values else np.nan for values in entries]
        for position, values in zip(positions, entries):
            if values:
                ax.scatter(np.full(len(values), position), values,
                           **{**_SCATTER_POINT_STYLE, "s": 9})
        ax.plot(positions, medians, **connector)
        whiskers = []
        for position, values in zip(positions, entries):
            if values:
                mean, spread = _mean_sd(values)
                whiskers.extend([mean - spread, mean + spread])
                ax.errorbar(position + _ACCURACY_MEAN_OFFSET, mean, yerr=spread or None,
                            capsize=1.2, zorder=5, **mean_style)
        # The marks sit in a row just above the panel, under its raised title.
        ax.set_title(display_name, loc="left", fontsize=7, pad=11 if has_statistics else 2)
        if has_statistics:
            for position, p_value in zip(positions, column_p.get(task, ())):
                _annotate_significance(ax, position, 1.0, p_value,
                                       xycoords=("data", "axes fraction"))
        all_values = [value for values in entries for value in values]
        if all_values:
            # The axis holds the SD whiskers as well as the networks.
            lo, hi = min(all_values + whiskers), max(all_values + whiskers)
            pad = max((hi - lo) * 0.08, 2.0)
            ax.set_ylim(np.floor(max(0.0, lo - pad) / 5.0) * 5.0,
                        np.ceil((hi + pad) / 5.0) * 5.0)
            locator = mpl.ticker.MaxNLocator(nbins=3, steps=[1, 2, 5, 10])
            ticks = locator.tick_values(*ax.get_ylim())
            ax.set_yticks([tick for tick in ticks if 0 <= tick <= 100
                          and ax.get_ylim()[0] <= tick <= ax.get_ylim()[1]])
        else:
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 100])
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                    ha="center", va="center", fontsize=7, color="0.5")
        ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.tick_params(axis="both", labelsize=6, length=2)
        ax.spines[["top", "right"]].set_visible(False)
        print(f"  {display_name}: " + ", ".join(f"{key} n={len(values)}"
                                       for key, values in zip(groups, entries)))
    for ax in axes[-1]:
        ax.set_xticks(positions)
        ax.set_xticklabels(column_labels)
    fig.supxlabel(xlabel, y=0.012, fontsize=8)
    fig.supylabel("Task test accuracy (%)", x=0.012, fontsize=8)
    handles = [mpl.lines.Line2D([], [], label="median", **connector),
               mpl.lines.Line2D([], [], label="mean \u00b1 SD", **mean_style)] + list(legend_handles)
    show_legend = _figure_top_legend(fig, handles, ncol=len(handles))
    fig.subplots_adjust(left=0.5 / width, right=1 - 0.08 / width,
                        top=1 - (0.5 if show_legend else 0.28) / height, bottom=0.4 / height,
                        hspace=0.8 if has_statistics else 0.55, wspace=0.3)
    _save_fig(fig, _multitask_out(out_name))


def _plot_dimension_task_accuracy(*, vary_hidden):
    """Show 15 compact task panels with seed dots, connected seed medians
    and the means with their SD across the saved widths, at index positions
    labeled by the actual dimensions (see _plot_task_accuracy_columns), each
    width marked with its test against the default 300
    (_task_reference_tests)."""

    _ensure_out_dir()
    if not PERF_RESULT_PATH.exists():
        print(f"  Skipped: {PERF_RESULT_PATH} not found. Run multiple_task_performance.py first.")
        return
    with PERF_RESULT_PATH.open() as handle:
        result_dict = json.load(handle)
    groups = _projection_accuracy_groups(result_dict, vary_hidden=vary_hidden, per_task=True)
    if not any(groups.values()):
        print("  Skipped: no metadata-matched per-task accuracies; rerun multiple_task_performance.py.")
        return
    dimension_name = "hidden" if vary_hidden else "projection"
    names = [str(dimension) for dimension in groups]
    _plot_task_accuracy_columns(
        groups, names,
        "Hidden dimension" if vary_hidden else "Projection dimension",
        f"{dimension_name}_dim_task_accuracy.png",
        **_task_reference_tests(groups, _ACCURACY_REFERENCE_WIDTH, names,
                                f"{dimension_name} dimension {_ACCURACY_REFERENCE_WIDTH}"))


def _plot_dimension_accuracy(*, vary_hidden):
    """Render either width sweep at index positions labeled by actual
    dimensions, each width marked with its test against the default 300
    (_plot_accuracy_columns)."""
    _ensure_out_dir()
    if not PERF_RESULT_PATH.exists():
        print(f"  Skipped: {PERF_RESULT_PATH} not found. Run multiple_task_performance.py first.")
        return

    with open(PERF_RESULT_PATH) as f:
        result_dict = json.load(f)

    accuracies = _projection_accuracy_groups(result_dict, vary_hidden=vary_hidden)
    dimension_name = "hidden" if vary_hidden else "projection"
    fixed_name = "projection300" if vary_hidden else "hidden300"
    if not accuracies:
        print(f"  Skipped: no metadata-matched {fixed_name}/Tanh/L2=1e-4 {dimension_name} results.")
        return

    dimensions = list(accuracies)
    names = [str(dimension) for dimension in dimensions]
    fig = _plot_accuracy_columns(
        list(accuracies.values()), names,
        "Hidden dimension" if vary_hidden else "Projection dimension",
        reference=(dimensions.index(_ACCURACY_REFERENCE_WIDTH)
                   if _ACCURACY_REFERENCE_WIDTH in dimensions else None),
        column_names=names,
        reference_label=f"{dimension_name} dimension {_ACCURACY_REFERENCE_WIDTH}")
    count_prefix = "hidden" if vary_hidden else "proj"
    counts = ", ".join(
        f"{count_prefix}{dimension} n={len(entries)}" for dimension, entries in accuracies.items()
    )
    _save_fig(fig, _multitask_out(f"{dimension_name}_dim_accuracy.png"), extra=f" ({counts})")


# ─── Figure: M retention comparison (lambda 0.9999 to 0.9) ──────────────────

# The M retentions of the regular L2 = 1e-4 cohort, slowest decay first:
# feature tag, m_time_scale (ms) and tick label (lambda; the time scales are
# in SCHEME.md). The 4000 ms cohort is the historical one and carries no
# tag; multiple_task.py tags every other retention after the bound tag
# (400 ms -> lam0.9, SCHEME.md). lambda = 1 - 40 ms / m_time_scale. A
# cohort without evaluated runs keeps its empty column.
_RETENTION_SPECS = (
    ("L21e4lam0.9999", 400000, "0.9999"),
    ("L21e4lam0.999", 40000, "0.999"),
    ("L21e4", MULTITASK_M_TIME_SCALE_MS, "0.99"),
    ("L21e4lam0.98", 2000, "0.98"),
    ("L21e4lam0.95", 800, "0.95"),
    ("L21e4lam0.9", 400, "0.9"),
)
_RETENTION_XLABEL = "Modulation retention $\\lambda$"
# The cohort every other retention is tested against: the default
# lambda = 0.99 one, with the most runs (_mark_reference_tests).
_RETENTION_REFERENCE_TAG = "L21e4"
RETENTION_L2_STRENGTH = _ACCURACY_REFERENCE_L2


def _retention_accuracy_groups(result_dict, config_dir=Path("multiple_tasks"), *,
                               per_task=False):
    """Collect the regular L2 = 1e-4 runs' accuracies (%) by M retention.

    Returns feature tag -> accuracy list in _RETENTION_SPECS order (all keys
    always present) or, with per_task, tag -> task -> accuracy list. A run
    counts when its feature tag is listed there and its saved config is a
    regular run (_regular_multitask_config) at RETENTION_L2_STRENGTH with the
    default M bounds. A config whose m_time_scale disagrees with its tag is
    reported and skipped rather than trusted either way.
    """

    expected_time_scale = {tag: time_scale for tag, time_scale, _ in _RETENTION_SPECS}
    groups = {tag: ({} if per_task else []) for tag in expected_time_scale}
    for model_name, result in result_dict.items():
        tag = _performance_feature_tag(model_name, result)
        if tag not in expected_time_scale:
            continue
        config_path = config_dir / f"param_{model_name}_param.json"
        try:
            with config_path.open() as handle:
                regular = _regular_multitask_config(json.load(handle))
            if (regular is None
                    or not np.isclose(regular["l2"], RETENTION_L2_STRENGTH, rtol=1e-9, atol=0)
                    or regular["bounds"] != (-1.0, 1.0)):
                continue
            if (regular["m_time_scale"] is None
                    or not np.isclose(regular["m_time_scale"], expected_time_scale[tag],
                                      rtol=1e-9, atol=0)):
                raise ValueError(
                    f"feature {tag!r} disagrees with m_time_scale={regular['m_time_scale']}")
            accuracy = float(result["acc"])
            if not np.isfinite(accuracy) or not 0 <= accuracy <= 1:
                raise ValueError(f"invalid overall accuracy: {accuracy!r}")
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"  Note: skipped {model_name}: invalid or missing retention "
                  f"metadata/result ({error}).")
            continue
        if per_task:
            task_scores = _task_accuracies_percent(model_name, result)
            if task_scores is None:
                continue
            for task, value in task_scores.items():
                groups[tag].setdefault(task, []).append(value)
        else:
            groups[tag].append(accuracy * 100.0)
    return groups


def _retention_reference():
    """(column index, printed column names, legend label) of the reference
    retention; the names are the lambda values (40 ms steps)."""
    names = [f"{1 - 40 / time_scale:g}" for _, time_scale, _ in _RETENTION_SPECS]
    index = next(index for index, (tag, _, _) in enumerate(_RETENTION_SPECS)
                 if tag == _RETENTION_REFERENCE_TAG)
    return index, names, f"$\\lambda = {names[index]}$"


def _load_retention_groups(per_task):
    """The retention groups of the saved performance results, or None (with
    the reason printed) when there is nothing to plot."""

    _ensure_out_dir()
    if not PERF_RESULT_PATH.exists():
        print(f"  Skipped: {PERF_RESULT_PATH} not found. Run multiple_task_performance.py first.")
        return None
    with PERF_RESULT_PATH.open() as handle:
        result_dict = json.load(handle)
    groups = _retention_accuracy_groups(result_dict, per_task=per_task)
    if not any(groups.values()):
        print("  Skipped: no metadata-matched regular L2 = 1e-4 accuracies at "
              "any retention; rerun multiple_task_performance.py.")
        return None
    missing = [tag for tag, values in groups.items() if not values]
    if missing:
        print("  Note: evaluate the missing cohort with: python "
              "multiple_task/multiple_task_performance.py --merge "
              + " ".join(f"--feature {tag}" for tag in missing))
    return groups


def plot_retention_accuracy():
    """Overall accuracy at every retention of _RETENTION_SPECS (L2 = 1e-4).

    One dot per network and the medians joined in black. Over each retention,
    the mark of its two-sided Mann-Whitney U test against lambda = 0.99,
    Holm-adjusted across the tests with sufficient data: one to three
    asterisks for p < 0.05, 0.01, 0.001, "n.s." otherwise, nothing for a
    cohort with fewer than two runs. The exact p values are printed.
    """
    groups = _load_retention_groups(per_task=False)
    if groups is None:
        return
    reference, names, reference_label = _retention_reference()
    fig = _plot_accuracy_columns(
        [groups[tag] for tag, _, _ in _RETENTION_SPECS],
        [label for _, _, label in _RETENTION_SPECS], _RETENTION_XLABEL,
        reference=reference, column_names=names, reference_label=reference_label)
    counts = ", ".join(f"{tag} n={len(groups[tag])}" for tag, _, _ in _RETENTION_SPECS)
    _save_fig(fig, _multitask_out("retention_accuracy.png"), extra=f" ({counts})")


def plot_retention_task_accuracy():
    """Per-task accuracy at every retention of _RETENTION_SPECS, in fifteen
    panels.

    Over each retention of a panel, the mark of its two-sided Mann-Whitney U
    test against lambda = 0.99 (asterisks or "n.s." as in
    plot_retention_accuracy), Holm-adjusted jointly across all tasks and
    pairs with sufficient data. The exact p values are printed.
    """
    groups = _load_retention_groups(per_task=True)
    if groups is None:
        return
    _, names, reference_label = _retention_reference()
    _plot_task_accuracy_columns(
        groups, [label for _, _, label in _RETENTION_SPECS],
        _RETENTION_XLABEL, "retention_task_accuracy.png",
        **_task_reference_tests(groups, _RETENTION_REFERENCE_TAG, names, reference_label))


# ─── Figure: State space PCA ─────────────────────────────────────────────────

STATE_SPACE_DIR = Path("state_space")
RVAL_RESULT_PATH = STATE_SPACE_DIR / "initial_condition_distance_vs_angle_results.pkl"
STATE_SPACE_EXAMPLE_L2 = 1e-4
STATE_SPACE_NOISE_LEVEL = 0.01
STATE_SPACE_L2_STRENGTHS = (1e-5, 1e-4, 1e-3, 1e-2)


def _eff_mod_task_centroid_metrics(data):
    """Score full-dimensional task centers using the six paper color groups."""
    record = data["pca_results"]["eff_mod"]
    all_rules = list(data["all_rules"])
    if record.get("centroid_space") != "original_features":
        raise ValueError("Missing original-feature task centers; rerun state_space_shift.py.")
    counts = np.asarray(record["task_trial_counts"])
    if (len(set(all_rules)) != len(all_rules)
            or counts.shape != (len(all_rules),)
            or not np.all(np.isfinite(counts)) or np.any(counts <= 0)):
        raise ValueError("Every distinct task must have context samples.")
    categories = [_RULE_MOTIF[rule][1] for rule in all_rules]
    return task_centroid_separation(record["task_centroids"], categories)


def _state_space_centroid_ranking(result_dict, pca_loader=None, strength=STATE_SPACE_EXAMPLE_L2):
    """Rank all valid seeds of the L2 `strength` cohort, best task-center
    separation first with ties broken by run name, and summarize their
    high-dimensional separation."""
    if pca_loader is None:
        pca_loader = _load_state_space_pca
    rankings, skipped = [], []
    for aname in sorted(result_dict):
        try:
            entry = result_dict[aname]
            l2_strength = float(entry["l2_info"])
        except (KeyError, TypeError, ValueError):
            continue
        if (not np.isfinite(l2_strength)
                or not np.isclose(l2_strength, strength, rtol=1e-6, atol=0.0)):
            continue
        try:
            data = pca_loader(aname)
            if data is None:
                raise ValueError("No state-space PCA cache at the configured noise level.")
            metrics = _eff_mod_task_centroid_metrics(data)
        except (KeyError, IndexError, TypeError, ValueError, OSError,
                EOFError, pickle.UnpicklingError) as exc:
            skipped.append({"aname": aname, "reason": str(exc)})
            continue
        rankings.append({"aname": aname, **metrics})
    rankings.sort(key=lambda row: (-row["score"], row["aname"]))
    summary = {}
    if rankings:
        for metric in ("score", "within_distance", "between_distance"):
            values = np.asarray([row[metric] for row in rankings])
            summary[metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if values.size > 1 else None,
                "min": float(values.min()),
                "max": float(values.max()),
            }
    return {
        "criterion": "(between_distance - within_distance) / (between_distance + within_distance)",
        "space": "original effective-modulation features (W * M)",
        "weighting": "equal within-category means and equal between-category-pair means",
        "l2": strength,
        "noise_level": STATE_SPACE_NOISE_LEVEL,
        "n_candidates": len(rankings) + len(skipped),
        "n_scored": len(rankings),
        "best_aname": rankings[0]["aname"] if rankings else None,
        "rankings": rankings,
        "summary": summary,
        "skipped": skipped,
    }


def _load_best_state_space_trial(strength=STATE_SPACE_EXAMPLE_L2):
    """Print every seed score of the L2 `strength` cohort and select its
    example without a 2D fallback. Nothing is written: the figures are the
    output (the ranking was saved as state_space_centroid_scores{_L21e2}.json
    until 2026-11-09)."""
    result_dict = _load_pkl_or_skip(
        RVAL_RESULT_PATH, "Run python multiple_task/state_space_shift.py first.")
    if result_dict is None:
        return None
    report = _state_space_centroid_ranking(result_dict, strength=strength)
    print(f"  Task-center ranking: {report['n_scored']}/{report['n_candidates']} seeds "
          f"at L2={strength:.0e}")
    for row in report["rankings"]:
        print(f"    {row['aname']}: S={row['score']:.6f}, "
              f"within={row['within_distance']:.6g}, "
              f"between={row['between_distance']:.6g}")
    for row in report["skipped"]:
        print(f"    Skipped {row['aname']}: {row['reason']}")
    if report["skipped"] or not report["rankings"]:
        print("  Populate missing task centers: python multiple_task/state_space_shift.py")
    if not report["rankings"]:
        return None
    stats = report["summary"]["score"]
    spread = f"{stats['std']:.6f}" if stats["std"] is not None else "N/A (one seed)"
    print(f"  Across scored seeds: mean S={stats['mean']:.6f}, sample SD={spread}")
    best = report["rankings"][0]
    aname, score = best["aname"], best["score"]
    print(f"  State-space trial selected automatically: {aname} "
          f"(high-dimensional task-center separation={score:.6f})")
    return aname, score, result_dict[aname]


# The state-space caches' modulation states must be on the hidden state's
# clock (state_space_cache.M_ALIGNMENT and DISTANCE_ANGLE_SCHEMA_VERSION):
# the network records M before each update, so caches written before the
# alignment took M one step early. Such caches are skipped, never drawn.
_STATE_SPACE_STALE_HINT = ("Re-run multiple_task/state_space_shift.py (then "
                           "state_space_structure.py): the cache predates the alignment of "
                           "M to the hidden state.")


def _state_space_cache_is_aligned(data, path):
    """True when PCA cache `data` (from `path`) carries the alignment marker;
    otherwise says why it is skipped."""
    if data.get("m_alignment") == STATE_SPACE_M_ALIGNMENT:
        return True
    print(f"  Skipped: {path} has no aligned modulation states. {_STATE_SPACE_STALE_HINT}")
    return False


def _state_space_entry_is_current(entry, name):
    """True when distance-angle results entry `entry` (of run `name`) was
    written with aligned modulation states (schema STATE_SPACE_RESULTS_SCHEMA
    or later); otherwise says why it is skipped."""
    if distance_angle_is_current(entry):
        return True
    print(f"  Skipped: the distance-angle entry of {name} is schema "
          f"{entry.get('schema_version', 'unknown')}. {_STATE_SPACE_STALE_HINT}")
    return False


def _load_state_space_pca(aname):
    """Load state_space_shift's shared PCA and original-feature task centers,
    or None when the cache is missing or its modulation is not aligned."""
    path = STATE_SPACE_DIR / f"state_space_pca_{aname}_noise{STATE_SPACE_NOISE_LEVEL}.pkl"
    if not path.exists():
        return None
    with path.open("rb") as stream:
        data = pickle.load(stream)
    return data if _state_space_cache_is_aligned(data, path) else None


# Legend for the state-space panels: one entry per DISTINCT color in
# _RULE_MOTIF, labeled by what that color means across figures (dms shares
# the Reaction hues by the match=pro / non-match=anti pairing, so green and
# orange cover both).
_STATE_SPACE_LEGEND = [
    ("Pro Delayed", _SCATTER_POINT_COLOR),
    ("Anti Delayed", "#e53e3e"),
    ("Pro Reaction / Match", "#38a169"),
    ("Anti Reaction / Non-match", "#dd6b20"),
    ("Integration", "#805ad5"),
    ("Category", "#ff1493"),
]


# The two cohorts of the context-end PCA figures, drawn side by side: the
# default example cohort on the left and the cohort with the strongest
# category structure (state_space_category_vs_untrained) on the right, each
# with its own automatically selected run.
STATE_SPACE_STRONG_L2 = 1e-2
STATE_SPACE_PCA_COHORTS = (STATE_SPACE_EXAMPLE_L2, STATE_SPACE_STRONG_L2)

# Figure size of a state-space PCA figure by panel count: 2.0 in per panel
# plus a 0.4 in margin, 2.5 in high. With the square axes boxes, the two-line
# y label of the left panel, the panel titles and the two-row color key
# across the top this lands each drawn box at about 1.6 in, the size of one
# `_render_multitask_cue_interp_2d` subpanel (its 1.8 in column minus labels).
_STATE_SPACE_PANEL_WIDTH_IN = 2.0
_STATE_SPACE_MARGIN_WIDTH_IN = 0.4
_STATE_SPACE_FIGURE_HEIGHT_IN = 2.5


def _state_space_figsize(n_panels):
    """(width, height) in inches of a state-space PCA figure of `n_panels`."""
    return (_STATE_SPACE_PANEL_WIDTH_IN * n_panels + _STATE_SPACE_MARGIN_WIDTH_IN,
            _STATE_SPACE_FIGURE_HEIGHT_IN)

# The three context-end PCA representations, as (cache key, display name).
_STATE_SPACE_PCA_REPRESENTATIONS = (
    ("hidden", "Hidden state"),
    ("mod", "Modulation"),
    ("eff_mod", "Eff. modulation"),
)


def _draw_state_space_panel(ax, data, key, ylabel_prefix=None):
    """One context-end PCA scatter on `ax`, colored PER TASK from _RULE_MOTIF
    — the single color mapping every figure shares (same colors as the
    lesion-heatmap task labels). The pickle's rule_motif_mapping supplies data
    only, so recoloring never requires re-running state_space_shift.py. The y
    label names the representation when `ylabel_prefix` is given (the left
    panel of a figure) and is a plain "PC2" otherwise."""
    all_rules = data["all_rules"]
    pca = data["pca_results"][key]
    X_2d, ctx_rule_labels = pca["X_2d"], pca["ctx_rule_labels"]
    for idx, rule in enumerate(all_rules):
        sel = ctx_rule_labels == idx
        ax.scatter(X_2d[sel, 0], X_2d[sel, 1],
                   color=_RULE_MOTIF[rule][1], alpha=0.5, s=14,
                   edgecolors="none")

    # A square box the size of one rule-cue sweep subpanel
    # (`_render_multitask_cue_interp_2d`, about 1.6 in), so the state-space
    # and sweep panels can sit side by side at one scale.
    ax.set_box_aspect(1)
    ax.set_xlabel("PC1", fontsize=8)
    ax.set_ylabel("PC2" if ylabel_prefix is None else f"{ylabel_prefix}\nPC2", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    # A few round ticks per axis whatever the PC range (the ranges differ by
    # orders of magnitude between representations and cohorts), labelled
    # without trailing zeros, as in the association scatters.
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(mticker.MaxNLocator(4, steps=[1, 2, 5, 10]))
        axis.set_major_formatter(mticker.FuncFormatter(_short_tick))


def _state_space_legend_handles():
    """One color-key entry per DISTINCT category color, from the shared color
    list rather than the scatters (dms shares the Reaction hues)."""
    return [mpl.lines.Line2D([0], [0], marker="o", linestyle="", color=col, alpha=0.5,
                             markersize=4, label=lab)
            for lab, col in _STATE_SPACE_LEGEND]


def _l2_panel_title(strength):
    """The title of a trained cohort's PCA panel, by its L2 strength."""
    return rf"$L_2 = 10^{{{int(round(np.log10(strength)))}}}$"


def _plot_state_space_figure(panels, key, ylabel_prefix, out_name, anames=()):
    """One context-end PCA figure of representation `key`: one panel per
    (title, PCA cache) of `panels`, left to right, with one color key across
    the top of the figure (gated by SHOW_LEGEND like every legend; inside
    the axes it covered task clusters in some runs). The panels are separate
    PCA spaces, so each keeps its own axes; only the left one names the
    representation in its y label. The file name ends in the seeds of the
    trained runs `anames`."""
    fig, axs = plt.subplots(1, len(panels), figsize=_state_space_figsize(len(panels)))
    for index, (ax, (title, data)) in enumerate(zip(np.atleast_1d(axs), panels)):
        _draw_state_space_panel(ax, data, key, ylabel_prefix if index == 0 else None)
        ax.set_title(title, fontsize=8, pad=4)
    _state_space_figure_legend(fig, _state_space_legend_handles(), ncol=3, top=0.88)
    _save_fig(fig, _state_space_out(out_name, *anames))


def plot_state_space_combined():
    """
    Figures: context-end PCA colored by task category — hidden state, raw
    modulation and effective modulation, as THREE figures of up to three
    panels each:
      state_space_hidden_{seeds}.png
      state_space_mod_{seeds}.png
      state_space_eff_mod_{seeds}.png
    ({seeds}: those of the two trained runs, in panel order)

    From the left: the untrained control, when its PCA cache exists; the
    run of the L2 = STATE_SPACE_EXAMPLE_L2 cohort with the best
    high-dimensional task-center separation; and the run of the
    L2 = STATE_SPACE_STRONG_L2 cohort, whose category structure is the
    strongest (state_space_category_vs_untrained), selected by the same criterion
    (STATE_SPACE_PCA_COHORTS; each cohort's ranking is printed, not saved).

    The untrained control is a network with the architecture and config of
    the example run, or of another run of its training setting
    (_untrained_source), but fresh random weights drawn from
    STATE_SPACE_UNTRAINED_INIT_SEED and eta at its initial value, run on the
    same evaluation trials by state_space_shift.py --untrained; no trained
    weight is used, and the training run's own initialization was never
    saved. Any task separation there comes from the rule-cue inputs passing
    through random weights, and since L2 acts only during training, one
    such network is the baseline of every cohort. Without its cache the
    figures hold the two trained panels and the command to build it is
    printed.
    The panels are separate PCA spaces whose PCs are not comparable, so each
    keeps its own axes; ``mod`` plots M and ``eff_mod`` plots M elementwise
    multiplied by the learned plastic weight matrix W. A figure needs both
    trained cohorts: when either has no analyzed run or no PCA cache, the
    three figures are skipped with a message rather than drawn with one
    trained panel.
    """
    _ensure_out_dir()
    panels = []
    anames = []
    for strength in STATE_SPACE_PCA_COHORTS:
        selected = _load_best_state_space_trial(strength)
        if selected is None:
            print(f"  Skipped: no analyzed state-space run at L2={strength:.0e}.")
            return
        aname = selected[0]
        data = _load_state_space_pca(aname)
        if data is None:
            print(f"  Skipped: state-space PCA pickle for {aname} not found. "
                  "Run state_space_shift.py first.")
            return
        anames.append(aname)
        panels.append((_l2_panel_title(strength), data))
    # The untrained control stands for the example cohort, the first of
    # STATE_SPACE_PCA_COHORTS; L2 acts only during training, so it is the
    # baseline of every cohort.
    untrained = _load_state_space_untrained_pca(anames[0])
    if untrained is None:
        print("  The PCA figures are drawn without an untrained panel.")
    else:
        panels.insert(0, ("Untrained", untrained))

    for key, ylabel_prefix in _STATE_SPACE_PCA_REPRESENTATIONS:
        _plot_state_space_figure(panels, key, ylabel_prefix, f"{key}.png", anames=anames)


# Untrained control of the PCA figures: state_space_shift.py --untrained
# writes the PCA of a freshly initialized network with a run's architecture
# and config into this subdirectory, out of reach of the trained caches'
# readers; the network is the Untrained panel of the trained PCA figures.
STATE_SPACE_UNTRAINED_DIR = STATE_SPACE_DIR / "untrained"
# The untrained network drawn in the PCA figures, by the seed of its weights
# (state_space_evaluation.UNTRAINED_INIT_SEED, the default of --init-seed).
STATE_SPACE_UNTRAINED_INIT_SEED = 0


def _untrained_command(aname, init_seeds=(STATE_SPACE_UNTRAINED_INIT_SEED,)):
    """The command that builds untrained networks from run `aname`'s config."""
    seeds = " ".join(str(seed) for seed in init_seeds)
    return ("python multiple_task/state_space_shift.py --untrained "
            f"--checkpoint multiple_tasks/savednet_{aname}.pt --init-seed {seeds}")


def _run_configuration(aname):
    """The training setting of multi-task run `aname`: its name without the
    seed (everything_seed921_L21e4+hidden300+batch128+angle and
    everything_seed202_L21e4+hidden300+batch128+angle both give
    everything_L21e4+hidden300+batch128+angle), shared by every run of one
    setting. A name without a seed is its own setting."""
    return re.sub(r"_seed\d+_", "_", aname, count=1)


def _untrained_source(aname, sources):
    """The run among `sources` (runs whose config built untrained networks)
    whose controls stand for run `aname`: `aname` itself when it is one,
    otherwise the first, in name order, of the same training setting
    (_run_configuration), or None when there is none. An untrained network
    depends only on the setting's net_params and its init seed
    (core/network_loading.build_network), so the controls built from any
    run of the setting are the same networks and are not rebuilt when the
    example run is re-ranked. Every reader takes one source, so no init
    seed is counted twice."""
    sources = {source for source in sources if source}
    if aname in sources:
        return aname
    setting = _run_configuration(aname)
    same_setting = sorted(source for source in sources
                          if _run_configuration(source) == setting)
    return same_setting[0] if same_setting else None


def _note_untrained_source(aname, source):
    """Say whose controls stand for `aname` when they are another run's."""
    if source != aname:
        print(f"  Untrained controls built from {source}'s config stand for {aname} "
              "(same training setting).")


def _untrained_pca_cache_sources(init_seed):
    """{aname: PCA cache path} of the untrained networks with weights from
    `init_seed`, keyed by the run whose config built them (from the cache
    names, state_space_evaluation.untrained_file_stem)."""
    prefix = "state_space_pca_"
    suffix = f"_init{init_seed}_noise{STATE_SPACE_NOISE_LEVEL}.pkl"
    return {path.name[len(prefix):-len(suffix)]: path
            for path in STATE_SPACE_UNTRAINED_DIR.glob(f"{prefix}*{suffix}")}


def _load_state_space_untrained_pca(aname, init_seed=STATE_SPACE_UNTRAINED_INIT_SEED):
    """The PCA cache of the untrained network with weights from `init_seed`
    built from run `aname`'s config, or from another run of the same
    training setting (_untrained_source), or None (with a message) when
    there is none or it is not marked untrained."""
    command = _untrained_command(aname, (init_seed,))
    caches = _untrained_pca_cache_sources(init_seed)
    source = _untrained_source(aname, caches)
    if source is None:
        print(f"  Skipped: no untrained-network PCA cache for {aname} or another run of "
              f"its setting (init seed {init_seed}). Run: {command}")
        return None
    path = caches[source]
    with path.open("rb") as stream:
        data = pickle.load(stream)
    if data.get("untrained") is not True:
        print(f"  Skipped: {path} is not marked as an untrained network. Run: {command}")
        return None
    if not _state_space_cache_is_aligned(data, path):
        return None
    _note_untrained_source(aname, source)
    return data


def _state_space_r_values_by_l2(result_dict, data_types,
                                minimum_schema=STATE_SPACE_RESULTS_SCHEMA,
                                rerun="multiple_task/state_space_shift.py"):
    """Per analyzed L2 strength and representation, the runs' saved
    distance-angle r and two-sided task-label permutation p as
    {"r", "p_perm", "aname"} dicts. Runs of other strengths are left out; a
    run whose cache predates the permutation test (no saved p) or
    `minimum_schema` is left out with a message (naming the `rerun` script)
    rather than drawn with a made-up significance."""
    grouped = {
        strength: {data_type: [] for data_type in data_types}
        for strength in STATE_SPACE_L2_STRENGTHS
    }
    legacy = 0
    for aname, results in result_dict.items():
        saved_strength = results.get("l2_info")
        if saved_strength is None:
            continue
        strength = next(
            (candidate for candidate in STATE_SPACE_L2_STRENGTHS
             if np.isclose(float(saved_strength), candidate,
                           rtol=1e-6, atol=0.0)),
            None,
        )
        if strength is None:
            continue
        legacy += _add_r_value_entry(grouped[strength], aname, results, data_types,
                                     minimum_schema)
    if legacy:
        print(f"  Skipped {legacy} run/representation entries without a saved task-label "
              "permutation test or aligned modulation states (legacy cache). "
              f"Re-run {rerun}.")
    return grouped


def _add_r_value_entry(group, name, results, data_types,
                       minimum_schema=STATE_SPACE_RESULTS_SCHEMA):
    """Append one results entry's saved r and permutation p to `group`
    ({data type: [{"r", "p_perm", "aname"}]}) for each of `data_types` it
    holds. Returns the number of data types left out because the entry has
    no saved permutation test or is older than `minimum_schema` (for the
    distance-angle results, the modulation alignment; legacy cache)."""
    legacy = 0
    current = (results.get("schema_version", 0) >= minimum_schema
               and (minimum_schema != STATE_SPACE_RESULTS_SCHEMA or is_aligned(results)))
    for data_type in data_types:
        if data_type not in results.get("rval_dict", {}):
            continue
        if not current:
            legacy += 1
            continue
        scatter = (results.get("scatter") or {}).get(data_type, {})
        reason = scatter.get("regression", {}).get("skipped") or scatter.get("permutation_skipped")
        if reason:
            print(f"  Skipped {name}/{data_type} in r summary: {reason}.")
            continue
        permutation = scatter.get("permutation")
        if not permutation or "p_value" not in permutation:
            legacy += 1
            continue
        if not np.isfinite([results["rval_dict"][data_type][0], permutation["p_value"]]).all():
            print(f"  Skipped {name}/{data_type}: undefined r or permutation p.")
            continue
        group[data_type].append({
            "r": float(results["rval_dict"][data_type][0]),
            "p_perm": float(permutation["p_value"]),
            "aname": name,
        })
    return legacy


# The untrained networks' own distance-angle results (state_space_shift.py
# --untrained), keyed by file stem, next to their PCA caches.
STATE_SPACE_UNTRAINED_RVAL_PATH = STATE_SPACE_UNTRAINED_DIR / RVAL_RESULT_PATH.name


def _untrained_r_values(data_types, path=None, minimum_schema=STATE_SPACE_RESULTS_SCHEMA,
                        command=_untrained_command, trained_results=None):
    """{data type: [{"r", "p_perm", "aname"}]} of the untrained networks built
    from the selected example run's config, or from another run of its
    training setting (_untrained_source; the networks of the PCA figures'
    Untrained panel and of the category figure), or None, with the command
    to run, when there are none. `path` is the untrained networks' results
    pickle (default: the distance-angle results,
    STATE_SPACE_UNTRAINED_RVAL_PATH), `minimum_schema` the entry version
    the figure needs and `command(aname, init_seeds)` the command that adds
    the networks. With `trained_results`, choose a compatible source from
    those results alone, without depending on the natural-trajectory PCA ranking."""
    path = STATE_SPACE_UNTRAINED_RVAL_PATH if path is None else path
    if not path.exists():
        print(f"  No untrained results ({path}); drawing the trained cohorts only. "
              f"Add them with: {command('<example aname>', range(8))}")
        return None
    with path.open("rb") as stream:
        results = pickle.load(stream)
    untrained = {stem: entry for stem, entry in results.items()
                 if entry.get("untrained") is True
                 and entry.get("schema_version", 0) >= minimum_schema}
    if trained_results is None:
        selected = _load_best_state_space_trial()
        if selected is None:
            return None
        aname = selected[0]
    else:
        candidates = sorted(name for name, entry in trained_results.items()
                            if entry.get("schema_version", 0) >= minimum_schema
                            and entry.get("l2_info") is not None)
        candidates.sort(key=lambda name: not np.isclose(
            float(trained_results[name]["l2_info"]), STATE_SPACE_EXAMPLE_L2,
            rtol=1e-6, atol=0.0))
        sources = {entry.get("config_source") for entry in untrained.values()}
        aname = next((name for name in candidates
                      if _untrained_source(name, sources) is not None), None)
        if aname is None:
            print(f"  No untrained results in {path} match the trained configurations; "
                  "drawing the trained cohorts only.")
            return None
    source = _untrained_source(aname, (entry.get("config_source")
                                       for entry in untrained.values()))
    group = {data_type: [] for data_type in data_types}
    legacy = 0
    for stem in sorted(untrained):
        entry = untrained[stem]
        if source is not None and entry.get("config_source") == source:
            legacy += _add_r_value_entry(group, stem, entry, data_types, minimum_schema)
    if not any(group.values()):
        print(f"  No untrained results built from {aname}'s config or another run of its "
              f"setting; drawing the trained cohorts only. Add them with: {command(aname)}")
        return None
    _note_untrained_source(aname, source)
    if legacy:
        print(f"  Skipped {legacy} untrained network/representation entries without a saved "
              "permutation test or aligned modulation states (legacy cache).")
    return group


# Bars of the R-value figure: (saved name, label, color, hatched). A hatched
# bar is the first step of the same-colored full-step bar with the linear
# decay removed, M[t] - lam * M[t-1] (state_space_shift.STEP_HEBBIAN): the
# bound clipping and the M activation of the update stay in it, so it is not
# the Hebbian term alone, and the labels name what is removed.
_STATE_SPACE_R_BARS = (
    ("hidden", "Hidden", _SCATTER_POINT_COLOR, False),
    ("mod", "Mod.", "#dd6b20", False),
    ("eff_mod", "Eff.\nMod.", "#38a169", False),
    ("mod_hebb", "Mod.\n- decay", "#dd6b20", True),
    ("eff_mod_hebb", "Eff. Mod.\n- decay", "#38a169", True),
)
_STATE_SPACE_HEBB_HATCH = "///"


# Cohort-level tests of the R-value figures, computed here from the saved
# per-network r: each bar against zero (two-sided Wilcoxon signed-rank) and
# each trained bar against the same bar of the untrained panel (two-sided
# Mann-Whitney U; the networks are independent). BH-adjusted within each
# kind of test over the figure's bars. The marks sit in a band above the
# data, which ends at r = 1.
_R_VALUE_UNTRAINED_TITLE = "Untrained"
_R_VALUE_MARKS = {"zero": "*", "untrained": "\u2020"}          # asterisk, dagger
_R_VALUE_MARK_Y = {"zero": 1.07, "untrained": 1.15}
_R_VALUE_YLIM_TOP = 1.24


def _r_value_cohort_tests(panels, bars):
    """{(panel title, bar name): {"n", "median", "p_zero", "q_zero",
    "p_untrained", "q_untrained"}} for the (title, runs) panels of an
    R-value figure. A test that cannot be run (fewer than two networks, all
    values zero, or no untrained panel) is NaN; the untrained panel has no
    untrained comparison. q is the Benjamini-Hochberg adjustment within one
    kind of test over every bar of the figure."""
    from scipy.stats import false_discovery_control, mannwhitneyu

    values = {(title, name): np.array([run["r"] for run in runs[name]], dtype=float)
              for title, runs in panels for name, _, _, _ in bars}
    tests = {}
    for (title, name), r in values.items():
        reference = values.get((_R_VALUE_UNTRAINED_TITLE, name))
        p_untrained = np.nan
        if (title != _R_VALUE_UNTRAINED_TITLE and reference is not None
                and r.size >= 2 and reference.size >= 2):
            p_untrained = float(mannwhitneyu(r, reference, alternative="two-sided").pvalue)
        tests[(title, name)] = {
            "n": int(r.size), "median": float(np.median(r)) if r.size else np.nan,
            "p_zero": _wilcoxon_vs_zero(r)[0], "p_untrained": p_untrained,
            "q_zero": np.nan, "q_untrained": np.nan}
    for kind in ("zero", "untrained"):
        finite = [key for key, test in tests.items() if np.isfinite(test[f"p_{kind}"])]
        if finite:
            adjusted = false_discovery_control([tests[key][f"p_{kind}"] for key in finite], method="bh")
            for key, q_value in zip(finite, adjusted):
                tests[key][f"q_{kind}"] = float(q_value)
    return tests


def _significance_marks(q_value, mark):
    """`mark` repeated for q < 0.05, 0.01, 0.001; "n.s." otherwise; "" for
    a test that was not run."""
    if not np.isfinite(q_value):
        return ""
    levels = sum(q_value < threshold for threshold in (0.05, 0.01, 0.001))
    return mark * levels if levels else "n.s."


def _r_value_test_legend_handles(tests):
    """Legend entries naming the marks of the cohort tests that were run."""
    labels = {"zero": "vs 0 (Wilcoxon)", "untrained": "vs untrained (Mann\u2013Whitney)"}
    return [mpl.lines.Line2D([], [], linestyle="none", marker=f"${_R_VALUE_MARKS[kind]}$",
                             color="k", markersize=5,
                             label=f"q < 0.05 / 0.01 / 0.001 {labels[kind]}")
            for kind in ("zero", "untrained")
            if any(np.isfinite(test[f"q_{kind}"]) for test in tests.values())]


def _r_value_test_summary(tests, bars):
    """One line per panel for the saved message: each bar's n, median r and
    the two BH q values."""
    lines = []
    for title in dict.fromkeys(title for title, _ in tests):
        parts = []
        for name, _, _, _ in bars:
            test = tests[(title, name)]
            text = f"{name} n={test['n']} median r={test['median']:.2f} q(vs 0)={test['q_zero']:.3g}"
            if np.isfinite(test["q_untrained"]):
                text += f" q(vs untrained)={test['q_untrained']:.3g}"
            parts.append(text)
        lines.append(f"{title}: " + "; ".join(parts))
    return ("  cohort tests (two-sided; Wilcoxon signed-rank vs 0, Mann-Whitney U vs untrained; "
            "BH within each kind): " + " | ".join(lines))


def _draw_r_value_panel(ax, runs, title, jitter, bars=_STATE_SPACE_R_BARS, tests=None):
    """One panel of the R-value figure: per bar of `bars` (saved name,
    label, color, hatched; _STATE_SPACE_R_BARS by default) the mean r of
    `runs` ({data type: [{"r", "p_perm"}]}) with the sample SD, and one dot
    per run or network, filled when its permutation p is below 0.05. With
    `tests` (_r_value_cohort_tests) each bar carries its cohort-level marks
    above the data: _R_VALUE_MARKS by BH q against zero and, one line up,
    against the untrained networks. Returns the lowest r drawn (0 when
    none)."""
    lowest = 0.0
    if not any(runs[name] for name, _, _, _ in bars):
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, color="0.4")
    positions = np.arange(len(bars))
    for position, (name, _, color, hatched) in zip(positions, bars):
        values = np.array([run["r"] for run in runs[name]], dtype=float)
        if values.size == 0:
            continue
        lowest = min(lowest, float(values.min()))
        spread = float(values.std(ddof=1)) if values.size > 1 else 0.0
        ax.bar(position, values.mean(), yerr=spread, capsize=4, color=color,
               edgecolor="k", linewidth=0.6, width=0.6,
               hatch=_STATE_SPACE_HEBB_HATCH if hatched else None)
        for offset, run in zip(jitter.uniform(-0.12, 0.12, values.size), runs[name]):
            significant = run["p_perm"] < _STATE_SPACE_SIGNIFICANCE
            ax.scatter(position + offset, run["r"], s=15, zorder=5,
                       color="k" if significant else "white",
                       edgecolors="k", linewidths=0.6)
        if tests is not None:
            for kind, mark in _R_VALUE_MARKS.items():
                text = _significance_marks(tests[(title, name)][f"q_{kind}"], mark)
                ax.text(position, _R_VALUE_MARK_Y[kind], text, ha="center", va="center",
                        fontsize=5 if text == "n.s." else 7,
                        color="0.45" if text == "n.s." else "k")
    ax.set_title(title)
    ax.set_xticks(positions)
    ax.set_xticklabels([label for _, label, _, _ in bars], fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, color="0.8", zorder=0)
    return lowest


def plot_state_space_r_values():
    """
    Figure: state_space_r_values.png — the distance-angle r of every
    analyzed run, one panel per L2 strength and one bar per representation:
    hidden state, raw modulation and effective modulation with the full first
    step, then (hatched, same colors) the two modulation representations with
    the linear decay removed from the step, M[t] - lam * M[t-1] (the
    decay-term control explained in plot_state_space_dist_angle; the bound
    clipping stays in it, so it is not the Hebbian term alone). Bars are the
    mean over runs with the sample SD; the dots are the runs, filled when the
    run's saved two-sided task-label permutation p is below 0.05 and hollow
    otherwise. Nothing is recomputed; runs whose cache has no saved
    permutation test are left out. Above each bar, the cohort-level tests
    computed here from those r (_r_value_cohort_tests): asterisks for the
    two-sided Wilcoxon signed-rank test against zero and, one line up,
    daggers for the two-sided Mann-Whitney U test against the same bar of
    the untrained networks, one to three marks for BH q < 0.05, 0.01,
    0.001 ("n.s." otherwise); the saved message lists every n, median and q.

    When the untrained networks built from the selected example run's config
    have distance-angle results (state_space_shift.py --untrained), a first
    panel, "Untrained", draws them the same way, one dot per init seed: the
    r that the rule-cue inputs and the Hebbian update give without any
    learning, against which the trained cohorts are read. Without them the
    figure keeps its four cohort panels and says how to add the control.
    """
    _ensure_out_dir()
    result_dict = _load_pkl_or_skip(RVAL_RESULT_PATH, "Run state_space_shift.py first.")
    if result_dict is None:
        return

    names = [name for name, _, _, _ in _STATE_SPACE_R_BARS]
    grouped = _state_space_r_values_by_l2(result_dict, names)
    panels = [(_l2_panel_title(strength), grouped[strength])
              for strength in STATE_SPACE_L2_STRENGTHS]
    untrained = _untrained_r_values(names)
    if untrained is not None:
        panels.insert(0, (_R_VALUE_UNTRAINED_TITLE, untrained))
    tests = _r_value_cohort_tests(panels, _STATE_SPACE_R_BARS)
    fig, axs = plt.subplots(1, len(panels), figsize=(2.5 * len(panels), 3.2), sharey=True)
    jitter = np.random.default_rng(42)
    lowest = min(_draw_r_value_panel(ax, runs, title, jitter, tests=tests)
                 for ax, (title, runs) in zip(axs, panels))
    axs[0].set_ylabel("R-value")
    axs[0].set_ylim(min(0.0, lowest - 0.05), _R_VALUE_YLIM_TOP)
    axs[0].set_yticks(np.arange(0.0, 1.01, 0.2))

    handles = [
        *_significance_legend_handles("k", markersize=4),
        mpl.patches.Patch(facecolor="white", edgecolor="k", hatch=_STATE_SPACE_HEBB_HATCH,
                          label=r"- decay: $M[t] - \lambda M[t-1]$, the linear decay removed (clipping kept)"),
    ]
    _state_space_figure_legend(fig, handles + _r_value_test_legend_handles(tests), ncol=3,
                               top=0.88)
    _save_fig(fig, _state_space_out("r_values.png"),
              extra=_r_value_test_summary(tests, _STATE_SPACE_R_BARS))


# The modulation transplant experiment (multiple_task/state_space_transplant.py):
# its results pickles, in the transplant/ subdirectory of the state-space
# directory (the untrained networks' in untrained/ below it), and the entry
# version the figure needs.
_STATE_SPACE_TRANSPLANT_SCRIPT = "multiple_task/state_space_transplant.py"
STATE_SPACE_TRANSPLANT_DIR = STATE_SPACE_DIR / "transplant"
STATE_SPACE_TRANSPLANT_RVAL_PATH = STATE_SPACE_TRANSPLANT_DIR / "transplant_results.pkl"
STATE_SPACE_TRANSPLANT_UNTRAINED_RVAL_PATH = (
    STATE_SPACE_TRANSPLANT_DIR / "untrained" / "transplant_results.pkl")
STATE_SPACE_TRANSPLANT_SCHEMA = 1
# Bars of the transplant figure: the frozen-M hidden response and the full
# M / W * M updates (the decay term's share is saved in step_norms instead
# of a decay-removed bar).
_STATE_SPACE_TRANSPLANT_BARS = tuple(bar for bar in _STATE_SPACE_R_BARS if not bar[3])


def _transplant_untrained_command(aname, init_seeds=(STATE_SPACE_UNTRAINED_INIT_SEED,)):
    """The command that runs the transplant experiment on untrained networks
    built from run `aname`'s config."""
    seeds = " ".join(str(seed) for seed in init_seeds)
    return (f"python {_STATE_SPACE_TRANSPLANT_SCRIPT} --untrained "
            f"--checkpoint multiple_tasks/savednet_{aname}.pt --init-seed {seeds}")


def plot_state_space_transplant_r_values():
    """
    Figure: state_space_transplant_r_values.png — the r of the
    modulation transplant experiment (multiple_task/state_space_transplant.py)
    of every analyzed run, laid out as plot_state_space_r_values: one panel
    per L2 strength, preceded by an "Untrained" panel when the untrained
    networks of a matching transplant configuration have results, one bar
    per representation (hidden state, raw and effective modulation) with
    the mean over runs and the sample SD, and one dot per run, filled when
    its saved two-sided task-label permutation p is below 0.05, and the same
    cohort-level marks above each bar (_r_value_cohort_tests). The r is
    the correlation, over the 105 task pairs, between the distance of two
    tasks' Context-end M and the angle between response vectors from either
    state under one and the same input: the full M update, W times that
    update, or h(M, x_on) - h(M, x_ctx) with M frozen (a trial of the
    host task, averaged over both hosting directions), so the angle
    reflects the state change alone: the input, rule cue included, is the
    same in both branches, where the matched-stimulus figure's trials only
    share a stimulus label. Nothing is recomputed; entries older than
    STATE_SPACE_TRANSPLANT_SCHEMA are left out.
    """
    _ensure_out_dir()
    result_dict = _load_pkl_or_skip(STATE_SPACE_TRANSPLANT_RVAL_PATH,
                                    f"Run python {_STATE_SPACE_TRANSPLANT_SCRIPT} first.")
    if result_dict is None:
        return
    names = [name for name, _, _, _ in _STATE_SPACE_TRANSPLANT_BARS]
    grouped = _state_space_r_values_by_l2(result_dict, names, STATE_SPACE_TRANSPLANT_SCHEMA,
                                          _STATE_SPACE_TRANSPLANT_SCRIPT)
    panels = [(_l2_panel_title(strength), grouped[strength])
              for strength in STATE_SPACE_L2_STRENGTHS]
    untrained = _untrained_r_values(names, STATE_SPACE_TRANSPLANT_UNTRAINED_RVAL_PATH,
                                    STATE_SPACE_TRANSPLANT_SCHEMA, _transplant_untrained_command,
                                    trained_results=result_dict)
    if untrained is not None:
        panels.insert(0, (_R_VALUE_UNTRAINED_TITLE, untrained))
    tests = _r_value_cohort_tests(panels, _STATE_SPACE_TRANSPLANT_BARS)
    fig, axs = plt.subplots(1, len(panels), figsize=(1.9 * len(panels), 3.2), sharey=True)
    jitter = np.random.default_rng(42)
    lowest = min(_draw_r_value_panel(ax, runs, title, jitter, _STATE_SPACE_TRANSPLANT_BARS,
                                     tests=tests)
                 for ax, (title, runs) in zip(axs, panels))
    axs[0].set_ylabel("R-value")
    axs[0].set_ylim(min(0.0, lowest - 0.05), _R_VALUE_YLIM_TOP)
    axs[0].set_yticks(np.arange(0.0, 1.01, 0.2))
    handles = [
        *_significance_legend_handles("k", markersize=4),
    ]
    _state_space_figure_legend(fig, handles + _r_value_test_legend_handles(tests), ncol=2,
                               top=0.88)
    _save_fig(fig, _state_space_out("transplant_r_values.png"),
              extra=_r_value_test_summary(tests, _STATE_SPACE_TRANSPLANT_BARS))


_DISTANCE_ANGLE_XLABEL = "Distance between\ninitial conditions"
_DISTANCE_ANGLE_YLABEL = "Angle between first step\nof trajectories (deg.)"


def _distance_angle_panel(entry, key):
    """The saved task-pair coordinates and statistics of one representation
    (`key`) of a distance-angle results entry written by state_space_shift.py,
    or None with a message when the cache predates the free-intercept fit,
    the task-label permutation test or the modulation alignment. Nothing is
    refitted or recomputed."""
    if not _state_space_entry_is_current(entry, key):
        return None
    scatter = (entry.get("scatter") or {}).get(key)
    if scatter is None:
        print(f"  Skipped: no saved scatter for {key} (legacy cache). "
              "Re-run multiple_task/state_space_shift.py.")
        return None
    regression = scatter.get("regression", {})
    if regression.get("through_origin") is not False or "intercept" not in regression:
        print(f"  Skipped: {key} has no saved free-intercept regression (legacy cache). "
              "Re-run multiple_task/state_space_shift.py.")
        return None
    permutation = scatter.get("permutation")
    if not permutation or "p_value" not in permutation:
        reason = scatter.get("permutation_skipped") or "legacy cache"
        print(f"  Skipped: {key} has no saved task-label permutation test ({reason}). "
              "Re-run multiple_task/state_space_shift.py.")
        return None
    r_value, slope, _ = entry["rval_dict"][key]
    return {
        "x": np.asarray(scatter["dists"], float),
        "y": np.asarray(scatter["angles_deg"], float),
        "r": float(r_value),
        "slope": float(slope),
        "intercept": float(regression["intercept"]),
        "p_perm": float(permutation["p_value"]),
        "step_norms": scatter.get("step_norms"),
    }


def _draw_distance_angle_panel(ax, panel, title):
    """One distance-angle scatter: the saved task-pair points, the saved OLS
    guide and, as the legend, r with its two-sided task-label permutation p."""
    _stat_scatter(ax, panel["x"], panel["y"],
                  f"r = {panel['r']:.2f}\npermutation {_permutation_p_text(panel['p_perm'])}",
                  trend_line={"slope": panel["slope"], "intercept": panel["intercept"]},
                  # Two lines: the square axes box is narrower than the label.
                  xlabel=_DISTANCE_ANGLE_XLABEL, ylabel=_DISTANCE_ANGLE_YLABEL)
    # The statistics sit above the axes, so the panel title goes higher.
    ax.set_title(title, fontsize=9, pad=22)


# Panels of the distance-angle figure: (saved name, title). The last two share
# their initial conditions (x) and are drawn on one y range: the full first
# step of W * M and that step with the linear decay removed
# (state_space_shift.py).
_STATE_SPACE_DIST_ANGLE_PANELS = (
    ("hidden", "Hidden state"),
    ("eff_mod", "Eff. modulation"),
    ("eff_mod_hebb", "Eff. modulation,\ndecay removed"),
)


def _state_space_timecourses(results):
    """Current multi-step entries only; single-step caches cannot supply a curve."""
    current = {}
    for name, entry in results.items():
        course = entry.get("timecourse", {})
        n_steps = course.get("n_steps", 0)
        dt_ms = course.get("dt_ms", 0)
        if (distance_angle_is_current(entry)
                and course.get("schema_version") == 1
                and course.get("distance_reference") == "context_end_step1_pairs"
                and n_steps >= 2 and np.isfinite(dt_ms) and dt_ms > 0
                and all(k in course.get("by_step", {}) for k in range(1, n_steps + 1))):
            current[name] = entry
    if len(current) != len(results):
        print(f"  Skipped {len(results) - len(current)} entries without a current timecourse. "
              "Run multiple_task/state_space_shift.py --steps 5 --skip-pca "
              "(with --untrained --checkpoint PATH --init-seed ... for controls).")
    return current


def plot_state_space_r_timecourse():
    """Local-step r versus time since stimulus onset: untrained, then four L2 cohorts.

    Same three representations as state_space_dist_angle. Distances and task
    pairs stay fixed at their first-step values. Lines show the mean across
    networks, shading the sample SD; no per-time significance annotations.
    All panels use the common recorded horizon. An undefined r in any run
    leaves that cohort/time point undefined rather than changing its sample.
    """
    _ensure_out_dir()
    results = _load_pkl_or_skip(
        RVAL_RESULT_PATH, "Run multiple_task/state_space_shift.py --steps 5 --skip-pca.")
    trained = _state_space_timecourses(results or {})
    controls = {}
    if STATE_SPACE_UNTRAINED_RVAL_PATH.exists():
        with STATE_SPACE_UNTRAINED_RVAL_PATH.open("rb") as stream:
            controls = _state_space_timecourses(pickle.load(stream))
        controls = {name: entry for name, entry in controls.items()
                    if entry.get("untrained") is True}
    # One compatible source, without PCA ranking or duplicate initializations
    # from equivalent checkpoint configs.
    candidates = sorted(trained, key=lambda name: (
        not np.isclose(float(trained[name].get("l2_info") or 0), STATE_SPACE_EXAMPLE_L2,
                       rtol=1e-6, atol=0.0), name))
    sources = {entry.get("config_source") for entry in controls.values()}
    source = next((matched for name in candidates
                   if (matched := _untrained_source(name, sources)) is not None), None)
    if not trained:
        source = next(iter(sorted(s for s in sources if s)), None)
    controls = {name: entry for name, entry in controls.items()
                if source is not None and entry.get("config_source") == source}
    panels = [("Untrained", controls)]
    for strength in STATE_SPACE_L2_STRENGTHS:
        runs = {name: entry for name, entry in trained.items()
                if entry.get("l2_info") is not None
                and np.isclose(float(entry["l2_info"]), strength, rtol=1e-6, atol=0.0)}
        panels.append((_l2_panel_title(strength), runs))
    courses = [entry["timecourse"] for _, runs in panels for entry in runs.values()]
    if not courses:
        print("  Skipped timecourse figure: no multi-step results. "
              "Run multiple_task/state_space_shift.py --steps 5 --skip-pca.")
        return
    if len({course["dt_ms"] for course in courses}) != 1:
        print("  Skipped timecourse figure: inconsistent simulation time steps across networks.")
        return
    n_steps = min(course["n_steps"] for course in courses)
    if len({course["n_steps"] for course in courses}) != 1:
        print(f"  Different recorded horizons: drawing the common first {n_steps} steps.")
    dt_ms = courses[0]["dt_ms"]
    steps = np.arange(1, n_steps + 1)
    times_ms = steps * dt_ms     # the state after step k, k * dt after onset (SCHEME.md)
    names = {name for name, _ in _STATE_SPACE_DIST_ANGLE_PANELS}
    lines = [bar for bar in _STATE_SPACE_R_BARS if bar[0] in names]
    fig, axs = plt.subplots(1, len(panels), figsize=(2.25 * len(panels), 3.0), sharey=True)
    for ax, (title, runs) in zip(axs, panels):
        for key, _, color, decay_removed in lines:
            if not runs:
                continue
            values = np.array([
                [entry["timecourse"]["by_step"][int(k)]["rval_dict"]
                 .get(key, (np.nan,))[0] for k in steps]
                for entry in runs.values()], dtype=float)
            mean = values.mean(axis=0)
            spread = values.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros(n_steps)
            if not np.isfinite(values).all():
                print(f"  {title}/{key}: undefined r; gaps preserve the fixed cohort.")
            ax.plot(times_ms, mean, color=color, linestyle="--" if decay_removed else "-",
                    marker="o", markersize=3)
            ax.fill_between(times_ms, mean - spread, mean + spread, color=color, alpha=0.12)
        if not runs:
            ax.text(0.5, 0.5, "No multi-step data", ha="center", va="center",
                    transform=ax.transAxes, color="0.4")
        ax.set_title(f"{title} (n={len(runs)})")
        ax.set_xlabel("Time since stimulus\nonset (ms)")
        ax.set_xticks(times_ms)
        ax.axhline(0, color="0.7", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Distance–angle Pearson r")
    axs[0].set_ylim(-1.05, 1.05)
    handles = [mpl.lines.Line2D([], [], color=color,
                                linestyle="--" if decay_removed else "-",
                                label=label.replace("\n", " "))
               for _, label, color, decay_removed in lines]
    _state_space_figure_legend(fig, handles, top=0.9)
    _save_fig(fig, _state_space_out("r_timecourse.png"))


# Context-length sweep: state_space_shift.py --context-ms writes every
# Context length other than the default to its own context<ms>ms/ directory
# beside the default one (state_space_evaluation.context_dir_of).
_STATE_SPACE_CONTEXT_DIR_GLOB = "context*ms"


def _state_space_results_by_context():
    """{Context length in ms: (distance-angle results, their directory)} of
    the default state-space directory and every context<ms>ms/ directory
    under it, the length read from the current entries' fixed_fixation_ms;
    a directory without a current entry or with entries of several lengths
    is skipped with a message."""
    by_context = {}
    directories = [STATE_SPACE_DIR, *sorted(STATE_SPACE_DIR.glob(_STATE_SPACE_CONTEXT_DIR_GLOB))]
    for directory in directories:
        path = directory / RVAL_RESULT_PATH.name
        if not path.exists():
            continue
        with path.open("rb") as stream:
            results = pickle.load(stream)
        lengths = {float(entry["fixed_fixation_ms"]) for entry in results.values()
                   if distance_angle_is_current(entry) and "fixed_fixation_ms" in entry}
        if len(lengths) != 1:
            print(f"  Skipped {path}: " + ("no current distance-angle entry." if not lengths else
                                           f"entries of several Context lengths {sorted(lengths)}."))
            continue
        by_context[lengths.pop()] = (results, directory)
    return by_context


def _context_untrained_command(length, directory):
    """The command that builds untrained networks for the Context length of
    `directory`: _untrained_command, with --context-ms unless it is the
    default directory."""
    def command(aname, init_seeds=(STATE_SPACE_UNTRAINED_INIT_SEED,)):
        suffix = "" if directory == STATE_SPACE_DIR else f" --context-ms {length:g}"
        return _untrained_command(aname, init_seeds) + suffix
    return command


def plot_state_space_r_vs_context():
    """
    Figure: state_space_r_vs_context.png — the distance-angle r
    against the Context length of the evaluation trials: the default
    state-space directory (FIXED_FIXATION_MS) and every context<ms>ms/
    directory that state_space_shift.py --context-ms wrote, in the layout
    of plot_state_space_r_timecourse (Untrained, then the four L2 cohorts)
    with one line per bar of plot_state_space_r_values (decay-removed steps
    dashed): the mean r over the runs at each length, shaded by the sample
    SD, on a log2 axis of the length. Each length's Untrained panel takes
    that length's own untrained/ results (one source config, as in
    plot_state_space_r_values); a length without them leaves a gap. Nothing
    is recomputed; the figure is skipped below two lengths.
    """
    _ensure_out_dir()
    by_context = _state_space_results_by_context()
    if len(by_context) < 2:
        print("  Skipped r vs Context figure: distance-angle results of fewer than two Context "
              "lengths. Run multiple_task/state_space_shift.py --context-ms <ms> (with --steps 5 "
              "--skip-pca, and --untrained ... for the controls) for each other length.")
        return
    names = [name for name, _, _, _ in _STATE_SPACE_R_BARS]
    lengths = sorted(by_context)
    # {panel title: the runs of that panel at each length, None when absent}
    panels = {"Untrained": []}
    panels.update((_l2_panel_title(strength), []) for strength in STATE_SPACE_L2_STRENGTHS)
    for length in lengths:
        results, directory = by_context[length]
        grouped = _state_space_r_values_by_l2(results, names)
        panels["Untrained"].append(_untrained_r_values(
            names, directory / "untrained" / RVAL_RESULT_PATH.name,
            command=_context_untrained_command(length, directory), trained_results=results))
        for strength in STATE_SPACE_L2_STRENGTHS:
            panels[_l2_panel_title(strength)].append(grouped[strength])
    fig, axs = plt.subplots(1, len(panels), figsize=(2.25 * len(panels), 3.0),
                            sharex=True, sharey=True)
    lowest = 0.0
    for ax, (title, runs_by_length) in zip(axs, panels.items()):
        for name, _, color, decay_removed in _STATE_SPACE_R_BARS:
            values = [np.array([run["r"] for run in runs[name]], dtype=float) if runs else np.array([])
                      for runs in runs_by_length]
            mean = np.array([v.mean() if v.size else np.nan for v in values])
            spread = np.array([v.std(ddof=1) if v.size > 1 else 0.0 for v in values])
            lowest = min(lowest, float(np.nanmin(mean - spread)) if np.isfinite(mean).any() else 0.0)
            ax.plot(lengths, mean, color=color, linestyle="--" if decay_removed else "-",
                    marker="o", markersize=3)
            ax.fill_between(lengths, mean - spread, mean + spread, color=color, alpha=0.12)
        counts = [max(len(runs[name]) for name in names) if runs else 0 for runs in runs_by_length]
        if not any(counts):
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes, color="0.4")
        n_text = f"n={counts[0]}" if len(set(counts)) == 1 else f"n={min(counts)}-{max(counts)}"
        ax.set_title(f"{title} ({n_text})")
        ax.set_xscale("log", base=2)
        ax.set_xticks(lengths)
        ax.set_xticklabels([f"{length:g}" for length in lengths])
        ax.minorticks_off()
        ax.set_xlabel("Context length (ms)")
        ax.axhline(0, color="0.7", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Distance–angle Pearson r")
    axs[0].set_ylim(min(0.0, lowest - 0.05), 1.05)
    handles = [mpl.lines.Line2D([], [], color=color, linestyle="--" if decay_removed else "-",
                                label=label.replace("\n", " "))
               for _, label, color, decay_removed in _STATE_SPACE_R_BARS]
    _state_space_figure_legend(fig, handles, top=0.9)
    _save_fig(fig, _state_space_out("r_vs_context.png"),
              extra=f" (Context lengths {', '.join(f'{length:g}' for length in lengths)} ms)")


def plot_state_space_dist_angle():
    """
    Figure: state_space_dist_angle_{seed}.png — initial-condition distance
    vs first-step trajectory angle for the automatically selected L2=1e-4
    state-space trial with the best task-center separation in full
    effective-modulation space; the per-task-pair scatter that the R-value
    bars (plot_state_space_r_values) summarize. The same selected trial
    supplies the hidden-state and effective-modulation PCA figures.

    Three panels: the hidden state and the effective modulation W * M with
    the full first step x[t] - x[t-1], then W * M with the linear decay
    removed from that step. The modulation update is
    M[t] = lam * M[t-1] + eta * post (x) pre, clamped to the M bounds, so the
    full step contains
    -(1 - lam) * M[t-1]: a component along the initial condition itself,
    which would relate the step angle to the initial-condition distance
    without any task-dependent computation. The third panel removes it
    (x[t] - lam * x[t-1]). What is left is the Hebbian outer product together
    with the bound clipping and the M activation of that step, not the Hebbian
    term alone (which is why the panel names what is removed), so a
    correlation that survives there is not carried by the decay. The two
    W * M panels share their x coordinates and are drawn on one y range, so
    the change in angles is visible. Each point is one task pair: x = mean
    Euclidean distance between the two tasks' pre-stimulus states (end of the
    Context period, matched by stimulus), y = mean angle (deg) between their
    first post-stimulus displacement vectors. The line and r come from the
    free-intercept OLS fit state_space_shift.py computed; the p is its
    two-sided task-label permutation (Mantel-type) p, because task pairs share
    tasks. Nothing is refit; caches without the saved fit, the permutation
    test or the decay-removed step are skipped with a message to rerun the
    analysis.
    The saved message appends the decay term's share of the full W * M step.
    """
    _ensure_out_dir()
    selected = _load_best_state_space_trial()
    if selected is None:
        return
    aname, _, entry = selected
    panels = []
    for key, title in _STATE_SPACE_DIST_ANGLE_PANELS:
        panel = _distance_angle_panel(entry, key)
        if panel is None:
            return
        panels.append((panel, title))
    fig, axs = plt.subplots(1, len(panels), figsize=(2.7 * len(panels), 2.6))
    for ax, (panel, title) in zip(axs, panels):
        _draw_distance_angle_panel(ax, panel, title)
    # One y range for the full and the decay-removed step of W * M.
    modulation = [panel for panel, _ in panels[1:]]
    low = min(float(panel["y"].min()) for panel in modulation)
    high = max(float(panel["y"].max()) for panel in modulation)
    pad = 0.05 * ((high - low) or 1.0)
    for ax in axs[1:]:
        ax.set_ylim(low - pad, high + pad)
    norms = modulation[0]["step_norms"] or {}
    note = ""
    if norms.get("full_step") and "decay_term" in norms:
        note = (f"  (eff_mod decay term / full step = "
                f"{norms['decay_term'] / norms['full_step']:.3f})")
    fig.tight_layout()
    _save_fig(fig, _state_space_out("dist_angle.png", aname), extra=note)


# ─── Figure: State space structure (task distance matrices, category test) ──
# These figures read the caches of multiple_task/state_space_structure.py: the
# per-run `state_space_structure_<aname>_noise0.01.pkl` (distances, linkage,
# null arrays) and the combined `state_space_structure_results.pkl` (every
# run's statistics). Nothing is recomputed here.

STATE_SPACE_STRUCTURE_RESULT_PATH = STATE_SPACE_DIR / "state_space_structure_results.pkl"
_STATE_SPACE_STRUCTURE_HINT = "Run python multiple_task/state_space_structure.py first."
# The two representations the structure figures show, as (key, title); raw M
# stays in the caches but, as in the distance-angle figure, is not drawn.
_STATE_SPACE_STRUCTURE_PANELS = (("hidden", "Hidden state"), ("eff_mod", "Eff. modulation"))
# The distance-matrix figures show the effective modulation only.
_STATE_SPACE_RDM_PANELS = (("eff_mod", "Eff. modulation"),)
_STATE_SPACE_RDM_FIGSIZE = (3.0, 3.5)
_STATE_SPACE_SIGNIFICANCE = 0.05


def _load_aligned_structure(path):
    """Read derived geometry only when its alignment provenance is explicit."""
    data = _load_pkl_or_skip(path, _STATE_SPACE_STRUCTURE_HINT)
    if data is not None and not is_aligned(data):
        print(f"  Skipped: {path} has no aligned structure provenance. "
              f"{_STATE_SPACE_STRUCTURE_HINT}")
        return None
    return data


def _load_state_space_structure(aname):
    """Load state_space_structure.py's per-run cache, or None."""
    path = STATE_SPACE_DIR / f"state_space_structure_{aname}_noise{STATE_SPACE_NOISE_LEVEL}.pkl"
    if not path.exists():
        return None
    return _load_aligned_structure(path)


def _permutation_p_text(p_value):
    return "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"


def _run_offsets(n_runs, step, half_width):
    """x offsets that set the per-run points of one column side by side:
    `step` apart and centered, but never wider than +-`half_width` (the
    column's median dash), so a large cohort packs its points closer instead
    of spilling into the neighboring columns. The order is the runs' order,
    which carries no meaning."""
    if n_runs < 2:
        return np.zeros(n_runs)
    step = min(step, 2 * half_width / (n_runs - 1))
    return (np.arange(n_runs) - (n_runs - 1) / 2) * step


def _significance_marker(ax, x, y, significant, size=32, color=_SCATTER_POINT_COLOR):
    """One statistic as a point: filled in `color` when its saved permutation
    p is below 0.05, a hollow ring in `color` otherwise (the convention of
    every per-run `_seeds` figure; the lesion-mode ones pass
    _LESION_POINT_COLOR)."""
    ax.scatter([x], [y], s=size, zorder=3,
               color=color if significant else "white",
               edgecolors=color, linewidths=0.6)


def _significance_legend_handles(color=_SCATTER_POINT_COLOR, markersize=5):
    """Legend entries matching _significance_marker with the same colors."""
    filled = mpl.lines.Line2D([], [], marker="o", linestyle="none", color=color,
                              markersize=markersize,
                              label=f"permutation p < {_STATE_SPACE_SIGNIFICANCE}")
    hollow = mpl.lines.Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                              markeredgecolor=color, markersize=markersize,
                              label=rf"p $\geq$ {_STATE_SPACE_SIGNIFICANCE}")
    return [filled, hollow]


def _plot_state_space_rdm_panel(rules, entry, legend_text, out_name, colorbar_name,
                                colorbar_label, key, anames=()):
    """One task distance matrix (`entry`: distances, linkage, leaf_order and
    separation, from a per-run or a cohort-mean cache), ordered by its saved
    average-linkage tree drawn above it, with `legend_text` as the legend. The
    matrix is symmetric, so only its lower triangle (with the zero diagonal)
    is drawn; tick labels carry the task display names on their category
    color. The color scale is exported as its own figure, `colorbar_name`, in
    the style of the task-variance heatmap colorbars. `anames`: the run of a
    per-run matrix, whose seed both file names then end in."""
    rules = list(rules)
    distances = np.asarray(entry["distances"], dtype=float)
    fig = plt.figure(figsize=_STATE_SPACE_RDM_FIGSIZE)
    grid = fig.add_gridspec(2, 1, height_ratios=[0.22, 1.0], hspace=0.04)
    ax_tree = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[1, 0])

    # The dendrogram decides the leaf order on screen; the heatmap follows it,
    # and the saved order (same scipy routine) is checked rather than trusted.
    tree = dendrogram(np.asarray(entry["linkage"], dtype=float), ax=ax_tree, no_labels=True,
                      color_threshold=0.0, above_threshold_color="0.35")
    order = np.asarray(tree["leaves"], dtype=int)
    if not np.array_equal(order, np.asarray(entry["leaf_order"], dtype=int)):
        print(f"  Note: {key} dendrogram leaf order differs from the saved order; "
              "the drawn tree's order is used.")
    ax_tree.set_axis_off()

    ordered = distances[np.ix_(order, order)]
    vmax = float(ordered.max())
    lower = np.ma.masked_where(np.triu(np.ones_like(ordered, dtype=bool), k=1), ordered)
    cmap = plt.get_cmap(_MULTITASK_HEATMAP_CMAP).copy()
    cmap.set_bad("none")                       # masked upper triangle stays blank
    ax.imshow(lower, cmap=cmap, vmin=0.0, vmax=vmax, interpolation="nearest", aspect="equal")
    names = [_TASK_DISPLAY.get(rules[index], rules[index]) for index in order]
    ax.set_xticks(np.arange(len(order)))
    ax.set_yticks(np.arange(len(order)))
    ax.set_xticklabels(names, rotation=45, ha="right", rotation_mode="anchor", fontsize=5)
    ax.set_yticklabels(names, fontsize=5)
    ax.tick_params(length=0, pad=1.5)
    for axis in ("x", "y"):
        _color_motif_ticklabels(ax, [rules[index] for index in order], axis=axis)
    for spine in ax.spines.values():
        spine.set_visible(False)

    separation = entry["separation"]
    _legend(ax_tree, [_invisible_legend_handle()], [legend_text], handlelength=0,
            handletextpad=0, loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.0,
            fontsize=6, frameon=False)
    _save_fig(fig, _state_space_out(out_name, *anames),
              extra=f"  ({key}: S = {separation['score']:.4f}, "
                    f"{_permutation_p_text(separation['p_value'])})")
    # Each representation has its own distance scale, so each exports its own
    # bar, at the size and placement of plot_multitask_heatmap_colorbar.
    _save_standalone_colorbar(
        _state_space_out(colorbar_name, *anames), cmap=_MULTITASK_HEATMAP_CMAP, vmin=0.0, vmax=vmax,
        ticks=[0.0, vmax], ticklabels=["0", f"{vmax:.1f}"], label=colorbar_label,
        orientation="horizontal", figsize=(1.9, 0.62), rect=(0.05, 0.62, 0.90, 0.24),
        labelsize=8, label_fontsize=8)


def _state_space_cohort_structure(combined, strength):
    """The cohort-mean entry of the combined structure results for one L2
    strength, or None (with a message) when the cache predates cohort means
    or holds no runs of that strength."""
    cohorts = combined.get("cohorts")
    if cohorts is None:
        print(f"  Skipped: structure results hold no cohort means. {_STATE_SPACE_STRUCTURE_HINT}")
        return None
    for saved_strength, cohort in cohorts.items():
        if np.isclose(float(saved_strength), strength, rtol=1e-6, atol=0.0):
            return cohort
    print(f"  Skipped: no runs at L2={strength:.0e} in the structure results.")
    return None


def plot_state_space_rdm():
    """
    Figure: the mean 15 x 15 distance matrix between the full-dimensional
    context-end effective-modulation (W * M) task centroids over every run of
    the L2 = STATE_SPACE_EXAMPLE_L2 cohort:
      state_space_rdm_eff_mod.png

    Each run's matrix is divided by its mean task-pair distance before
    averaging (state_space_structure.py), so the scale is "distance / mean
    distance" and a run with a larger representation does not dominate. Only
    the lower triangle of the symmetric matrix is drawn. Tasks are ordered by
    the mean matrix's average-linkage tree drawn above it, so same-category
    tasks that cluster appear as blocks; tick labels sit on their category
    color. The legend names the representation and the cohort; the category
    separation S of the mean matrix with its label-permutation p and the
    seed-to-seed Spearman correlation of the runs' matrices are drawn by
    plot_state_space_rdm_stats (and printed with the save message). Each
    representation's color scale is exported as a separate colorbar figure
    (state_space_rdm_colorbar_{key}.png) in the style of the
    task-variance heatmap colorbar. The single selected run's matrix is
    plot_state_space_rdm_example.
    """
    _ensure_out_dir()
    combined = _load_aligned_structure(STATE_SPACE_STRUCTURE_RESULT_PATH)
    if combined is None:
        return
    cohort = _state_space_cohort_structure(combined, STATE_SPACE_EXAMPLE_L2)
    if cohort is None:
        return
    for key, title in _STATE_SPACE_RDM_PANELS:
        if key not in cohort["representations"]:
            print(f"  Skipped {key}: not in the cohort means.")
            continue
        entry = cohort["representations"][key]
        text = (f"{title}, mean of {cohort['n_runs']} runs at "
                f"{_l2_panel_title(STATE_SPACE_EXAMPLE_L2)}")
        _plot_state_space_rdm_panel(cohort["all_rules"], entry, text,
                                    f"rdm_{key}.png",
                                    f"rdm_colorbar_{key}.png",
                                    "Distance / mean distance", key)


# The statistics figure of the cohort-mean RDM: two histograms side by side.
_STATE_SPACE_RDM_STATS_FIGSIZE = (3.6, 1.8)
_STATE_SPACE_RDM_STATS_BINS = 40
# Fill of a permutation-null histogram: the gray of the null bands, darkened
# enough to stand on white.
_NULL_HIST_COLOR = "0.72"


def plot_state_space_rdm_stats():
    """
    Figure: the statistics behind the cohort-mean RDM (plot_state_space_rdm)
    of the L2 = STATE_SPACE_EXAMPLE_L2 cohort, as two histograms:
      state_space_rdm_stats_eff_mod.png

    Left: the label-permutation null of the category separation S of the
    mean matrix (one count per permutation, gray) with the observed S as a
    black line; the title gives S and its one-sided p. Right: the Spearman
    rank correlation between every two runs' task distance matrices (one
    count per run pair, blue) with its median as a black line: how far the
    mean matrix stands for every run. Read from the combined
    state_space_structure.py results; cohort means saved without the null
    array or the run-pair correlations are skipped with the hint to rerun it.
    """
    _ensure_out_dir()
    combined = _load_aligned_structure(STATE_SPACE_STRUCTURE_RESULT_PATH)
    if combined is None:
        return
    cohort = _state_space_cohort_structure(combined, STATE_SPACE_EXAMPLE_L2)
    if cohort is None:
        return
    cohort_text = f"{cohort['n_runs']} runs at {_l2_panel_title(STATE_SPACE_EXAMPLE_L2)}"
    for key, title in _STATE_SPACE_RDM_PANELS:
        if key not in cohort["representations"]:
            print(f"  Skipped {key}: not in the cohort means.")
            continue
        entry = cohort["representations"][key]
        separation, consistency = entry["separation"], entry["consistency"]
        if separation.get("null") is None or consistency.get("pairwise_spearman") is None:
            print(f"  Skipped {key}: the cohort means hold no permutation null or run-pair "
                  f"correlations. {_STATE_SPACE_STRUCTURE_HINT}")
            continue
        null = np.asarray(separation["null"], dtype=float)
        pairwise = np.asarray(consistency["pairwise_spearman"], dtype=float)
        p_text = _permutation_p_text(separation["p_value"])

        fig, (ax_null, ax_rho) = plt.subplots(1, 2, figsize=_STATE_SPACE_RDM_STATS_FIGSIZE)
        ax_null.hist(null, bins=_STATE_SPACE_RDM_STATS_BINS, color=_NULL_HIST_COLOR,
                     linewidth=0)
        ax_null.axvline(separation["score"], color=_TREND_LINE_COLOR, linewidth=1.5)
        ax_null.set_title(f"S = {separation['score']:.3f}, {p_text}", fontsize=8, pad=4)
        ax_null.set_xlabel("Category separation S\nof the mean matrix", fontsize=8)
        ax_null.set_ylabel(f"Label permutations\n(of {null.size})", fontsize=8)

        ax_rho.hist(pairwise, bins=_STATE_SPACE_RDM_STATS_BINS, color=_SCATTER_POINT_COLOR,
                    linewidth=0)
        ax_rho.axvline(consistency["median"], color=_TREND_LINE_COLOR, linewidth=1.5)
        ax_rho.set_title(rf"median $\rho$ = {consistency['median']:.2f}", fontsize=8, pad=4)
        ax_rho.set_xlabel("Spearman $\\rho$\nbetween runs' matrices", fontsize=8)
        ax_rho.set_ylabel(f"Run pairs\n(of {pairwise.size})", fontsize=8)
        for ax in (ax_null, ax_rho):
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7)
        fig.tight_layout()
        _save_fig(fig, _state_space_out(f"rdm_stats_{key}.png"),
                  extra=(f"  ({title}, {cohort_text}: S = {separation['score']:.4f}, {p_text}; "
                         rf"{pairwise.size} run pairs, Spearman $\rho$ median "
                         f"{consistency['median']:.3f} ({consistency['min']:.2f} to "
                         f"{consistency['max']:.2f}))"))


# The same two statistics across the L2 cohorts: two panels of one column
# per cohort of STATE_SPACE_L2_STRENGTHS.
_STATE_SPACE_RDM_VS_L2_FIGSIZE = (4.8, 2.2)
# Half-width of the x jitter of the run-pair points of one column.
_STATE_SPACE_RDM_VS_L2_JITTER = 0.25


def _cohort_rdm_stats(combined, key):
    """(strength, n_runs, separation, consistency) of every L2 cohort of
    STATE_SPACE_L2_STRENGTHS whose mean of representation `key` holds the
    run-pair correlations, in L2 order; cohorts without a mean or without
    the correlations (an older cache) are skipped with a message."""
    rows = []
    for strength in STATE_SPACE_L2_STRENGTHS:
        cohort = _state_space_cohort_structure(combined, strength)
        if cohort is None or key not in cohort["representations"]:
            continue
        entry = cohort["representations"][key]
        if entry["consistency"].get("pairwise_spearman") is None:
            print(f"  Skipped L2={strength:.0e} {key}: the cohort mean holds no run-pair "
                  f"correlations. {_STATE_SPACE_STRUCTURE_HINT}")
            continue
        rows.append((strength, cohort["n_runs"], entry["separation"], entry["consistency"]))
    return rows


def plot_state_space_rdm_stats_vs_l2():
    """
    Figure: the statistics of the cohort-mean RDM (plot_state_space_rdm_stats)
    across the L2 cohorts (STATE_SPACE_L2_STRENGTHS), for the effective
    modulation:
      state_space_rdm_stats_vs_l2_eff_mod.png

    Left: the category separation S of each cohort's mean task distance
    matrix, filled when its one-sided label-permutation p is below 0.05 and
    with the p above it, over the null's 95th percentile as a gray dash.
    Right: the Spearman rank correlation between every two runs' matrices of
    each cohort, one point per run pair (x jittered), with the median as a
    black dash: how reproducible the task geometry is across seeds. Tick
    labels count the cohort's runs. Read from the combined
    state_space_structure.py results; cohorts saved without the run-pair
    correlations are skipped with the hint to rerun it.
    """
    _ensure_out_dir()
    combined = _load_aligned_structure(STATE_SPACE_STRUCTURE_RESULT_PATH)
    if combined is None:
        return
    if not combined.get("cohorts"):
        print(f"  Skipped: structure results hold no cohort means. {_STATE_SPACE_STRUCTURE_HINT}")
        return
    for key, _ in _STATE_SPACE_RDM_PANELS:
        rows = _cohort_rdm_stats(combined, key)
        if not rows:
            print(f"  Skipped {key}: no cohort mean with run-pair correlations.")
            continue
        positions = np.arange(len(rows))
        jitter = np.random.RandomState(0)
        fig, (ax_s, ax_rho) = plt.subplots(1, 2, figsize=_STATE_SPACE_RDM_VS_L2_FIGSIZE)
        summaries = []
        for position, (strength, n_runs, separation, consistency) in zip(positions, rows):
            p_value = separation["p_value"]
            ax_s.hlines(separation["null_quantile_95"], position - 0.3, position + 0.3,
                        color="0.82", linewidth=3, zorder=1)
            _significance_marker(ax_s, position, separation["score"],
                                 p_value < _STATE_SPACE_SIGNIFICANCE, size=22)
            ax_s.text(position, 0.98, _short_p(p_value), ha="center", va="top", fontsize=6,
                      color="0.3", transform=mpl.transforms.blended_transform_factory(
                          ax_s.transData, ax_s.transAxes))
            pairwise = np.asarray(consistency["pairwise_spearman"], dtype=float)
            offsets = jitter.uniform(-_STATE_SPACE_RDM_VS_L2_JITTER,
                                     _STATE_SPACE_RDM_VS_L2_JITTER, pairwise.size)
            ax_rho.scatter(position + offsets, pairwise, s=6, color=_SCATTER_POINT_COLOR,
                           alpha=0.5, edgecolors="none", zorder=2)
            ax_rho.hlines(consistency["median"], position - 0.3, position + 0.3,
                          color=_TREND_LINE_COLOR, linewidth=1.8, zorder=4)
            summaries.append(f"L2 {strength:.0e}: {n_runs} runs, S = {separation['score']:.4f} "
                             f"({_permutation_p_text(p_value)}), {pairwise.size} run pairs, "
                             f"rho median {consistency['median']:.3f}")
        labels = [f"{_l2_tick_label(strength)}\nn={n_runs}" for strength, n_runs, _, _ in rows]
        for ax in (ax_s, ax_rho):
            ax.set_xticks(positions)
            ax.set_xticklabels(labels, fontsize=7)
            ax.set_xlim(positions[0] - 0.6, positions[-1] + 0.6)
            ax.set_xlabel(r"$L_2$", fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="y", labelsize=7)
        ax_s.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
        bottom, top = ax_s.get_ylim()
        ax_s.set_ylim(top=top + _SEPARATION_P_HEADROOM * (top - bottom))
        ax_s.set_ylabel("Category separation S\nof the mean matrix", fontsize=8)
        ax_rho.set_ylabel("Spearman $\\rho$\nbetween runs' matrices", fontsize=8)
        band = mpl.lines.Line2D([], [], color="0.82", linewidth=3, label="null 95th percentile")
        pair = mpl.lines.Line2D([], [], marker="o", linestyle="none", color=_SCATTER_POINT_COLOR,
                                alpha=0.5, markersize=3, label="run pair")
        median = mpl.lines.Line2D([], [], color=_TREND_LINE_COLOR, linewidth=1.8,
                                  label="median over run pairs")
        _state_space_figure_legend(fig, _significance_legend_handles() + [band, pair, median],
                                   ncol=3, top=0.86)
        _save_fig(fig, _state_space_out(f"rdm_stats_vs_l2_{key}.png"),
                  extra="  " + "; ".join(summaries))


def plot_state_space_rdm_example():
    """
    Figure: the 15 x 15 Euclidean distance matrix between the full-dimensional
    context-end effective-modulation task centroids of the automatically
    selected state-space trial (the run of the PCA and distance-angle figures):
      state_space_rdm_example_eff_mod_{seed}.png

    Drawn like plot_state_space_rdm (lower triangle, tree-ordered, labels on
    their category color, separate colorbar figures
    state_space_rdm_example_colorbar_{key}_{seed}.png) but from the
    per-run cache in the run's own distance units, with that run's saved
    category separation S and permutation p in the legend.
    """
    _ensure_out_dir()
    selected = _load_best_state_space_trial()
    if selected is None:
        return
    aname = selected[0]
    structure = _load_state_space_structure(aname)
    if structure is None:
        print(f"  Skipped: no state-space structure cache for {aname}. "
              f"{_STATE_SPACE_STRUCTURE_HINT}")
        return
    for key, title in _STATE_SPACE_RDM_PANELS:
        if key not in structure["representations"]:
            print(f"  Skipped {key}: not in the structure cache.")
            continue
        entry = structure["representations"][key]
        separation = entry["separation"]
        text = (f"{title}: S = {separation['score']:.3f}, "
                f"{_permutation_p_text(separation['p_value'])}")
        _plot_state_space_rdm_panel(structure["all_rules"], entry, text,
                                    f"rdm_example_{key}.png",
                                    f"rdm_example_colorbar_{key}.png",
                                    "Centroid distance", key, anames=(aname,))


def _state_space_runs_by_l2(runs):
    """Group the combined structure results by the four analyzed L2 strengths,
    skipping runs of any other strength."""
    grouped = {strength: {} for strength in STATE_SPACE_L2_STRENGTHS}
    for aname in sorted(runs):
        entry = runs[aname]
        strength = next(
            (candidate for candidate in STATE_SPACE_L2_STRENGTHS
             if np.isclose(float(entry["l2_info"]), candidate, rtol=1e-6, atol=0.0)),
            None)
        if strength is not None:
            grouped[strength][aname] = entry
    return grouped


def _draw_separation_column(ax, position, runs, key):
    """One column of a category-separation figure at x = `position`: the saved
    S of representation `key` of every run (or untrained network) in `runs`
    as a point, filled when its one-sided label-permutation p is below 0.05,
    the range of their null 95th percentiles as a gray band behind them, and
    their median as a dash. Returns the "significant/total" count and the
    scores."""
    entries = [run["representations"][key] for run in runs if key in run["representations"]]
    scores = [entry["separation"]["score"] for entry in entries]
    quantiles = [entry["separation"]["null_quantile_95"] for entry in entries]
    if quantiles:
        # The runs' null 95th percentiles nearly coincide, so one band
        # from the lowest to the highest spans the column.
        ax.fill_between([position - 0.3, position + 0.3], min(quantiles),
                        max(quantiles), color="0.82", linewidth=0, zorder=1)
    offsets = _run_offsets(len(entries), 0.07, 0.3)
    significant = 0
    for offset, entry in zip(offsets, entries):
        separation = entry["separation"]
        is_significant = separation["p_value"] < _STATE_SPACE_SIGNIFICANCE
        significant += int(is_significant)
        _significance_marker(ax, position + offset, separation["score"], is_significant,
                             size=22)
    if scores:
        ax.hlines(np.median(scores), position - 0.3, position + 0.3,
                  color=_TREND_LINE_COLOR, linewidth=1.8, zorder=4)
    return f"{significant}/{len(entries)}", scores


# Fraction of the y range added above the highest point of a
# category-separation figure for the p text over each column.
_SEPARATION_P_HEADROOM = 0.15


def _plot_separation_columns(columns, positions, figsize, out_name, divider=None,
                             reference=None):
    """A two-panel category-separation figure (hidden state, effective
    modulation): one column per (tick label, summary name, runs) of `columns`
    at `positions`, each drawn by _draw_separation_column, with the
    significant/total count under its tick label, an optional dotted vertical
    line at x = `divider`, one shared legend and the counts in the save
    message. With `reference`, the index of one column, every other column
    carries above it the two-sided Mann-Whitney p of its scores against that
    column's (_mann_whitney_p, _short_p), also in the save message, and the
    y range gains headroom for the text."""
    fig, axs = plt.subplots(1, len(_STATE_SPACE_STRUCTURE_PANELS), figsize=figsize, sharey=True)
    summaries = []
    for ax, (key, title) in zip(axs, _STATE_SPACE_STRUCTURE_PANELS):
        ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
        drawn = [_draw_separation_column(ax, position, runs, key)
                 for position, (_, _, runs) in zip(positions, columns)]
        counts = [count for count, _ in drawn]
        if divider is not None:
            ax.axvline(divider, color="0.35", linestyle=":", linewidth=0.8, zorder=1)
        summary = [f"{name} {count}" for (_, name, _), count in zip(columns, counts)]
        if reference is not None:
            reference_scores = drawn[reference][1]
            for index, (position, (_, scores)) in enumerate(zip(positions, drawn)):
                if index == reference:
                    continue
                p_text = _short_p(_mann_whitney_p(scores, reference_scores))
                ax.text(position, 0.98, p_text, ha="center", va="top", fontsize=6,
                        color="0.3", transform=mpl.transforms.blended_transform_factory(
                            ax.transData, ax.transAxes))
                summary[index] += f" ({p_text} vs {columns[reference][1]})"
        summaries.append(f"{key}: " + ", ".join(summary))
        ax.set_xticks(positions)
        ax.set_xticklabels([f"{label}\n{count}" for (label, _, _), count
                            in zip(columns, counts)], fontsize=7)
        ax.set_xlim(positions[0] - 0.6, positions[-1] + 0.6)
        ax.set_xlabel(r"$L_2$ (runs with p < 0.05)", fontsize=8)
        ax.set_title(title, fontsize=9, pad=4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7)
    if reference is not None:
        bottom, top = axs[0].get_ylim()
        axs[0].set_ylim(top=top + _SEPARATION_P_HEADROOM * (top - bottom))
    axs[0].set_ylabel("Category separation S", fontsize=8)
    band = mpl.patches.Patch(color="0.82", label="null 95th percentile (range over runs)")
    median = mpl.lines.Line2D([], [], color=_TREND_LINE_COLOR, linewidth=1.8,
                              label="median over runs")
    _state_space_figure_legend(fig, _significance_legend_handles() + [band, median])
    _save_fig(fig, _state_space_out(out_name), extra="  " + "; ".join(summaries))


def _untrained_structure_entries(combined, aname):
    """The structure summaries of the untrained networks built from run
    `aname`'s config, or from another run of its training setting
    (_untrained_source), one per init seed, in name order; empty when the
    combined results hold none (or predate the untrained analysis)."""
    untrained = combined.get("untrained") or {}
    source = _untrained_source(aname, (entry.get("config_source")
                                       for entry in untrained.values()))
    entries = [untrained[stem] for stem in sorted(untrained)
               if source is not None and untrained[stem].get("config_source") == source]
    if entries:
        _note_untrained_source(aname, source)
    return entries


def _category_vs_untrained_columns(strengths):
    """The columns of a category-separation figure with the untrained
    networks first: (tick label, summary name, structure summaries) of the
    untrained networks built from the selected example run's config
    (_untrained_structure_entries) and then of the trained runs of each L2
    strength of `strengths`. None, with the reason and the commands to run
    printed, when the structure results or those untrained networks are
    missing. Read from the combined state_space_structure.py results."""
    _ensure_out_dir()
    combined = _load_aligned_structure(STATE_SPACE_STRUCTURE_RESULT_PATH)
    if combined is None:
        return None
    selected = _load_best_state_space_trial()
    if selected is None:
        return None
    aname = selected[0]
    untrained = _untrained_structure_entries(combined, aname)
    if not untrained:
        print(f"  Skipped: the structure results hold no untrained network built from "
              f"{aname}'s config or another run of its setting. Run: "
              f"{_untrained_command(aname)}; then "
              "python multiple_task/state_space_structure.py")
        return None
    grouped = _state_space_runs_by_l2(combined["runs"])
    return [("Untrained", "untrained", untrained)] + [
        (_l2_tick_label(strength), f"L2 {strength:.0e}", list(grouped[strength].values()))
        for strength in strengths]


def plot_state_space_category_vs_untrained():
    """
    Figure: state_space_category_vs_untrained.png — the category
    separation S of untrained networks beside the trained runs of every L2
    cohort (STATE_SPACE_L2_STRENGTHS), for the hidden state and the
    effective modulation W * M.

    The left column holds the untrained networks of state_space_shift.py
    --untrained built from the selected L2 = STATE_SPACE_EXAMPLE_L2 example
    run's config, or from another run of its training setting
    (_untrained_source), one point per init seed (fresh random weights, eta
    at its initial value, same evaluation trials); a dotted line and a wider
    gap set it apart from the four trained cohorts. Every column shows one
    point per network,
    filled when its saved one-sided label-permutation p is below 0.05, the
    range of the networks' null 95th percentiles as a gray band, and the
    median as a dash; the tick label counts the significant networks, and
    above each trained column is the two-sided Mann-Whitney p of its runs' S
    against the untrained networks'. The untrained column is the baseline
    the rule-cue inputs give through random weights, so the trained cohorts'
    excess over it is what training adds.
    Read from the combined state_space_structure.py results (``untrained``
    and ``runs``); nothing is recomputed. Skipped, with the commands to run,
    when no untrained network of that config has been analyzed.
    """
    columns = _category_vs_untrained_columns(STATE_SPACE_L2_STRENGTHS)
    if columns is None:
        return
    # The untrained column sits one and a half steps left of the first cohort.
    positions = np.array([0.0] + [1.5 + index for index in range(len(STATE_SPACE_L2_STRENGTHS))])
    _plot_separation_columns(columns, positions, figsize=(5.6, 2.4),
                             out_name="category_vs_untrained.png", divider=0.75,
                             reference=0)


# The plain untrained-vs-trained figure: the hidden state above the effective
# modulation, with the rows of the stacked figures it stands beside (the PCA
# stack below and the stacked rule-cue sweeps,
# plot_multitask_memory_cue_interp_stacked): two panels that together are
# _PRO_ANTI_CUE_STACK_BOX_IN tall, less _PRO_ANTI_CUE_STACK_GAP_IN between
# them, so its rows line up with theirs. The panels carry no name of their
# own; the PCA stack's y labels name the rows. (Until 2026-12-12 the stack
# was one panel of the PCA figures, 1.524 in, in height and width, and each
# panel named its representation inside the axes.) The panels are
# _STATE_SPACE_STACK_WIDTH_IN wide, which two columns of points fill;
# _STATE_SPACE_STACK_XPAD is the room, in column steps, left of the first
# column and right of the last, just enough for the two column labels to
# stand side by side at this width. The margins hold the shared y label and
# the tick labels; the saved image is cropped to its content.
_STATE_SPACE_STACK_WIDTH_IN = 1.0
# Its points: darker than _LESION_POINT_COLOR, having no overlay to stand back
# from (the grey of the composed Figure 4).
_STATE_SPACE_STACK_POINT_COLOR = "0.45"
_STATE_SPACE_STACK_XPAD = 0.45
_STATE_SPACE_STACK_MARGINS_IN = dict(left=0.62, right=0.06, bottom=0.28, top=0.06)


def plot_state_space_category_vs_untrained_l2e4():
    """
    Figure: state_space_category_vs_untrained_l2e4.png — the
    category separation S of the untrained networks beside the trained runs
    of the main cohort, L2 = STATE_SPACE_EXAMPLE_L2 (1e-4, the cohort of the
    example run whose config the untrained networks are built from), for the
    hidden state (top) and the effective modulation W * M (bottom).

    A plain version of plot_state_space_category_vs_untrained, drawn in
    grey: one point per network (_STATE_SPACE_STACK_POINT_COLOR), none marked
    by its own permutation test, and no summary line; the medians are in the
    save message. The two panels are stacked and
    share the column labels (under the bottom panel), the y axis and its one
    label; they carry no name of their own. Together they are as tall as
    the panels of the stacked figures (_PRO_ANTI_CUE_STACK_BOX_IN; the PCA
    stack, plot_state_space_pca_stacked, names the same two rows in its y
    labels) and narrower (_STATE_SPACE_STACK_WIDTH_IN). The figure leaves out the five-column
    figure's other three cohorts, its null bands, its per-network
    significance (filled points, counts under the ticks) and the
    Mann-Whitney p on the panel; that p is still printed in the save
    message. Same data, nothing recomputed.
    """
    columns = _category_vs_untrained_columns((STATE_SPACE_EXAMPLE_L2,))
    if columns is None:
        return
    labels = ["Untrained", rf"$L_2 = {_l2_tick_label(STATE_SPACE_EXAMPLE_L2).strip('$')}$"]
    positions = np.arange(len(columns), dtype=float)
    box, gap, margins = (_PRO_ANTI_CUE_STACK_BOX_IN, _PRO_ANTI_CUE_STACK_GAP_IN,
                         _STATE_SPACE_STACK_MARGINS_IN)
    panel_width = _STATE_SPACE_STACK_WIDTH_IN
    n_panels = len(_STATE_SPACE_STRUCTURE_PANELS)
    panel_height = (box - gap * (n_panels - 1)) / n_panels
    width = margins["left"] + panel_width + margins["right"]
    height = margins["bottom"] + box + margins["top"]
    fig = plt.figure(figsize=(width, height))
    axes, summaries = [], []
    for index, (key, _) in enumerate(_STATE_SPACE_STRUCTURE_PANELS):
        below = n_panels - 1 - index
        ax = fig.add_axes([margins["left"] / width,
                           (margins["bottom"] + below * (panel_height + gap)) / height,
                           panel_width / width, panel_height / height],
                          sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
        scores = [np.array([run["representations"][key]["separation"]["score"]
                            for run in runs if key in run["representations"]], dtype=float)
                  for _, _, runs in columns]
        for position, values in zip(positions, scores):
            if values.size == 0:
                continue
            ax.scatter(position + _run_offsets(values.size, 0.07, 0.3), values,
                       **{**_SCATTER_POINT_STYLE, "color": _STATE_SPACE_STACK_POINT_COLOR})
        summaries.append(
            f"{key}: " + ", ".join(f"{name} n={values.size} median S={np.median(values):.3f}"
                                   for (_, name, _), values in zip(columns, scores) if values.size)
            + f"; Mann-Whitney {_short_p(_mann_whitney_p(scores[1], scores[0]))}")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_xlim(positions[0] - _STATE_SPACE_STACK_XPAD,
                    positions[-1] + _STATE_SPACE_STACK_XPAD)
        ax.tick_params(axis="x", labelbottom=below == 0)
        ax.tick_params(axis="y", labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    # Round ticks on the shared axis, at most two intervals: the short
    # panels read better with 0 and 0.1 than with 0.05 between them.
    axes[0].yaxis.set_major_locator(mticker.MaxNLocator(2, steps=[1, 2, 5, 10]))
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_short_tick))
    # One y label for both panels, centered on the stack.
    fig.text(0.16 / width, (margins["bottom"] + box / 2) / height, "Category separation S",
             rotation=90, ha="center", va="center", fontsize=8)
    _save_fig(fig, _state_space_out("category_vs_untrained_l2e4.png"),
              extra="  " + "; ".join(summaries))


# The category separation schematic: what the S of the two category figures
# above measures. S = (between - within) / (between + within), `within` the
# mean distance between the centers of two tasks of one category and
# `between` the mean distance between two tasks of different categories
# (task_centroid_separation). The schematic draws the two cases those
# figures set side by side: task centers whose position has nothing to do
# with their category (S near 0) and centers grouped by category (S above
# 0). A line joins every two centers of one category, so the lines ARE the
# within-category distances: long and crossing on the left, short on the
# right. The POSITIONS ARE INVENTED and fixed (the right panel separates far
# more than any measured network), so the figure explains the score and must
# not be captioned as data; the tasks, their categories and colors are the
# paper's (_RULE_MOTIF), and S of the drawn points is printed in the save
# message.
_SEPARATION_SCHEMATIC_PANEL_IN = 1.0        # side of one square panel
_SEPARATION_SCHEMATIC_GAP_IN = 0.2
_SEPARATION_SCHEMATIC_MARGINS_IN = dict(left=0.06, right=0.06, bottom=0.24, top=0.4)
_SEPARATION_SCHEMATIC_LIMIT = 1.5           # both panels span +-this
_SEPARATION_SCHEMATIC_MEMBER_SPREAD = 0.11  # x sqrt(category size) = its radius, grouped panel
_SEPARATION_SCHEMATIC_MIXED_RADIUS = 1.25   # disc the mixed panel's centers fill
# Which shuffle of the category labels the mixed panel draws: one whose S is
# near 0, as its title says (test_state_space_separation_schematic pins it).
_SEPARATION_SCHEMATIC_MIXED_SEED = 37
_SEPARATION_SCHEMATIC_PANELS = (("mixed", r"$S \approx 0$", "Categories mixed"),
                                ("grouped", r"$S > 0$", "Categories apart"))
_SEPARATION_SCHEMATIC_KEY_COLOR = "0.45"


def _separation_schematic_categories():
    """The category color of each of the paper's tasks, the tasks of one
    category adjacent (the color is the category id, as in
    state_space_structure.py)."""
    colors = [color for _, color in _RULE_MOTIF.values()]
    return sorted(colors, key=list(dict.fromkeys(colors)).index)


def _separation_schematic_centers(categories, seed=_SEPARATION_SCHEMATIC_MIXED_SEED):
    """Invented 2D task centers of the two panels, one row per entry of
    `categories`: "grouped" puts each category's tasks around its own point
    of a ring, "mixed" spreads the tasks evenly over the same area in an
    order (`seed`) unrelated to their category."""
    rng = np.random.RandomState(seed)
    n_tasks = len(categories)
    names = list(dict.fromkeys(categories))
    grouped = np.empty((n_tasks, 2))
    for index, name in enumerate(names):
        members = np.flatnonzero([category == name for category in categories])
        ring = 2 * np.pi * (index + 0.25) / len(names)
        around = 2 * np.pi * (np.arange(members.size) / members.size + rng.rand())
        radius = _SEPARATION_SCHEMATIC_MEMBER_SPREAD * np.sqrt(members.size)
        grouped[members] = (np.array([np.cos(ring), np.sin(ring)])
                            + radius * np.column_stack([np.cos(around), np.sin(around)]))
    # A sunflower spiral: evenly spread points, none on top of another.
    steps = np.arange(n_tasks)
    spiral_radius = _SEPARATION_SCHEMATIC_MIXED_RADIUS * np.sqrt((steps + 0.5) / n_tasks)
    spiral_angle = steps * np.pi * (3.0 - np.sqrt(5.0))
    spiral = spiral_radius[:, None] * np.column_stack([np.cos(spiral_angle),
                                                       np.sin(spiral_angle)])
    return {"mixed": spiral[rng.permutation(n_tasks)], "grouped": grouped}


def _draw_separation_schematic_panel(ax, points, categories):
    """The task centers colored by category, and a line between every two
    centers of one category (the within-category distances)."""
    for name in dict.fromkeys(categories):
        members = points[[category == name for category in categories]]
        for first, second in combinations(members, 2):
            ax.plot([first[0], second[0]], [first[1], second[1]], color=name, lw=0.8,
                    alpha=0.55, solid_capstyle="round", zorder=1)
    ax.scatter(points[:, 0], points[:, 1], color=list(categories), s=16,
               edgecolors="none", zorder=2)
    ax.set_xlim(-_SEPARATION_SCHEMATIC_LIMIT, _SEPARATION_SCHEMATIC_LIMIT)
    ax.set_ylim(-_SEPARATION_SCHEMATIC_LIMIT, _SEPARATION_SCHEMATIC_LIMIT)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)


def plot_state_space_category_separation_schematic(out_path=None):
    """
    Figure: state_space_category_separation_schematic.png — a SCHEMATIC of
    what the category separation S measures. Two state spaces with the
    paper's 15 task centers in their category colors: on the left their
    positions are unrelated to the category (S near 0, as in the untrained
    networks), on the right the tasks of one category lie together (S above
    0). The lines join the centers of one category.

    The positions are invented and fixed: this explains the score of
    state_space_structure.py and is not data. The score of the drawn
    points is printed in the save message. `out_path` writes the figure
    elsewhere (cartoon.py keeps a copy in cartoon_plot/).
    """
    if out_path is None:
        _ensure_out_dir()
        out_path = _state_space_out("category_separation_schematic.png")
    categories = _separation_schematic_categories()
    centers = _separation_schematic_centers(categories)
    side, gap, margins = (_SEPARATION_SCHEMATIC_PANEL_IN, _SEPARATION_SCHEMATIC_GAP_IN,
                          _SEPARATION_SCHEMATIC_MARGINS_IN)
    n_panels = len(_SEPARATION_SCHEMATIC_PANELS)
    width = margins["left"] + n_panels * side + (n_panels - 1) * gap + margins["right"]
    height = margins["bottom"] + side + margins["top"]
    fig = plt.figure(figsize=(width, height))
    scores = []
    for index, (key, title, note) in enumerate(_SEPARATION_SCHEMATIC_PANELS):
        ax = fig.add_axes([(margins["left"] + index * (side + gap)) / width,
                           margins["bottom"] / height, side / width, side / height])
        _draw_separation_schematic_panel(ax, centers[key], categories)
        ax.set_title(title, fontsize=8, pad=2)
        ax.set_xlabel(note, fontsize=7, labelpad=2)
        scores.append(f"{key} S = "
                      f"{task_centroid_separation(centers[key], categories)['score']:+.2f}")
    if SHOW_LEGEND:
        handles = [mpl.lines.Line2D([], [], marker="o", linestyle="", markersize=4,
                                    markeredgewidth=0, color=_SEPARATION_SCHEMATIC_KEY_COLOR,
                                    label="task center"),
                   mpl.lines.Line2D([], [], color=_SEPARATION_SCHEMATIC_KEY_COLOR, lw=0.8,
                                    label="same-category pair")]
        fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=6.5,
                   handletextpad=0.4, columnspacing=1.2, borderaxespad=0.0,
                   bbox_to_anchor=(0.5, 1.0))
    _save_fig(fig, out_path, extra=f"  (SYNTHETIC: {', '.join(scores)})")


# The PCA stack: the example run's context-end PCA of the hidden state above
# that of the effective modulation, with the panel geometry of the stacked
# rule-cue sweeps (plot_multitask_memory_cue_interp_stacked) so the two
# stand side by side: panels _PRO_ANTI_CUE_STACK_BOX_IN wide that together
# are as tall, less _PRO_ANTI_CUE_STACK_GAP_IN between them (0.06 in more
# than one panel of the PCA figures, whose size they had until 2026-12-12).
# The margins hold the two-line y labels and the PC1 label; the saved image
# is cropped to its content.
_STATE_SPACE_PCA_STACK_MARGINS_IN = dict(left=0.42, right=0.06, bottom=0.24, top=0.06)


def plot_state_space_pca_stacked():
    """
    Figure: state_space_pca_stacked_{seed}.png — the context-end PCA of the example
    run of the main cohort (L2 = STATE_SPACE_EXAMPLE_L2; the middle panel of
    state_space_hidden and of state_space_eff_mod) for the hidden state (top)
    and the effective modulation W * M (bottom), in one compact figure.

    The two panels are drawn like the panels of plot_state_space_combined
    (one point per trial, colored per task from _RULE_MOTIF) at the size of
    the stacked rule-cue sweep figures' panels (_PRO_ANTI_CUE_STACK_BOX_IN
    wide, together as tall), about the footprint of ONE panel of the PCA
    figures, half the height each. They are separate PCA
    spaces, so their axes share nothing: the y label names the
    representation, the PC1 label stands under the bottom panel only, and
    the ticks carry no numbers (the PC units are arbitrary and differ
    between the two). There is no color key; it is the one of the PCA
    figures. Same run selection and caches as those figures, nothing
    recomputed.
    """
    _ensure_out_dir()
    selected = _load_best_state_space_trial(STATE_SPACE_EXAMPLE_L2)
    if selected is None:
        print(f"  Skipped: no analyzed state-space run at L2={STATE_SPACE_EXAMPLE_L2:.0e}.")
        return
    aname = selected[0]
    data = _load_state_space_pca(aname)
    if data is None:
        print(f"  Skipped: state-space PCA pickle for {aname} not found. "
              "Run state_space_shift.py first.")
        return
    box, gap, margins = (_PRO_ANTI_CUE_STACK_BOX_IN, _PRO_ANTI_CUE_STACK_GAP_IN,
                         _STATE_SPACE_PCA_STACK_MARGINS_IN)
    n_panels = len(_STATE_SPACE_STRUCTURE_PANELS)
    panel_height = (box - gap * (n_panels - 1)) / n_panels
    width = margins["left"] + box + margins["right"]
    height = margins["bottom"] + box + margins["top"]
    fig = plt.figure(figsize=(width, height))
    for index, (key, title) in enumerate(_STATE_SPACE_STRUCTURE_PANELS):
        below = n_panels - 1 - index
        ax = fig.add_axes([margins["left"] / width,
                           (margins["bottom"] + below * (panel_height + gap)) / height,
                           box / width, panel_height / height])
        _draw_state_space_panel(ax, data, key)
        # The panel fills its half-height box instead of a square one.
        ax.set_box_aspect(None)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(3, steps=[1, 2, 5, 10]))
        ax.tick_params(labelbottom=False, labelleft=False)
        ax.set_ylabel(f"{title}\nPC2", fontsize=6.5)
        ax.set_xlabel("PC1" if below == 0 else "", fontsize=8)
    _save_fig(fig, _state_space_out("pca_stacked.png", aname),
              extra=f"  ({aname}, the example run of the "
                    f"L2={STATE_SPACE_EXAMPLE_L2:.0e} cohort)")


def _state_space_figure_legend(fig, handles, ncol=None, top=0.92):
    """One frameless legend across the top of a multi-panel figure (an axes
    legend would make tight_layout reserve its width for one panel), gated by
    SHOW_LEGEND like every legend: `ncol` columns (default: one row) and the
    figure laid out underneath, below the `top` fraction of its height."""
    if SHOW_LEGEND:
        fig.legend(handles=handles, loc="upper center", ncol=ncol or len(handles),
                   frameon=False, fontsize=6, columnspacing=1.0, handletextpad=0.4,
                   bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, top if SHOW_LEGEND else 1))


# ─── Figure: Over-membership ─────────────────────────────────────────────────

def _find_experiment_dirs():
    """Return all experiment subfolders under multiple_tasks_analysis/ matching
    the same feature/hidden/batch signature as ANAME (any seed), i.e. every
    analyzed run of the selected MULTITASK_L2 cohort."""
    _check_same_cohort(MULTITASK_L2, multiple_tasks=ANAME)
    # ANAME = everything_seed{seed}_{feature}+hidden{h}+batch{b}+angle
    m = re.match(r"everything_seed\d+_(.+)$", ANAME)
    suffix = m.group(1) if m else ""
    dirs = sorted(DATA_DIR.parent.glob(f"everything_seed*_{suffix}"))
    return [d for d in dirs if d.is_dir()]


def _plot_overmembership_single(pkl_template, out_filename):
    """
    Plot a 2×1 over-membership figure (top: same-neuron, bottom: same neuron-cluster),
    aggregated across all available experiments (seeds) that have the matching
    prepost_belonging pickle. Bars show the mean over-membership; error bars show
    the standard error across experiments, without individual seed points.
    The same-neuron Both slot is N/A:
    distinct modulation entries cannot share both neuron endpoints, making its
    observed and control counts zero and its relative over-membership undefined.

    pkl_template: a filename template containing "{aname}", e.g.
        "modulation_all_prepost_belonging_{aname}_unnormalized.pkl"
    One figure exists per modulation clustering variant of
    core/modulation_variants.py (normalized, unnormalized, weighted,
    var_weighted, abs_weighted); see the plot_overmembership_* wrappers below.
    """
    _ensure_out_dir()

    # Collect per-experiment over-membership for each row (G=100, optimal-k entry).
    per_row_over = {0: [], 1: []}      # row_idx -> list of (n_bars,) arrays
    bar_name_lst = None
    n_experiments = 0

    for exp_dir in _find_experiment_dirs():
        aname = exp_dir.name
        pkl_path = exp_dir / pkl_template.format(aname=aname)
        if not pkl_path.exists():
            continue
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        try:
            require_current_variance_result(data, pkl_path)
        except ValueError as exc:
            print(f"  Skipped: {exc}")
            continue
        entry = data["prepost_belonging_results"][0]  # G=100, optimal k
        if bar_name_lst is None:
            bar_name_lst = entry["bar_name_lst"]
        for row_idx in range(2):
            obs = np.array(entry["bar_all_lst"][row_idx], dtype=float)
            ctrl = np.array(entry["bar_all_ctrl_lst"][row_idx], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                over = np.where(ctrl > 0, (obs - ctrl) / ctrl, 0.0)
            per_row_over[row_idx].append(over)
        n_experiments += 1

    if n_experiments == 0:
        print(f"  Skipped: no experiments with pickle '{pkl_template}'.")
        return

    fig, axes = plt.subplots(2, 1, figsize=(2.5, 3.2))

    for row_idx in range(2):
        ax = axes[row_idx]
        stacked = np.vstack(per_row_over[row_idx])      # (n_exp, n_bars)
        mean = stacked.mean(axis=0)
        sem = stacked.std(axis=0, ddof=1) / np.sqrt(n_experiments) if n_experiments > 1 else np.zeros_like(mean)

        bar_names = bar_name_lst[row_idx]
        # Upright labels: one word per bar on the neuron row, two lines on the
        # cluster row, so four 7 pt labels fit a 2.5 in panel without rotation.
        short_names = [n.replace("Share-", "").replace("-Cluster", "\ncluster") for n in bar_names]

        x = np.arange(len(mean))
        if row_idx == 0:
            short_names.insert(2, "Both")
            x[x >= 2] += 1
            ax.annotate("N/A", xy=(2, 0), xytext=(0, 5),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=7, color="0.4")
        ax.bar(x, mean, yerr=sem, capsize=3, color="0.6",
               edgecolor="k", linewidth=0.5, width=0.6, zorder=2)
        ax.axhline(0, color="k", lw=0.5, zorder=0)
        ax.set_xticks(np.arange(len(short_names)))
        ax.set_xticklabels(short_names, rotation=0, ha="center", fontsize=7)
        ax.set_xlim(-0.6, len(short_names) - 0.4)
        ax.spines[["top", "right"]].set_visible(False)

    fig.subplots_adjust(hspace=0.45)
    out_path = _multitask_out(out_filename)
    _save_fig(fig, out_path, extra=f"  (n={n_experiments} experiments)")


def plot_overmembership_norm():
    """Figure: Over-membership for normalized modulation (G=100), aggregated across seeds."""
    _plot_overmembership_single(
        "modulation_all_prepost_belonging_{aname}_normalized.pkl",
        "overmembership_normalized.png",
    )


def plot_overmembership_unnorm():
    """Figure: Over-membership for unnormalized modulation (G=100), aggregated across seeds."""
    _plot_overmembership_single(
        "modulation_all_prepost_belonging_{aname}_unnormalized.pkl",
        "overmembership_unnormalized.png",
    )


def plot_overmembership_weighted():
    """Figure: Over-membership for weighted unnormalized modulation (G=100), aggregated across seeds."""
    _plot_overmembership_single(
        "modulation_all_weighted_prepost_belonging_{aname}_unnormalized.pkl",
        "overmembership_weighted.png",
    )


def plot_overmembership_var_weighted():
    """Figure: Over-membership for var-weighted unnormalized modulation (G=100), aggregated across seeds."""
    _plot_overmembership_single(
        "modulation_all_var_weighted_prepost_belonging_{aname}_unnormalized.pkl",
        "overmembership_var_weighted.png",
    )


def plot_overmembership_abs_weighted():
    """Figure: Over-membership for |W|-weighted (abs_weighted) unnormalized modulation
    (G=100), aggregated across seeds. Fifth clustering variant of
    core/modulation_variants.py; runs analyzed before it existed have no pickle and
    are skipped."""
    _plot_overmembership_single(
        "modulation_all_abs_weighted_prepost_belonging_{aname}_unnormalized.pkl",
        "overmembership_abs_weighted.png",
    )


OVERMEMBERSHIP_EXAMPLE_FIXED_K = 20
# How many synapse (modulation) clusters plot_overmembership_examples draws,
# and which. With OVERMEMBERSHIP_EXAMPLE_CLUSTERS = None the examples are the
# OVERMEMBERSHIP_EXAMPLE_N clusters of the resolved run with the strongest
# block enrichment, ranked by the highest OM = observed/expected - 1 over
# their well-supported blocks (expected count at least OVERMEMBERSHIP_EXAMPLE_SELECT_MIN_EXPECTED;
# ties to the larger expected count), so the choice follows MULTITASK_L2 and
# ANAME. A tuple of 1-based fixed-k cluster IDs forces the examples in that
# order; cluster numbers are not comparable across runs, so a forced tuple is
# meaningful for one run only and the figure skips when an ID is absent.
OVERMEMBERSHIP_EXAMPLE_N = 2
OVERMEMBERSHIP_EXAMPLE_CLUSTERS = None
# Blocks must expect at least this many synapses to rank the examples and to
# be drawn as a cell of the block map. At 1 expected synapse a ratio of 9 is
# nine synapses and mostly noise; at 5 expected a ratio of 6 is thirty
# synapses. Without this, the pick is the cluster with the luckiest
# near-empty block.
OVERMEMBERSHIP_EXAMPLE_SELECT_MIN_EXPECTED = 5.0
# Blocks expecting at least this many synapses under the label-shuffle null
# count toward the axis order and the marginal bars of the block map; below
# it the observed/expected ratio swings wildly with one or two synapses.
# Blocks between this and the ranking threshold above are counted but not
# drawn. NOT the OM-vs-lesion scatter's threshold: that scatter's points
# were selected by lesion_plot.py with its own OM_MIN_EXPECTED (3, saved as
# the cache's min_expected).
OVERMEMBERSHIP_EXAMPLE_MIN_EXPECTED = 1.0
# The block map keeps the lesion scatters' footprint, a 1.5-inch square; the
# figure is larger to fit the marginal enrichment bars above and to its right.
_OVERMEMBERSHIP_EXAMPLE_FIGSIZE = (2.5, 2.5)
# Block maps: each drawn block is a cell colored by its OM on _OM_BLOCK_CMAP,
# a diverging map centered on chance (OM = 0; _om_block_cmap_norm).
_OM_BLOCK_CMAP = "RdBu_r"
# Background of the block maps: a block that is not assessed (too few
# expected synapses) is this light grey, so white means OM = 0.
_OM_BLANK_COLOR = "0.9"
# The marginal bars show log2 of each input or hidden cluster's
# observed/expected over its counted blocks, on an axis symmetric about chance
# (0) that spans at least this many doublings and grows to cover every
# example; a cluster with no synapse of the example sits at the floor.
_OVERMEMBERSHIP_MARGIN_MIN_DOUBLINGS = 1.0
# Circle maps (overmembership_examples_circles_<r>): a few blocks of each
# example as two circles, a ring for the expected synapse count, the same
# size in every cell, and a disc whose area is the observed count relative to
# it, so a disc spilling over its ring is enrichment and one inside it
# depletion. The cells are those of the input and hidden clusters of the
# example's OVERMEMBERSHIP_CIRCLE_N_BLOCKS most enriched and most depleted
# well-supported blocks, and of as many most enriched thin blocks (expecting
# at least OVERMEMBERSHIP_EXAMPLE_MIN_EXPECTED synapses but fewer than the
# ranking threshold), which bring in the small neuron clusters. A thin
# block's ring is dashed, its ratio resting on few synapses. The circles are
# one grey with no color scale: the two sizes carry the ratio. The only color
# is the frame of the deciding block, in the color the block maps give that
# block's OM, which for the first example is the color of the OM-vs-lesion
# scatter's "Example block", so the two figures point at one block by one
# color.
OVERMEMBERSHIP_CIRCLE_N_BLOCKS = 3
# Side of one cell in inches, the same in every map whatever its grid, and
# the margins that hold the axis labels and the title.
_OM_CIRCLE_CELL_IN = 0.36
_OM_CIRCLE_MARGINS_IN = dict(left=0.3, right=0.1, bottom=0.3, top=0.3)
_OM_CIRCLE_FILL = "0.72"
_OM_CIRCLE_THIN_LINESTYLE = (0, (2.0, 1.3))
_OM_CIRCLE_FRAME_LINEWIDTH = 1.3
# Radius of the largest disc of the figures, in cells; the ring radius
# follows from it, shared by the examples.
_OM_CIRCLE_MAX_RADIUS = 0.46
# (observed / expected, label) of the three examples of the OM key.
_OM_CIRCLE_LEGEND_RATIOS = ((0.5, "OM = −0.5 (half)"), (1.0, "OM = 0 (as expected)"),
                            (2.0, "OM = +1 (twice)"))


def _ranked_om_clusters(ratios, expected, cluster_ids, skip_ids=()):
    """Candidate synapse clusters, strongest block enrichment first.

    `ratios` stores observed/expected, and `expected` stores counts, both
    (clusters, inputs, hiddens). Ranking ratios is equivalent to ranking
    OM = ratio - 1; a block counts
    when `expected` is finite there (callers pass masked arrays with
    unsupported blocks set to NaN). Each candidate is scored by the highest
    OM over its counted blocks, ties by that block's expected count. Clusters
    in `skip_ids` (the unresponsive class) or without a counted block are
    left out. These are most-enriched examples, not representative clusters
    or blocks selected by a significance test. Returns indices in rank order."""
    scored = []
    for index, cluster_id in enumerate(cluster_ids):
        if cluster_id in skip_ids or not np.isfinite(expected[index]).any():
            continue
        ratio = np.where(np.isfinite(expected[index]), ratios[index], -np.inf)
        block = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
        scored.append(((float(ratio[block]), float(expected[index][block])), index))
    return [index for _, index in sorted(scored, key=lambda item: item[0], reverse=True)]


def _om_dot_cell_pt(n_in, n_hid, layout):
    """Side of one block-map cell in points, from the figure size and the
    axes rectangle (`layout` has left/right/bottom/top fractions)."""
    width_in = _OVERMEMBERSHIP_EXAMPLE_FIGSIZE[0] * (layout["right"] - layout["left"])
    height_in = _OVERMEMBERSHIP_EXAMPLE_FIGSIZE[1] * (layout["top"] - layout["bottom"])
    return 72.0 * min(width_in / n_in, height_in / n_hid)


def _om_block_cmap_norm(vmax):
    """The block maps' color scale, shared with the OM-vs-lesion scatter's
    highlighted point: _OM_BLOCK_CMAP over OM = observed/expected - 1 from -1
    (no synapse) through chance (0, the map's white center) to `vmax`, the
    examples' peak OM over well-supported blocks; higher OM saturates."""
    return plt.get_cmap(_OM_BLOCK_CMAP), mpl.colors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=vmax)


# Figure fractions of the block map's axes rectangle (left, right, bottom,
# top; square cells fill it from its bottom left), the gap to the marginal
# bar axes and their thickness. The bar grey is neutral, like the lesion
# figures' point grey.
_OM_DOT_LAYOUT = dict(left=0.16, right=0.76, bottom=0.14, top=0.74, gap=0.015, margin=0.11)
_OM_DOT_BAR_COLOR = "0.45"


def _marginal_enrichment(observed, expected, shown, axis):
    """log2 of one synapse cluster's observed/expected summed over its shown
    blocks along `axis` (1: per input cluster, 0: per hidden cluster). A
    cluster with no synapse of the example gives -inf, one with no shown
    block NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log2(np.where(shown, observed, 0.0).sum(axis=axis)
                       / np.where(shown, expected, 0.0).sum(axis=axis))


def _om_axis_order(observed, expected, shown, kept, axis):
    """`kept` cluster indices sorted by the example's enrichment
    (_marginal_enrichment along `axis`), most enriched first, ties in cluster
    order: the order of the block map's input (axis 1) or hidden (axis 0)
    clusters."""
    enrichment = _marginal_enrichment(observed, expected, shown, axis)[kept]
    return [int(kept[position]) for position in np.argsort(-enrichment, kind="stable")]


def _doublings_tick_label(doublings):
    """'1/4', '1' or '4' for a log2 ratio of -2, 0 or 2."""
    factor = 2.0 ** abs(doublings)
    return f"1/{factor:g}" if doublings < 0 else f"{factor:g}"


def _plot_om_block_map(ratio, shown, counted, observed, expected, vmax, margin_limit, deciding,
                       title, out_path, extra=""):
    """The block map of one synapse cluster, with its marginal enrichment
    bars.

    `ratio`, `shown`, `counted`, `observed` and `expected` are (inputs,
    hiddens) over the kept clusters in their sorted order; `ratio` retains
    observed/expected. x is the input (pre) cluster, y the hidden (post)
    cluster. Each shown block is a cell colored by OM = ratio - 1 on the
    shared diverging scale of _om_block_cmap_norm (below chance toward blue,
    chance white, above toward red, `vmax` the examples' peak OM over
    well-supported blocks, higher OM saturated). The map is filled with
    _OM_BLANK_COLOR behind the cells, so an unshown block reads as "not
    assessed" and white is left to shown blocks at chance. `deciding`
    (input, hidden) is the example's deciding block, ringed in black like
    the OM-vs-lesion scatter's highlighted point. The bars above (inputs)
    and to the right (hiddens) of the map show each cluster's log2
    observed/expected over its `counted` blocks (the shown ones and the
    thinner ones the map leaves out) on an axis of +-`margin_limit`
    doublings, with ticks labelled as ratios (chance 1 at log2 coordinate 0),
    so the sorted axes read as a monotone profile. The axes carry no
    cluster names; the caller's saved message lists them. The title sits
    over the top bar axis. The color scale is saved separately
    (plot_overmembership_examples)."""
    n_in, n_hid = ratio.shape
    layout = _OM_DOT_LAYOUT
    cell_pt = _om_dot_cell_pt(n_in, n_hid, layout)
    fig = plt.figure(figsize=_OVERMEMBERSHIP_EXAMPLE_FIGSIZE)
    # Square cells: the map takes the part of its rectangle that n_in x
    # n_hid cells of side cell_pt fill, and the bar axes align with it.
    width = cell_pt / 72.0 * n_in / _OVERMEMBERSHIP_EXAMPLE_FIGSIZE[0]
    height = cell_pt / 72.0 * n_hid / _OVERMEMBERSHIP_EXAMPLE_FIGSIZE[1]
    axis = fig.add_axes([layout["left"], layout["bottom"], width, height])
    top = fig.add_axes([layout["left"], layout["bottom"] + height + layout["gap"], width,
                        layout["margin"]], sharex=axis)
    right = fig.add_axes([layout["left"] + width + layout["gap"], layout["bottom"],
                          layout["margin"], height], sharey=axis)
    cmap, norm = _om_block_cmap_norm(vmax)
    rows, cols = np.nonzero(shown)
    squares = [[(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)] for i, j in zip(rows, cols)]
    axis.add_collection(mpl.collections.PolyCollection(
        squares, facecolors=cmap(norm(ratio[rows, cols] - 1.0)), edgecolors="none", zorder=2))
    # The deciding block, as the scatter rings its point.
    axis.scatter([deciding[0] + 0.5], [deciding[1] + 0.5], s=(1.1 * cell_pt) ** 2,
                 facecolors="none", edgecolors="k", linewidths=0.8, zorder=5)
    axis.set_xlim(0, n_in)
    axis.set_ylim(n_hid, 0)
    axis.set_facecolor(_OM_BLANK_COLOR)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_xlabel("Input cluster", fontsize=8)
    axis.set_ylabel("Hidden cluster", fontsize=8)
    axis.spines[["top", "right"]].set_visible(False)
    # Marginal enrichment bars; the floor holds clusters without a synapse.
    bars = {"x": np.clip(_marginal_enrichment(observed, expected, counted, axis=1),
                         -margin_limit, margin_limit),
            "y": np.clip(_marginal_enrichment(observed, expected, counted, axis=0),
                         -margin_limit, margin_limit)}
    top.bar(np.arange(n_in) + 0.5, bars["x"], width=0.8, color=_OM_DOT_BAR_COLOR, linewidth=0)
    top.axhline(0, color="0.2", linewidth=0.5)
    right.barh(np.arange(n_hid) + 0.5, bars["y"], height=0.8, color=_OM_DOT_BAR_COLOR, linewidth=0)
    right.axvline(0, color="0.2", linewidth=0.5)
    ticks = [-margin_limit, 0.0, margin_limit]
    tick_labels = [_doublings_tick_label(tick) for tick in ticks]
    top.set_ylim(-margin_limit, margin_limit)
    top.set_yticks(ticks)
    top.set_yticklabels(tick_labels)
    top.set_ylabel("obs / exp", fontsize=6)
    top.tick_params(axis="x", bottom=False, labelbottom=False)
    top.tick_params(axis="y", length=2, labelsize=5.5)
    top.spines[["top", "right", "bottom"]].set_visible(False)
    right.set_xlim(-margin_limit, margin_limit)
    right.set_xticks(ticks)
    right.set_xticklabels(tick_labels)
    right.tick_params(axis="y", left=False, labelleft=False)
    right.tick_params(axis="x", length=2, labelsize=5.5)
    right.spines[["top", "right", "left"]].set_visible(False)
    top.set_title(title, fontsize=8)
    _save_fig(fig, out_path, extra=extra)


def _om_circle_clusters(ratio, expected, supported, counted, deciding):
    """(input indices, hidden indices) of a circle map: the clusters of the
    OVERMEMBERSHIP_CIRCLE_N_BLOCKS most enriched and of the as many most
    depleted well-supported blocks of one synapse cluster, and of its as many
    most enriched thin blocks (`counted` but not `supported`); ties go toward
    the larger expected count, then the lower indices. The clusters of the
    `deciding` block (input, hidden) are always included. `ratio`,
    `expected`, `supported` and `counted` are (inputs, hiddens); indices are
    ascending."""
    def blocks(mask, sign):
        """The selected blocks of `mask`, enriched (sign 1) or depleted (-1) first."""
        found = [(ratio[i, j], expected[i, j], int(i), int(j)) for i, j in zip(*np.nonzero(mask))]
        found.sort(key=lambda block: (-sign * block[0], -block[1]))
        return found[:OVERMEMBERSHIP_CIRCLE_N_BLOCKS]

    chosen = blocks(supported, 1) + blocks(supported, -1) + blocks(counted & ~supported, 1)
    return (sorted({block[2] for block in chosen} | {int(deciding[0])}),
            sorted({block[3] for block in chosen} | {int(deciding[1])}))


def _om_circle_patches(ax, center, ratio, ring_radius, thin=False):
    """One block as two circles at `center`: the disc of the observed count
    (area `ratio` times the ring's; none without a synapse) under the ring
    of the expected count, dashed for a `thin` block."""
    if ratio > 0:
        ax.add_patch(mpl.patches.Circle(center, ring_radius * np.sqrt(ratio),
                                        facecolor=_OM_CIRCLE_FILL, edgecolor="none", zorder=2))
    ax.add_patch(mpl.patches.Circle(center, ring_radius, facecolor="none", edgecolor="k",
                                    linewidth=0.7, zorder=3,
                                    linestyle=_OM_CIRCLE_THIN_LINESTYLE if thin else "-"))


def _plot_om_circle_map(ratio, shown, thin, ring_radius, deciding, title, out_path, extra="",
                        frame_color="k"):
    """The circle map of one synapse cluster: `ratio` (observed/expected),
    `shown` and `thin` are (inputs, hiddens) over the selected clusters in
    their drawn order, x the input (pre) cluster, y the hidden (post)
    cluster. Each shown block is drawn by _om_circle_patches with one
    `ring_radius`, a `thin` one with a dashed ring; a block that is not shown
    (hardly any expected synapses) stays empty, which no drawn block does,
    since even one without a synapse keeps its ring. The
    `deciding` block (input, hidden) is framed in `frame_color` (the caller
    passes the block maps' color of that block's OM). The axes carry no
    cluster names; the caller's saved message lists them."""
    n_in, n_hid = ratio.shape
    margins = _OM_CIRCLE_MARGINS_IN
    width = margins["left"] + n_in * _OM_CIRCLE_CELL_IN + margins["right"]
    height = margins["bottom"] + n_hid * _OM_CIRCLE_CELL_IN + margins["top"]
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([margins["left"] / width, margins["bottom"] / height,
                       n_in * _OM_CIRCLE_CELL_IN / width, n_hid * _OM_CIRCLE_CELL_IN / height])
    for i, j in zip(*np.nonzero(shown)):
        _om_circle_patches(ax, (i + 0.5, j + 0.5), ratio[i, j], ring_radius, thin=thin[i, j])
    ax.add_patch(mpl.patches.Rectangle((deciding[0] + 0.02, deciding[1] + 0.02), 0.96, 0.96,
                                       facecolor="none", edgecolor=frame_color,
                                       linewidth=_OM_CIRCLE_FRAME_LINEWIDTH, zorder=4))
    ax.set_xlim(0, n_in)
    ax.set_ylim(n_hid, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Input cluster", fontsize=8)
    ax.set_ylabel("Hidden cluster", fontsize=8)
    ax.set_title(title, fontsize=8)
    _save_fig(fig, out_path, extra=extra)


def _save_om_circle_legends(select_min):
    """The circle maps' two keys, each its own small figure (only when
    legends are on): `..._legend_symbols` says what each mark is by showing
    it alone (the ring of the expected count, the disc of the observed one,
    the dashed ring of a block expecting fewer than `select_min` synapses),
    and `..._legend_om` defines over-membership and shows the two circles at
    _OM_CIRCLE_LEGEND_RATIOS, each with its OM."""
    if not SHOW_LEGEND:
        return
    ring_radius = _OM_CIRCLE_MAX_RADIUS / np.sqrt(max(ratio for ratio, _ in _OM_CIRCLE_LEGEND_RATIOS))

    def ring(ax, center, thin):
        _om_circle_patches(ax, center, 0.0, ring_radius, thin=thin)

    def disc(ax, center):
        ax.add_patch(mpl.patches.Circle(center, ring_radius, facecolor=_OM_CIRCLE_FILL,
                                        edgecolor="none"))

    symbols = [(lambda ax, center: ring(ax, center, False), "expected synapses"),
               (disc, "observed synapses"),
               (lambda ax, center: ring(ax, center, True), f"expected, fewer than {select_min:g}")]
    scale = [(lambda ax, center, ratio=ratio: _om_circle_patches(ax, center, ratio, ring_radius), label)
             for ratio, label in _OM_CIRCLE_LEGEND_RATIOS]
    for name, rows, title in (
            ("symbols", symbols, None),
            ("om", scale, "Over-membership (OM)\n= observed / expected − 1")):
        # One under the other, the label to the right of each, 0.42 in a row.
        top = 0.0 if title is None else 0.75
        fig = plt.figure(figsize=(1.75, 0.42 * (len(rows) + top)))
        ax = fig.add_axes([0, 0, 1, 1])
        for position, (draw, label) in enumerate(rows):
            draw(ax, (0.5, position + 0.5))
            ax.text(1.15, position + 0.5, label, ha="left", va="center", fontsize=6)
        if title is not None:
            ax.text(0.04, -0.12, title, ha="left", va="bottom", fontsize=6)
        ax.set_xlim(0, 1.75 / 0.42)
        ax.set_ylim(len(rows), -top)
        ax.axis("off")
        _save_fig(fig, _multitask_out(f"overmembership_examples_circles_legend_{name}.png"),
                  extra="  (key of overmembership_examples_circles)")


# Overview of the example ranking: on the log size axis a cluster's median
# dash reaches this factor to either side of its synapse count, and its range
# is a line in this neutral grey.
_OM_OVERVIEW_DASH_FACTOR = 1.14
_OM_OVERVIEW_RANGE_COLOR = "0.7"


def _plot_om_cluster_overview(sizes, block_oms, names, shown, out_path, extra=""):
    """Where the examples stand among the synapse clusters: one column per
    cluster with a well-supported block, at its synapse count (log x), for
    the distribution of its OM over those blocks (`block_oms`, one array per
    cluster, every block one sample).

    Drawn like the per-run `_seeds` figures: the data value is a point in
    the statistics blue, here each cluster's peak OM, the quantity that
    ranks the examples, and the summary of the distribution is the black
    overlay, a dash at the median with a bar over the interquartile range
    (_TREND_LINE_COLOR); a thin grey line spans the full range down from
    the peak. `shown` flags the example clusters, whose peaks are larger
    with a black edge, as the OM-vs-lesion scatter marks its example block,
    and are named by `names`; the dashed line is chance (OM = 0). The legend
    sits above the axes with the cluster count as its title, and the figure
    has the lesion scatters' footprint and square axes box."""
    sizes, shown = np.asarray(sizes, float), np.asarray(shown, bool)
    low, q25, median, q75, peak = np.array(
        [np.percentile(values, [0, 25, 50, 75, 100]) for values in block_oms], dtype=float).T
    fig, ax = plt.subplots(figsize=_LESION_SCATTER_FIGSIZE)
    ax.axhline(0.0, color="0.6", linewidth=0.6, linestyle="--", zorder=1)
    ax.vlines(sizes, low, peak, color=_OM_OVERVIEW_RANGE_COLOR, linewidth=0.6, zorder=2)
    ax.vlines(sizes, q25, q75, color=_TREND_LINE_COLOR, linewidth=1.0, zorder=4)
    ax.hlines(median, sizes / _OM_OVERVIEW_DASH_FACTOR, sizes * _OM_OVERVIEW_DASH_FACTOR,
              color=_TREND_LINE_COLOR, linewidth=1.8, zorder=4)
    ax.scatter(sizes[~shown], peak[~shown], **_SCATTER_POINT_STYLE)
    ax.scatter(sizes[shown], peak[shown], **dict(
        _SCATTER_POINT_STYLE, s=_OM_SCATTER_HIGHLIGHT_SIZE, alpha=1.0, edgecolors="k",
        linewidths=0.8, zorder=5))
    # Names beside the peaks: the smallest example's to its left, the
    # others' to their right, so two neighboring examples keep their names.
    by_size = sorted(np.flatnonzero(shown), key=lambda index: sizes[index])
    for position, index in enumerate(by_size):
        left = position == 0 and len(by_size) > 1
        ax.annotate(names[index], (sizes[index], peak[index]),
                    xytext=(-6 if left else 6, 0), textcoords="offset points",
                    ha="right" if left else "left", va="center", fontsize=6)
    ax.set_xscale("log")
    ax.set_box_aspect(1)
    ax.set_xlabel("Synapses in the cluster", fontsize=8)
    ax.set_ylabel("OM over\nwell-supported blocks", fontsize=8)
    ax.tick_params(labelsize=_STAT_SCATTER_TICK_FONTSIZE)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(_STAT_SCATTER_MAX_TICKS, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_short_tick))
    ax.spines[["top", "right"]].set_visible(False)
    handles = [
        mpl.lines.Line2D([], [], marker="o", linestyle="none", color=_SCATTER_POINT_COLOR,
                         markeredgecolor="none", markersize=4.5, label="peak"),
        mpl.lines.Line2D([], [], marker="o", linestyle="none", color=_SCATTER_POINT_COLOR,
                         markeredgecolor="k", markeredgewidth=0.8, markersize=5.5,
                         label="example"),
        mpl.lines.Line2D([], [], color=_TREND_LINE_COLOR, linewidth=1.8, marker="|",
                         markersize=6, markeredgewidth=1.0, label="median, IQR"),
        mpl.lines.Line2D([], [], color=_OM_OVERVIEW_RANGE_COLOR, linewidth=0.6, label="range"),
    ]
    # The `_seeds` figures' legend: above the axes, the count as its title.
    _legend(ax, handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.0,
            ncol=2, columnspacing=0.8, handletextpad=0.3, fontsize=6, frameon=False,
            title=f"{sizes.size} synapse clusters", title_fontsize=6)
    fig.tight_layout()
    _save_fig(fig, out_path, extra=extra)


def _om_example_selection():
    """Data and choice of the OM examples of ANAME, shared by
    plot_overmembership_examples and the OM-vs-lesion scatter's highlight so
    the two cannot pick different clusters or blocks.

    Reads the fixed-k var-weighted assignment; expected counts are
    n_active_block * cluster_size_percent. Returns a dict with `ratios`
    (clusters x input x hidden observed/expected), `cluster_ids`, `expected`, `stable`
    (blocks shown), `supported` (blocks that rank), `select_min`, `ranked`,
    `chosen` (cluster indices), `tops` (each chosen cluster's deciding block:
    peak OM over supported blocks, over shown blocks for a forced cluster
    without one) and `vmax` (the shared upper color limit for OM = ratio - 1:
    the peak OM over the chosen clusters' well-supported blocks, over shown
    blocks for a forced cluster without one, at least 1).
    Cached ratios remain unchanged for count reconstruction and checking the
    OM ratio of the scatter point matched by identity; the displayed chance
    baseline is zero. Returns None
    with a printed reason when the cache is missing or nothing qualifies.
    """
    mod_info = _load_cluster_info_mod()
    if mod_info is None:
        print("  Skipped OM examples: modulation cluster cache not found.")
        return None
    entry = mod_info["modulation_all_var_weighted_unnormalized"]
    assignment_key = f"global_assignment_fixed_k{OVERMEMBERSHIP_EXAMPLE_FIXED_K}"
    assignment = entry.get(assignment_key)
    if (assignment is None or "n_active_block" not in assignment
            or assignment.get("fixed_k") != OVERMEMBERSHIP_EXAMPLE_FIXED_K):
        print(f"  Skipped OM examples: regenerate {assignment_key} with active-block counts.")
        return None
    ratios = np.asarray(assignment["om_stack"], dtype=float)
    cluster_ids = list(assignment["all_choice_order"])
    fractions = np.asarray(assignment["cluster_size_percent"], dtype=float)
    active = np.asarray(assignment["n_active_block"], dtype=float)
    if (ratios.ndim != 3 or ratios.shape != (len(cluster_ids), *active.shape)
            or active.ndim != 2 or fractions.shape != (len(cluster_ids),)
            or len(set(cluster_ids)) != len(cluster_ids)
            or not np.isfinite(ratios).all() or np.any(ratios < 0)
            or not np.isfinite(active).all() or np.any(active < 0)
            or not np.isfinite(fractions).all() or np.any(fractions <= 0)
            or not np.isclose(fractions.sum(), 1.0)):
        raise ValueError("Invalid OM example cache: counts, ratios and cluster IDs must align.")
    expected = active[None, :, :] * fractions[:, None, None]
    stable = expected >= OVERMEMBERSHIP_EXAMPLE_MIN_EXPECTED
    select_min = max(OVERMEMBERSHIP_EXAMPLE_SELECT_MIN_EXPECTED, OVERMEMBERSHIP_EXAMPLE_MIN_EXPECTED)
    supported = expected >= select_min
    unresponsive = assignment.get("unresponsive_mod_label")
    skip_ids = () if unresponsive is None else (unresponsive,)
    del mod_info, entry, assignment

    ranked = _ranked_om_clusters(ratios, np.where(supported, expected, np.nan), cluster_ids, skip_ids)
    if OVERMEMBERSHIP_EXAMPLE_CLUSTERS is None:
        chosen = ranked[:OVERMEMBERSHIP_EXAMPLE_N]
        if not chosen:
            print(f"  Skipped OM examples: no synapse cluster has a block with expected >= "
                  f"{select_min:g} synapses in {ANAME}.")
            return None
    else:
        chosen = []
        for cluster_id in OVERMEMBERSHIP_EXAMPLE_CLUSTERS:
            if cluster_id not in cluster_ids:
                print(f"  Skipped OM examples: synapse cluster C{cluster_id} not found in {ANAME}.")
                return None
            index = cluster_ids.index(cluster_id)
            if not stable[index].any():
                print(f"  Skipped OM examples: C{cluster_id} has no block with expected >= "
                      f"{OVERMEMBERSHIP_EXAMPLE_MIN_EXPECTED:g} synapses.")
                return None
            chosen.append(index)
    tops = [np.unravel_index(int(np.argmax(np.where(supported[index], ratios[index], -np.inf)))
                             if supported[index].any() else
                             int(np.argmax(np.where(stable[index], ratios[index], -np.inf))),
                             ratios[index].shape)
            for index in chosen]
    vmax = max(1.0, float(np.ceil(max(
        ratios[index][supported[index] if supported[index].any() else stable[index]].max()
        for index in chosen) - 1.0)))
    return {"ratios": ratios, "cluster_ids": cluster_ids, "expected": expected,
            "stable": stable, "supported": supported, "select_min": select_min,
            "ranked": ranked, "chosen": chosen, "tops": tops, "vmax": vmax}


def plot_overmembership_examples():
    """Show the synapse clusters with the strongest block enrichment as
    input-by-hidden block maps, one colored map with marginal bars per example.

    Reads global_assignment_fixed_k20: input, hidden and modulation use their
    fixed-k unnormalized clusterings, with variance weighting for modulation.
    Extra endpoint group k+1, when present, is the unresponsive class (U).
    Block OM is observed/expected - 1, with baseline 0. It measures synapse
    counts within endpoint-cluster blocks; the pooled G=100 pair statistic
    counts synapse pairs. Cached om_stack retains observed/expected so
    observed counts and the selected examples are unchanged.
    The null shuffles labels among surviving synapses, so expected counts are
    n_active_block * cluster_size_percent.

    The examples are OVERMEMBERSHIP_EXAMPLE_CLUSTERS, or with None the
    OVERMEMBERSHIP_EXAMPLE_N clusters with the highest well-supported block
    OM (_ranked_om_clusters), rather than hand-picked IDs that go stale when
    the run changes; the saved messages name the choices and the runners-up.
    They illustrate strong enrichment, not typical clusters; there is no
    block-level significance test in the example selection.
    Even these are diffuse in the L21e4 run: their most enriched blocks hold
    a few per cent of their synapses, and their structure is marginal (which
    neuron clusters they avoid or favor), which the sorted axes and bars show.
    The fixed k, the thresholds, the deciding block (the peak OM over
    well-supported blocks) and the axis order go to the saved message rather
    than onto the figure.

    Outputs, each name ending in the run's seed except the circle maps'
    keys, rank r = 1..N: `overmembership_examples_supported_<r>`, a block
    map of the blocks that rank the examples (expected >=
    OVERMEMBERSHIP_EXAMPLE_SELECT_MIN_EXPECTED synapses), each a cell colored
    by OM on a diverging scale centered on chance (_om_block_cmap_norm), the
    deciding block ringed in black as in the OM-vs-lesion scatter. Thinner
    blocks, whose ratios rest on a handful of synapses, are not drawn, and
    neither are the input and hidden clusters left without a block; the map
    is filled with _OM_BLANK_COLOR behind the cells, so grey is a block that
    is not assessed and white a block at chance. The input and hidden
    clusters are sorted by the example's observed/expected over their
    counted blocks (expected >= OVERMEMBERSHIP_EXAMPLE_MIN_EXPECTED; zero-
    expectation blocks, and with them U and very small neuron clusters, never
    count), most enriched first (_om_axis_order); the bars above and to the
    right of the map show that log2 ratio (_marginal_enrichment) on one
    symmetric axis, with ticks labelled as ratios (chance 1), so the thin
    blocks' trend stays in the bars. The axes carry no cluster names; the
    saved message lists each axis in its drawn order. An example without a
    well-supported block (possible only for a forced cluster) is skipped.
    The examples come from ANAME, and so does the OM-vs-lesion scatter
    (_om_example_run), unlike most lesion figures, so its points
    include the example clusters. All examples share one color scale, whose
    upper limit is their peak OM over well-supported blocks, and one
    marginal bar axis; the scale is saved once as
    `overmembership_examples_colorbar` (chance OM = 0 marked). Until
    2026-11-10 `overmembership_examples_dots_<r>` also drew the thin blocks,
    as smaller squares; their saturated colors drew the eye to the least
    reliable ratios, and those maps were removed.

    Each example is also saved as `overmembership_examples_circles_<r>`, a
    reading aid for what over-membership is: a few of its blocks as two
    circles each, a black ring for the expected synapse count, the same size
    in every cell and both figures, and a grey disc whose area is
    observed/expected times the ring's, so a disc beyond its ring is
    enrichment, one inside it depletion and a ring alone a block without a
    synapse (_plot_om_circle_map; one grey, no color scale, no marginal
    bars). The cells are those of the input and hidden clusters of the
    example's OVERMEMBERSHIP_CIRCLE_N_BLOCKS most enriched and most depleted
    well-supported blocks and of as many most enriched thin ones, which
    expect fewer synapses than the ranking threshold (_om_circle_clusters),
    in enrichment order as in the block map. A thin block's ring is dashed;
    a cell expecting fewer than OVERMEMBERSHIP_EXAMPLE_MIN_EXPECTED synapses
    stays empty and the deciding block is framed in the block maps' color of
    its OM (for example 1 the color of the scatter's example block, the same
    block). These are the example's most extreme blocks, a fraction of its
    synapses that the saved message states. With legends on, two keys are
    saved (_save_om_circle_legends):
    `overmembership_examples_circles_legend_symbols` for the marks and
    `overmembership_examples_circles_legend_om`, which defines OM and shows
    it at half, one and two times the expected count.

    `overmembership_examples_overview` places the examples among the other
    synapse clusters: every cluster with a well-supported block as a column
    at its synapse count, showing the distribution of its OM over those
    blocks: the peak that ranks the examples as a point, the median and
    interquartile range as the black overlay and the full range as a grey
    line (_plot_om_cluster_overview); the examples' peaks are ringed in
    black and named. A cluster's peak is the upper end of its
    own distribution, and the range widens with the number of blocks a
    cluster has, so the peak alone favors clusters with many. The examples
    are the top of that ranking, not typical clusters: in the L21e4 run most
    synapses lie in two large clusters whose highest OM is near 1, and most
    small clusters have no enriched well-supported block at all, their
    synapses lying in blocks too thin to assess.
    The full cluster cache can be several GB; run on an allocated compute node.
    """
    selection = _om_example_selection()
    if selection is None:
        return
    ratios, cluster_ids, expected = (selection[key] for key in ("ratios", "cluster_ids", "expected"))
    stable, supported, select_min = (selection[key] for key in ("stable", "supported", "select_min"))
    ranked, chosen, vmax = selection["ranked"], selection["chosen"], selection["vmax"]
    # Peak OM over well-supported blocks of every ranked candidate, for the
    # saved messages (runners-up after the chosen examples).
    peaks = [(float(np.max(np.where(supported[index], ratios[index], -np.inf))) - 1.0, cluster_ids[index])
             for index in ranked]
    runners = ", ".join([f"C{cid} {peak:.1f}" for peak, cid in peaks
                         if cid not in {cluster_ids[index] for index in chosen}][:3])

    def _labels(indices):
        return ["U" if index == OVERMEMBERSHIP_EXAMPLE_FIXED_K else f"C{index + 1}"
                for index in indices]

    _ensure_out_dir()
    # One color scale (selection["vmax"]) and one marginal bar axis across
    # the examples.
    observed = ratios * expected
    doublings = [abs(value) for index in chosen for axis in (1, 0)
                 for value in _marginal_enrichment(observed[index], expected[index], stable[index], axis)
                 if np.isfinite(value)]
    margin_limit = max(_OVERMEMBERSHIP_MARGIN_MIN_DOUBLINGS, float(np.ceil(max(doublings, default=0.0))))
    circle_maps = []
    for rank, (cluster_index, top) in enumerate(zip(chosen, selection["tops"]), start=1):
        cluster_id = cluster_ids[cluster_index]
        ratio, counted = ratios[cluster_index], stable[cluster_index]
        if not supported[cluster_index][top]:
            print(f"  Skipped overmembership_examples_supported_{rank}: C{cluster_id} has no "
                  f"block expecting >= {select_min:g} synapses.")
            continue
        # Clusters in enrichment order over their counted blocks, most
        # enriched at the top left.
        order_input = _om_axis_order(observed[cluster_index], expected[cluster_index], counted,
                                     np.nonzero(counted.any(axis=1))[0], axis=1)
        order_hidden = _om_axis_order(observed[cluster_index], expected[cluster_index], counted,
                                      np.nonzero(counted.any(axis=0))[0], axis=0)
        # The circle map: the clusters of the most extreme well-supported
        # blocks and of the most enriched thin ones, in the same order.
        circle_input, circle_hidden = _om_circle_clusters(
            ratio, expected[cluster_index], supported[cluster_index], counted, top)
        circle_maps.append((rank, cluster_index, top,
                            [i for i in order_input if i in circle_input],
                            [j for j in order_hidden if j in circle_hidden]))
        # The block map keeps the clusters with a well-supported block.
        order_input = [i for i in order_input if supported[cluster_index][i].any()]
        order_hidden = [j for j in order_hidden if supported[cluster_index][:, j].any()]
        grid = np.ix_(order_input, order_hidden)
        sub_shown, sub_counted = supported[cluster_index][grid], counted[grid]
        input_names, hidden_names = _labels(order_input), _labels(order_hidden)
        # `top` is the deciding block (_om_example_selection), the one the
        # OM-vs-lesion scatter highlights; it is ringed and named.
        share = expected[cluster_index][supported[cluster_index]].sum() / expected[cluster_index][counted].sum()
        _plot_om_block_map(
            ratio[grid], sub_shown, sub_counted, observed[cluster_index][grid],
            expected[cluster_index][grid], vmax, margin_limit,
            (order_input.index(top[0]), order_hidden.index(top[1])),
            f"Synapse cluster C{cluster_id}",
            _multitask_out(f"overmembership_examples_supported_{rank}.png", ANAME),
            extra=(f"  ({ANAME}; fixed k={OVERMEMBERSHIP_EXAMPLE_FIXED_K}; var-weighted "
                   f"unnormalized modulation; unnormalized input/hidden) example {rank}: synapse "
                   f"cluster C{cluster_id}: the {int(sub_shown.sum())} blocks expecting >= "
                   f"{select_min:g} synapses ({share:.0%} of the cluster's expected synapses in "
                   f"blocks expecting >= {OVERMEMBERSHIP_EXAMPLE_MIN_EXPECTED:g}); cell color = "
                   f"OM (observed/expected - 1), diverging about chance, saturating above "
                   f"{vmax:g}; grey: block not assessed (expected < {select_min:g}); black ring: "
                   f"deciding block; axes sorted by observed/expected over the blocks expecting "
                   f">= {OVERMEMBERSHIP_EXAMPLE_MIN_EXPECTED:g}, input {', '.join(input_names)}; "
                   f"hidden {', '.join(hidden_names)}; marginal bars log2(observed/expected) over "
                   f"those blocks on +-{margin_limit:g} doublings; peak OM {ratio[top] - 1.0:.2f} "
                   f"at input {_labels([top[0]])[0]} / hidden {_labels([top[1]])[0]} "
                   f"({observed[cluster_index][top]:.0f} observed / "
                   f"{expected[cluster_index][top]:.2f} expected; blocks with expected >= "
                   f"{select_min:g} rank the examples)"
                   + (f"; runners-up: {runners}" if runners else "")))
    # One ring size for every circle map: the largest drawn disc fills its cell.
    largest = max((ratios[index][np.ix_(rows, cols)][stable[index][np.ix_(rows, cols)]].max()
                   for _, index, _, rows, cols in circle_maps), default=1.0)
    ring_radius = _OM_CIRCLE_MAX_RADIUS / np.sqrt(max(1.0, float(largest)))
    # The frame of each deciding block takes the block maps' color of its OM;
    # for example 1 that is the color of the scatter's "Example block".
    frame_cmap, frame_norm = _om_block_cmap_norm(vmax)
    for rank, cluster_index, top, rows, cols in circle_maps:
        grid = np.ix_(rows, cols)
        shown = stable[cluster_index][grid]
        thin = shown & ~supported[cluster_index][grid]
        drawn_ratio = ratios[cluster_index][grid]
        drawn_observed = observed[cluster_index][grid][shown].sum()
        _plot_om_circle_map(
            drawn_ratio, shown, thin, ring_radius, (rows.index(top[0]), cols.index(top[1])),
            f"Synapse cluster C{cluster_ids[cluster_index]}",
            _multitask_out(f"overmembership_examples_circles_{rank}.png", ANAME),
            frame_color=frame_cmap(frame_norm(
                float(ratios[cluster_index][top[0], top[1]]) - 1.0)),
            extra=(f"  ({ANAME}) example {rank}: synapse cluster C{cluster_ids[cluster_index]}, "
                   f"the clusters of its {OVERMEMBERSHIP_CIRCLE_N_BLOCKS} most enriched and "
                   f"{OVERMEMBERSHIP_CIRCLE_N_BLOCKS} most depleted blocks expecting >= "
                   f"{select_min:g} synapses and of its {OVERMEMBERSHIP_CIRCLE_N_BLOCKS} most "
                   f"enriched thinner ones: input {', '.join(_labels(rows))}; hidden "
                   f"{', '.join(_labels(cols))}; {int(shown.sum())}/{shown.size} blocks drawn "
                   f"({int(thin.sum())} with a dashed ring, expecting "
                   f"{OVERMEMBERSHIP_EXAMPLE_MIN_EXPECTED:g} to {select_min:g} synapses; those "
                   f"expecting fewer stay empty), holding "
                   f"{drawn_observed / observed[cluster_index].sum():.0%} of the cluster's "
                   f"synapses; ring: expected count, disc area: observed/expected "
                   f"({drawn_ratio[shown].min():.2f} to {drawn_ratio[shown].max():.2f}); "
                   f"framed in its block-map color: deciding block"))
    if circle_maps:
        _save_om_circle_legends(select_min)
    # Every ranked cluster, by size and by the peak OM that ranks it. A
    # cluster's size is its expected count summed over the blocks.
    sizes = [float(expected[index].sum()) for index in ranked]
    shown = [index in chosen for index in ranked]
    block_oms = [ratios[index][supported[index]] - 1.0 for index in ranked]
    ranking = ", ".join(
        f"C{cid} peak {peak:.2f}, median {np.median(values):.2f}, IQR "
        f"{np.percentile(values, 25):.2f} to {np.percentile(values, 75):.2f} "
        f"({values.size} blocks, {size:.0f} synapses)"
        for (peak, cid), size, values in zip(peaks, sizes, block_oms))
    n_unranked = len(cluster_ids) - len(ranked)
    _plot_om_cluster_overview(
        sizes, block_oms, [f"C{cid}" for _, cid in peaks], shown,
        _multitask_out("overmembership_examples_overview.png", ANAME),
        extra=(f"  ({ANAME}) {len(ranked)} synapse clusters with a block expecting >= "
               f"{select_min:g} synapses ({n_unranked} without one or unresponsive left out); "
               f"OM over those blocks, each block one sample: {ranking}; "
               f"{int(np.sum(np.array([p for p, _ in peaks]) > 0))} peaks above chance; "
               f"examples ringed"))
    ticks = sorted({-1.0, 0.0, vmax / 2, vmax})
    cmap, norm = _om_block_cmap_norm(vmax)
    _save_standalone_colorbar(
        _multitask_out("overmembership_examples_colorbar.png", ANAME),
        cmap=cmap, norm=norm, ticks=ticks,
        ticklabels=[f"{tick:g}" for tick in ticks], label="OM (observed / expected − 1)",
        **_VERTICAL_COLORBAR_STYLE)


# ─── Figure: Lesion heatmap ──────────────────────────────────────────────────
# Drawn from the run of the OM example panels (_om_example_run).

# Synapse intervention drawn in the lesion heatmap, and read by its cluster-size
# companion, every modulation tuning-vs-lesion figure and the modulation side
# of causal-vs-activity. The synapse clusters of the task-specificity and
# task-sharing figures (lesion_plot.py's TASK_SPECIFICITY_MOD_MODE) and the
# synapse column of state_space_vs_lesion (state_space_vs_lesion.py's
# SYNAPSE_LESION_MODE) are computed with the same mode; their tests check the
# constants agree. freeze_M keeps W and holds the selected synapses'
# modulation at its initial value, so the panel measures what their
# plasticity contributes. The OM-vs-lesion scatter and its cohort view read
# the same mode (OM_LESION_MODE is this constant). zero_W (W <- 0) stays in
# the same caches for plasticity share, which compares the two modes. Both
# modes lesion the same synapse clusters.
LESION_HEATMAP_MODE = "freeze_M"
_LESION_HEATMAP_MOD_KEY = f"modulation_all_var_weighted_unnormalized__{LESION_HEATMAP_MODE}"


def _load_lesion_results(aname):
    """Load the lesion/prune results pickle of the run `aname`."""
    pkl_path = LESION_PERF_ROOT / aname / f"lesion_prune_results_{aname}.pkl"
    if not pkl_path.exists():
        return None
    return load_lesion_pickle(pkl_path)


def plot_lesion_heatmap():
    """Plot cached random-control-adjusted effects for unnormalized clusters.

    Two task-by-cluster panels: hidden neuron clusters (post, from
    lesion_unnorm) above modulation clusters from
    modulation_all_var_weighted_unnormalized__freeze_M. The input (pre) effects
    saved in the same cache are not drawn. The modulation panel freezes the
    selected synapses' M at its initial value and keeps W
    (LESION_HEATMAP_MODE); a cache without freeze_M effects is skipped, never
    replaced by zero_W.

    lesion_plot.py computes random_acc - cluster_acc. Positive values mean the
    targeted lesion impairs accuracy more than the size-matched random control.
    This renderer selects columns, aligns task rows and multiplies by 100 to
    show accuracy percentage points; it does not recompute effects or tests.
    Each panel retains its own cluster identities. C21 is displayed as U for
    the fixed-k=20 results. Both share a symmetric color scale, with the
    colorbar saved separately. The run is that of the OM example panels
    (_om_example_run), so a modulation column here and the synapse cluster of
    that number there are the same synapses.
    """
    _ensure_out_dir()
    run_dir, aname = _om_example_run()
    path = run_dir / f"normalized_lesion_effects_{aname}.pkl"
    data = _load_pkl_or_skip(path, "Run multiple_task/lesion_plot.py first.")
    if data is None:
        return

    try:
        data = normalize_lesion_cache(data)
        require_current_variance_result(data, path)
        if data["schema_version"] != 1 or data["aname"] != aname:
            raise ValueError("normalized-effect cache version/run does not match")
        hidden = data["entries"]["lesion_unnorm"]
        modulation = data["entries"][_LESION_HEATMAP_MOD_KEY]
        if modulation.get("mod_lesion_mode", LESION_HEATMAP_MODE) != LESION_HEATMAP_MODE:
            raise ValueError(f"modulation heatmap requires {LESION_HEATMAP_MODE} effects")
        for entry in (hidden, modulation):
            if entry["definition"] != "random_minus_lesion" or entry["units"] != "fraction":
                raise ValueError("unexpected effect definition or units")
            if np.shape(entry["effect"]) != (len(entry["tasks"]), len(entry["conditions"])):
                raise ValueError("effect axes do not match saved labels")
            if (len(set(entry["tasks"])) != len(entry["tasks"])
                    or len(set(entry["conditions"])) != len(entry["conditions"])):
                raise ValueError("duplicate task or cluster labels")
        all_tasks = hidden["tasks"]
        if set(all_tasks) != set(modulation["tasks"]):
            raise ValueError("hidden and modulation task sets differ")
        post_idx = [index for index, name in enumerate(hidden["conditions"]) if name.startswith("post_c")]
        mod_idx = [index for index, name in enumerate(modulation["conditions"]) if name.startswith("mod_c")]
        if not post_idx or not mod_idx:
            raise ValueError("missing saved hidden or modulation cluster effects")
        mod_rows = [modulation["tasks"].index(task) for task in all_tasks]
        effect_post = np.asarray(hidden["effect"], dtype=float)[:, post_idx] * 100
        effect_mod = np.asarray(modulation["effect"], dtype=float)[np.ix_(mod_rows, mod_idx)] * 100
        if not all(np.isfinite(effect).all() for effect in (effect_post, effect_mod)):
            raise ValueError("non-finite saved effect values")
        post_labels = ["C" + hidden["conditions"][index].removeprefix("post_c") for index in post_idx]
        mod_labels = ["C" + modulation["conditions"][index].removeprefix("mod_c") for index in mod_idx]
    except (KeyError, TypeError, ValueError) as error:
        print(f"  Skipped: incompatible {path.name} ({error}). Run multiple_task/lesion_plot.py again.")
        return

    all_tasks_display = [_TASK_DISPLAY.get(task, task) for task in all_tasks]
    vmax = max(np.abs(effect_post).max(), np.abs(effect_mod).max(), 1e-6)

    fig, axes = plt.subplots(
        2, 1, figsize=(6, 5.5),
        gridspec_kw={"height_ratios": [1, 1], "hspace": 0.1},
    )

    panels = [
        (axes[0], effect_post, post_labels),
        (axes[1], effect_mod, mod_labels),
    ]

    for idx, (ax, effect, cluster_labels) in enumerate(panels):
        cluster_labels = ["U" if label == "C21" else label for label in cluster_labels]
        sns.heatmap(
            effect, ax=ax, cmap="RdBu_r", center=0,
            vmin=-vmax, vmax=vmax,
            xticklabels=cluster_labels,
            yticklabels=all_tasks_display,
            cbar=False,
        )
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelsize=6, rotation=0)
        ax.tick_params(axis="x", labelsize=6)
        if idx < len(panels) - 1:
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Cluster", fontsize=8)

        # Color each task tick label's background by its computation-category motif
        _color_motif_ticklabels(ax, all_tasks, axis="y")

    # Ticks every 30, symmetric around 0, within [-vmax, vmax]
    _tick_max = int(np.floor(vmax / 30.0)) * 30
    _ticks = np.arange(-_tick_max, _tick_max + 1, 30)
    out_path = _multitask_out("lesion_heatmap_unnorm.png", aname)
    _save_fig(fig, out_path, extra=f"  (modulation lesion: {LESION_HEATMAP_MODE})")
    _save_standalone_colorbar(
        _multitask_out("lesion_heatmap_unnorm_colorbar.png", aname),
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        ticks=_ticks,
        ticklabels=[f"{t:.0f}" for t in _ticks],
        label="Normalized effect (%)",
        **_VERTICAL_COLORBAR_STYLE,
    )


def plot_lesion_cluster_sizes():
    """
    Figure: relative sizes of the hidden and modulation clusters in the lesion
    heatmap (plot_lesion_heatmap), as two bar panels retaining their column order:

        Top    — hidden (post) neuron clusters from the unnormalized
                 clustering: % of all hidden neurons per cluster
        Bottom — var-weighted-unnormalized modulation (synapse) clusters from
                 the freeze_M result (LESION_HEATMAP_MODE), matching the
                 heatmap: % of all clustered synapses per cluster

    Read hidden counts from saved lesion_units and compute modulation counts
    from the saved memberships of that same entry. Percentages are calculated
    here using each panel's summed counts; no lesion effects or significance
    tests are fitted.
    The input clusters, which the heatmap does not draw either, have no size
    panel. Numberings are
    independent and displayed as C1..Cn; unlike the heatmap, C21 is not relabeled
    U in this figure. Percentages use log y axes; zero-size clusters are labeled
    0% without a bar. Sizes provide context for interpreting lesion effects.
    """
    _ensure_out_dir()
    _, aname = _om_example_run()
    data = _load_lesion_results(aname)
    if data is None:
        print("  Skipped: lesion results not found. Run lesion.py first.")
        return

    # Top: hidden (post) cluster sizes, in the heatmap's column order
    lu = data["lesion_unnorm"].get("lesion_units", {})
    comb_names = data["lesion_unnorm"]["all_comb_names_lesion"]
    post_names = [n for n in comb_names if n.startswith("post_c")]
    if not post_names or any(n not in lu for n in post_names):
        print("  Skipped: lesion_units missing for hidden clusters.")
        return
    hid_sizes = np.array([lu[n] for n in post_names], float)

    # Bottom: var-weighted modulation cluster sizes (sorted ids = heatmap order)
    mod_entry = data["mod_lesion"].get(_LESION_HEATMAP_MOD_KEY)
    if mod_entry is None:
        print(f"  Skipped: var-weighted {LESION_HEATMAP_MODE} lesion entry not found.")
        return
    if mod_entry.get("mod_lesion_mode", LESION_HEATMAP_MODE) != LESION_HEATMAP_MODE:
        print(f"  Skipped: modulation cluster sizes require a {LESION_HEATMAP_MODE} lesion entry.")
        return
    col_clusters = mod_entry["mod_col_clusters"]
    mod_sizes = np.array([len(col_clusters[c]) for c in sorted(col_clusters)],
                         float)

    panels = [
        (hid_sizes, f"Hidden neuron clusters (n = {int(hid_sizes.sum())} neurons)"),
        (mod_sizes, f"Modulation clusters (n = {int(mod_sizes.sum())} synapses)"),
    ]
    if any(not np.isfinite(sizes).all() or np.any(sizes < 0) or sizes.sum() <= 0
           for sizes, _ in panels):
        print("  Skipped: cluster sizes must be nonnegative with positive totals.")
        return
    fig, axes = plt.subplots(2, 1, figsize=(6, 3.6), sharex=False)
    for ax, (sizes, title) in zip(axes, panels):
        pct = sizes / sizes.sum() * 100
        xs = np.arange(len(pct))
        positive = pct > 0
        ax.bar(xs[positive], pct[positive], color="#4682b4", edgecolor="k",
               linewidth=0.4, width=0.7)
        ax.set_yscale("log")
        ax.set_ylim(pct[positive].min() * 0.5, pct[positive].max() * 1.4)
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:g}"))
        for index in xs[~positive]:
            ax.text(index, 0.04, "0%", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=6)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"C{i + 1}" for i in xs], fontsize=6)
        ax.set_ylabel("Cluster size (%)\n(log scale)", fontsize=8)
        ax.set_title(title, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    axes[1].set_xlabel("Cluster", fontsize=8)

    fig.tight_layout()
    _save_fig(fig, _multitask_out("lesion_cluster_sizes.png", aname))


# ─── Figure: OM vs lesion ────────────────────────────────────────────────────

def _saved_om_rank_association(entry, side="less"):
    """Validate cached rank/permutation identity without recomputing statistics."""
    association = entry["association"]
    if (association["statistic"] != "spearman" or association["side"] != side
            or association["permutation_unit"] != "modulation_cluster_footprint"):
        raise ValueError(f"OM scatter requires a {side}-sided Spearman cluster permutation")
    rho, probability = float(association["rho"]), float(association["p_perm"])
    n_perm, n_clusters = int(association["n_perm"]), int(association["n_clusters"])
    if (n_perm < 1 or n_clusters < (1 if side == "less" else 0)
            or not (np.isnan(rho) or np.isfinite(rho) and -1 <= rho <= 1)
            or not (np.isnan(probability) or np.isfinite(probability) and 0 <= probability <= 1)
            or np.isfinite(probability) and (not np.isfinite(rho) or n_clusters < 2)):
        raise ValueError("Invalid cached Spearman correlation or permutation metadata")
    return {"rho": rho, "p_perm": probability, "n_perm": n_perm, "n_clusters": n_clusters}


def _saved_om_medians(entry, x, lower=0.0, upper=np.inf):
    """Validate saved bin summaries against one panel's retained points."""
    medians = entry["binned_medians"]
    if x.size == 0 and medians is None:
        return None
    bin_x, bin_y = np.asarray(medians["x"], float), np.asarray(medians["y"], float)
    counts = np.asarray(medians["counts"])
    if (medians["method"] != "quantile" or bin_x.ndim != 1 or bin_x.size == 0
            or bin_y.shape != bin_x.shape or counts.shape != bin_x.shape
            or not np.issubdtype(counts.dtype, np.integer) or np.any(counts <= 0)
            or counts.sum() != x.size
            or not np.isfinite(bin_x).all() or not np.isfinite(bin_y).all()
            or np.any(bin_y < lower) or np.any(bin_y > upper) or np.any(np.diff(bin_x) <= 0)
            or np.any(bin_x < x.min()) or np.any(bin_x > x.max())):
        raise ValueError("Invalid saved quantile-bin medians")
    return {"x": bin_x, "y": bin_y, "counts": counts}


# Intervention shown in the OM-vs-lesion scatter and its cohort view: the
# lesion heatmap's freeze_M, so every synapse-lesion figure reads one
# intervention, except plasticity share, which compares the two modes by
# definition. The scatter read zero_W (selected synaptic weights set to
# zero) until 2026-11-08; both modes stay in the same caches.
OM_LESION_MODE = LESION_HEATMAP_MODE


def _om_example_run():
    """(post-processing directory, run name) of the lesion figures that name
    clusters of the OM example panels: the lesion heatmap, its cluster sizes
    and the OM-vs-lesion scatter.

    They read ANAME, the run of the OM example panels
    (overmembership_examples_supported_*), so the run-specific cluster IDs
    refer to the same clusters. Other single-run lesion figures read
    LESION_ANAME. At L2=1e-4 the designated seeds are 427 and 921,
    respectively; either selection can fall back to another cached run.
    om_vs_lesion_seeds instead pools eligible sibling runs in the cohort.
    """
    return LESION_NORM_ROOT / ANAME, ANAME


# The scatter's highlighted point (example 1's deciding block) is drawn this
# much larger than the others, with a black ring.
_OM_SCATTER_HIGHLIGHT_SIZE = 46


def _om_scatter_highlight(om_vals, aname, point_ids=None):
    """The scatter point that is the deciding block of overmembership_examples_supported_1
    (its most enriched supported input x hidden block), or None with a note.

    Only possible because the scatter and the examples share a run
    (_om_example_run); a scatter of another run returns None. Match by the
    saved (mod cluster, input cluster, hidden cluster) identity, with all
    labels 1-based. Repeated OM values are harmless. The matched point's
    cached ratio must also agree with the current example, as a consistency
    check; the ratio is never used to find the point. Missing identities in
    older caches, ambiguous identities or a changed ratio skip the highlight
    with a note. Returns
    {"point", "om", "cluster_id", "input", "hidden", "vmax"}, with `om`
    shifted to ratio - 1 for display, the input/hidden clusters 1-based, and
    `vmax` the examples' upper color limit on that same zero-baseline scale.
    """
    if aname != ANAME:
        print(f"  Note: no example block highlighted ({aname} is not the OM examples' run {ANAME}).")
        return None
    if point_ids is None:
        print("  Note: no example block highlighted: cache lacks point_ids. "
              "Rerun multiple_task/lesion_plot.py to save block identities.")
        return None
    selection = _om_example_selection()
    if selection is None:
        return None
    index, (row, column) = selection["chosen"][0], selection["tops"][0]
    value = selection["ratios"][index][row, column]
    cluster_id = selection["cluster_ids"][index]
    identity = (int(cluster_id), int(row) + 1, int(column) + 1)
    hits = np.flatnonzero(np.all(np.asarray(point_ids) == identity, axis=1))
    if hits.size != 1:
        print(f"  Note: example block C{cluster_id} (input C{row + 1}, hidden C{column + 1}, "
              f"identity {identity}) matches {hits.size} scatter points; not highlighted.")
        return None
    point = int(hits[0])
    if not np.isclose(om_vals[point], value, rtol=1e-12, atol=1e-12):
        print(f"  Note: example block {identity} has a different cached OM ratio "
              "from the current example; not highlighted. Rerun multiple_task/lesion_plot.py.")
        return None
    return {"point": point, "om": float(value) - 1.0, "cluster_id": cluster_id,
            "input": int(row) + 1, "hidden": int(column) + 1, "vmax": selection["vmax"]}


def _load_om_lesion_scatter(run_dir=None, aname=None, *, require_profile_correlation=False):
    """Load the saved OM_LESION_MODE scatter, Spearman test and bin medians,
    without fitting, of run `aname` from its post-processing directory
    `run_dir` (default: LESION_ANAME in LESION_NORM_DIR). Cached `om_vals`
    and bin x coordinates retain observed/expected; plotting subtracts one
    to express block OM with a zero chance baseline. The two-panel scatter
    and cohort figures require the additive Pearson task-profile entry;
    callers requesting only L1 can still read older schema-v2 caches. Optional
    point_ids are unique positive integer triples (mod, input, hidden) aligned
    with the original point arrays, including undefined Pearson values.
    Missing IDs disable highlighting, without invalidating saved statistics.
    """
    run_dir = LESION_NORM_DIR if run_dir is None else Path(run_dir)
    aname = LESION_ANAME if aname is None else aname
    tag = "var-weighted-unnormalized"
    mode_tag = OM_LESION_MODE.replace("_", "-")
    candidates = ((f"om_vs_lesion_diff_{tag}_combined_unnorm_{aname}.pkl", True),
                  (f"om_vs_lesion_diff_{tag}_{mode_tag}_unnorm_{aname}.pkl", False))
    for filename, combined in candidates:
        path = resolve_lesion_cache_path(run_dir / filename)
        if not path.exists():
            continue
        try:
            saved = load_lesion_pickle(path)
            base_key = saved["base_key"] if combined else saved["mod_type_key"]
            if (base_key != "modulation_all_var_weighted_unnormalized"
                    or saved["variant"] != "unnorm" or saved.get("aname", aname) != aname):
                raise ValueError("OM cache belongs to a different run or variant")
            if saved.get("y_definition") != "task-profile L1/T: mean_t |mod_effect(t) - combined_effect(t)|":
                raise ValueError("OM cache does not describe task-profile L1/T distance")
            if saved.get("schema_version") != 2:
                raise ValueError("Legacy OM cache; rerun lesion_plot.py for Spearman and bin medians")
            if combined:
                entry = saved["mode_data"][OM_LESION_MODE]
            else:
                if saved["mod_lesion_mode"] != OM_LESION_MODE:
                    raise ValueError("OM cache uses a different lesion mode")
                entry = saved
            association = _saved_om_rank_association(entry)
            om_vals = np.asarray(entry["om_vals"], dtype=float)
            lesion_diffs = np.asarray(entry["lesion_diffs"], dtype=float)
            if (om_vals.ndim != 1 or om_vals.shape != lesion_diffs.shape or om_vals.size < 2
                    or not np.isfinite(om_vals).all() or not np.isfinite(lesion_diffs).all()
                    or np.any(om_vals < 0) or np.any(lesion_diffs < 0)):
                raise ValueError("invalid saved OM scatter coordinates")
            point_ids = entry.get("point_ids")
            if point_ids is not None:
                point_ids = np.asarray(point_ids)
                if (point_ids.shape != (om_vals.size, 3)
                        or not np.issubdtype(point_ids.dtype, np.integer)
                        or np.any(point_ids < 1)
                        or len(np.unique(point_ids, axis=0)) != om_vals.size):
                    raise ValueError("Invalid OM point_ids: expected unique 1-based integer triples")
            medians = _saved_om_medians(entry, om_vals)
            correlation = None
            if "profile_correlation" in entry:
                corr = entry["profile_correlation"]
                values = np.asarray(corr["values"], float)
                valid = np.isfinite(values)
                if (corr["definition"] != "Pearson correlation across tasks"
                        or values.shape != om_vals.shape or np.isinf(values).any()
                        or np.any(np.abs(values[valid]) > 1)
                        or corr["n_excluded"] != int((~valid).sum())):
                    raise ValueError("Invalid saved Pearson task-profile correlations")
                correlation = {
                    "values": values, "n_excluded": corr["n_excluded"],
                    **_saved_om_rank_association(corr, side="greater"),
                    "binned_medians": _saved_om_medians(corr, om_vals[valid], -1.0, 1.0),
                }
            elif require_profile_correlation:
                raise ValueError("Missing Pearson task-profile panel; rerun lesion_plot.py")
            min_expected = float(saved["min_expected"])
            if not np.isfinite(min_expected) or min_expected < 0:
                raise ValueError("invalid saved OM threshold")
            return {"om_vals": om_vals, "lesion_diffs": lesion_diffs, **association,
                    "point_ids": point_ids,
                    "binned_medians": medians, "profile_correlation": correlation,
                    "min_expected": min_expected, "path": path, "mode": OM_LESION_MODE}
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"  Note: incompatible {path.name}: {error}.")
    print(f"  Skipped: no complete saved OM scatter/statistics for {aname}. "
          "Run multiple_task/lesion_plot.py again.")
    return None


def plot_om_vs_lesion():
    """Replot OM versus lesion-profile L1 distance and Pearson similarity.

    The sample set and min_expected threshold come from lesion_plot's cache.
    The coordinates, tests and medians are read from that cache without
    recomputation. The example highlight separately reads the current cluster
    cache to match its block identity and check the saved OM ratio. The
    scatter uses OM_LESION_MODE, the lesion heatmap's freeze_M.
    Its x values and bin x coordinates are the cached observed/expected
    ratios minus one, giving block OM a zero chance baseline, as in the
    example block maps. This translation preserves the saved Spearman
    statistic and permutation p. Left: mean absolute differences over tasks
    (L1/T), retaining overall effect magnitude. Right: Pearson correlation
    across tasks, removing each vector's mean and scale; constant profiles
    are omitted, never assigned zero correlation. The OM association is
    Spearman in BOTH panels, with whole-footprint permutation toward negative
    rho for distance and positive rho for similarity. Median connectors are
    descriptive. The two-panel figure requires cached statistics for both.

    NOTE the run: _om_example_run, i.e. ANAME (the clustering example, the
    OM example panels' run, which the lesion heatmap and its cluster sizes
    read too), NOT LESION_ANAME like most lesion figures.
    Because the two share that run, the deciding block of
    overmembership_examples_supported_1 (its most enriched supported block) is
    one of the scatter's points; it is drawn on top in the color the
    examples' block maps give its OM, with a black ring (_om_scatter_highlight).
    Each panel has the axes box of the single-panel lesion scatters
    (_LESION_SCATTER_BOX_INCHES; the figure is sized to hold them).
    """
    _ensure_out_dir()
    run_dir, aname = _om_example_run()
    saved = _load_om_lesion_scatter(run_dir, aname, require_profile_correlation=True)
    if saved is None:
        return
    om_vals, lesion_diffs = saved["om_vals"] - 1.0, saved["lesion_diffs"]
    correlation = saved["profile_correlation"]
    highlight = _om_scatter_highlight(saved["om_vals"], aname, saved["point_ids"])
    width, height = _LESION_SCATTER_FIGSIZE
    fig, axes = plt.subplots(1, 2, figsize=(2 * width + 0.4, height), sharex=True)
    panels = ((saved, lesion_diffs, "Lesion-effect\ndistance (L1)", "less"),
              (correlation, correlation["values"], "Task-profile similarity\n(Pearson r)", "greater"))
    for ax, (panel, values, ylabel, side) in zip(axes, panels):
        medians, handles = panel["binned_medians"], []
        if medians is not None:
            median_line, = ax.plot(medians["x"] - 1.0, medians["y"], "o-", markersize=3.5,
                                  label="Binned median", **_TREND_LINE_STYLE)
            handles.append(median_line)
        if highlight is not None and np.isfinite(values[highlight["point"]]):
            cmap, norm = _om_block_cmap_norm(highlight["vmax"])
            color = cmap(norm(highlight["om"]))
            point = highlight["point"]
            ax.scatter([om_vals[point]], [values[point]], s=_OM_SCATTER_HIGHLIGHT_SIZE,
                       color=color, edgecolors="k", linewidths=0.8, zorder=5)
            handles.append(mpl.lines.Line2D([], [], marker="o", linestyle="none", markersize=5.5,
                                           markerfacecolor=color, markeredgecolor="k",
                                           markeredgewidth=0.8, label="Example block"))
        rho, p_perm = panel["rho"], panel["p_perm"]
        p_text = f"p_perm = {p_perm:.3f}" if np.isfinite(p_perm) else "p_perm = n/a"
        rho_text = rf"Spearman $\rho$ = {rho:.2f}" if np.isfinite(rho) else r"Spearman $\rho$ = n/a"
        tail = "<" if side == "less" else ">"
        valid = np.isfinite(values)
        _stat_scatter(ax, om_vals[valid], values[valid], f"{rho_text}\n{p_text} (one-sided {tail})",
                      legend_handles=handles, point_alpha=_DENSE_SCATTER_ALPHA,
                      xlabel="Over-membership\n(observed / expected − 1)", ylabel=ylabel,
                      point_color=_LESION_POINT_COLOR)
        if side == "less":
            ax.set_ylim(bottom=0)
        else:
            ax.axhline(0, color="0.7", linewidth=0.5, linestyle="--", zorder=1)
            ax.set_ylim(-1.05, 1.05)
            if not valid.any():
                ax.text(0.5, 0.5, "No nonconstant profiles", transform=ax.transAxes,
                        ha="center", va="center", fontsize=7)
        print(f"  om_vs_lesion_scatter [{saved['mode']}, {side}]: Spearman rho={rho:.3f}, "
              f"p_perm={p_perm:.3f} ({panel['n_perm']} saved permutations, "
              f"{panel['n_clusters']} clusters, {valid.sum()} points)")
    # The two panels at the axes box of the single-panel lesion scatters;
    # their statistics legend is taller, so tight_layout alone leaves less.
    _fit_axes_boxes(fig, list(axes), _LESION_SCATTER_BOX_INCHES)
    out_path = _multitask_out("om_vs_lesion_scatter.png", aname)
    run_note = ("" if aname == LESION_ANAME else
                f"; the OM examples' run, not the lesion example {LESION_ANAME}")
    highlight_note = ("" if highlight is None else
                      f"; highlighted: example 1 block, synapse cluster C{highlight['cluster_id']} "
                      f"at input C{highlight['input']} / hidden C{highlight['hidden']}, "
                      f"OM {highlight['om']:.2f}, L1 {lesion_diffs[highlight['point']]:.3f}")
    _save_fig(fig, out_path, extra=(f"  [{aname}{run_note}{highlight_note}; "
              f"Pearson excluded {correlation['n_excluded']} constant-profile points; "
              f"min_expected={saved['min_expected']:g}; {saved['path'].name}]"))


def _om_lesion_seed_runs():
    """Sibling runs with defined L1 AND Pearson-panel OM associations.

    Both panels use this same cohort (same feature, any seed), so differences
    between them cannot come from missing-cache selection. Each association
    must have a finite Spearman rho and whole-footprint permutation p.
    Incomplete, legacy or undefined caches are left out with a note.
    """
    runs = {}
    for directory in _sibling_run_dirs():
        saved = _load_om_lesion_scatter(directory, directory.name, require_profile_correlation=True)
        if saved is None:
            continue
        if not all(np.isfinite(panel[key]) for panel in (saved, saved["profile_correlation"])
                   for key in ("rho", "p_perm")):
            print(f"  Skipped {directory.name}: undefined saved L1/Pearson OM rank statistics.")
            continue
        runs[directory.name] = saved
    return runs


def plot_om_vs_lesion_seeds():
    """
    Figure: multitask_om_vs_lesion_seeds.png — two panels of per-run OM
    Spearman rho, the cohort view of plot_om_vs_lesion (freeze_M).

    Left: OM vs lesion-profile L1/T distance; right: OM vs Pearson correlation
    of the task vectors. Each point is one network's saved Spearman rho,
    NOT a task-vector Pearson r. Both panels use the same complete runs and
    offsets. Filled points have whole-footprint permutation p < 0.05, tested
    toward negative rho for distance and positive rho for similarity. Dashes
    mark medians. The cohort Wilcoxon tests use the corresponding less/greater
    alternatives against zero. Per-network statistics are only read from
    caches; missing Pearson summaries require rerunning lesion_plot.py.
    """
    _ensure_out_dir()
    runs = _om_lesion_seed_runs()
    if len(runs) < 2:
        print(f"  Skipped: {len(runs)} run(s) with both L1 and Pearson OM associations; "
              "need >= 2. Rerun multiple_task/lesion_plot.py for the selected cohort.")
        return
    width, height = _LESION_SCATTER_FIGSIZE
    fig, axes = plt.subplots(1, 2, figsize=(2 * width + 0.4, height), sharey=True)
    offsets = _run_offsets(len(runs), 0.03, 0.22)
    panels = ((list(runs.values()), "lesion distance", "less", "<"),
              ([saved["profile_correlation"] for saved in runs.values()],
               "profile Pearson r", "greater", ">"))
    notes = []
    for ax, (entries, label, alternative, sign) in zip(axes, panels):
        rhos = np.array([entry["rho"] for entry in entries], dtype=float)
        ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
        significant = 0
        for offset, entry in zip(offsets, entries):
            is_significant = entry["p_perm"] < 0.05
            significant += int(is_significant)
            _significance_marker(ax, offset, entry["rho"], is_significant,
                                 color=_LESION_POINT_COLOR)
        ax.hlines(np.median(rhos), -0.22, 0.22, color=_TREND_LINE_COLOR, linewidth=1.8, zorder=4)
        p_value, p_text = _wilcoxon_vs_zero(rhos, alternative=alternative)
        ax.set_xticks([0])
        ax.set_xticklabels(["Synapse clusters"], fontsize=_STAT_SCATTER_TICK_FONTSIZE)
        ax.set_xlim(-0.6, 0.6)
        ax.set_ylabel(r"Spearman $\rho$" + f"\n(OM vs {label})", fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=_STAT_SCATTER_TICK_FONTSIZE)
        _seeds_legend(ax, _significance_legend_handles(_LESION_POINT_COLOR),
                      len(runs),
                      note="Wilcoxon signed-rank,\n" + rf"$\rho$ {sign} 0 (one-sided): {p_text}")
        directional = np.sum(rhos < 0) if alternative == "less" else np.sum(rhos > 0)
        notes.append(f"{label}: {directional}/{len(runs)} rho {sign} 0, {significant} significant, "
                     f"one-sided Wilcoxon p = {p_value:.3f}")
    fig.tight_layout()
    _save_fig(fig, _multitask_out("om_vs_lesion_seeds.png"),
              extra="  " + "; ".join(notes))


# ─── Figure: Plasticity share ────────────────────────────────────────────────

PLASTICITY_SHARE_MOD_TYPE = "modulation_all_var_weighted_unnormalized"
_PLASTICITY_SHARE_YLIM = (-0.6, 1.6)
_PLASTICITY_SHARE_FIGSIZE = (4.6, 2.8)
_PLASTICITY_SHARE_FAMILY_LABELS = {"reaction": "No working memory",
                                   "memory": "Working memory"}
# Each run's median dash: darker than the lesion grey of the cells and lighter
# than the black dash of the pooled median.
_PLASTICITY_SHARE_RUN_MEDIAN_COLOR = "0.45"
# Task labels slant at this angle from horizontal: low enough that the long
# names stay short vertically, high enough that neighbors do not overlap.
_PLASTICITY_SHARE_TICK_ROTATION = 45
# Cohort violin: each task's pooled cells within the y-limits as a Gaussian
# kernel density, this half-width at its peak, filled in the lesion grey.
_PLASTICITY_SHARE_VIOLIN_HALF_WIDTH = 0.42
_PLASTICITY_SHARE_VIOLIN_FILL_ALPHA = 0.35
_PLASTICITY_SHARE_VIOLIN_POINTS = 200


def _load_plasticity_share(directory=None, aname=None):
    """Load a saved plasticity-share cache (LESION_ANAME in LESION_NORM_DIR by
    default; the cohort figure passes each sibling run), or None with a note.

    lesion_plot.py computes share(task, cluster) = freeze_M effect / zero_W
    effect on (task, synapse cluster) cells whose zero_W effect is significant
    and the per-task medians; the figure draws those values. The cache also
    holds a task-level Mann-Whitney U test, which the figure does not report.
    Nothing is recomputed here.
    """
    directory = LESION_NORM_DIR if directory is None else Path(directory)
    aname = LESION_ANAME if aname is None else aname
    tag = PLASTICITY_SHARE_MOD_TYPE.replace("modulation_all_", "").replace("_", "-")
    path = resolve_lesion_cache_path(directory / f"plasticity_share_{tag}_{aname}.pkl")
    if not path.exists():
        print(f"  Skipped: {path.name} not found. Run multiple_task/lesion_plot.py first.")
        return None
    try:
        saved = load_lesion_pickle(path)
        if saved.get("mod_type") != PLASTICITY_SHARE_MOD_TYPE:
            raise ValueError("cache belongs to another modulation clustering")
        share = np.asarray(saved["share"], dtype=float)
        tasks = list(saved["tasks"])
        family = [str(value) for value in saved["task_family"]]
        medians = np.asarray(saved["task_median_share"], dtype=float)
        if (share.ndim != 2 or share.shape[0] != len(tasks) or len(family) != len(tasks)
                or medians.shape != (len(tasks),)
                or set(family) - set(_PLASTICITY_SHARE_FAMILY_LABELS)
                or not np.isfinite(share[np.isfinite(share)]).all()):
            raise ValueError("share matrix, task labels or medians do not align")
        for index in range(len(tasks)):
            values = share[index][np.isfinite(share[index])]
            if values.size and not np.isclose(np.median(values), medians[index]):
                raise ValueError("saved task medians disagree with the saved shares")
        n_cells = int(np.isfinite(share).sum())
        if n_cells == 0:
            raise ValueError("no significant cells")
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"  Skipped: incompatible {path.name}: {error}. Run multiple_task/lesion_plot.py again.")
        return None
    return {"share": share, "tasks": tasks, "family": family, "medians": medians,
            "n_cells": n_cells, "path": path}


def _draw_plasticity_share_axes(ax, tasks, family, cells, medians, run_medians=None,
                                point_alpha=0.45, violins=False):
    """Draw one plasticity-share panel: one column per task, no-working-memory
    tasks first, `cells[i]` (the task's share values) as pale points, or with
    `violins` as the kernel density of _draw_plasticity_share_violin (points
    where it declines), with values beyond _PLASTICITY_SHARE_YLIM as hollow
    triangles at the edge, all in _LESION_POINT_COLOR, `medians[i]` as the
    black dash and, when given, `run_medians[i]` (one value per run) as short
    thin grey dashes. Returns the number of clipped cells."""
    order = ([index for index, kind in enumerate(family) if kind == "reaction"]
             + [index for index, kind in enumerate(family) if kind == "memory"])
    n_no_memory = sum(kind == "reaction" for kind in family)
    low, high = _PLASTICITY_SHARE_YLIM
    ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
    ax.axhline(1.0, color="0.6", linewidth=0.6, linestyle="--", zorder=1)
    if 0 < n_no_memory < len(order):
        ax.axvline(n_no_memory - 0.5, color="0.3", linewidth=0.8, linestyle=":", zorder=1)
    n_clipped = 0
    for position, index in enumerate(order):
        values = np.asarray(cells[index], dtype=float)
        if values.size:
            jitter = np.linspace(-0.22, 0.22, values.size) if values.size > 1 else np.zeros(1)
            inside = (values >= low) & (values <= high)
            if not (violins and _draw_plasticity_share_violin(ax, position, values[inside])):
                ax.scatter(position + jitter[inside], values[inside], color=_LESION_POINT_COLOR,
                           edgecolors="none", s=14, alpha=point_alpha, zorder=2)
            for beyond, marker, edge in ((values > high, "^", high), (values < low, "v", low)):
                if beyond.any():
                    n_clipped += int(beyond.sum())
                    ax.scatter(position + jitter[beyond], np.full(beyond.sum(), edge),
                               marker=marker, facecolors="none", edgecolors=_LESION_POINT_COLOR,
                               linewidths=0.6, s=16, zorder=2)
        if run_medians is not None and len(run_medians[index]):
            ax.hlines(np.clip(run_medians[index], low, high), position - 0.3, position + 0.3,
                      color=_PLASTICITY_SHARE_RUN_MEDIAN_COLOR, linewidth=0.7, zorder=3)
        if np.isfinite(medians[index]):
            ax.scatter([position], [medians[index]], marker="_", s=160, color=_TREND_LINE_COLOR,
                       linewidths=1.8, zorder=4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([_TASK_DISPLAY.get(tasks[index], tasks[index]) for index in order],
                       rotation=_PLASTICITY_SHARE_TICK_ROTATION, ha="right",
                       rotation_mode="anchor", fontsize=6)
    _color_motif_ticklabels(ax, [tasks[index] for index in order], axis="x")
    for start, stop, kind in ((0, n_no_memory, "reaction"), (n_no_memory, len(order), "memory")):
        if stop > start:
            ax.text((start + stop - 1) / 2, high + 0.05 * (high - low),
                    _PLASTICITY_SHARE_FAMILY_LABELS[kind],
                    ha="center", va="bottom", fontsize=7, color="0.3", clip_on=False)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(low, high)
    ax.set_ylabel("Plasticity share\n(freeze M / zero W)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=7)
    return n_clipped


def _draw_plasticity_share_violin(ax, position, values):
    """Fill the Gaussian kernel density (scipy's Scott bandwidth) of `values`,
    one task's cells within the y-limits, around column `position` over the
    range of the values, _PLASTICITY_SHARE_VIOLIN_HALF_WIDTH wide at its
    peak, in the lesion grey. Every column is scaled to that same peak
    width, so the shapes compare and the counts do not. Returns False and
    draws nothing below three values or when they do not spread, so the
    caller shows the points instead."""
    from scipy.stats import gaussian_kde

    values = np.asarray(values, dtype=float)
    if values.size < 3 or np.ptp(values) == 0:
        return False
    grid = np.linspace(values.min(), values.max(), _PLASTICITY_SHARE_VIOLIN_POINTS)
    density = gaussian_kde(values)(grid)
    half = _PLASTICITY_SHARE_VIOLIN_HALF_WIDTH * density / density.max()
    ax.fill_betweenx(grid, position - half, position + half,
                     facecolor=mpl.colors.to_rgba(_LESION_POINT_COLOR,
                                                  _PLASTICITY_SHARE_VIOLIN_FILL_ALPHA),
                     edgecolor=_LESION_POINT_COLOR, linewidth=0.6, zorder=2)
    return True


def _plasticity_share_median_handle(label="Task median"):
    return mpl.lines.Line2D([], [], color=_TREND_LINE_COLOR, marker="_", linestyle="none",
                            markersize=8, markeredgewidth=1.8, label=label)


def plot_plasticity_share():
    """
    Figure: plasticity share of each task's synapse-cluster dependence.

    One column per task, no-working-memory tasks first. Pale grey points are
    the saved share values, one per (task, synapse cluster) cell whose zero_W
    effect was significant; the black dash is the saved task median. Share 1
    means freezing the plasticity of that cluster costs the task as much as
    removing its weights; 0 means the static wiring suffices. Values beyond
    the y-limits are drawn as hollow triangles at the edge, so no cell is
    hidden. The figure shows the values only, with no test statistic; task
    labels carry their motif colors. Everything is read from lesion_plot.py's
    cache for LESION_ANAME and the var-weighted modulation clustering.
    """
    _ensure_out_dir()
    saved = _load_plasticity_share()
    if saved is None:
        return
    share = saved["share"]
    cells = [row[np.isfinite(row)] for row in share]
    fig, ax = plt.subplots(1, 1, figsize=_PLASTICITY_SHARE_FIGSIZE)
    n_clipped = _draw_plasticity_share_axes(ax, saved["tasks"], saved["family"], cells,
                                            saved["medians"])
    # The band below share 0 is empty for the memory tasks, so the legend sits
    # there instead of over the points at the right edge.
    _legend(ax, handles=[_plasticity_share_median_handle()], loc="lower center", fontsize=6,
            frameon=True)
    fig.tight_layout()
    _save_fig(fig, _multitask_out("plasticity_share.png", LESION_ANAME),
              extra=f"  [{LESION_ANAME}] {saved['n_cells']} cells, {n_clipped} beyond y-limits")


def _plasticity_share_cohort_runs():
    """The saved plasticity-share caches of every sibling run of LESION_ANAME
    (same feature, any seed) that validates and lists the same tasks with the
    same families as the first; a run with another task list is left out with
    a note. Returns the list of loaded caches."""
    runs = []
    for directory in _sibling_run_dirs():
        saved = _load_plasticity_share(directory, directory.name)
        if saved is None:
            continue
        if runs and (saved["tasks"] != runs[0]["tasks"] or saved["family"] != runs[0]["family"]):
            print(f"  Skipped {directory.name}: its task list differs from the other runs.")
            continue
        runs.append(saved)
    return runs


def _plasticity_share_cohort_cells(runs):
    """Per task of the cohort `runs` (one task list): the finite saved cells
    of every run pooled, the saved task medians of the runs that have cells
    for the task, and the median of the pooled cells (NaN without cells)."""
    cells, run_medians = [], []
    for index in range(len(runs[0]["tasks"])):
        rows = [saved["share"][index] for saved in runs]
        cells.append(np.concatenate([row[np.isfinite(row)] for row in rows]))
        run_medians.append(np.array([saved["medians"][index] for saved, row in zip(runs, rows)
                                     if np.isfinite(row).any()]))
    medians = [float(np.median(values)) if values.size else np.nan for values in cells]
    return cells, run_medians, medians


def _plasticity_share_run_median_handle():
    return mpl.lines.Line2D([], [], color=_PLASTICITY_SHARE_RUN_MEDIAN_COLOR, linewidth=0.7,
                            label="Run median")


def _plasticity_share_cohort_legend(ax, handles, n_runs):
    """Legend of the cohort figure, titled with the run count and placed
    outside, to the right of the axes: with every run pooled no band of the
    axes stays empty."""
    _legend(ax, handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0),
            borderaxespad=0.0, fontsize=6, frameon=False, title=f"{n_runs} runs",
            title_fontsize=6)


def plot_plasticity_share_cohort_violin():
    """
    Figure: multitask_plasticity_share_cohort_violin.png — the plasticity-
    share figure with every sibling run of LESION_ANAME pooled, each task's
    cells drawn as a distribution.

    Same layout as plot_plasticity_share: one column per task, no-working-
    memory tasks first, share 1 meaning that freezing a cluster's plasticity
    costs the task as much as removing its weights. The saved significant
    (task, synapse cluster) cells of every sibling run (same feature, any
    seed; _plasticity_share_cohort_runs) are pooled per task. Each column is
    the Gaussian kernel density of the pooled cells within the y-limits
    (scipy's Scott bandwidth) over their range, every column scaled to the
    same peak width, so the shapes compare and the counts do not; cells
    beyond the y-limits are hollow triangles at the edge and are left out of
    the density. The short thin grey dashes are the runs' saved task
    medians and the black dash the median of the pooled cells; the legend
    title gives the run count. A task with fewer than three cells within the
    limits, or with all of them equal, shows its points instead. Only saved
    values are drawn; the figure is skipped below two runs. A point overlay
    of the same pooled cells (plasticity_share_cohort) was removed in favor
    of this figure.
    """
    _ensure_out_dir()
    runs = _plasticity_share_cohort_runs()
    if len(runs) < 2:
        print(f"  Skipped: {len(runs)} run(s) with saved plasticity-share caches; need >= 2.")
        return
    cells, run_medians, medians = _plasticity_share_cohort_cells(runs)
    fig, ax = plt.subplots(1, 1, figsize=_PLASTICITY_SHARE_FIGSIZE)
    n_clipped = _draw_plasticity_share_axes(ax, runs[0]["tasks"], runs[0]["family"], cells,
                                            medians, run_medians, point_alpha=0.3, violins=True)
    density_handle = mpl.patches.Patch(
        facecolor=mpl.colors.to_rgba(_LESION_POINT_COLOR, _PLASTICITY_SHARE_VIOLIN_FILL_ALPHA),
        edgecolor=_LESION_POINT_COLOR, linewidth=0.6, label="Pooled cells (KDE)")
    _plasticity_share_cohort_legend(
        ax, [density_handle, _plasticity_share_median_handle("Pooled median"),
             _plasticity_share_run_median_handle()], len(runs))
    fig.tight_layout()
    n_cells = int(sum(values.size for values in cells))
    _save_fig(fig, _multitask_out("plasticity_share_cohort_violin.png"),
              extra=(f"  {len(runs)} runs, {n_cells} cells, {n_clipped} beyond y-limits "
                     "(left out of the densities)"))


# ─── Figure: Task-pair sharing of impaired clusters, over runs ──────────────

# Display names of lesion_plot.TASK_PAIR_RELATIONS, the task component the
# two tasks of a pair differ in; "related" pools every such pair.
_TASK_SHARING_RELATION_LABELS = {
    "related": "All\nrelated", "response rule": "Response\nrule", "timing": "Timing",
    "modality": "Modality", "context cue": "Context\ncue",
    "integration family": "Integration\nfamily", "match/category family": "Match /\ncategory",
}
_TASK_SHARING_FIGSIZE = (4.2, 5.4)


def _short_p(p_value):
    """Compact p text for tight column annotations: 'p<.001', 'p=.004', 'p=.54'."""
    if not np.isfinite(p_value):
        return "p=n/a"
    if p_value < 0.001:
        return "p<.001"
    digits = 3 if p_value < 0.01 else 2
    return "p=" + f"{p_value:.{digits}f}".lstrip("0")


def _load_task_sharing(directory, aname):
    """The saved task-pair sharing statistics of run `aname` from its
    task-specificity cache in `directory`: {cluster type: {"relations":
    [...], "mean": {relation: mean Jaccard}, "p_perm": {relation: p}}},
    where the means and one-sided task-label permutation p cover every
    relation, the pooled "related" pairs and the reference "other" pairs
    (whose p is undefined). A mean is NaN, with its p, when no task pair of
    the relation has an impaired cluster in either task, so that none has a
    Jaccard overlap (lesion_plot._jaccard_matrix); the entry is kept and the
    cohort figure leaves out that one point. None, silently, when the run has
    no cache; None with a note when the cache is incompatible."""
    path = resolve_lesion_cache_path(Path(directory) / f"task_specificity_{aname}.pkl")
    if not path.exists():
        return None
    try:
        saved = load_lesion_pickle(path)
        _check_task_specificity_cache(saved, aname)
        types = {}
        for type_name, entry in saved["types"].items():
            if type_name not in _TASK_SPECIFICITY_TYPES:
                raise ValueError(f"unknown cluster type {type_name!r}")
            sharing = entry["sharing"]
            if (sharing.get("permutation_unit") != "task_label"
                    or sharing.get("side") != "greater"):
                raise ValueError(f"{type_name}: sharing test is not the task-label permutation")
            relations = [name for name in sharing["relations"] if name != "other"]
            if not relations or "other" not in sharing["relations"]:
                raise ValueError(f"{type_name}: sharing has no relation groups or no reference")
            means, p_values = {}, {}
            for name in relations + ["other", "related"]:
                rel = sharing["by_relation"][name]
                means[name] = float(rel["mean"])
                p_values[name] = float(rel["p_perm"])
            if any(np.isinf(value) for value in means.values()):
                raise ValueError(f"{type_name}: infinite mean sharing")
            types[type_name] = {"relations": relations, "mean": means, "p_perm": p_values}
        if not types:
            raise ValueError("no cluster types saved")
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"  Skipped {aname}: incompatible {path.name} ({error}). "
              "Run multiple_task/lesion_plot.py again.")
        return None
    return types


def _task_sharing_runs():
    """{aname: _load_task_sharing(...)} over the sibling runs of LESION_ANAME
    whose caches validate and agree with the first run on the cluster types
    and relation lists; a disagreeing run is left out with a note."""
    runs = {}
    for directory in _sibling_run_dirs():
        types = _load_task_sharing(directory, directory.name)
        if types is None:
            continue
        if runs:
            first = next(iter(runs.values()))
            if (set(types) != set(first)
                    or any(types[name]["relations"] != first[name]["relations"] for name in first)):
                print(f"  Skipped {directory.name}: its cluster types or relations differ "
                      "from the other runs.")
                continue
        runs[directory.name] = types
    return runs


def plot_task_sharing_cohort():
    """
    Figure: multitask_task_sharing_cohort.png — do tasks that differ in one
    component depend on the same clusters? Every sibling run of LESION_ANAME,
    one panel per cluster type (synapse clusters impair tasks through their
    freeze_M lesions, as in the task-specificity counts).

    For each run and relation (the component the two tasks of a pair differ
    in, lesion_plot.TASK_PAIR_RELATIONS; "All related" pools them), the point
    is the excess sharing: the run's saved mean Jaccard overlap of impaired
    clusters over the relation's task pairs minus that over the unrelated
    ("other") pairs, so zero means related pairs share no more than unrelated
    ones and the panels are comparable although synapse clusters are shared
    far more than neuron clusters. A point is filled when the run's saved
    one-sided task-label permutation p for that relation is below 0.05; the
    points are the lesion figures' grey (_LESION_POINT_COLOR), the panel
    titles name the cluster type. The dash is the median over runs, and the
    small text above each column is the cohort-level test, a one-sided
    Wilcoxon signed-rank p of the runs' excess sharing being above zero
    (computed here from the saved per-run means, as in the other cohort
    figures). The dotted line separates the pooled column from the relations.

    A run has no excess for a relation whose saved mean (or the reference
    mean) is NaN: no task pair of the relation has an impaired cluster in
    either task. Only that point is left out; the run stays in every other
    column, the column's median and test cover the runs that have a value,
    and its text adds their number (n) below the p. Skipped below two runs.
    """
    _ensure_out_dir()
    runs = _task_sharing_runs()
    if len(runs) < 2:
        print(f"  Skipped: {len(runs)} run(s) with saved task-sharing caches; need >= 2.")
        return
    first = next(iter(runs.values()))
    type_names = [name for name in _TASK_SPECIFICITY_TYPES if name in first]
    columns = ["related"] + first[type_names[0]]["relations"]
    fig, axs = plt.subplots(len(type_names), 1, figsize=_TASK_SHARING_FIGSIZE,
                            sharex=True, sharey=True)
    axs = np.atleast_1d(axs)
    offsets = _run_offsets(len(runs), 0.06, 0.3)
    summaries, undefined = [], []
    for ax, type_name in zip(axs, type_names):
        ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
        ax.axvline(0.5, color="0.3", linewidth=0.8, linestyle=":", zorder=1)
        parts = []
        for position, name in enumerate(columns):
            excess = np.array([types[type_name]["mean"][name] - types[type_name]["mean"]["other"]
                               for types in runs.values()])
            p_values = np.array([types[type_name]["p_perm"][name] for types in runs.values()])
            # A NaN excess is a run without a Jaccard overlap for this
            # relation (_load_task_sharing): the column covers the others.
            defined = np.isfinite(excess)
            n_defined = int(defined.sum())
            excess, p_values = excess[defined], p_values[defined]
            for offset, value, p_value in zip(offsets[defined], excess, p_values):
                _significance_marker(ax, position + offset, value, p_value < 0.05, size=18,
                                     color=_LESION_POINT_COLOR)
            if n_defined:
                ax.hlines(np.median(excess), position - 0.3, position + 0.3,
                          color=_TREND_LINE_COLOR, linewidth=1.8, zorder=4)
            p_cohort, _ = _wilcoxon_vs_zero(excess, alternative="greater")
            column_text = _short_p(p_cohort)
            if n_defined < len(runs):
                column_text += f"\nn={n_defined}"
                undefined.append(f"{type_name} {name} in {len(runs) - n_defined} run(s)")
            ax.text(position, 0.98, column_text, ha="center", va="top", fontsize=5,
                    color="0.3", transform=mpl.transforms.blended_transform_factory(
                        ax.transData, ax.transAxes))
            parts.append(f"{name} {int(np.sum(excess > 0))}/{n_defined} > 0, "
                         f"{int(np.sum(p_values < 0.05))} significant, "
                         f"Wilcoxon p = {p_cohort:.3f}")
        summaries.append(f"{type_name}: " + "; ".join(parts))
        ax.set_title(_TASK_SPECIFICITY_LABELS[type_name], fontsize=8, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7)
    axs[-1].set_xticks(np.arange(len(columns)))
    axs[-1].set_xticklabels([_TASK_SHARING_RELATION_LABELS.get(name, name) for name in columns],
                            fontsize=6)
    axs[-1].set_xlim(-0.6, len(columns) - 0.4)
    # Room above the points for the column p texts, the zero line always shown.
    low, high = axs[0].get_ylim()
    axs[0].set_ylim(min(low, -0.05), high + 0.18 * (high - low))
    axs[len(axs) // 2].set_ylabel("Excess shared impaired clusters\n(Jaccard, related - other pairs)",
                                  fontsize=8)
    filled, hollow = _significance_legend_handles(_LESION_POINT_COLOR)
    filled.set_label("run, permutation p < 0.05")
    median = mpl.lines.Line2D([], [], color=_TREND_LINE_COLOR, linewidth=1.8,
                              label="median over runs")
    # One legend across the top of the stacked panels (shared with the
    # state-space PCA figures, which lay out the same way).
    _state_space_figure_legend(fig, [filled, hollow, median], ncol=3, top=0.95)
    left_out = f"; no overlap defined, left out: {', '.join(undefined)}" if undefined else ""
    _save_fig(fig, _multitask_out("task_sharing_cohort.png"),
              extra=f"  {len(runs)} runs; " + " | ".join(summaries) + left_out)


# ─── Figure: Context-end task geometry vs causal dependence ──────────────────
# These figures read the combined results of multiple_task/state_space_vs_lesion.py,
# which links the state-space structure caches to the lesion caches over the
# task pairs; nothing is recomputed here.

STATE_SPACE_VS_LESION_RESULT_PATH = Path("state_space") / "state_space_vs_lesion_results.pkl"
_STATE_SPACE_VS_LESION_HINT = "Run python multiple_task/state_space_vs_lesion.py first."
_SSL_CLUSTER_TYPES = (("neuron", "Neuron clusters"), ("synapse", "Synapse clusters"))
_SSL_REPRESENTATIONS = (("hidden", "Hidden"), ("eff_mod", r"W $\odot$ M"))
_SSL_DISTANCE_LABELS = {"hidden": "hidden-state centroids", "eff_mod": r"W $\odot$ M centroids"}
# The synapse panels' lesion-profile measures, as state_space_vs_lesion.py
# records them: freeze_M, the lesion heatmap's mode. Entries computed with
# zero_W (before the switch) are skipped, never drawn as freeze_M.
_SSL_SYNAPSE_DEFINITION = ("pearson_corr_of_task_freeze_M_lesion_effect_profiles"
                           "_over_var_weighted_synapse_clusters")
_SSL_SYNAPSE_DISTANCE_DEFINITION = ("mean_over_var_weighted_synapse_clusters_abs_task_freeze_M"
                                    "_lesion_effect_difference")
# The two lesion-profile measures of every (representation, cluster type)
# pair, in the OM-vs-lesion scatter's order: the L1/C distance (mean absolute
# effect difference over clusters, keeping effect magnitude) then the Pearson
# correlation (scale-free). Each names its panels' y label, the short form
# for the cohort figures' y labels, and the results-entry keys of its pair
# values, Mantel tests, OLS guides and within-family restricted tests
# (state_space_vs_lesion.MEASURES).
_SSL_MEASURES = (
    {"key": "distance", "ylabel": "Lesion-profile\ndistance (L1/C)", "short": "L1/C distance",
     "entry_keys": ("profile_distances", "profile_distance_tests", "profile_distance_trend_lines",
                    "profile_distance_restricted_tests")},
    {"key": "similarity", "ylabel": "Lesion-profile\nsimilarity (r)", "short": "similarity (r)",
     "entry_keys": ("similarities", "tests", "trend_lines", "restricted_tests")},
)
# The single-run grids' column titles span a cluster type's pair of panels,
# this far above the taller of the pair's statistics legends (which sit
# above the axes), with the layout leaving them the top of the figure.
_SSL_PAIR_TITLE_GAP_PT = 5
_SSL_PAIR_TITLE_TOP = 0.91
# The task families (key, label, color), in the script's TASK_FAMILIES
# order; the labels are short because they sit under three ticks of the
# per-family cohort figure. The `_families` grid colors the pairs of one
# family by it (categorical c_vals, SCHEME.md: statistics overlay) over the
# lesion scatters' grey; the black guide stays the only line. The color key is
# its own small figure (_SSL_FAMILY_LEGEND_FIGSIZE), so the panels keep the
# full-pairs grid's size.
_SSL_FAMILIES = (("go", "go", c_vals[1]), ("decision", "decision", c_vals[9]),
                 ("matching", "matching", c_vals[3]))
# The per-family cohort figure reads one representation: the hidden-state
# and W * M distances rank the task pairs alike (rho 0.93 over the cohort).
_SSL_PER_FAMILY_REPRESENTATION = "hidden"
_SSL_FAMILY_LEGEND_FIGSIZE = (1.9, 0.9)


def _ssl_panel(entry, measure, representation, cluster_type):
    """(pair values, Mantel test, OLS guide, within-family restricted test)
    of one _SSL_MEASURES measure in one (representation, cluster type) panel
    of a results entry."""
    values_key, tests_key, trends_key, restricted_key = measure["entry_keys"]
    return (np.asarray(entry[values_key][cluster_type], dtype=float),
            entry[tests_key][representation][cluster_type],
            entry[trends_key][representation][cluster_type],
            entry[restricted_key][representation][cluster_type])


def _ssl_pair_titles(fig, top_axes, titles):
    """`titles` centered over consecutive pairs of `top_axes`,
    _SSL_PAIR_TITLE_GAP_PT above the pair's legends (or axes, without
    legends), placed once the layout is final (tight_layout with rect top
    _SSL_PAIR_TITLE_TOP leaves the room)."""
    renderer = fig.canvas.get_renderer()
    gap = _SSL_PAIR_TITLE_GAP_PT / 72.0 / fig.get_size_inches()[1]
    for pair, title in zip(zip(top_axes[0::2], top_axes[1::2]), titles):
        boxes = [axis.get_position() for axis in pair]
        top = max(box.y1 for box in boxes)
        for axis in pair:
            if axis.get_legend() is not None:
                top = max(top, axis.get_legend().get_window_extent(renderer).y1 / fig.bbox.height)
        fig.text((boxes[0].x0 + boxes[1].x1) / 2.0, top + gap, title,
                 ha="center", va="bottom", fontsize=9)


def _ssl_xlabel(representation):
    return f"Context-end distance\n({_SSL_DISTANCE_LABELS[representation]})"


def _ssl_legend_text(test, n_pairs):
    """The two statistics lines of a panel: the saved rho over the pairs and
    its task-label permutation p."""
    return (rf"$\rho$ = {test['rho']:.2f} (n = {n_pairs} pairs)" + "\n"
            f"permutation {_permutation_p_text(test['p_value'])}")


def _ssl_grid(entry, out_name, draw_panel):
    """The single-run figures' 2 x 4 grid: one _LESION_SCATTER_FIGSIZE square
    per panel (so each matches the single-panel lesion scatters), a row per
    representation and, per cluster type, the pair of _SSL_MEASURES panels
    with the cluster type titled over the pair. `draw_panel(ax, x,
    representation, cluster_type, measure, ylabel)` draws one panel and
    returns its note for the saved message; each measure's y label is given
    once per row, on the first pair, and the distance panels start at zero."""
    columns = [(cluster_type, measure) for cluster_type, _ in _SSL_CLUSTER_TYPES
               for measure in _SSL_MEASURES]
    n_rows, n_cols = len(_SSL_REPRESENTATIONS), len(columns)
    panel_width, panel_height = _LESION_SCATTER_FIGSIZE
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * panel_width, n_rows * panel_height))
    notes = []
    for row, (representation, _) in enumerate(_SSL_REPRESENTATIONS):
        x = np.asarray(entry["distances"][representation], dtype=float)
        for column, (cluster_type, measure) in enumerate(columns):
            ax = axs[row, column]
            notes.append(draw_panel(ax, x, representation, cluster_type, measure,
                                    measure["ylabel"] if column < len(_SSL_MEASURES) else ""))
            if measure["key"] == "distance":
                ax.set_ylim(bottom=0)
    fig.tight_layout(rect=(0, 0, 1, _SSL_PAIR_TITLE_TOP))
    _ssl_pair_titles(fig, axs[0], [title for _, title in _SSL_CLUSTER_TYPES])
    _save_fig(fig, _multitask_out(out_name, LESION_ANAME),
              extra=f"  [{LESION_ANAME}] " + "; ".join(notes))


def _ssl_full_statistic(entry, measure, representation, cluster_type):
    """(rho, p) of the panel's full task-label permutation test."""
    test = _ssl_panel(entry, measure, representation, cluster_type)[1]
    return test["rho"], test["p_value"]


def _ssl_same_family_statistic(entry, measure, representation, cluster_type):
    """(rho, p) over the panel's same-family pairs alone, p from the
    within-family restricted permutations."""
    within = _ssl_panel(entry, measure, representation, cluster_type)[3]["within"]
    return within["rho"], within["p_value"]


def _ssl_family_statistic(entry, measure, family, cluster_type):
    """(rho, p) over the pairs of one task family alone, for the
    _SSL_PER_FAMILY_REPRESENTATION distance, p from permutations of that
    family's labels."""
    restricted = _ssl_panel(entry, measure, _SSL_PER_FAMILY_REPRESENTATION, cluster_type)[3]
    test = restricted["per_family"][family]
    return test["rho"], test["p_value"]


def _ssl_seeds(out_name, columns, statistic, ylabel_suffix, significance_label):
    """The cohort figures' grid: one row per _SSL_MEASURES measure, one
    column per cluster type, and in each panel one tick per `columns` entry
    ((key, label): the representations, or the task families). One point
    per sibling run of LESION_ANAME with results, at the (rho, p)
    `statistic(entry, measure, key, cluster_type)` returns, filled when
    p < 0.05 (`significance_label` names the test in the legend), the median
    over runs as a dash and under each tick the two-sided Wilcoxon
    signed-rank p of the runs' rhos against zero, the cohort-level test
    computed here. Skipped below two runs."""
    _ensure_out_dir()
    combined = _load_pkl_or_skip(STATE_SPACE_VS_LESION_RESULT_PATH, _STATE_SPACE_VS_LESION_HINT)
    if combined is None:
        return
    names = [directory.name for directory in _sibling_run_dirs()]
    entries = [entry for entry in (_state_space_vs_lesion_entry(combined, name)
                                   for name in names if name in combined)
               if entry is not None]
    if len(entries) < 2:
        print(f"  Skipped: {len(entries)} run(s) with state-space-vs-lesion results; need >= 2.")
        return
    n_rows, n_cols = len(_SSL_MEASURES), len(_SSL_CLUSTER_TYPES)
    # 1.9 in per panel for two ticks, wider in proportion for more.
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(3.8 * len(columns) / 2, 2.2 * n_rows),
                            sharey="row")
    positions = np.arange(len(columns))
    offsets = _run_offsets(len(entries), 0.05, 0.3)
    summaries = []
    for row, measure in enumerate(_SSL_MEASURES):
        # Closer tasks depending on more similar clusters: a negative rho for
        # the similarity, a positive one for the distance.
        expected_sign = "<" if measure["key"] == "similarity" else ">"
        for ax, (cluster_type, title) in zip(axs[row], _SSL_CLUSTER_TYPES):
            ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
            tick_labels = []
            for position, (key, label) in zip(positions, columns):
                statistics = [statistic(entry, measure, key, cluster_type) for entry in entries]
                rhos = np.array([rho for rho, _ in statistics])
                for offset, (rho, p_value) in zip(offsets, statistics):
                    _significance_marker(ax, position + offset, rho,
                                         p_value < _STATE_SPACE_SIGNIFICANCE, size=22,
                                         color=_LESION_POINT_COLOR)
                ax.hlines(np.median(rhos), position - 0.3, position + 0.3, color=_TREND_LINE_COLOR,
                          linewidth=1.8, zorder=4)
                p_cohort, p_text = _wilcoxon_vs_zero(rhos)
                tick_labels.append(f"{label}\n{p_text}")
                as_expected = int(np.sum(rhos < 0) if expected_sign == "<" else np.sum(rhos > 0))
                summaries.append(f"{measure['key']}/{cluster_type}/{key}: "
                                 f"{as_expected}/{len(rhos)} rho {expected_sign} 0, "
                                 f"{sum(p_value < 0.05 for _, p_value in statistics)} significant, "
                                 f"Wilcoxon p = {p_cohort:.3f}")
            ax.set_xticks(positions)
            ax.set_xticklabels(tick_labels, fontsize=7)
            ax.set_xlim(-0.6, len(positions) - 0.4)
            if row == 0:
                ax.set_title(title, fontsize=9, pad=4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="y", labelsize=7)
        axs[row, 0].set_ylabel(r"Spearman $\rho$" + f"{ylabel_suffix}\n(distance vs lesion-profile\n"
                               f"{measure['short']})", fontsize=7)
    handles = _significance_legend_handles(_LESION_POINT_COLOR)
    handles[0].set_label(f"{significance_label} p < {_STATE_SPACE_SIGNIFICANCE}")
    _state_space_figure_legend(
        fig, handles + [mpl.lines.Line2D([], [], color=_TREND_LINE_COLOR, linewidth=1.8,
                                         label="median over runs")])
    _save_fig(fig, _multitask_out(out_name), extra=f"  {len(entries)} runs; " + "; ".join(summaries))


def _state_space_vs_lesion_entry(combined, aname):
    """The validated results entry of run `aname`, or None with a message."""
    entry = combined.get(aname)
    if entry is None:
        print(f"  Skipped: {aname} has no state-space-vs-lesion results. "
              f"{_STATE_SPACE_VS_LESION_HINT}")
        return None
    # state_space_vs_lesion.py reads the lesion caches of one pool (all; its
    # command line takes no other) and records it. A render of another pool
    # must not show these numbers as that pool's, and rerunning the script
    # would read the same pool again, so this message names no command.
    if isinstance(entry, dict) and entry.get("control_pool", "all") != LESION_CONTROL_POOL:
        print(f"  Skipped: the state-space-vs-lesion results of {aname} were computed from the "
              f"{entry.get('control_pool', 'all')} control pool; these figures are drawn in "
              f"that pool's render only, not for {LESION_CONTROL_POOL}.")
        return None
    try:
        require_aligned(entry, "state-space-vs-lesion result")
        # Schema 5 adds each family's own test to the within-family
        # restricted test of every panel (schema 4), after the L1/C
        # lesion-profile distance beside the Pearson similarity (3) and the
        # saved OLS guide line of every panel (2).
        require_current_variance_result(entry, aname)
        if entry["schema_version"] != 5 or entry["aname"] != aname:
            raise ValueError("schema or run does not match")
        if entry["similarity_definitions"]["synapse"] != _SSL_SYNAPSE_DEFINITION:
            raise ValueError("synapse lesion similarity of another lesion mode (rerun the script)")
        if entry["profile_distance_definitions"]["synapse"] != _SSL_SYNAPSE_DISTANCE_DEFINITION:
            raise ValueError("synapse lesion-profile distance of another lesion mode "
                             "(rerun the script)")
        n_pairs = len(entry["pairs"])
        if np.asarray(entry["pair_same_family"]).shape != (n_pairs,):
            raise ValueError("same-family flags do not match the pairs")
        for representation, _ in _SSL_REPRESENTATIONS:
            if np.asarray(entry["distances"][representation]).shape != (n_pairs,):
                raise ValueError(f"{representation} distances do not match the pairs")
            for cluster_type, _ in _SSL_CLUSTER_TYPES:
                for measure in _SSL_MEASURES:
                    values, test, trend, restricted = _ssl_panel(
                        entry, measure, representation, cluster_type)
                    panel = f"{representation} vs {cluster_type} {measure['key']}"
                    if values.shape != (n_pairs,):
                        raise ValueError(f"{panel} values do not match the pairs")
                    candidates = [("test", test), ("within-family test", restricted),
                                  ("same-family pairs test", restricted["within"])]
                    candidates += [(f"{family} family test", restricted["per_family"][family])
                                   for family, _, _ in _SSL_FAMILIES]
                    for name, candidate in candidates:
                        if (candidate["statistic"] != "spearman" or candidate["sided"] != "two-sided"
                                or not np.isfinite(candidate["rho"])
                                or not np.isfinite(candidate["p_value"])):
                            raise ValueError(f"invalid {name} for {panel}")
                    if trend is not None and not all(np.isfinite(float(trend[key]))
                                                     for key in ("slope", "intercept")):
                        raise ValueError(f"invalid guide line for {panel}")
    except (KeyError, TypeError, ValueError) as error:
        print(f"  Skipped: incompatible state-space-vs-lesion entry for {aname} ({error}). "
              f"{_STATE_SPACE_VS_LESION_HINT}")
        return None
    return entry


def plot_state_space_vs_lesion():
    """
    Figure: multitask_state_space_vs_lesion_{seed}.png — do tasks whose context-end
    states lie closer depend on the same clusters? LESION_ANAME, a 2 x 4
    grid: one row per representation of the context-end state (hidden state,
    W * M) and, per cluster type (neuron clusters, synapse clusters, titled
    over the pair), the OM-vs-lesion scatter's pair of panels: the L1/C
    lesion-profile distance on the left, the Pearson similarity on the right
    (_SSL_MEASURES).

    Each point is one task pair: x the Euclidean distance between the two
    tasks' full-dimensional context-end centroids in that row's
    representation (the state-space analysis, state_space_structure.py), y
    how alike their lesion-effect profiles (random-control minus lesion
    accuracy) are over all unnormalized input and hidden neuron clusters (the
    causal-vs-activity matrix's profiles) or over the var-weighted synapse
    clusters lesioned with freeze_M (_SSL_SYNAPSE_DEFINITION), without the
    unresponsive class: the mean absolute effect difference over clusters
    (L1/C, in accuracy fraction, axis from zero) or the Pearson correlation
    of the two profiles. Each panel's legend reports the saved Spearman rho
    with its two-sided task-label permutation (Mantel) p, from
    multiple_task/state_space_vs_lesion.py; a positive rho for the distance
    and a negative one for the similarity link the task geometry of the
    state-space chapter to the causal dependence of the lesion chapter. The
    black line is the script's saved OLS guide, as in the causal-vs-activity
    scatter: descriptive only, the statistic is the rank correlation.
    plot_state_space_vs_lesion_families is the same grid with the task
    families marked and the within-family permutation p added.
    """
    _ensure_out_dir()
    combined = _load_pkl_or_skip(STATE_SPACE_VS_LESION_RESULT_PATH, _STATE_SPACE_VS_LESION_HINT)
    if combined is None:
        return
    entry = _state_space_vs_lesion_entry(combined, LESION_ANAME)
    if entry is None:
        return

    def draw_panel(ax, x, representation, cluster_type, measure, ylabel):
        y, test, trend, _ = _ssl_panel(entry, measure, representation, cluster_type)
        _stat_scatter(ax, x, y, _ssl_legend_text(test, x.size), trend_line=trend,
                      xlabel=_ssl_xlabel(representation), ylabel=ylabel,
                      point_color=_LESION_POINT_COLOR)
        return (f"{representation}/{cluster_type}/{measure['key']}: "
                f"rho = {test['rho']:.3f}, p = {test['p_value']:.4f}")

    _ssl_grid(entry, "state_space_vs_lesion.png", draw_panel)


def plot_state_space_vs_lesion_families():
    """
    Figure: multitask_state_space_vs_lesion_families_{seed}.png — the grid of
    multitask_state_space_vs_lesion with the task families made visible.
    The same points and guide lines; the pairs of two tasks of one family
    (go, decision-making or matching, the results' `families`) in that
    family's _SSL_FAMILIES color over the pairs of different families in
    grey, and each legend adds, under the full permutation p, the
    within-family permutation p: the task labels permuted within families
    only (multiple_task/state_space_vs_lesion.py, restricted Mantel), so
    family membership is part of the null and the p is that of the
    association the arrangement of the tasks within their families adds.
    The color key (family names and pair counts) is saved as its own figure,
    state_space_vs_lesion_families_legend, when legends are on, so every
    panel carries the statistics only and keeps the full-pairs grid's size.

    Same-family pairs lie close in state space and share lesion profiles, so
    the full test is significant whenever the families separate on both
    axes; a within-family p above 0.05 says the link does not resolve
    beyond the family level. The companion cohort figures draw per run the
    rho over the same-family pairs alone
    (plot_state_space_vs_lesion_families_seeds) and over each family's
    pairs (plot_state_space_vs_lesion_family_seeds).
    """
    _ensure_out_dir()
    combined = _load_pkl_or_skip(STATE_SPACE_VS_LESION_RESULT_PATH, _STATE_SPACE_VS_LESION_HINT)
    if combined is None:
        return
    entry = _state_space_vs_lesion_entry(combined, LESION_ANAME)
    if entry is None:
        return
    family_of = entry["families"]
    pair_family = np.array([family_of[a] if family_of[a] == family_of[b] else ""
                            for a, b in entry["pairs"]])
    classes = [(color, pair_family == family, f"{label} ({np.sum(pair_family == family)} pairs)")
               for family, label, color in _SSL_FAMILIES]
    classes.append((_LESION_POINT_COLOR, pair_family == "",
                    f"different families ({np.sum(pair_family == '')} pairs)"))

    def draw_panel(ax, x, representation, cluster_type, measure, ylabel):
        y, test, trend, restricted = _ssl_panel(entry, measure, representation, cluster_type)
        text = (_ssl_legend_text(test, x.size) + "\n"
                f"within-family {_permutation_p_text(restricted['p_value'])}")
        _stat_scatter(ax, x, y, text, trend_line=trend,
                      xlabel=_ssl_xlabel(representation), ylabel=ylabel,
                      point_color=_LESION_POINT_COLOR)
        for color, mask, _ in classes[:-1]:
            ax.scatter(x[mask], y[mask], **dict(_SCATTER_POINT_STYLE, color=color, zorder=3.5))
        return (f"{representation}/{cluster_type}/{measure['key']}: "
                f"rho = {test['rho']:.3f}, p = {test['p_value']:.4f}, "
                f"within-family p = {restricted['p_value']:.4f}, "
                f"same-family pairs rho = {restricted['within']['rho']:.3f}")

    _ssl_grid(entry, "state_space_vs_lesion_families.png", draw_panel)
    if SHOW_LEGEND:
        handles = [mpl.lines.Line2D([], [], marker="o", linestyle="none", markersize=4,
                                    color=color, label=label) for color, _, label in classes]
        fig = plt.figure(figsize=_SSL_FAMILY_LEGEND_FIGSIZE)
        fig.legend(handles=handles, loc="center", frameon=False, fontsize=6,
                   handletextpad=0.4, labelspacing=0.5, title="Task pair", title_fontsize=6)
        _save_fig(fig, _multitask_out("state_space_vs_lesion_families_legend.png"),
                  extra="  (color key of state_space_vs_lesion_families)")


def plot_state_space_vs_lesion_seeds():
    """
    Figure: multitask_state_space_vs_lesion_seeds.png — the Spearman rho of
    context-end distance vs each lesion-profile measure for every sibling run
    of LESION_ANAME: one row per measure (L1/C distance above, Pearson
    similarity below, _SSL_MEASURES), one column per cluster type (neuron,
    synapse), hidden-state and W * M distances side by side.

    One point per run, filled when its saved two-sided task-label permutation
    p is below 0.05, the median over runs as a dash, and under each tick the
    two-sided Wilcoxon signed-rank p of the runs' rhos against zero, the
    cohort-level test computed here from the saved per-run rhos. Only runs of
    the selected cohort with saved results are drawn; skipped below two runs.
    """
    _ssl_seeds("state_space_vs_lesion_seeds.png", _SSL_REPRESENTATIONS, _ssl_full_statistic,
               "", "permutation")


def plot_state_space_vs_lesion_families_seeds():
    """
    Figure: multitask_state_space_vs_lesion_families_seeds.png — the grid of
    multitask_state_space_vs_lesion_seeds for the same-family task pairs
    alone: per run the Spearman rho of context-end distance vs each
    lesion-profile measure over the pairs of two tasks of one family (the
    results' `pair_same_family`), filled when its within-family permutation
    p (labels permuted within families, multiple_task/state_space_vs_lesion.py)
    is below 0.05, the median over runs as a dash and under each tick the
    two-sided Wilcoxon signed-rank p of these rhos against zero.

    Beside the full-pairs figure it shows whether the link holds within the
    task families or only between them. Skipped below two runs.
    """
    _ssl_seeds("state_space_vs_lesion_families_seeds.png", _SSL_REPRESENTATIONS,
               _ssl_same_family_statistic, ", same-family pairs", "within-family permutation")


def plot_state_space_vs_lesion_family_seeds():
    """
    Figure: multitask_state_space_vs_lesion_family_seeds.png — the cohort
    grid of multitask_state_space_vs_lesion_seeds per task family: one row
    per measure, one column per cluster type, one tick per family, and per
    run the Spearman rho of the hidden-state context-end distance
    (_SSL_PER_FAMILY_REPRESENTATION; the W * M distances rank the pairs
    alike) vs the measure over that family's pairs alone (go 15 pairs,
    decision-making 10, matching 6), filled when its permutation p (that
    family's labels shuffled, the results' `per_family`) is below 0.05, the
    median over runs as a dash and under each tick the Wilcoxon p of the
    runs' rhos against zero.

    Four matching tasks allow only 24 distinct permutations, so that
    family's p cannot fall below about 0.04. Skipped below two runs.
    """
    _ssl_seeds("state_space_vs_lesion_family_seeds.png",
               [(family, label) for family, label, _ in _SSL_FAMILIES],
               _ssl_family_statistic, ", one family's pairs", "within-family permutation")


# ─── Figure: Input weight correlation ────────────────────────────────────────

def plot_input_weight_correlation():
    """
    Figure: Pearson correlation between columns of W_initial_linear (input weight).

    Each column corresponds to an input feature: two fixation channels, four
    stimulus channels and the 15 task indicators.
    """
    import torch

    _ensure_out_dir()

    ckpt_path = Path("multiple_tasks") / f"savednet_{ANAME}.pt"
    param_path = Path("multiple_tasks") / f"param_{ANAME}_param.json"

    if not ckpt_path.exists():
        print(f"  Skipped: {ckpt_path} not found.")
        return

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    input_W = ckpt["state_dict"]["W_initial_linear.weight"].numpy()

    with open(param_path) as f:
        cfg = json.load(f)
    rules = cfg["task_params"]["rules"]

    # Transform raw rule names to their display/session names; stimulus-channel
    # labels are already display-ready.
    rule_labels = [_TASK_DISPLAY.get(r, r) for r in rules]
    all_input = ["Fix On", "Fix Off", "Stim 1 Sin", "Stim 1 Cos",
                 "Stim 2 Sin", "Stim 2 Cos"] + rule_labels
    input_corr = np.corrcoef(input_W.T)
    mask = np.triu(np.ones_like(input_corr, dtype=bool), k=0)

    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    hm = sns.heatmap(input_corr, ax=ax, cmap="coolwarm", center=0, mask=mask,
                     vmin=-1, vmax=1, square=True, cbar_kws={"shrink": 0.5})
    cbar = hm.collections[0].colorbar
    cbar.set_ticks([-1, 0, 1])
    cbar.ax.tick_params(labelsize=9)
    ax.set_xticks(np.arange(len(all_input)) + 0.5)
    ax.set_xticklabels(all_input, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(len(all_input)) + 0.5)
    ax.set_yticklabels(all_input, rotation=0, fontsize=7)

    fig.tight_layout()
    out_path = _multitask_out("input_weight_correlation.png", ANAME)
    _save_fig(fig, out_path)


# ─── Figures: Row clusters by period or by task ──────────────────────────────
# Read from multiple_task/sibling_row_sharing.py, which saves one result per
# cohort as multiple_tasks_diagnosis/sibling_row_sharing_{feature}.pkl (every
# clustered run of that cohort) and, for the untrained networks of
# untrained_clustering.py, as sibling_row_sharing_untrained.pkl (one control
# set per architecture, shared by every L2 cohort of it; `lam0.9_untrained`
# for the lambda = 0.9 cohort, see core/multitask_naming.py). Bar statistics
# are read directly; organization recomputes trained/untrained comparisons
# from the saved per-network enrichment values. A row of the
# clustered input / hidden / modulation heatmaps is one task in one trial
# period, and these figures ask whether the row clusters group the rows by
# period or by task.
MULTITASK_DIAGNOSIS_ROOT = Path("multiple_tasks_diagnosis")
# The documented untrained controls (README quick start): ten initializations
# of seed 749's config. Their weights depend on the architecture and the init
# seed only, so this one set serves both L2 cohorts these figures can read.
_UNTRAINED_CLUSTERING_COMMAND = (
    "python multiple_task/untrained_clustering.py --feature L21e4 --seed 749 "
    "--init-seed 0 1 2 3 4 5 6 7 8 9 --skip-completed")
_ROW_SHARING_RESULT_VERSION = 6
_ROW_SHARING_REPRESENTATIONS = (("input", "Input\nneurons"), ("hidden", "Hidden\nneurons"),
                                ("modulation", "Synapses"))
_ROW_ORGANIZATION_PANELS = (("period", "Same period,\ndifferent task"),
                            ("task", "Same task,\ndifferent period"))
_ROW_ORGANIZATION_FIGSIZE = (4.2, 2.6)
_ROW_ORGANIZATION_YTICKS = (0.25, 0.5, 1, 2, 4, 8, 16)
# Within a representation's column the trained runs sit left of the untrained
# controls, each sub-column this far from the column's center.
_ROW_ORGANIZATION_SPLIT = 0.2
_ROW_ORGANIZATION_UNTRAINED_MEDIAN = "0.6"
_ROW_SAME_TASK_BAR = 0.26
_ROW_SAME_TASK_Y_TOP = 112                # head room for the stars above 100%
# Width per group of the per-task / per-period bar figures; with untrained
# networks each representation's slot holds a trained and an untrained bar.
_ROW_SHARING_GROUP_IN = {False: 0.42, True: 0.55}
_ROW_SHARING_CHANCE_COLOR = "0.25"
# Whiskers of the sharing bars: the SD over runs of each run's %.
_ROW_SHARING_SPREAD_COLOR = "0.15"
_ROW_SHARING_SIGNIFICANCE = 0.05


def _row_sharing_commands(untrained=False):
    """Recompute statistics from existing cluster caches, without reclustering."""
    feature = multitask_feature()
    return (f"python multiple_task/sibling_row_sharing.py --feature {feature}"
            + (" --untrained" if untrained else ""))


def _row_sharing_path(untrained=False):
    """The selected cohort's row-cluster sharing result file, or with
    `untrained` that of the untrained controls of its architecture, which
    every L2 cohort of that architecture shares (core/multitask_naming.py)."""
    feature = multitask_feature()
    tag = untrained_sharing_tag(feature) if untrained else feature
    return MULTITASK_DIAGNOSIS_ROOT / f"sibling_row_sharing_{tag}.pkl"


def _load_row_cluster_sharing(untrained=False):
    """The selected cohort's saved row-cluster sharing result, or with
    `untrained` that of its architecture's untrained controls
    (untrained_clustering.py); None with a message when it is missing, older
    than the current statistical schema or of another cohort or architecture."""
    feature = multitask_feature()
    path = _row_sharing_path(untrained)
    command = f"Run {_row_sharing_commands(untrained)}"
    data = _load_pkl_or_skip(path, f"{command}.")
    if data is None:
        return None
    if untrained:
        matches = (data.get("feature") is None
                   and data.get("architecture") == architecture_tag(feature))
        expected = f"{architecture_tag(feature) or 'default'}-architecture untrained"
    else:
        matches = data.get("feature") == feature
        expected = f"{feature} cohort"
    if (data.get("version") != _ROW_SHARING_RESULT_VERSION or not matches
            or data.get("variance_method") != VARIANCE_METHOD
            or data.get("seed") is not None or bool(data.get("untrained")) != untrained):
        if data.get("variance_method") != VARIANCE_METHOD:
            upstream = "untrained_clustering.py" if untrained else "run_pipeline.py"
            command = (f"First rerun clustering via {upstream} for trial_time variance "
                       f"and actual trial endpoints; then {command}")
        print(f"  Skipped: {path} is not a version-{_ROW_SHARING_RESULT_VERSION} {expected} "
              f"result. {command}.")
        return None
    return data


def _load_untrained_row_sharing():
    """The untrained controls' row-cluster sharing result, or None with a
    message when there is none, so a figure draws the trained runs alone."""
    path = _row_sharing_path(untrained=True)
    if path.exists():
        return _load_row_cluster_sharing(untrained=True)
    print(f"  No untrained control ({path.name}); drawing the trained runs only. "
          f"Run {_row_sharing_commands(untrained=True)}. "
          "Only if the untrained cluster caches are missing, first run "
          f"{_UNTRAINED_CLUSTERING_COMMAND}.")
    return None


def _import_sibling_row_sharing():
    """multiple_task/sibling_row_sharing.py as a module. Analysis scripts
    also run as flat modules; in that environment the training script
    multiple_task.py shadows the directory's package name."""
    try:
        import sibling_row_sharing as sharing
    except ModuleNotFoundError as exc:
        if exc.name != "sibling_row_sharing":
            raise
        from multiple_task import sibling_row_sharing as sharing
    return sharing


def _row_sharing_source_rows(data, sharing):
    """(aname, row clusterings) of every network of the saved sharing summary
    `data`, read from the current source caches one network at a time,
    without reclustering. Raises ValueError when a cache is incomplete or
    its cluster counts differ from the summary, so a refreshed source is
    never mixed silently with an older summary."""
    if data.get("mod_g_index") != sharing.diag.MOD_G_INDEX:
        raise ValueError("sharing summary uses a missing or different modulation variant")
    for aname in data["experiments"]:
        rows = sharing.diag._load_experiment(aname, root=MULTITASK_ANALYSIS_ROOT)
        if rows is None or any(rep not in rows for rep in sharing.REPRESENTATIONS):
            raise ValueError(f"{aname}: current clustering is incomplete")
        for rep in sharing.REPRESENTATIONS:
            saved = data.get("organization", {}).get("representations", {}).get(rep, {})
            if sharing._organization_counts(rows[rep]) != saved.get("counts", {}).get(aname):
                raise ValueError(f"{aname}/{rep}: cluster counts differ from the sharing summary")
        yield aname, rows


def _canonical_row_order(names):
    """Indices that put '{rule}-{phase}' rows in the figures' fixed order:
    tasks as in _TASK_DISPLAY, periods chronologically within a task."""
    task_order = {task: i for i, task in enumerate(_TASK_DISPLAY)}
    phase_order = {phase: i for i, phase in enumerate(
        ("stim1", "delay1", "stim2", "delay2", "go1"))}
    parts = [name.rsplit("-", 1) for name in names]
    return sorted(range(len(names)), key=lambda i: (
        task_order.get(parts[i][0], len(task_order)), parts[i][0],
        phase_order.get(parts[i][1], len(phase_order)), parts[i][1]))


# Joint-pair figure: this many row pairs, a bar panel this wide and a row this
# high (inches), the two row labels this far left of the first panel, and the
# short period names of those labels.
_ROW_JOINT_PAIRS_TOP = 20
_ROW_JOINT_PAIRS_PANEL_WIDTH_IN = 0.95
_ROW_JOINT_PAIRS_ROW_IN = 0.18
_ROW_JOINT_PAIRS_LABEL_IN = (-1.34, -0.06)
_ROW_JOINT_PAIRS_PERIODS = {"stim1": "Stim 1", "delay1": "Mem 1", "stim2": "Stim 2",
                            "delay2": "Mem 2", "go1": "Resp"}
_ROW_JOINT_PAIRS_COLOR = "0.3"


def plot_row_cluster_joint_pairs():
    """
    Figure: multitask_row_cluster_joint_pairs.png — the task-period row pairs
    most often placed in one row cluster by the input, the hidden and the
    synapse clustering at once, in the trained MULTITASK_L2 cohort.

    One row per pair, the _ROW_JOINT_PAIRS_TOP pairs with the highest joint
    probability: the fraction of networks in which the two rows share a
    cluster in all three representations (the `joint` matrix of
    sibling_row_sharing.summarize_row_coassignment), most probable at the
    top, ties in the fixed task and period order. Four bar panels share the
    rows: the fraction of networks in which the pair shares a cluster in the
    input, the hidden and the synapse clustering alone, and in all three.
    Each row is labelled by its two rows, task and period, on the period's
    heatmap color. The dashed line of a panel is its mean over all row
    pairs. A proportion of networks has no spread, so there are no whiskers.

    Read with three limits. Most of the leading pairs share a cluster in the
    input and hidden clusterings in every network, so the joint probability
    is close to the synapse one: the figure shows which synapse-level
    pairings also hold at the neuron level. The input rows of periods
    without a changing input are all zero and cluster together by
    construction, which is part of the input panel's 100%. And these are
    raw frequencies of the trained networks, with no chance correction,
    test or untrained control. Read from the current source caches of the
    saved sharing summary's cohort, without reclustering.
    """
    _plot_row_joint_pairs("row_cluster_joint_pairs.png")


def plot_row_cluster_joint_pairs_pro_anti():
    """
    Figure: multitask_row_cluster_joint_pairs_pro_anti.png — the joint-pair
    figure (plot_row_cluster_joint_pairs) for one kind of row pair only: the
    same period of a task and of its pro / anti sibling, e.g. MemoryPro's
    memory row with MemoryAnti's.

    The candidates are the row pairs whose two tasks form a pair of
    sibling_row_sharing.PAIR_GROUPS["Pro / anti"] (DelayPro/Anti,
    MemoryPro/Anti, ReactPro/Anti, the two matching tasks and the two
    category tasks) and whose periods are the same; the modality pairs are
    not included. They are ranked by the joint probability and drawn like
    that figure, at most _ROW_JOINT_PAIRS_TOP of them (the 49-row set has
    twelve, so all are shown). The dashed line of a panel is still its mean
    over all row pairs of any tasks and periods, the level a candidate is
    read against. Same data, limits and raw frequencies as that figure.
    In caches clustered before 2026-11-15 the stimulus-row pairs also depend
    on the stimulus modality the clustering's evaluation trials drew for each
    task (one draw per task and pipeline process, see
    MULTITASK_DESIGNATED_SEEDS), so there they are not a property of the
    networks alone.
    """
    sharing = _import_sibling_row_sharing()
    siblings = {frozenset(pair) for pair in sharing.PAIR_GROUPS["Pro / anti"]}

    def eligible(first_name, second_name):
        (first_rule, first_phase), (second_rule, second_phase) = (
            name.rsplit("-", 1) for name in (first_name, second_name))
        return first_phase == second_phase and frozenset((first_rule, second_rule)) in siblings

    _plot_row_joint_pairs("row_cluster_joint_pairs_pro_anti.png", eligible=eligible,
                          kind="pro / anti same-period ")


def _plot_row_joint_pairs(out_name, eligible=None, kind=""):
    """Renderer of the joint-pair figures (plot_row_cluster_joint_pairs): the
    _ROW_JOINT_PAIRS_TOP row pairs with the highest joint probability among
    the candidates, saved as `out_name`. `eligible(first row name, second row
    name)` selects the candidates (default: every row pair) and `kind` names
    them in the messages; the panels' dashed means stay over all row pairs.
    Skipped, with a note, when no row pair is a candidate."""
    sharing = _import_sibling_row_sharing()
    _ensure_out_dir()
    data = _load_row_cluster_sharing()
    if data is None:
        return
    try:
        summary = sharing.summarize_row_coassignment(_row_sharing_source_rows(data, sharing))
    except ValueError as exc:
        print(f"  Skipped joint-pair figure: {exc}. Check source caches and "
              f"run {_row_sharing_commands()}.")
        return
    order = _canonical_row_order(summary["row_names"])
    names = [summary["row_names"][i] for i in order]
    first, second = np.triu_indices(len(names), k=1)
    panels = [(rep, title.replace("\n", " "), _TASK_SPECIFICITY_COLORS[rep],
               summary["representations"][rep][np.ix_(order, order)][first, second])
              for rep, title in _ROW_SHARING_REPRESENTATIONS]
    joint = summary["joint"][np.ix_(order, order)][first, second]
    panels.append(("joint", "All three", _ROW_JOINT_PAIRS_COLOR, joint))
    candidates = np.arange(joint.size) if eligible is None else np.array(
        [pair for pair in range(joint.size)
         if eligible(names[first[pair]], names[second[pair]])], dtype=int)
    if candidates.size == 0:
        print(f"  Skipped joint-pair figure: no {kind}row pair among the cohort's rows.")
        return
    top = candidates[np.argsort(-joint[candidates], kind="stable")][:_ROW_JOINT_PAIRS_TOP]
    positions = np.arange(top.size)

    fig, axs = plt.subplots(
        1, len(panels), sharex=True, sharey=True,
        figsize=(-2 * _ROW_JOINT_PAIRS_LABEL_IN[0] + 0.2
                 + _ROW_JOINT_PAIRS_PANEL_WIDTH_IN * len(panels),
                 1.0 + _ROW_JOINT_PAIRS_ROW_IN * top.size))
    for ax, (_, title, color, values) in zip(axs, panels):
        ax.barh(positions, 100.0 * values[top], height=0.72, color=color, edgecolor="k",
                linewidth=0.3, zorder=2)
        ax.axvline(100.0 * float(values.mean()), color=_ROW_SHARING_CHANCE_COLOR, linewidth=1.0,
                   linestyle="--", zorder=3)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 100])
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
        ax.tick_params(axis="x", labelsize=7)
        ax.set_yticks([])
        ax.set_title(title, fontsize=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axs[0].set_ylim(top.size - 0.5, -0.5)
    fig.supxlabel("Networks placing the two rows in one cluster", fontsize=8)

    def row_label(name):
        rule, phase = name.rsplit("-", 1)
        return (f"{_TASK_DISPLAY.get(rule, rule)} \u00b7 "
                f"{_ROW_JOINT_PAIRS_PERIODS.get(phase, phase)}"), phase

    row_axis = mpl.transforms.blended_transform_factory(axs[0].transAxes, axs[0].transData)
    for position, pair in zip(positions, top):
        for row, offset in zip((first[pair], second[pair]), _ROW_JOINT_PAIRS_LABEL_IN):
            text, phase = row_label(names[row])
            axs[0].text(0.0, position, text, ha="right", va="center", fontsize=5.5,
                        transform=row_axis + mpl.transforms.ScaledTranslation(
                            offset, 0, fig.dpi_scale_trans),
                        bbox=dict(facecolor=_PHASE_COLORS.get(phase, "none"), edgecolor="none",
                                  boxstyle="round,pad=0.15", alpha=0.8))
    handles = [mpl.lines.Line2D([], [], color=_ROW_SHARING_CHANCE_COLOR, linewidth=1.0,
                                linestyle="--", label="mean over all row pairs")]
    _state_space_figure_legend(fig, handles, top=0.94)
    listed = "; ".join(
        f"{names[first[pair]]} + {names[second[pair]]} "
        + " / ".join(f"{100 * values[pair]:.0f}" for _, _, _, values in panels)
        for pair in top)
    _save_fig(fig, _multitask_out(out_name),
              extra=(f"  {data['feature']}; {summary['n_runs']} trained networks; top {top.size} "
                     f"of {candidates.size} {kind}row pairs by joint probability; "
                     f"{int(np.sum(joint[candidates] >= 0.5))} pairs at >= 50%; "
                     f"mean over all {joint.size} pairs: "
                     + ", ".join(f"{name} {100 * values.mean():.1f}%" for name, _, _, values in panels)
                     + "; pair: input / hidden / synapse / all three (%): " + listed))


# Period-pair figure: at most this many pairs per panel, most probable first
# (five periods give fifteen), a panel this wide and a row this high, in
# inches, and the two period labels of a row this far left of the axis.
_ROW_PERIOD_PAIRS_TOP = 20
_ROW_PERIOD_PAIRS_PANEL_WIDTH_IN = 2.6
_ROW_PERIOD_PAIRS_ROW_IN = 0.17
_ROW_PERIOD_PAIRS_LABEL_IN = (-0.68, -0.06)


def _percent_axis_limit(highest):
    """Upper limit of a percentage axis whose largest drawn value is
    `highest`: the full 100% when the values pass half of it, otherwise the
    multiple of 10 that leaves them some room (at least 10), so a panel of
    small probabilities is not drawn as slivers of a 0-100% axis."""
    if highest > 50.0:
        return 100.0
    return max(10.0, 10.0 * np.ceil(1.15 * highest / 10.0))


def plot_row_cluster_period_pairs():
    """
    Figure: multitask_row_cluster_period_pairs.png — which pairs of trial
    periods tend to share a row cluster, for the input, hidden and synapse
    clusterings of the trained MULTITASK_L2 cohort.

    One panel per representation, one bar per pair of period types (a period
    with itself included: two rows of that period, from different tasks),
    the _ROW_PERIOD_PAIRS_TOP most probable pairs of the panel, most
    probable at the top. In each network the row pairs of the two period
    types that fall in one cluster are counted over all such row pairs
    (sibling_row_sharing.summarize_period_pair_coassignment); the bar is
    the mean of that network-level probability over the networks, the
    whisker its sample SD, clipped to 0-100%. Each panel has its own x
    range (_percent_axis_limit): the full 0-100% when its bars pass 50%, as
    for the input and hidden rows, and a shorter one fitted to the bars
    otherwise, as for the synapse rows, so the panels' bar lengths are not
    comparable and the tick labels carry the scale. The two period names of
    a row sit on their heatmap phase colors (_PHASE_COLORS). The dashed line is
    the cohort mean of the same probability over all row pairs, the level
    the networks' cluster sizes give; it differs between the panels because
    the representations select different numbers of row clusters, so a bar
    is read against its own panel's line. Raw frequencies of the trained
    networks: no chance correction, no test and no untrained control. Read
    from the current source caches of the
    saved sharing summary's cohort, without reclustering.
    """
    sharing = _import_sibling_row_sharing()
    _ensure_out_dir()
    data = _load_row_cluster_sharing()
    if data is None:
        return
    try:
        summary = sharing.summarize_period_pair_coassignment(
            _row_sharing_source_rows(data, sharing))
    except ValueError as exc:
        print(f"  Skipped period-pair figure: {exc}. Check source caches and "
              f"run {_row_sharing_commands()}.")
        return
    pairs, n_runs = summary["pairs"], summary["n_runs"]
    n_shown = min(_ROW_PERIOD_PAIRS_TOP, len(pairs))
    fig, axs = plt.subplots(
        1, len(_ROW_SHARING_REPRESENTATIONS),
        figsize=(_ROW_PERIOD_PAIRS_PANEL_WIDTH_IN * len(_ROW_SHARING_REPRESENTATIONS),
                 1.0 + _ROW_PERIOD_PAIRS_ROW_IN * n_shown))
    label_base = [mpl.transforms.ScaledTranslation(offset, 0, fig.dpi_scale_trans)
                  for offset in _ROW_PERIOD_PAIRS_LABEL_IN]
    notes = []
    for ax, (rep, title) in zip(axs, _ROW_SHARING_REPRESENTATIONS):
        stats = summary["representations"][rep]
        values = 100.0 * stats["fractions"]                 # (networks, period pairs)
        mean = values.mean(axis=0)
        spread = values.std(axis=0, ddof=1) if n_runs > 1 else np.zeros_like(mean)
        order = np.argsort(-mean, kind="stable")[:n_shown]
        positions = np.arange(order.size)
        upper = np.minimum(spread[order], 100.0 - mean[order])
        ax.barh(positions, mean[order], height=0.72, color=_TASK_SPECIFICITY_COLORS[rep],
                edgecolor="k", linewidth=0.3, zorder=2,
                xerr=[np.minimum(spread[order], mean[order]), upper],
                error_kw=dict(ecolor=_ROW_SHARING_SPREAD_COLOR, elinewidth=0.7, capsize=1.5,
                              capthick=0.7))
        baseline = 100.0 * float(stats["any"].mean())
        ax.axvline(baseline, color=_ROW_SHARING_CHANCE_COLOR, linewidth=1.0, linestyle="--",
                   zorder=3)
        row_axis = mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData)
        for position, index in zip(positions, order):
            for phase, offset in zip(pairs[index], label_base):
                ax.text(0.0, position, _PHASE_DISPLAY.get(phase, phase), ha="right", va="center",
                        fontsize=6, transform=row_axis + offset,
                        bbox=dict(facecolor=_PHASE_COLORS.get(phase, "none"), edgecolor="none",
                                  boxstyle="round,pad=0.15", alpha=0.8))
        ax.set_ylim(order.size - 0.5, -0.5)
        ax.set_yticks([])
        limit = _percent_axis_limit(max(float(np.max(mean[order] + upper)), baseline))
        ax.set_xlim(0, limit)
        ax.set_xticks([0, limit / 2, limit])
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlabel("Row pairs in one cluster", fontsize=8)
        ax.set_title(title.replace("\n", " "), fontsize=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        notes.append(f"{rep} (any two rows {baseline:.1f}%): " + ", ".join(
            f"{pairs[index][0]}-{pairs[index][1]} {mean[index]:.1f}% (SD {spread[index]:.1f})"
            for index in order))
    handles = [mpl.lines.Line2D([], [], color=_ROW_SHARING_SPREAD_COLOR, linewidth=0.7,
                                marker="|", markersize=4, label="mean ± SD over networks"),
               mpl.lines.Line2D([], [], color=_ROW_SHARING_CHANCE_COLOR, linewidth=1.0,
                                linestyle="--", label="any two rows")]
    _state_space_figure_legend(fig, handles, top=0.93)
    counts = ", ".join(f"{a}-{b} {count}" for (a, b), count in zip(pairs, summary["n_row_pairs"]))
    _save_fig(fig, _multitask_out("row_cluster_period_pairs.png"),
              extra=(f"  {data['feature']}; {n_runs} trained networks, equal weight; original "
                     f"selected row clusters; raw fractions, no chance correction; row pairs per "
                     f"period pair: {counts}; " + "; ".join(notes)))


def _untrained_provenance(experiments):
    """'seed 749 config, init 0, 1, 2' from the untrained networks' names
    ({aname}_init{k}), or '' when the names do not carry them."""

    configs = sorted({int(match.group(1)) for name in experiments
                      if (match := re.search(r"_seed(\d+)_", name))})
    inits = sorted(int(match.group(1)) for name in experiments
                   if (match := re.search(r"_init(\d+)$", name)))
    if not configs or not inits:
        return ""
    return (f"seed {', '.join(map(str, configs))} config, "
            f"init {', '.join(map(str, inits))}")


def _row_sharing_view_command(entry_key, payload, untrained=False):
    """Suggest the lightweight supplement update when its base summary exists."""
    command = _row_sharing_commands(untrained)
    if entry_key.startswith("variance_partition_") and "organization" in payload:
        return command + " --variance-partition-only"
    if (entry_key.startswith("cut_robustness")
            and payload.get("organization_matched_tasks", {}).get("schema_version") == 1):
        command += " --cut-robustness-only"
    return command


def _load_row_sharing_view(entry_key):
    """Load one all-task or matched-task view with compatible control metadata."""
    _ensure_out_dir()
    data = _load_row_cluster_sharing()
    if data is None:
        return None
    matched = entry_key.endswith("_matched_tasks")
    variance = entry_key.startswith("variance_partition_")
    schema = 2 if variance else 1
    entry = data.get(entry_key)
    if entry is None or ((matched or variance) and entry.get("schema_version") != schema):
        print(f"  Skipped: missing current {entry_key} results. "
              f"Run {_row_sharing_view_command(entry_key, data)}.")
        return None
    untrained = _load_untrained_row_sharing()
    control = {} if untrained is None else untrained.get(entry_key, {})
    if untrained is not None and matched:
        # The first period supplement used `tasks` for this metadata; the
        # task view needs that key for its actual per-task statistics.
        if (control.get("schema_version") != schema
                or control.get("task_names", control.get("tasks"))
                != entry.get("task_names", entry.get("tasks"))
                or control.get("phases") != entry["phases"]):
            print("  Skipped untrained supplement: matched tasks/phases missing or different. "
                  f"Run {_row_sharing_view_command(entry_key, untrained, untrained=True)}.")
            untrained, control = None, {}
    return data, entry, untrained, control


def _organization_values(entry, pair_class, include_zero=False):
    """One representation's per-run enrichments of `pair_class` that a log
    axis can show (finite and positive), or all nonnegative values for the
    matched-task linear plot and its tests."""
    values = np.asarray(entry["enrichment"][pair_class], dtype=float)
    return values[np.isfinite(values) & ((values >= 0) if include_zero else (values > 0))]


def plot_row_cluster_organization():
    """
    Figure: multitask_row_cluster_organization.png — are the rows of the
    clustered input, hidden and modulation heatmaps (one row per task and
    trial period) grouped by period or by task, and does training make them
    so? Every clustered run of the MULTITASK_L2 cohort, every task, beside
    the untrained networks of the cohort's architecture when they are
    clustered (one set per architecture, shared by every L2 cohort of it).

    Left panel: two rows of one period from different tasks; right panel: two
    rows of one task from different periods. Each point is one network's fold
    enrichment, the fraction of such row pairs that share a row cluster over
    the fraction of any two rows that do, which is the chance the network's
    cluster sizes give; so 1 (dashed) is chance on both panels, and the
    representations compare although they have different numbers of row
    clusters. Each panel has its own logarithmic y range. In each representation's column
    the trained runs (filled, black median dash) sit left of the untrained
    networks (hollow, gray median dash: untrained_clustering.py, fresh
    weights of one run's config of the same architecture, clustered by the
    same pipeline; the saved message names the config and init seeds).
    The text above a column is the raw two-sided Mann-Whitney p of trained
    against untrained, or, without untrained networks, the two-sided
    Wilcoxon signed-rank p of the trained runs against 1. These organization
    p values are not the BH-adjusted q values of the two sharing bar figures.
    The saved message
    adds the trained runs' paired Wilcoxon p of task-minus-period enrichment
    between representations. Read from
    multiple_tasks_diagnosis/sibling_row_sharing_{feature}.pkl and the
    architecture's shared control sibling_row_sharing_untrained.pkl
    (multiple_task/sibling_row_sharing.py); skipped without the trained
    result, drawn without the untrained networks when theirs is missing.
    """
    _plot_row_cluster_organization("organization", "row_cluster_organization.png")


def plot_row_cluster_organization_matched_tasks():
    """The same five tasks, with all 300 selected row pairs as the baseline.
    A linear axis retains zero-sharing networks in both the plot and tests.
    """
    _plot_row_cluster_organization(
        "organization_matched_tasks", "row_cluster_organization_matched_tasks.png")


_CLUSTER_COUNT_PANELS = (("row_k", "Row clusters\n(task × period rows)"),
                         ("col_k", "Column clusters\n(neurons; synapses for modulation)"))


def _variance_partition_samples(entry, experiments):
    """Validate additive fractions and preserve undefined, constant-network rows."""
    samples = {}
    components = ("task", "period", "residual")
    for rep, _ in _ROW_SHARING_REPRESENTATIONS:
        stats = entry["representations"][rep]
        if stats["anames"] != experiments or len(set(experiments)) != len(experiments):
            raise ValueError("Variance partition must use the saved cohort in the same order")
        values = np.array([stats["fractions"][key] for key in components], dtype=float).T
        ss = np.array([stats["ss"][key] for key in components], dtype=float).T
        total = np.asarray(stats["ss"]["total"], dtype=float)
        if (values.shape != (len(experiments), 3) or ss.shape != values.shape
                or total.shape != (len(experiments),) or not np.isfinite(ss).all()
                or not np.isfinite(total).all() or (ss < 0).any() or (total < 0).any()
                or not np.allclose(ss.sum(axis=1), total, rtol=1e-10, atol=0)):
            raise ValueError("Invalid variance partition sums of squares")
        valid = total > 0
        if (not np.isnan(values[~valid]).all() or not np.isfinite(values[valid]).all()
                or not np.allclose(values[valid], ss[valid] / total[valid, None])
                or not np.allclose(values[valid].sum(axis=1), 1)
                or stats["n_valid"] != int(valid.sum())):
            raise ValueError("Invalid variance partition fractions")
        samples[rep] = values[valid]
    return samples


def _variance_partition_comparisons(trained, control):
    """Six network-level tests: task/period x three representations, one BH family.

    Undefined fractions are removed together by _variance_partition_samples.
    Untestable comparisons occupy a p=1 slot in the six-test correction but
    are returned as NaN, so a smaller valid cohort never shrinks the family.
    """
    from scipy.stats import false_discovery_control, mannwhitneyu

    tests, p_values = {}, []
    for rep, _ in _ROW_SHARING_REPRESENTATIONS:
        for i, key in enumerate(("task", "period")):
            a, b = trained[rep], control.get(rep, np.empty((0, 3)))
            p = (float(mannwhitneyu(a[:, i], b[:, i], alternative="two-sided",
                                    method="asymptotic", use_continuity=True).pvalue)
                 if len(a) >= 2 and len(b) >= 2 else float("nan"))
            tests[(rep, key)] = {"p": p, "n_trained": len(a), "n_untrained": len(b)}
            p_values.append(p if np.isfinite(p) else 1.0)
    for stats, q in zip(tests.values(), false_discovery_control(p_values, method="bh")):
        stats["q"] = float(q) if np.isfinite(stats["p"]) else float("nan")
    return tests


def plot_variance_partition_matched_tasks():
    """Balanced five-task/five-period partition; equivalent to orthogonal main effects."""
    _plot_variance_partition("variance_partition_matched_tasks", "variance_partition_matched_tasks.png")


def plot_variance_partition_all():
    """All observed rows, equally weighted; average incremental SS over factor orders.

    Because tasks have different available phases, these allocations include
    overlapping information and are not unique independent main effects.
    """
    _plot_variance_partition("variance_partition_all", "variance_partition_all.png")


def _plot_variance_partition(entry_key, out_filename):
    """Shared display and tests for all-task and matched variance partitions.

    Both views retain full-task feature normalization. A single panel groups the
    three representations by component, in the style of same_task_seeds:
    filled trained bars, hollow untrained bars and sample-SD whiskers around
    equal-network means. Residual includes interaction and estimation noise.
    Bracketed stars compare trained against untrained (two-sided, tie/continuity-
    corrected asymptotic Mann-Whitney; BH over six task/period tests). There is
    no chance baseline; fractions are descriptive, not causal effects. Exact
    p/q values and valid network counts are retained in the save message.
    """
    loaded = _load_row_sharing_view(entry_key)
    if loaded is None:
        return
    data, entry, untrained, control = loaded
    metadata = ("schema_version", "variance_method", "normalization", "allocation",
                "row_weighting", "task_names", "phases", "row_names")
    if entry.get("variance_method") != VARIANCE_METHOD or any(not entry.get(key) for key in metadata):
        print("  Skipped variance partition: missing current feature method metadata. "
              f"Run {_row_sharing_view_command(entry_key, data)}.")
        return
    if untrained is not None and any(control.get(key) != entry[key] for key in metadata):
        print("  Skipped untrained variance partition: missing result or feature methods/rows differ. "
              f"Run {_row_sharing_view_command(entry_key, untrained, True)}.")
        untrained, control = None, {}
    trained = _variance_partition_samples(entry, data["experiments"])
    fresh = _variance_partition_samples(control, untrained["experiments"]) if control else {}
    tests = _variance_partition_comparisons(trained, fresh)
    components = ("task", "period", "residual")
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    width = _ROW_SAME_TASK_BAR * (0.45 if fresh else 0.9)
    notes, low, high = [], 0., _ROW_SAME_TASK_Y_TOP
    for position, key in enumerate(components):
        for k, (rep, _) in enumerate(_ROW_SHARING_REPRESENTATIONS):
            center = position + (k - 1) * _ROW_SAME_TASK_BAR
            color = _TASK_SPECIFICITY_COLORS[rep]
            groups = [("trained", trained[rep], center - width / 2 if fresh else center,
                       dict(color=color, edgecolor="k", linewidth=0.3))]
            if fresh:
                groups.append(("untrained", fresh[rep], center + width / 2,
                               dict(color="white", edgecolor=color, linewidth=0.6)))
            pair_top = 0.
            for cohort, values, x, style in groups:
                if not len(values):
                    notes.append(f"{rep} {key} {cohort}: valid n=0; undefined")
                    continue
                samples = 100 * values[:, position]
                height = float(samples.mean())
                spread = float(samples.std(ddof=1)) if len(samples) > 1 else 0.
                ax.bar(x, height, width=width * 0.92, zorder=2, **style)
                if spread > 0:
                    ax.errorbar(x, height, yerr=spread, color=_ROW_SHARING_SPREAD_COLOR,
                                linewidth=0.7, capsize=1.5, capthick=0.7, zorder=4)
                low = min(low, height - spread)
                pair_top = max(pair_top, height + spread)
                notes.append(f"{rep} {key} {cohort}: {height:.6g}%, SD={spread:.6g} pp, "
                             f"valid n={len(samples)}")
            if key != "residual":
                stats = tests[(rep, key)]
                if stats["q"] < _ROW_SHARING_SIGNIFICANCE:
                    # Connect the cohort twins: these stars test a group
                    # difference, unlike the sharing figures' chance tests.
                    y = pair_top + 1.5
                    ax.plot([center - width / 2, center - width / 2,
                             center + width / 2, center + width / 2],
                            [y, y + 1.2, y + 1.2, y], color="0.3", linewidth=0.5)
                    ax.text(center, y + 1.2, "*", ha="center", va="bottom", fontsize=6)
                    pair_top = y + 7
                notes.append(f"{rep} {key}: p={stats['p']:.6g}, q={stats['q']:.6g}")
            high = max(high, pair_top)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Task", "Period", "Interaction / residual"],
                       rotation=0, ha="center", fontsize=6)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(low - 2 if low < 0 else 0, high)
    ax.set_yticks([0, 50, 100])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax.spines["left"].set_bounds(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylabel("Fraction of variance-profile\nvariation", fontsize=8)
    handles = [mpl.patches.Patch(facecolor=_TASK_SPECIFICITY_COLORS[rep], edgecolor="k",
                                 linewidth=0.3, label=label.replace("\n", " "))
               for rep, label in _ROW_SHARING_REPRESENTATIONS]
    if fresh:
        handles.append(mpl.patches.Patch(facecolor="white", edgecolor="0.3", linewidth=0.6,
                                         label="untrained (hollow)"))
    handles.append(mpl.lines.Line2D([], [], color=_ROW_SHARING_SPREAD_COLOR, linewidth=0.7,
                                    marker="_", markersize=4, label="mean ± SD over runs"))
    if fresh:
        handles.append(mpl.lines.Line2D([], [], linestyle="none", marker="$*$", color="k",
                                        markersize=5, label="trained vs untrained\nBH-FDR q < 0.05"))
    _state_space_figure_legend(fig, handles, ncol=3, top=0.8)
    _save_fig(fig, _multitask_out(out_filename),
              extra=(f"  {data['feature']}; {entry_key}; {len(entry['task_names'])} tasks, "
                     f"{len(entry['row_names'])} observed task-period rows; "
                     f"{entry['row_weighting']}; {entry['allocation']}; "
                     "BH across six task/period cohort comparisons within this view; " + "; ".join(notes)))


def plot_row_cluster_counts_seeds():
    """
    Figure: multitask_row_cluster_counts_seeds.png — how many clusters the
    clustering selected per network: left the task × period row clusters,
    right the column clusters (neurons of the input and hidden heatmaps,
    synapses of the modulation one at its plotted pre-grouping), of the
    normalized clustering whose labels every row-cluster figure reads. Bars
    are medians over the networks of the MULTITASK_L2 cohort with
    interquartile whiskers (the counts are skewed: the hidden column count
    runs from 5 to over 100, so a mean with its SD reached below zero);
    hollow twins are the architecture's untrained
    networks, as in row_cluster_same_period_seeds. A bracket over each pair
    carries the two-sided Mann-Whitney test of trained against untrained,
    computed here: a star for BH q < 0.05 over the figure's six tests,
    "n.s." otherwise. The save message adds medians, ranges, p and q per
    representation and axis. Read from the `cluster_counts` entry of the
    sharing results (sibling_row_sharing.py).
    """
    from scipy.stats import false_discovery_control, mannwhitneyu

    loaded = _load_row_sharing_view("cluster_counts")
    if loaded is None:
        return
    data, entry, untrained, control = loaded
    if untrained is not None and not control:
        print("  Skipped untrained cluster counts: missing from the control result. "
              f"Run {_row_sharing_view_command('cluster_counts', untrained, True)}.")
    reps, control_reps = entry["representations"], control.get("representations", {})
    columns = [(rep, label) for rep, label in _ROW_SHARING_REPRESENTATIONS if rep in reps]
    split = bool(control_reps)
    width = 0.36 if split else 0.6
    # Trained against untrained per (axis, representation): two-sided
    # Mann-Whitney, BH-adjusted over the figure's tests.
    counts = {(axis_key, rep): (np.asarray(reps[rep][axis_key], dtype=float),
                                np.asarray(control_reps[rep][axis_key], dtype=float)
                                if rep in control_reps else np.array([]))
              for axis_key, _ in _CLUSTER_COUNT_PANELS for rep, _ in columns}
    tested = [key for key, (_, fresh) in counts.items() if fresh.size]
    p_values = [float(mannwhitneyu(*counts[key], alternative="two-sided").pvalue) for key in tested]
    tests = dict(zip(tested, zip(p_values, false_discovery_control(p_values, method="bh")
                                 if p_values else [])))
    fig, axs = plt.subplots(1, 2, figsize=(4.6, 2.4))
    notes = []
    for ax, (axis_key, title) in zip(axs, _CLUSTER_COUNT_PANELS):
        # The tallest whisker of the panel scales the brackets and the axis.
        panel_top = max(np.percentile(values, 75) for key, pair in counts.items()
                        if key[0] == axis_key for values in pair if values.size)
        for position, (rep, _) in enumerate(columns):
            color = _TASK_SPECIFICITY_COLORS[rep]
            trained, fresh = counts[(axis_key, rep)]
            groups = [(trained, position - width / 2 if split else position,
                       dict(color=color, edgecolor="k", linewidth=0.3))]
            if fresh.size:
                groups.append((fresh, position + width / 2,
                               dict(color="white", edgecolor=color, linewidth=0.6)))
            for values, x, style in groups:
                median = float(np.median(values))
                lower, upper = np.percentile(values, [25, 75])
                ax.bar(x, median, width=width * 0.92, zorder=2, **style)
                if upper > lower:
                    ax.errorbar(x, median, yerr=[[median - lower], [upper - median]],
                                color=_ROW_SHARING_SPREAD_COLOR, linewidth=0.7, capsize=1.5,
                                capthick=0.7, zorder=4)
            note = (f"{axis_key} {rep}: trained median {np.median(trained):g}, range "
                    f"{int(trained.min())}-{int(trained.max())}")
            if fresh.size:
                p_value, q_value = tests[(axis_key, rep)]
                note += (f"; untrained median {np.median(fresh):g}, range {int(fresh.min())}-"
                         f"{int(fresh.max())}; Mann-Whitney p = {p_value:.2g}, q = {q_value:.2g}")
                # The bracket joins the cohort twins over their higher whisker.
                y = max(np.percentile(trained, 75), np.percentile(fresh, 75)) + 0.05 * panel_top
                tip = 0.03 * panel_top
                ax.plot([position - width / 2, position - width / 2,
                         position + width / 2, position + width / 2],
                        [y, y + tip, y + tip, y], color="0.3", linewidth=0.5)
                significant = q_value < _ROW_SHARING_SIGNIFICANCE
                ax.text(position, y + tip, "*" if significant else "n.s.", ha="center",
                        va="bottom", fontsize=6 if significant else 5,
                        color="k" if significant else "0.45")
            notes.append(note)
        ax.set_ylim(0, panel_top * 1.2)
        ax.set_title(title, fontsize=8)
        ax.set_xticks(np.arange(len(columns)))
        ax.set_xticklabels([label for _, label in columns], fontsize=6)
        ax.set_xlim(-0.6, len(columns) - 0.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4, integer=True))
    axs[0].set_ylabel("Selected number of clusters", fontsize=8)
    handles = [mpl.patches.Patch(facecolor=_TASK_SPECIFICITY_COLORS[rep], edgecolor="k",
                                 linewidth=0.3, label=label.replace("\n", " "))
               for rep, label in columns]
    if split:
        handles.append(mpl.patches.Patch(facecolor="white", edgecolor="0.3", linewidth=0.6,
                                         label="untrained (hollow)"))
    handles.append(mpl.lines.Line2D([], [], color=_ROW_SHARING_SPREAD_COLOR, linewidth=0.7,
                                    marker="_", markersize=4, label="median, IQR over networks"))
    if tests:
        handles.append(mpl.lines.Line2D(
            [], [], linestyle="none", marker="$*$", color="k", markersize=5,
            label=f"q < {_ROW_SHARING_SIGNIFICANCE} trained vs untrained (Mann\u2013Whitney, BH)"))
    _state_space_figure_legend(fig, handles, ncol=3, top=0.84)
    n_runs = max(len(reps[rep]["anames"]) for rep, _ in columns)
    _save_fig(fig, _multitask_out("row_cluster_counts_seeds.png"),
              extra=(f"  {n_runs} {data['feature']} runs{_row_sharing_untrained_note(untrained)}; "
                     f"{entry['k_definition']}; " + "; ".join(notes)))


def _count_range(values):
    """'12' or '12–15': the range of integer counts over networks."""
    low, high = int(min(values)), int(max(values))
    return str(low) if low == high else f"{low}–{high}"


def _cut_robustness_tick_labels(cohort_cuts, k_values):
    """Tick labels of the cut-robustness x axis, and the matching axis label.

    Each label gives the target K, followed in parentheses by the range over
    the networks of every cohort of `cohort_cuts` ([(cohort, [cut per K])])
    of the full-tree count when tied merge heights keep it below K.
    """
    labels = []
    for index, k in enumerate(k_values):
        full = [count for _, cuts in cohort_cuts for count in cuts[index]["actual_k"]]
        labels.append(str(k) if set(full) == {k} else f"{k} ({_count_range(full)})")
    return labels, "Full-tree cluster target K"


_CUT_PAIR_CLASSES = (("task", "Same task,\ndifferent period"),
                     ("period", "Same period,\ndifferent task"),
                     ("neither", "Different task\nand period"))


def _cut_sharing_fractions(cut, pair_class):
    """Per network of one saved cut, in cohort order: the fraction of its
    `pair_class` row pairs (`_organization_counts` classes, "any" for every
    pair) that fall in one cluster; NaN for a network without such pairs."""
    return np.array([counts[pair_class]["n_shared"] / counts[pair_class]["n_pairs"]
                     if counts[pair_class]["n_pairs"] else np.nan
                     for counts in (cut["counts"][aname] for aname in cut["anames"])],
                    dtype=float)


def plot_row_cluster_cut_robustness():
    """Synapse row co-clustering after full-tree recuts, over every row of
    every task: the all-task twin of row_cluster_cut_robustness_matched_tasks,
    with the same panels, cohorts and K grid. Every pair of a network's rows
    enters (for a complete run 258 same-period, 70 same-task and 848
    unrelated pairs of the 49 rows), so the periods differ in task
    composition; the ticks carry K alone. Figure
    multitask_row_cluster_cut_robustness.png.
    """
    _plot_row_cluster_cut_robustness("cut_robustness_all", "row_cluster_cut_robustness.png",
                                     "All tasks")


def plot_row_cluster_cut_robustness_matched_tasks():
    """Synapse row co-clustering after full-tree recuts, among the 25 rows of
    the same five tasks (50 same-task, 50 same-period and 200 unrelated pairs).

    One panel per pair class (`_CUT_PAIR_CLASSES`): the fraction of those
    pairs that fall in one cluster at each K, as cohort means with SD
    whiskers over networks, trained solid and untrained dashed at the same
    K, on one shared 0-1 axis; the thin grey line of each cohort is the
    fraction over all pairs, the baseline of the organization figure's
    enrichments. K is the maxclust target (ties retained); the ticks carry
    K alone, as in the all-task twin, and the save message reports how many
    clusters each cut forms among the 25 selected rows, per cohort. The same
    networks recur across cuts, so no across-cut significance tests.
    """
    _plot_row_cluster_cut_robustness(
        "cut_robustness_matched_tasks", "row_cluster_cut_robustness_matched_tasks.png",
        "Same five tasks", selected_rows="the 25 rows")


def _plot_row_cluster_cut_robustness(entry_key, out_filename, rows_title, selected_rows=None):
    """Draw the saved cut entry `entry_key` of the trained runs, with the
    untrained control when its K grid and cut method match, into
    `out_filename`: one panel per pair class of `_CUT_PAIR_CLASSES` with the
    fraction of those row pairs in one cluster per K (see
    plot_row_cluster_cut_robustness_matched_tasks). `rows_title` names the
    rows in the suptitle and `selected_rows` their selection, if any, whose
    cluster counts the save message then reports."""
    loaded = _load_row_sharing_view(entry_key)
    if loaded is None:
        return
    data, entry, untrained, control = loaded
    if control and (control["k_values"] != entry["k_values"]
                    or control["cut_method"] != entry["cut_method"]):
        print("  Skipped untrained cut robustness: K grid or cut method differs. "
              f"Run {_row_sharing_view_command(entry_key, untrained, True)}.")
        control = {}
    k_values = entry["k_values"]
    x = np.asarray(k_values, dtype=float)
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.8), sharey=True)
    notes, handles, cohort_cuts = [], [], []
    for source, payload, color, style, cohort in (
            (entry, data, _TASK_SPECIFICITY_COLORS["modulation"], "-", "trained"),
            (control, untrained, "0.4", "--", "untrained")):
        if not source:
            continue
        cuts = [source["cuts"][k] for k in k_values]
        if any(cut["anames"] != payload["experiments"] for cut in cuts):
            plt.close(fig)
            raise ValueError("Cut robustness must use the saved cohort in the same order at every K")
        cohort_cuts.append((cohort, cuts))
        handles.append(mpl.lines.Line2D([], [], color=color, linestyle=style, linewidth=1.8,
                                        label=f"{cohort} (n={len(payload['experiments'])})"))
        baseline = np.array([np.nanmean(_cut_sharing_fractions(cut, "any")) for cut in cuts])
        notes.append(f"{cohort} all-pair shared fraction means={np.round(baseline, 3).tolist()}")
        for ax, (pair_class, _) in zip(axs, _CUT_PAIR_CLASSES):
            finite = [v[np.isfinite(v)] for v in
                      (_cut_sharing_fractions(cut, pair_class) for cut in cuts)]
            means = np.array([v.mean() if v.size else np.nan for v in finite])
            sds = np.array([v.std(ddof=1) if v.size > 1 else 0.0 for v in finite])
            ax.plot(x, baseline, color="0.75", linestyle=style, linewidth=0.8, zorder=2)
            ax.errorbar(x, means, yerr=sds, color=color, linestyle=style, marker="o",
                        markersize=3, linewidth=1.8, elinewidth=0.8, capsize=2, zorder=4)
            notes.append(f"{cohort} {pair_class} shared fraction means={np.round(means, 3).tolist()}, "
                         f"SDs={np.round(sds, 3).tolist()}, valid n={[v.size for v in finite]}")
        notes.append(f"{cohort} actual full-tree K ranges=" + str([
            (min(cut["actual_k"]), max(cut["actual_k"])) for cut in cuts]))
        if selected_rows:
            notes.append(f"{cohort} clusters among {selected_rows}=" + str([
                (min(cut["matched_k"]), max(cut["matched_k"])) for cut in cuts]))
    handles.append(mpl.lines.Line2D([], [], color="0.75", linewidth=0.8,
                                    label="all pairs (thin grey)"))
    tick_labels, xlabel = _cut_robustness_tick_labels(cohort_cuts, k_values)
    for ax, (_, title) in zip(axs, _CUT_PAIR_CLASSES):
        ax.set_title(title, fontsize=8)
        ax.set_xlabel(xlabel, fontsize=7)
        ax.set_xticks(k_values)
        ax.set_xticklabels(tick_labels, fontsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylim(0, 1)
    axs[0].set_yticks([0, 0.5, 1])
    axs[0].set_ylabel("Row pairs in one cluster\n(fraction)", fontsize=8)
    fig.suptitle(f"{rows_title}; synapses; mean ± SD over networks", y=0.87, fontsize=7)
    _state_space_figure_legend(fig, handles, ncol=len(handles), top=0.9)
    _save_fig(fig, _multitask_out(out_filename),
              extra=f"  {data['feature']}; K={k_values}; " + "; ".join(notes))


def _plot_row_cluster_organization(entry_key, out_filename):
    from scipy.stats import mannwhitneyu

    loaded = _load_row_sharing_view(entry_key)
    if loaded is None:
        return
    data, entry, untrained, control_entry = loaded
    matched = entry_key.endswith("_matched_tasks")
    reps = entry["representations"]
    columns = [(rep, label) for rep, label in _ROW_SHARING_REPRESENTATIONS if rep in reps]
    if not columns:
        print("  Skipped: the result holds no organization check.")
        return
    control = control_entry.get("representations", {})
    split = _ROW_ORGANIZATION_SPLIT if control else 0.0
    half_width = 0.13 if control else 0.28

    fig, axs = plt.subplots(1, len(_ROW_ORGANIZATION_PANELS), figsize=_ROW_ORGANIZATION_FIGSIZE)
    tests = []
    for ax, (pair_class, title) in zip(axs, _ROW_ORGANIZATION_PANELS):
        low = high = 1.0
        ax.axhline(1.0, color="0.6", linewidth=0.7, linestyle="--", zorder=1)
        for position, (rep, _) in enumerate(columns):
            color = _TASK_SPECIFICITY_COLORS[rep]
            trained = _organization_values(reps[rep], pair_class, include_zero=matched)
            groups = [(position - split, trained, color, _TREND_LINE_COLOR)]
            fresh = (_organization_values(control[rep], pair_class, include_zero=matched) if rep in control
                     else np.array([]))
            if fresh.size:
                groups.append((position + split, fresh, "white",
                               _ROW_ORGANIZATION_UNTRAINED_MEDIAN))
            for x, values, face, median_color in groups:
                if not values.size:
                    continue
                ax.scatter(x + _run_offsets(values.size, 0.035, half_width), values, s=12,
                           color=face, edgecolors=color, linewidths=0.6, alpha=0.8,
                           zorder=3)
                ax.hlines(np.median(values), x - half_width - 0.02, x + half_width + 0.02,
                          color=median_color, linewidth=1.8, zorder=4)
                low, high = min(low, values.min()), max(high, values.max())
            if fresh.size and trained.size:
                p_value = float(mannwhitneyu(trained, fresh, alternative="two-sided").pvalue)
                tests.append(f"{pair_class} {rep} trained {np.median(trained):.2f}x vs "
                             f"untrained {np.median(fresh):.2f}x, Mann-Whitney p = "
                             f"{p_value:.2g}")
            else:
                p_value = reps[rep]["p_vs_one"][pair_class]
            ax.text(position, 0.98, _short_p(p_value), ha="center", va="top", fontsize=5,
                    color="0.3", transform=mpl.transforms.blended_transform_factory(
                        ax.transData, ax.transAxes))
        ax.set_title(title, fontsize=8)
        ax.set_xticks(np.arange(len(columns)))
        ax.set_xticklabels([label for _, label in columns], fontsize=6)
        ax.set_xlim(-0.6, len(columns) - 0.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7)
        if matched:
            # Keep real zero-sharing observations visible on a linear axis.
            ax.set_ylim(-0.12, high * 1.3)
            ticks = list(range(int(np.floor(high * 1.3)) + 1))
        else:
            ax.set_yscale("log", base=2)
            ax.set_ylim(low / 1.3, high * 2.2)
            ticks = [tick for tick in _ROW_ORGANIZATION_YTICKS if low / 1.3 <= tick <= high * 2.2]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{tick:g}\u00d7" for tick in ticks])
        ax.yaxis.set_minor_locator(mticker.NullLocator())
    if matched:
        fig.suptitle("Same five tasks; original clustering retained", y=0.88, fontsize=7)
    axs[0].set_ylabel("Row pairs in one cluster\n(fold over chance)", fontsize=8)
    handles = [mpl.lines.Line2D([], [], color=_TREND_LINE_COLOR, linewidth=1.8,
                                label="trained, median")]
    if control:
        handles.append(mpl.lines.Line2D([], [], color=_ROW_ORGANIZATION_UNTRAINED_MEDIAN,
                                        linewidth=1.8, label="untrained, median"))
    handles.append(mpl.lines.Line2D([], [], color="0.6", linewidth=0.7, linestyle="--",
                                    label="chance"))
    _state_space_figure_legend(fig, handles, ncol=len(handles), top=0.92)
    n_runs = max(len(reps[rep]["anames"]) for rep, _ in columns)
    medians = "; ".join(
        f"{rep} " + ", ".join(f"{name} {reps[rep]['median'][name]:.2f}x"
                              for name, _ in _ROW_ORGANIZATION_PANELS)
        for rep, _ in columns)
    contrasts = "; ".join(f"{name.replace('_vs_', ' vs ')} p = {p_value:.2g}"
                          for name, p_value in entry["contrast_p"].items())
    n_untrained = (max(len(entry["anames"]) for entry in control.values()) if control else 0)
    provenance = _untrained_provenance(untrained["experiments"]) if control else ""
    note = ("; matched tasks: " + ", ".join(entry["task_names"])
            + "; baseline: all 300 pairs of the selected 25 rows; zero enrichments included"
            if matched else "")
    _save_fig(fig, _multitask_out(out_filename),
              extra=(f"  {n_runs} {data['feature']} runs, {n_untrained} untrained networks"
                     + (f" ({provenance})" if provenance else "") + "; "
                     f"trained median enrichment: {medians}; task - period enrichment, "
                     f"paired Wilcoxon: {contrasts}"
                     + (f"; {'; '.join(tests)}" if tests else "") + note))


def _row_sharing_run_values(stats):
    """Each network's sharing and restricted-null chance percentages,
    from saved observed/expected counts."""
    runs = list(stats["per_run"].values())
    shared = np.array([100.0 * run["observed"] / run["n_cells"] for run in runs])
    chance = np.array([100.0 * run["expected"] / run["n_cells"] for run in runs])
    return shared, chance


def _row_sharing_bar_values(stats):
    """Saved network-mean sharing and null mean, plus sample SD across networks."""
    shared, _ = _row_sharing_run_values(stats)
    spread = float(shared.std(ddof=1)) if shared.size > 1 else 0.0
    return stats["pct_same_cluster"], 100 * stats["chance_mean"], spread


def _draw_row_sharing_bars(ax, x0, trained, untrained=None):
    """Run-mean bars, restricted-null chance dashes and BH q stars.
    Trained bars are filled; optional untrained twins are hollow. Whiskers
    show sample SD across networks. Returns the highest drawn y."""
    split = untrained is not None
    width = _ROW_SAME_TASK_BAR * (0.45 if split else 0.9)
    top = 0.0
    for k, (rep, _) in enumerate(_ROW_SHARING_REPRESENTATIONS):
        center = x0 + (k - 1) * _ROW_SAME_TASK_BAR
        color = _TASK_SPECIFICITY_COLORS[rep]
        bars = [(trained.get(rep), center - width / 2 if split else center,
                 dict(color=color, edgecolor="k", linewidth=0.3))]
        if split:
            bars.append((untrained.get(rep), center + width / 2,
                         dict(color="white", edgecolor=color, linewidth=0.6)))
        for stats, x, style in bars:
            if stats is None:
                continue
            height, chance, spread = _row_sharing_bar_values(stats)
            ax.bar(x, height, width=width * 0.92, zorder=2, **style)
            if spread > 0:
                ax.errorbar(x, height, yerr=spread, color=_ROW_SHARING_SPREAD_COLOR,
                            linewidth=0.7, capsize=1.5, capthick=0.7, zorder=4)
            ax.hlines(chance, x - width * 0.46, x + width * 0.46,
                      color=_ROW_SHARING_CHANCE_COLOR, linewidth=1.0, zorder=3)
            top = max(top, height + spread, chance)
            if stats["q_fdr"] < _ROW_SHARING_SIGNIFICANCE:
                ax.text(x, max(height + spread, chance) + 1.5, "*", ha="center", va="bottom",
                        fontsize=6)
                top = max(top, height + spread + 6, chance + 6)
    return top


def _row_sharing_bar_figure(groups, labels, ylabel, untrained):
    """(fig, ax) of a per-task / per-period row-sharing figure: one
    `_draw_row_sharing_bars` group per (trained, untrained) entry of `groups`,
    labeled `labels` on x, with percentage ticks and the legend; `untrained`
    says whether the untrained networks are drawn. Bars show means over
    networks with SD whiskers; the axis expands to keep both ends visible."""
    fig, ax = plt.subplots(1, 1, figsize=(1.0 + _ROW_SHARING_GROUP_IN[untrained] * len(groups),
                                          2.4))
    top = _ROW_SAME_TASK_Y_TOP
    for position, (trained, control) in enumerate(groups):
        top = max(top, _draw_row_sharing_bars(ax, position, trained,
                                              control if untrained else None))
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=6)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    # SD is descriptive, not a bounded interval; keep both whisker ends visible.
    low = float(ax.dataLim.ymin)
    ax.set_ylim(min(0.0, low - 2 if low < 0 else 0.0), top)
    ax.set_yticks([0, 50, 100])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value:.0f}%"))
    ax.spines["left"].set_bounds(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylabel(ylabel, fontsize=8)
    handles = [mpl.patches.Patch(facecolor=_TASK_SPECIFICITY_COLORS[rep], edgecolor="k",
                                 linewidth=0.3, label=label.replace("\n", " "))
               for rep, label in _ROW_SHARING_REPRESENTATIONS]
    if untrained:
        handles.append(mpl.patches.Patch(facecolor="white", edgecolor="0.3", linewidth=0.6,
                                         label="untrained (hollow)"))
    handles.append(mpl.lines.Line2D([], [], color=_ROW_SHARING_CHANCE_COLOR, linewidth=1.0,
                                    label="chance"))
    handles.append(mpl.lines.Line2D([], [], color=_ROW_SHARING_SPREAD_COLOR, linewidth=0.7,
                                    marker="_", markersize=4, label="mean ± SD over runs"))
    handles.append(mpl.lines.Line2D([], [], linestyle="none", marker="$*$", color="k",
                                    markersize=5,
                                    label=f"permutation, BH-FDR q < {_ROW_SHARING_SIGNIFICANCE}"))
    # A narrow figure (few groups) wraps its legend onto more rows.
    ncol = len(handles) if len(groups) >= 8 else 4
    n_rows = -(-len(handles) // ncol)
    _state_space_figure_legend(fig, handles, ncol=ncol, top=0.9 if n_rows == 1 else 0.8)
    return fig, ax


def _row_sharing_untrained_note(untrained):
    """'; N untrained networks (seed S config, init ...)' for a save message,
    or '' without untrained networks."""
    if untrained is None:
        return ""
    provenance = _untrained_provenance(untrained["experiments"])
    return (f"; {len(untrained['experiments'])} untrained networks"
            + (f" ({provenance})" if provenance else ""))


def plot_row_cluster_same_task_seeds():
    """Per task, mean across networks of the fraction of phase pairs in one
    row cluster, with sample SD across networks. All available pairs enter,
    identically across representations.
    The dash is the null mean from shuffling row labels among tasks within
    each phase. Stars use saved two-sided permutation p values adjusted by BH
    within each cohort and analysis type (the result records the full family).
    Hollow twins show untrained controls with their own null and test; stars
    do not compare trained with untrained. Single-phase tasks have no pairs.
    Reads version-6 trial-time sharing results; see sibling_row_sharing.py."""
    _plot_row_cluster_same_task("same_task_all", "row_cluster_same_task_seeds.png")


def plot_row_cluster_same_task_matched_tasks_seeds():
    """The five complete tasks, with chance recalculated within this task set."""
    _plot_row_cluster_same_task(
        "same_task_matched_tasks", "row_cluster_same_task_matched_tasks_seeds.png")


def _plot_row_cluster_same_task(entry_key, out_filename):
    loaded = _load_row_sharing_view(entry_key)
    if loaded is None:
        return
    data, entry, untrained, control_entry = loaded
    matched = entry_key.endswith("_matched_tasks")
    tasks = list(entry["tasks"])
    if not tasks:
        print("  Skipped: the result holds no same-task cells.")
        return
    control = control_entry.get("tasks", {})
    fig, ax = _row_sharing_bar_figure(
        [(entry["tasks"][rule], control.get(rule, {})) for rule in tasks],
        [_TASK_DISPLAY.get(rule, rule) for rule in tasks],
        "Period pairs of one task\nin one row cluster", untrained is not None)
    missing = ([] if matched else
               [_TASK_DISPLAY.get(rule, rule) for rule in _TASK_DISPLAY if rule not in tasks])
    note = ""
    if matched:
        ax.set_title("Same five tasks; all five periods\nOriginal clustering retained", fontsize=7)
        note = "; matched tasks: " + ", ".join(entry["task_names"])
        note += f"; {entry['n_pairs_per_task']} phase pairs per task per network"
    _save_fig(fig, _multitask_out(out_filename),
              extra=(f"  {len(data['experiments'])} {data['feature']} runs, {len(tasks)} tasks"
                     + _row_sharing_untrained_note(untrained)
                     + "; bars: mean over runs, whiskers: SD over runs"
                     + (f"; no period pairs: {', '.join(missing)}" if missing else "")
                     + "; restricted permutation, BH-FDR within cohort and analysis type" + note))


def plot_row_cluster_same_period_seeds():
    """Per phase, mean across networks of the fraction of task pairs in one
    row cluster, with sample SD across networks. All available pairs enter,
    including single-phase tasks.
    The null shuffles row labels among available phases within each task.
    Chance, BH q stars and untrained twins follow row_cluster_same_task_seeds.
    Phase labels use the heatmap colors."""
    _plot_row_cluster_same_period("same_period_all", "row_cluster_same_period_seeds.png")


def plot_row_cluster_same_period_synapses():
    """Compare trained/untrained synapse sharing using all available task pairs."""
    _plot_row_cluster_same_period_synapses(
        "same_period_all", "row_cluster_same_period_synapses.png")


def plot_row_cluster_same_period_synapses_matched_tasks():
    """Compare synapse sharing for the same five tasks in every period.

    Retains the original full-task clustering. Matching the task population
    does not control differences in evaluation trials between networks.
    """
    _plot_row_cluster_same_period_synapses(
        "same_period_matched_tasks", "row_cluster_same_period_synapses_matched_tasks.png")


# Half-distance between the trained and untrained bars of the synapse cohort
# comparison, and their width.
_SYNAPSE_COHORT_OFFSET = 0.16
_SYNAPSE_COHORT_BAR = 0.29


def _plot_row_cluster_same_period_synapses(entry_key, out_filename):
    """Shared direct cohort comparison for all-task and matched-task synapses.

    Uses the same per-network sharing fractions, means, SDs and restricted-null
    dashes as the corresponding same-period seeds figure. One-sided
    Mann-Whitney U tests ask whether trained sharing fractions tend to exceed
    untrained fractions. Networks
    (not task pairs or pooled counts) are the samples, with tie/continuity-corrected
    asymptotic p values and BH correction across all displayed periods within
    this figure, separately from the other task population and within-cohort
    chance tests. The brackets compare cohorts, not sharing with chance: a
    star for BH q < 0.05, "n.s." otherwise, the exact p and q in the save
    message. Size, bar and whisker styles, chance dashes and fonts are those
    of the row-sharing bar figures (_row_sharing_bar_figure).

    The bottom panel repeats the comparison for the chance-corrected sharing:
    each network's sharing fraction minus its own restricted-null chance
    (observed minus expected pairs over the pairs, in percentage points).
    The raw fractions of the top panel depend on how many row clusters a
    network has and how large they are, which differ between the cohorts
    (fewer, larger clusters without training), and each network's null
    carries exactly that; the difference is what the period adds. Its tests
    are the top panel's: one-sided Mann-Whitney U, trained > untrained,
    BH-adjusted over the periods on their own, so a pair in which the
    untrained networks are the higher ones reads "n.s." in both panels.
    """
    from scipy.stats import false_discovery_control, mannwhitneyu

    loaded = _load_row_sharing_view(entry_key)
    if loaded is None:
        return
    data, entry, untrained, control = loaded
    matched = entry_key.endswith("_matched_tasks")
    periods = list(entry["periods"])
    if (not periods or untrained is None
            or any("modulation" not in source.get("periods", {}).get(phase, {})
                   for source in (entry, control) for phase in periods)):
        print("  Skipped synapse cohort comparison: trained and untrained synapse "
              "results are required for every period.")
        return
    groups = [[source["periods"][phase]["modulation"] for source in (entry, control)]
              for phase in periods]
    values = [[_row_sharing_run_values(stats)[0] for stats in group] for group in groups]
    if any(v.size < 2 or not np.isfinite(v).all() for group in values for v in group):
        print("  Skipped synapse cohort comparison: need at least two finite "
              "network values per cohort and period.")
        return
    # Each group is ordered (trained, untrained); use the same direction in
    # every period, including those whose trained sharing is lower.
    p_values = [mannwhitneyu(*group, alternative="greater", method="asymptotic",
                             use_continuity=True).pvalue for group in values]
    q_values = false_discovery_control(p_values, method="bh")
    # Chance-corrected: each network's sharing minus its own restricted null.
    excess = [[np.subtract(*_row_sharing_run_values(stats)) for stats in group]
              for group in groups]
    excess_p = [mannwhitneyu(*group, alternative="greater", method="asymptotic",
                             use_continuity=True).pvalue for group in excess]
    excess_q = false_discovery_control(excess_p, method="bh")

    # Two stacked panels in the row-sharing bar figures' style and size:
    # their bar, whisker and chance-dash styles, a star or "n.s." over each
    # cohort pair (the exact p and q go to the save message).
    fig, (ax, ax_excess) = plt.subplots(
        2, 1, figsize=(1.0 + _ROW_SHARING_GROUP_IN[True] * len(periods), 3.9), sharex=True)
    color = _TASK_SPECIFICITY_COLORS["modulation"]
    styles = ((-_SYNAPSE_COHORT_OFFSET, dict(color=color, edgecolor="k", linewidth=0.3)),
              (_SYNAPSE_COHORT_OFFSET, dict(color="white", edgecolor=color, linewidth=0.6)))

    def draw(axis, x, height, spread, style):
        axis.bar(x, height, width=_SYNAPSE_COHORT_BAR, zorder=2, **style)
        if spread > 0:
            axis.errorbar(x, height, yerr=spread, color=_ROW_SHARING_SPREAD_COLOR,
                          linewidth=0.7, capsize=1.5, capthick=0.7, zorder=4)

    def mark_pairs(axis, low, high, q_list, minimum_span):
        """Bracket every cohort pair above the tallest whisker with its mark
        and set the y limits around them."""
        span = max(minimum_span, high - low)
        bracket = high + 0.06 * span
        for position, q in enumerate(q_list):
            axis.plot([position - _SYNAPSE_COHORT_OFFSET, position - _SYNAPSE_COHORT_OFFSET,
                       position + _SYNAPSE_COHORT_OFFSET, position + _SYNAPSE_COHORT_OFFSET],
                      [bracket, bracket + 0.03 * span, bracket + 0.03 * span, bracket],
                      color="0.3", linewidth=0.5)
            significant = q < _ROW_SHARING_SIGNIFICANCE
            axis.text(position, bracket + 0.03 * span, "*" if significant else "n.s.",
                      ha="center", va="bottom", fontsize=6 if significant else 5,
                      color="k" if significant else "0.45")
        axis.set_ylim(low - 0.05 * span if low < 0 else 0, bracket + 0.2 * span)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="y", labelsize=7)

    low, high = 0.0, 0.0
    notes = []
    for position, (phase, group, samples, p, q) in enumerate(
            zip(periods, groups, values, p_values, q_values)):
        for stats, (offset, style) in zip(group, styles):
            height, chance, spread = _row_sharing_bar_values(stats)
            x = position + offset
            draw(ax, x, height, spread, style)
            ax.hlines(chance, x - _SYNAPSE_COHORT_BAR / 2, x + _SYNAPSE_COHORT_BAR / 2,
                      color=_ROW_SHARING_CHANCE_COLOR, linewidth=1.0, zorder=3)
            low, high = min(low, height - spread), max(high, height + spread, chance)
        notes.append(f"{phase}: trained {samples[0].mean():.3f}% (n={samples[0].size}), "
                     f"untrained {samples[1].mean():.3f}% (n={samples[1].size}), "
                     f"difference {samples[0].mean() - samples[1].mean():+.3f} pp, "
                     f"p={p:.6g}, q={q:.6g}")
    mark_pairs(ax, low, high, q_values, 20.0)
    ax.set_xlim(-0.6, len(periods) - 0.4)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax.set_ylabel("Task pairs of one period\nin one synapse row cluster", fontsize=8)
    title_prefix = "Same five tasks · " if matched else ""
    ax.set_title(title_prefix + "Synapses, one-sided: trained > untrained\nSharing",
                 fontsize=7)
    # Bottom panel: the same bars for the chance-corrected sharing.
    low, high = 0.0, 0.0
    for position, (phase, samples, p, q) in enumerate(zip(periods, excess, excess_p, excess_q)):
        for cohort, (offset, style) in zip(samples, styles):
            height, spread = float(cohort.mean()), float(cohort.std(ddof=1))
            draw(ax_excess, position + offset, height, spread, style)
            low, high = min(low, height - spread), max(high, height + spread)
        notes.append(f"{phase} above chance: trained {samples[0].mean():+.3f} pp, "
                     f"untrained {samples[1].mean():+.3f} pp, "
                     f"difference {samples[0].mean() - samples[1].mean():+.3f} pp, "
                     f"p={p:.6g}, q={q:.6g}")
    mark_pairs(ax_excess, low, high, excess_q, 10.0)
    ax_excess.axhline(0.0, color=_ROW_SHARING_CHANCE_COLOR, linewidth=1.0, zorder=3)
    ax_excess.set_xticks(range(len(periods)),
                         [_PHASE_DISPLAY.get(phase, phase) for phase in periods],
                         rotation=40, ha="right", fontsize=6)
    for label, phase in zip(ax_excess.get_xticklabels(), periods):
        if phase in _PHASE_COLORS:
            label.set_bbox(dict(facecolor=_PHASE_COLORS[phase], edgecolor="none",
                                boxstyle="round,pad=0.15", alpha=0.8))
    ax_excess.set_ylabel("Sharing minus chance\n(percentage points)", fontsize=8)
    ax_excess.set_title("Chance-corrected sharing", fontsize=7)
    handles = [
        mpl.patches.Patch(facecolor=color, edgecolor="k", linewidth=0.3,
                          label=f"trained (n={len(data['experiments'])})"),
        mpl.patches.Patch(facecolor="white", edgecolor=color, linewidth=0.6,
                          label=f"untrained (n={len(untrained['experiments'])})"),
        mpl.lines.Line2D([], [], color=_ROW_SHARING_CHANCE_COLOR, linewidth=1.0, label="chance"),
        mpl.lines.Line2D([], [], color=_ROW_SHARING_SPREAD_COLOR, linewidth=0.7,
                         marker="_", markersize=4, label="mean ± SD over runs"),
        mpl.lines.Line2D([], [], linestyle="none", marker="$*$", color="k", markersize=5,
                         label=f"Mann\u2013Whitney, BH-FDR q < {_ROW_SHARING_SIGNIFICANCE}"),
    ]
    _state_space_figure_legend(fig, handles, ncol=2, top=0.87)
    task_note = ("; matched tasks: " + ", ".join(entry["tasks"])
                 + f"; {entry['n_pairs_per_period']} task pairs per period per network"
                 + "; original clustering retained" if matched else "")
    _save_fig(fig, _multitask_out(out_filename),
              extra=(f"  {data['feature']}" + _row_sharing_untrained_note(untrained)
                     + "; bars: mean over runs, whiskers: SD over runs; "
                     "one-sided Mann-Whitney U, trained > untrained "
                     "(asymptotic, tie/continuity corrected); "
                     f"BH across {len(periods)} periods; bottom panel: sharing minus each "
                     "network's restricted-null chance, the same one-sided test, its own BH "
                     f"across {len(periods)} periods; " + "; ".join(notes) + task_note))


def plot_row_cluster_same_period_matched_tasks_seeds():
    """Same five tasks in every phase, using the original full-task clustering.

    Bars and stars retain the existing meaning: network mean/SD and tests
    against the restricted null. Direct phase contrasts are saved separately
    and printed; the stars do not test those contrasts.
    """
    _plot_row_cluster_same_period(
        "same_period_matched_tasks", "row_cluster_same_period_matched_tasks_seeds.png")


def _plot_row_cluster_same_period(entry_key, out_filename):
    """Shared renderer for all available tasks and the fixed-task supplement."""
    loaded = _load_row_sharing_view(entry_key)
    if loaded is None:
        return
    data, entry, untrained, control_entry = loaded
    matched = entry_key == "same_period_matched_tasks"
    periods = list(entry["periods"])
    if not periods:
        print("  Skipped: the result holds no same-period cells.")
        return
    control = control_entry.get("periods", {})
    fig, ax = _row_sharing_bar_figure(
        [(entry["periods"][phase], control.get(phase, {})) for phase in periods],
        [_PHASE_DISPLAY.get(phase, phase) for phase in periods],
        "Task pairs of one period\nin one row cluster", untrained is not None)
    for label, phase in zip(ax.get_xticklabels(), periods):
        if phase in _PHASE_COLORS:
            label.set_bbox(dict(facecolor=_PHASE_COLORS[phase], edgecolor="none",
                                boxstyle="round,pad=0.15", alpha=0.8))
    note = ""
    if matched:
        ax.set_title("Same five tasks across all periods\nOriginal clustering retained",
                     fontsize=7)
        note = "; matched tasks: " + ", ".join(entry["tasks"])
        note += f"; {entry['n_pairs_per_period']} task pairs per period per network"
        for cohort, saved in (("trained", data), ("untrained", untrained)):
            if saved is None:
                continue
            contrasts = saved[entry_key]["period_contrasts"]["contrasts"]
            for name, by_rep in contrasts.items():
                values = ", ".join(
                    f"{rep} {stats['mean_difference_pp']:+.2f} pp (q={stats['q_fdr']:.4g})"
                    for rep, stats in by_rep.items())
                print(f"  Matched-task paired contrast, {cohort}, {name}: {values}")
    _save_fig(fig, _multitask_out(out_filename),
              extra=(f"  {len(data['experiments'])} {data['feature']} runs, "
                     f"{len(periods)} periods" + _row_sharing_untrained_note(untrained)
                     + "; bars: mean over runs, whiskers: SD over runs"
                     + "; restricted permutation, BH-FDR within cohort and analysis type" + note))


# ─── Figure: Cluster tuning vs lesion effect ─────────────────────────────────
# LESION_NORM_DIR (LESION_NORM_ROOT/{LESION_ANAME}, the lesion control pool's
# cache root) is set by _set_multitask_l2.
CLUSTER_CORR_SCHEMA_VERSION = 2
CLUSTER_CORR_X_DEFINITION = "pearson_corr_of_cluster_mean_tuning_profiles"
CLUSTER_CORR_Y_DEFINITION = "one_minus_pearson_corr_of_z_scored_effect_profiles"
# One size for every lesion-mode scatter figure (tuning vs lesion, OM vs lesion,
# causal vs activity and the per-run `_seeds` dot plots), so they tile as equal
# squares; the task-specificity counts figure, one row per cluster type, is
# as wide but taller.
_LESION_SCATTER_FIGSIZE = (2.5, 2.5)
_TASK_SPECIFICITY_FIGSIZE = (2.5, 3.0)
# Side of the square axes box of those scatters, in inches: the box
# tight_layout gives a single panel of _LESION_SCATTER_FIGSIZE with a two-line
# y label (the single-run causal scatters). Panels that tight_layout would
# size differently are brought to it, so the figures can be composed at one
# scale: the seeds dot plot sets the box (no legend on top would enlarge it),
# the two-panel OM scatter grows its figure (_fit_axes_boxes; its taller
# statistics legend would shrink it). test_causal_vs_activity_figures checks
# the constant against the scatters.
_LESION_SCATTER_BOX_INCHES = 1.49


def _fit_axes_boxes(fig, axes, side):
    """Lay out `fig` (tight_layout) with the square boxes of `axes`, one row
    of equal panels, `side` inches wide: the figure grows or shrinks by the
    difference, once per panel in width and once in height, so the labels
    and legends keep their room and only the boxes change."""
    for _ in range(4):
        fig.tight_layout()
        fig.draw_without_rendering()          # applies the square box aspect
        width, height = fig.get_size_inches()
        box = axes[0].get_position()
        delta = side - min(box.width * width, box.height * height)
        if abs(delta) < 1e-3:
            break
        fig.set_size_inches(width + len(axes) * delta, height + delta)


def _seeds_legend(ax, handles, n_runs, note=None):
    """Legend of the per-run `_seeds` figures, placed above the axes (a 2.5 in
    panel has no empty corner for a box) with the run count as its title;
    `note` is appended to that title and may hold its own line breaks.
    tight_layout reserves the legend's width for the axes, so every title
    line must stay within the two-column handle row (about 1.4 in at 6 pt)
    or the axes shrink."""
    title = f"{n_runs} runs" + (f"; {note}" if note else "")
    return _legend(ax, handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0),
                   borderaxespad=0.0, ncol=2, columnspacing=0.8, handletextpad=0.3,
                   fontsize=6, frameon=False, title=title, title_fontsize=6)


def _rank_association_label(association, unit=""):
    """Legend text for a saved Spearman label-permutation test; nothing is refitted."""
    rho = float(association["rho"])
    p_perm = float(association["p_perm"])
    if not (np.isfinite(rho) and np.isfinite(p_perm)):
        raise ValueError("non-finite saved rank statistics")
    p_text = "p < 0.001" if p_perm < 0.001 else f"p = {p_perm:.3f}"
    suffix = f" {unit}" if unit else ""
    # Two short lines: a one-line label is wider than the 2.5 in scatter axes and
    # would make tight_layout squeeze the plot to make room for it.
    return (rf"$\rho$ = {rho:.2f} (n = {int(association['n_clusters'])}{suffix})"
            "\n" f"permutation {p_text}")


def _saved_association(association):
    """Validate and copy the fields a legend needs from a saved association."""
    if association is None:
        raise ValueError("missing saved association")
    copied = {key: float(association[key]) for key in ("rho", "p_perm")}
    copied["n_clusters"] = int(association["n_clusters"])
    if association.get("statistic") != "spearman" or "cluster" not in str(
            association.get("permutation_unit", "")):
        raise ValueError("saved association is not a cluster-permutation Spearman test")
    return copied


def _saved_binned_medians(medians):
    """Validate and copy a saved quantile-bin summary (median x, median y with
    quartiles and count per bin); None when the cache predates it."""
    if medians is None:
        return None
    copied = {key: np.asarray(medians[key], dtype=float)
              for key in ("x", "y", "y_q25", "y_q75")}
    counts = np.asarray(medians["counts"])
    size = copied["x"].size
    if (size == 0 or any(value.shape != (size,) for value in copied.values())
            or counts.shape != (size,)
            or not all(np.isfinite(value).all() for value in copied.values())
            or np.any(counts < 1)
            or np.any(copied["y_q25"] > copied["y"]) or np.any(copied["y"] > copied["y_q75"])):
        raise ValueError("invalid saved binned medians")
    copied["counts"] = counts.astype(int)
    return copied


def _read_cluster_corr_entry(name, data, expected_entry, aname=None):
    """Validate one saved cluster-correlation entry and extract plot inputs.

    Only `schema_version` 2 caches are accepted: they hold the scale-free
    comparison (tuning profile correlation against one minus the correlation
    of z-scored lesion profiles, over clusters with a significant effect).
    Older caches with OLS regressions are rejected so they are regenerated by
    lesion_plot.py instead of being drawn silently. Entries must come from
    `aname` (default LESION_ANAME; the per-run `_seeds` figure passes each
    sibling run).
    """
    aname = LESION_ANAME if aname is None else aname
    if data.get("schema_version") != CLUSTER_CORR_SCHEMA_VERSION:
        raise ValueError("legacy cache without the scale-free comparison")
    if expected_entry is not None:
        exclude_last = "unnormalized" in expected_entry
        # The entry name ends in its lesion mode ("..._zero-W", "..._freeze-M").
        expected_mode = expected_entry.rsplit("_", 1)[1].replace("-", "_")
        if (name != expected_entry
                or data.get("exclude_last_cluster") is not exclude_last
                or data.get("mod_lesion_mode", expected_mode) != expected_mode):
            raise ValueError("modulation variant, mode or cluster exclusion does not match")
    if (data.get("x_definition") != CLUSTER_CORR_X_DEFINITION
            or data.get("y_definition") != CLUSTER_CORR_Y_DEFINITION
            or data.get("aname", aname) != aname):
        raise ValueError("saved metric or run does not match")
    x = np.asarray(data["tuning_corr"], dtype=float)
    y = np.asarray(data["lesion_profile_dissim"], dtype=float)
    if (x.ndim != 1 or x.size == 0 or x.shape != y.shape
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("invalid saved scatter coordinates")
    return {"x": x, "y": y, "association": _saved_association(data["association"]),
            "binned_medians": _saved_binned_medians(data.get("binned_medians"))}


def plot_cluster_corr_vs_lesion():
    """
    Figure: cluster tuning-profile correlation vs lesion-profile similarity.

    Draws the coordinates and rank statistics saved by lesion_plot.py, seen
    from the similarity side: x is the Pearson correlation between cluster mean
    tuning profiles, y the Pearson correlation between per-task lesion effects
    z-scored against their random-control repeats (the caches store 1 - r; the
    renderer flips y, the sign of the saved Spearman rho and the saved bin
    medians, see _plot_cluster_corr_vs_lesion_variants), over clusters whose
    lesion effect exceeds the control null. The legend reports Spearman rho
    with a cluster-label permutation p, because cluster pairs share clusters.
    The saved quantile-bin medians (with their interquartile range) describe
    the shape of the relation, which is concentrated among the most similarly
    tuned pairs; they are descriptive, not the statistic.

    Produces input/hidden figures for both clustering variants, plus three
    modulation figures: normalized, var-weighted unnormalized (W*Var(M)) and
    abs-weighted unnormalized (|W|*Var(M)); Var(W*M) has its own entry point,
    plot_cluster_corr_vs_lesion_weighted. Every modulation figure uses the
    lesion heatmap's intervention, LESION_HEATMAP_MODE (freeze_M), and only
    that exact saved variant/mode entry, never the other mode as a
    substitute; its unnormalized variants drop the unresponsive cluster. All
    entries come from LESION_ANAME's caches. Legacy caches are skipped, not
    refitted, and the L1 supplement kept in the caches is not drawn here.
    """
    variants = [
        ("normalized_lesion_effect", None, None),
        ("normalized_lesion_effect_unnorm", None, None),
        _cluster_corr_modulation_variant("normalized", "norm"),
        _cluster_corr_modulation_variant("var-weighted-unnormalized", "var_weighted_unnorm"),
        _cluster_corr_modulation_variant("abs-weighted-unnormalized", "abs_weighted_unnorm"),
    ]
    _plot_cluster_corr_vs_lesion_variants(variants)


def plot_cluster_corr_vs_lesion_weighted():
    """Plot Var(W*M) tuning versus LESION_HEATMAP_MODE (freeze_M) lesion
    profiles from its exact saved cache.

    The weighted-unnormalized features are variance after multiplication by W,
    unlike var-weighted features W*Var(M). Keep the saved cluster memberships,
    last-cluster exclusion and rank statistics. Exports only the main figure,
    separately from the existing modulation figures.
    """
    _plot_cluster_corr_vs_lesion_variants([
        _cluster_corr_modulation_variant("weighted-unnormalized", "weighted_unnorm"),
    ])


def _cluster_corr_modulation_variant(type_tag, output_tag):
    """(cache suffix, output name, expected entry) of one modulation clustering
    type under LESION_HEATMAP_MODE, so every synapse tuning-vs-lesion figure
    reads the lesion heatmap's intervention. Cache names spell the mode with a
    hyphen ("freeze-M"), output names as the mode ("freeze_M")."""
    cache_mode = LESION_HEATMAP_MODE.replace("_", "-")
    return (f"mod_lesion_effect_{type_tag}_{cache_mode}",
            f"modulation_{output_tag}_{LESION_HEATMAP_MODE}",
            f"{type_tag}_{cache_mode}")


def _plot_cluster_corr_vs_lesion_variants(variants):
    """Render exact saved scatter variants without recomputing their analysis."""
    _ensure_out_dir()
    if not LESION_NORM_DIR.exists():
        print(f"  Skipped: {LESION_NORM_DIR} not found. Run lesion_plot.py first.")
        return

    for suffix, output_name, expected_entry in variants:
        pkl_path = resolve_lesion_cache_path(
            LESION_NORM_DIR / f"cluster_corr_vs_{suffix}_{LESION_ANAME}.pkl")
        if not pkl_path.exists():
            print(f"  Skipped: {pkl_path.name} not found.")
            continue
        try:
            scatter_data = load_lesion_pickle(pkl_path)
        except ValueError as exc:
            print(f"  Skipped: {exc}")
            continue

        for name, data in scatter_data.items():
            try:
                entry = _read_cluster_corr_entry(name, data, expected_entry)
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                print(f"  Skipped {name}: incomplete or incompatible cache ({error}); "
                      "run multiple_task/lesion_plot.py again.")
                continue

            weighted = (expected_entry or "").startswith("weighted-unnormalized_")
            tuning_word = r"$\mathrm{Var}(WM)$ tuning" if weighted else "Tuning"
            # e.g. "input_normalized_k20" -> "input_norm"
            clean_name = output_name or name.replace("_normalized", "_norm").replace(
                "_unnormalized", "_unnorm").replace("_k20", "")

            # The caches store the lesion-profile DISSIMILARITY 1 - r and the
            # rank statistics of that quantity. The figure shows the similarity
            # r instead, which is the same comparison seen from the other side:
            # y flips to 1 - y, the Spearman rho changes sign (rank order
            # reversed; the two-sided permutation p is unchanged) and each bin
            # median flips with its quartiles swapped. Nothing is refitted.
            similarity = 1.0 - entry["y"]
            association = dict(entry["association"])
            association["rho"] = -association["rho"]
            fig, ax = plt.subplots(1, 1, figsize=_LESION_SCATTER_FIGSIZE)
            handles = []
            if entry["binned_medians"] is None:
                print(f"  Note: {name} cache has no saved binned medians; "
                      "rerun multiple_task/lesion_plot.py to add them.")
            else:
                handles.append(_draw_similarity_bin_medians(ax, entry["binned_medians"]))
            _stat_scatter(ax, entry["x"], similarity, _rank_association_label(association),
                          legend_handles=handles, xlabel=f"{tuning_word} correlation",
                          ylabel="Lesion similarity (r)", point_color=_LESION_POINT_COLOR)
            fig.tight_layout()
            _save_fig(fig, _multitask_out(f"cluster_corr_vs_lesion_{clean_name}.png", LESION_ANAME),
                      extra=f" [{LESION_ANAME}]")


def _draw_similarity_bin_medians(ax, medians):
    """Draw saved quantile-bin medians of the lesion DISSIMILARITY on the
    similarity axis: 1 - median per bin, with the interquartile range as a
    bar (the quartiles swap under the flip). Returns the legend handle."""
    center = 1.0 - medians["y"]
    lower = 1.0 - medians["y_q75"]
    upper = 1.0 - medians["y_q25"]
    return ax.errorbar(medians["x"], center, yerr=[center - lower, upper - center],
                       fmt="o-", markersize=3.5, elinewidth=0.8, capsize=0,
                       label="Bin median, IQR", **_TREND_LINE_STYLE)


_CLUSTER_CORR_SEED_SIDES = ("hidden", "input")
_CLUSTER_CORR_SEED_LABELS = {"hidden": "Hidden", "input": "Input"}


def _cluster_corr_seed_runs(sides=_CLUSTER_CORR_SEED_SIDES):
    """Saved neuron-cluster tuning-vs-lesion associations of every sibling run.

    Reads each run's `cluster_corr_vs_normalized_lesion_effect_unnorm` cache
    (unnormalized clustering, fixed k = 20) and returns {aname: {side:
    association}} with rho on the similarity sign the figures use. A run is
    kept only when every side validates, so hidden and input always come from
    the same runs; legacy or incomplete caches are skipped with a note."""
    runs = {}
    for directory in _sibling_run_dirs():
        aname = directory.name
        path = resolve_lesion_cache_path(
            directory / f"cluster_corr_vs_normalized_lesion_effect_unnorm_{aname}.pkl")
        if not path.exists():
            continue
        saved = load_lesion_pickle(path)
        entries = {}
        for side in sides:
            name = f"{side}_unnormalized_k20"
            try:
                entry = _read_cluster_corr_entry(name, saved[name], None, aname=aname)
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                print(f"  Skipped {aname} {name}: incomplete or incompatible cache ({error}).")
                entries = None
                break
            association = dict(entry["association"])
            association["rho"] = -association["rho"]      # dissimilarity -> similarity
            entries[side] = association
        if entries:
            runs[aname] = entries
    return runs


def _wilcoxon_vs_zero(values, alternative="two-sided"):
    """Wilcoxon signed-rank p of per-run statistics against zero, the
    cohort-level test of the per-run figures: two-sided by default, or
    `alternative` ("less", "greater") when the per-run test is itself
    directional. NaN below two runs or when every value is zero. Returns
    (p, legend text)."""
    from scipy.stats import wilcoxon

    values = np.asarray(values, dtype=float)
    if values.size < 2 or np.all(values == 0):
        return np.nan, "p = n/a"
    p_value = float(wilcoxon(values, alternative=alternative).pvalue)
    return p_value, ("p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}")


def _plot_cluster_corr_seed_rhos(runs, out_name):
    """Renderer of the per-run rho figure: one joined hidden/input pair per
    run (filled when its saved permutation p is below 0.05), the median over
    runs as a dash, and in the legend title the two-sided Wilcoxon signed-rank
    p of each cluster type's rhos against zero (the axes are too narrow to
    hold a p under each tick label)."""
    sides = _CLUSTER_CORR_SEED_SIDES
    fig, ax = plt.subplots(1, 1, figsize=_LESION_SCATTER_FIGSIZE)
    ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
    positions = np.arange(len(sides))
    for run_index, entries in enumerate(runs.values()):
        offset = (run_index - (len(runs) - 1) / 2) * 0.03
        ax.plot(positions + offset, [entries[side]["rho"] for side in sides],
                color="0.75", linewidth=0.6, zorder=2)
        for position, side in zip(positions, sides):
            _significance_marker(ax, position + offset, entries[side]["rho"],
                                 entries[side]["p_perm"] < 0.05,
                                 color=_LESION_POINT_COLOR)
    cohort_tests, test_texts = {}, []
    for position, side in zip(positions, sides):
        rhos = [entries[side]["rho"] for entries in runs.values()]
        ax.hlines(np.median(rhos), position - 0.22, position + 0.22, color=_TREND_LINE_COLOR,
                  linewidth=1.8, zorder=4)
        cohort_tests[side], p_text = _wilcoxon_vs_zero(rhos)
        test_texts.append(f"{side} {p_text}")
    ax.set_xticks(positions)
    ax.set_xticklabels([_CLUSTER_CORR_SEED_LABELS[side] for side in sides],
                       fontsize=_STAT_SCATTER_TICK_FONTSIZE)
    ax.set_xlim(-0.6, len(positions) - 0.4)
    ax.set_ylabel(r"Spearman $\rho$" + "\n(tuning vs lesion similarity)", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=_STAT_SCATTER_TICK_FONTSIZE)
    _seeds_legend(ax, _significance_legend_handles(_LESION_POINT_COLOR),
                  len(runs),
                  note="Wilcoxon signed-rank vs 0:\n" + ", ".join(test_texts))
    fig.tight_layout()
    summary = ", ".join(
        f"{side}: {sum(e[side]['rho'] > 0 for e in runs.values())}/{len(runs)} rho > 0, "
        f"{sum(e[side]['p_perm'] < 0.05 for e in runs.values())} significant, "
        f"Wilcoxon p = {cohort_tests[side]:.3f}"
        for side in sides)
    _save_fig(fig, _multitask_out(out_name), extra="  " + summary)


def plot_cluster_corr_vs_lesion_seeds():
    """
    Figure: the cluster-level tuning-vs-lesion Spearman rho of every sibling
    run of LESION_ANAME, hidden and input neuron clusters side by side.

    The single-run `cluster_corr_vs_lesion` scatters have only 8-17 clusters
    each, so one run rarely reaches significance; this figure shows the whole
    cohort. Each run contributes one point per cluster type (rho of tuning
    correlation vs lesion-profile similarity, sign-flipped from the cached
    dissimilarity), joined by a thin line; filled markers have a saved
    cluster-label permutation p below 0.05, hollow ones do not. The dash is
    the median over runs, and the legend title carries the two-sided Wilcoxon
    signed-rank p of the runs' rhos against zero, the cohort-level test. Only
    saved per-run statistics enter; the saved message counts the runs with
    positive and with significant rho.
    """
    _ensure_out_dir()
    runs = _cluster_corr_seed_runs()
    if len(runs) < 2:
        print(f"  Skipped: {len(runs)} run(s) with saved cluster-level caches; need >= 2.")
        return
    _plot_cluster_corr_seed_rhos(runs, "cluster_corr_vs_lesion_seeds.png")


def _sibling_run_dirs():
    """Directories of LESION_ANAME's sibling runs (same feature, any seed),
    i.e. every post-processed run of the selected MULTITASK_L2 cohort."""

    _check_same_cohort(MULTITASK_L2, lesion=LESION_ANAME)
    pattern = re.sub(r"seed\d+", "seed*", LESION_ANAME)
    return sorted(LESION_NORM_DIR.parent.glob(pattern))


# ─── Figure: Causal vs activity task organization ────────────────────────────

CAUSAL_VS_ACTIVITY_SIDES = ("hidden", "input", "modulation")
# A run enters the seeds figure once both neuron sides are saved; the synapse
# side, added later to lesion_plot.py, is drawn for the runs that have it.
_CAUSAL_VS_ACTIVITY_NEURON_SIDES = ("hidden", "input")
_CAUSAL_VS_ACTIVITY_X_DEFINITION = "pearson_corr_of_task_mean_activity_variance_profiles"
_CAUSAL_VS_ACTIVITY_Y_DEFINITION = "pearson_corr_of_task_lesion_effect_profiles_over_neuron_clusters"
_CAUSAL_VS_ACTIVITY_MOD_X_DEFINITION = "pearson_corr_of_task_mean_abs_modulation_variance_profiles"
_CAUSAL_VS_ACTIVITY_MOD_Y_DEFINITION = "pearson_corr_of_task_lesion_effect_profiles_over_synapse_clusters"
# What the x axis compares between two tasks: their variance profiles over the
# side's units, called tuning as in the cluster-level scatters.
_CAUSAL_VS_ACTIVITY_SIDE_LABELS = {"hidden": "hidden tuning", "input": "input tuning",
                                   "modulation": "modulation tuning"}
# Unnormalized neuron clusters and raw task-variance features on both neuron
# sides, matching the lesion heatmap and the hidden tuning-vs-lesion scatter.
_CAUSAL_VS_ACTIVITY_VARIANT = "unnormalized"
# Metadata each side's cache must carry. The synapse side pairs the
# var-weighted features (by magnitude) with the freeze_M lesion effects over
# that clustering's synapse clusters, the intervention of the lesion heatmap.
_CAUSAL_VS_ACTIVITY_NEURON_FIELDS = {"neuron_variant": _CAUSAL_VS_ACTIVITY_VARIANT,
                                     "x_definition": _CAUSAL_VS_ACTIVITY_X_DEFINITION,
                                     "y_definition": _CAUSAL_VS_ACTIVITY_Y_DEFINITION}
_CAUSAL_VS_ACTIVITY_CACHE_FIELDS = {
    "hidden": _CAUSAL_VS_ACTIVITY_NEURON_FIELDS,
    "input": _CAUSAL_VS_ACTIVITY_NEURON_FIELDS,
    "modulation": {"modulation_type": "modulation_all_var_weighted_unnormalized",
                   "mod_lesion_mode": LESION_HEATMAP_MODE,
                   "x_definition": _CAUSAL_VS_ACTIVITY_MOD_X_DEFINITION,
                   "y_definition": _CAUSAL_VS_ACTIVITY_MOD_Y_DEFINITION},
}


def _read_causal_vs_activity(path, side, aname):
    """Validate one saved task-level Mantel cache and return its plot inputs."""
    saved = load_lesion_pickle(path)
    if saved.get("schema_version") != 2:
        raise ValueError("cache predates the unnormalized pairing; rerun lesion_plot.py")
    if saved.get("aname") != aname or saved.get("side") != side:
        raise ValueError("cache belongs to another run or side")
    for field, expected in _CAUSAL_VS_ACTIVITY_CACHE_FIELDS[side].items():
        if saved.get(field) != expected:
            raise ValueError(f"cache has {field} = {saved.get(field)!r}, expected {expected!r}")
    x = np.asarray(saved["activity_pairs"], dtype=float)
    y = np.asarray(saved["causal_pairs"], dtype=float)
    n_tasks = len(saved["tasks"])
    if (x.ndim != 1 or x.shape != y.shape or x.size != n_tasks * (n_tasks - 1) // 2
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("invalid saved task-pair similarities")
    association = _saved_association(saved["association"])
    if association["n_clusters"] != n_tasks:
        raise ValueError("permutation unit count does not match the tasks")
    trend = saved.get("trend_line")
    if trend is not None:
        trend = {key: float(trend[key]) for key in ("slope", "intercept")}
        if not all(np.isfinite(value) for value in trend.values()):
            raise ValueError("non-finite saved trend line")
    return {"x": x, "y": y, "association": association, "trend_line": trend,
            "n_tasks": n_tasks}


def _causal_vs_activity_path(directory, side, aname):
    return resolve_lesion_cache_path(
        Path(directory) / f"causal_vs_activity_tasksim_{side}_{aname}.pkl")


def plot_causal_vs_activity():
    """
    Figure: do tasks that look alike in activity depend on the same clusters?

    One figure per side (hidden, input, modulation). Each point is a pair of
    tasks: x is the Pearson correlation between the two tasks' mean
    task-variance profiles over that side's units, y the correlation between
    their lesion-effect profiles. The neuron sides compare activity over
    neurons with lesions of all input and hidden neuron clusters, both in the
    unnormalized variant (raw task-variance features, unnormalized neuron
    clusters). The modulation side compares |W| Var(M) over synapses with
    freeze_M lesions of the var-weighted synapse clusters, the unresponsive
    class left out. Coordinates, the two-sided Spearman task-label
    permutation test and the OLS guide line are read from lesion_plot.py's
    cache for LESION_ANAME; the style matches the cluster-level
    tuning-vs-lesion scatters. Caches of another variant are skipped.
    """
    _ensure_out_dir()
    for side in CAUSAL_VS_ACTIVITY_SIDES:
        path = _causal_vs_activity_path(LESION_NORM_DIR, side, LESION_ANAME)
        if not path.exists():
            print(f"  Skipped: {path.name} not found. Run multiple_task/lesion_plot.py first.")
            continue
        try:
            entry = _read_causal_vs_activity(path, side, LESION_ANAME)
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"  Skipped {side}: incompatible {path.name} ({error}); "
                  "run multiple_task/lesion_plot.py again.")
            continue
        fig, ax = plt.subplots(1, 1, figsize=_LESION_SCATTER_FIGSIZE)
        _stat_scatter(ax, entry["x"], entry["y"],
                      _rank_association_label(entry["association"], unit="tasks"),
                      trend_line=entry["trend_line"],
                      # Two lines each: the square axes box is about 1.5 in wide,
                      # narrower than either label on one line. "Between-task"
                      # because the cluster-level scatters compare clusters.
                      xlabel=f"Between-task similarity:\n{_CAUSAL_VS_ACTIVITY_SIDE_LABELS[side]} (r)",
                      ylabel="Between-task similarity:\nlesion effects (r)",
                      point_color=_LESION_POINT_COLOR)
        fig.tight_layout()
        _save_fig(fig, _multitask_out(f"causal_vs_activity_tasks_{side}.png", LESION_ANAME),
                  extra=f" [{LESION_ANAME}] {entry['n_tasks']} tasks")


def _causal_vs_activity_runs():
    """Sibling runs of LESION_ANAME (same feature, any seed) with both neuron
    sides saved, each with the sides it has; a missing or unreadable
    modulation cache only leaves that side out."""
    runs = {}
    for directory in _sibling_run_dirs():
        entries = {}
        for side in CAUSAL_VS_ACTIVITY_SIDES:
            path = _causal_vs_activity_path(directory, side, directory.name)
            if not path.exists():
                continue
            try:
                entries[side] = _read_causal_vs_activity(path, side, directory.name)
            except (OSError, KeyError, TypeError, ValueError) as error:
                print(f"  Skipped {directory.name} ({side}): {error}.")
        if all(side in entries for side in _CAUSAL_VS_ACTIVITY_NEURON_SIDES):
            runs[directory.name] = entries
    return runs


# Layout of the seeds figure. Hidden and input share their lesion basis (the
# same neuron-cluster lesion profiles; only the activity side differs), so they
# sit side by side with each run's pair joined: input is the control for
# hidden. Modulation pairs other features with other lesions, so it stands
# apart behind a dotted divider and is not joined.
_CAUSAL_SEEDS_POSITIONS = {"hidden": 0.0, "input": 1.0, "modulation": 2.4}
_CAUSAL_SEEDS_DIVIDER = 1.7
_CAUSAL_SEEDS_JITTER = 0.15        # max horizontal spread of a column's points
_CAUSAL_SEEDS_MEDIAN_HALF_WIDTH = 0.27
_CAUSAL_SEEDS_POINT_SIZE = 20
_CAUSAL_SEEDS_LEGEND_FIGSIZE = (1.6, 0.7)
# The panel's square axes box is the scatters' (_LESION_SCATTER_BOX_INCHES),
# so the seeds panel beside them is drawn at one scale.
_CAUSAL_SEEDS_BOX_ORIGIN = (0.3, 0.2)    # lower-left corner, figure fraction


def _causal_seeds_legend_handles():
    """Legend entries of the causal-vs-activity and task-specificity seeds
    figures: significant and non-significant runs, and the black median dash
    with its interquartile bar."""
    filled = mpl.lines.Line2D([], [], marker="o", linestyle="none", color=_LESION_POINT_COLOR,
                              markeredgecolor="none", markersize=4.5, label="permutation p < 0.05")
    hollow = mpl.lines.Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                              markeredgecolor=_LESION_POINT_COLOR, markeredgewidth=0.8,
                              markersize=4.5, label=r"permutation p $\geq$ 0.05")
    summary = mpl.lines.Line2D([], [], color=_TREND_LINE_COLOR, linewidth=1.8, marker="|",
                               markersize=6, markeredgewidth=1.0, label="median, IQR")
    return [filled, hollow, summary]


def _save_causal_seeds_legend(out_path):
    """Save the seeds figure's legend as its own small figure (only when
    legends are on), so the panel keeps the scatters' size."""
    if not SHOW_LEGEND:
        return
    fig = plt.figure(figsize=_CAUSAL_SEEDS_LEGEND_FIGSIZE)
    fig.legend(handles=_causal_seeds_legend_handles(), loc="center", frameon=False,
               fontsize=6, handletextpad=0.4, labelspacing=0.5)
    _save_fig(fig, out_path, extra="  (legend of causal_vs_activity_seeds)")


def plot_causal_vs_activity_seeds():
    """
    Figure: the task-level Mantel rho of every sibling run, hidden vs input
    vs modulation.

    One column per side, one point per run: filled when the run's saved
    permutation p is below 0.05, hollow otherwise, spread horizontally by a
    fixed random jitter (the runs have no order). A thin line joins each
    run's hidden and input points, the controlled pair; the bracket above
    them gives the paired Wilcoxon signed-rank p of hidden minus input over
    runs, the cohort-level test computed here from the saved rhos. Modulation
    stands apart (other features and lesions) and appears once any run has
    its cache. Each column carries its median (dash) and interquartile range
    (bar). Only saved per-run statistics are drawn.

    The panel has the size and square axes box of the single-run scatters
    (causal_vs_activity_tasks_*), so the two sit side by side as equals; its
    legend is saved as its own figure, causal_vs_activity_seeds_legend.png.
    """
    _ensure_out_dir()
    runs = _causal_vs_activity_runs()
    if len(runs) < 2:
        print(f"  Skipped: {len(runs)} run(s) with saved task-level Mantel caches; need >= 2.")
        return
    sides = [side for side in CAUSAL_VS_ACTIVITY_SIDES
             if any(side in entries for entries in runs.values())]
    associations = {side: [entries[side]["association"] for entries in runs.values()
                           if side in entries]
                    for side in sides}
    rhos = {side: np.array([saved["rho"] for saved in saved_list])
            for side, saved_list in associations.items()}
    significant = {side: np.array([saved["p_perm"] < 0.05 for saved in saved_list])
                   for side, saved_list in associations.items()}
    rng = np.random.default_rng(0)
    xs = {side: _CAUSAL_SEEDS_POSITIONS[side]
          + rng.uniform(-_CAUSAL_SEEDS_JITTER, _CAUSAL_SEEDS_JITTER, rhos[side].size)
          for side in sides}

    fig, ax = plt.subplots(1, 1, figsize=_LESION_SCATTER_FIGSIZE)
    ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
    if "modulation" in sides:
        ax.axvline(_CAUSAL_SEEDS_DIVIDER, color="0.7", linewidth=0.6, linestyle=":", zorder=1)
    # Every run has both neuron sides (_causal_vs_activity_runs), in run order.
    for run in range(len(runs)):
        ax.plot([xs["hidden"][run], xs["input"][run]],
                [rhos["hidden"][run], rhos["input"][run]],
                color="0.85", linewidth=0.5, zorder=2)
    for side in sides:
        hit = significant[side]
        ax.scatter(xs[side][hit], rhos[side][hit], s=_CAUSAL_SEEDS_POINT_SIZE,
                   color=_LESION_POINT_COLOR, edgecolors="none", zorder=3)
        ax.scatter(xs[side][~hit], rhos[side][~hit], s=_CAUSAL_SEEDS_POINT_SIZE,
                   facecolors="white", edgecolors=_LESION_POINT_COLOR, linewidths=0.8,
                   zorder=3)
        position = _CAUSAL_SEEDS_POSITIONS[side]
        q25, median, q75 = np.percentile(rhos[side], [25, 50, 75])
        ax.vlines(position, q25, q75, color=_TREND_LINE_COLOR, linewidth=1.0, zorder=4)
        ax.hlines(median, position - _CAUSAL_SEEDS_MEDIAN_HALF_WIDTH,
                  position + _CAUSAL_SEEDS_MEDIAN_HALF_WIDTH,
                  color=_TREND_LINE_COLOR, linewidth=1.8, zorder=4)

    # Paired test of hidden against its input control, as a bracket.
    p_paired, p_text = _wilcoxon_vs_zero(rhos["hidden"] - rhos["input"])
    values = np.concatenate(list(rhos.values()))
    span = max(values.max() - values.min(), 1e-6)
    base = max(rhos["hidden"].max(), rhos["input"].max()) + 0.06 * span
    top = base + 0.04 * span
    ax.plot([0.0, 0.0, 1.0, 1.0], [base, top, top, base], color="0.3", linewidth=0.7,
            zorder=4)
    # Only the p sits on the bracket (the test belongs in the caption), so the
    # label stays within the bracket and clear of the y tick labels.
    ax.text(0.5, top + 0.01 * span, p_text, ha="center", va="bottom", fontsize=6)
    bottom = min(values.min(), 0.0) - 0.06 * span
    ax.set_ylim(bottom, top + 0.14 * span)
    # The scatter family's tick steps and labels, with no tick beside the
    # bracket, which is not on the rho scale; one more interval than the
    # scatters allow covers the bracket's headroom, which then drops its ticks.
    ax.yaxis.set_major_locator(mticker.MaxNLocator(_STAT_SCATTER_MAX_TICKS + 1,
                                                   steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_short_tick))
    ax.set_yticks([tick for tick in ax.get_yticks() if bottom <= tick <= base])

    ax.set_xticks([_CAUSAL_SEEDS_POSITIONS[side] for side in sides])
    ax.set_xticklabels([side.capitalize() for side in sides],
                       fontsize=_STAT_SCATTER_TICK_FONTSIZE)
    ax.set_xlim(-0.55, max(_CAUSAL_SEEDS_POSITIONS[side] for side in sides) + 0.55)
    ax.set_ylabel(r"Task-level Mantel $\rho$" + "\n(tuning vs lesion similarity)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=_STAT_SCATTER_TICK_FONTSIZE)
    # A fixed square box instead of tight_layout, which would hand this panel
    # (no legend on top) a larger box than the scatters; the saved image is
    # cropped to its content, so the margins only have to hold the labels.
    width, height = _LESION_SCATTER_FIGSIZE
    ax.set_position([*_CAUSAL_SEEDS_BOX_ORIGIN,
                     _LESION_SCATTER_BOX_INCHES / width, _LESION_SCATTER_BOX_INCHES / height])
    _save_causal_seeds_legend(_multitask_out("causal_vs_activity_seeds_legend.png"))
    _save_fig(fig, _multitask_out("causal_vs_activity_seeds.png"),
              extra="  " + ", ".join(
                  f"{side}: {int(np.sum(rhos[side] > 0))}/{rhos[side].size} rho > 0, "
                  f"{int(significant[side].sum())} significant, "
                  f"median {np.median(rhos[side]):.2f}"
                  for side in sides)
              + f"; hidden vs input paired Wilcoxon p = {p_paired:.2g}")


# ─── Figure: Task specificity ────────────────────────────────────────────────

_TASK_SPECIFICITY_TYPES = ("input", "hidden", "modulation")
_TASK_SPECIFICITY_LABELS = {"input": "Input neuron clusters", "hidden": "Hidden neuron clusters",
                            "modulation": "Synapse clusters"}
_TASK_SPECIFICITY_COLORS = {"input": c_vals[1], "hidden": c_vals[0], "modulation": c_vals[4]}
_TASK_SPECIFICITY_TICK_LABELS = {"input": "Input", "hidden": "Hidden", "modulation": "Synapse"}
# The cache lesion_plot.py writes (its TASK_SPECIFICITY_SCHEMA_VERSION); its
# synapse clusters must impair tasks through the lesion heatmap's mode, and
# since schema 4 it records the control pool and the counts under every pool.
_TASK_SPECIFICITY_SCHEMA_VERSION = 4
# Counts figure: the dots and the gray mixing-null histogram behind them.
_TASK_SPECIFICITY_DOT_SIZE = 12
_TASK_SPECIFICITY_NULL_COLOR = "0.86"
# Seeds figure: runs tied on a value spread this far apart, within the
# column's median dash.
_TASK_SPECIFICITY_SEEDS_TIE_STEP = 0.09
_TASK_SPECIFICITY_SEEDS_HALF_WIDTH = 0.27
# Robustness figures: the fixed effect threshold (accuracy fraction) whose
# saved counts the threshold seeds figure draws and the size figure compares
# with the significance counts; it must be one of the cache's
# TASK_SPECIFICITY_EFFECT_THRESHOLDS.
_TASK_SPECIFICITY_FIGURE_THRESHOLD = 0.05
_TASK_SPECIFICITY_SIZE_FIGSIZE = (3.6, 2.5)


def _task_specificity_threshold_label():
    return f"effect > {100 * _TASK_SPECIFICITY_FIGURE_THRESHOLD:g} pp"


def _check_task_specificity_cache(saved, aname):
    """Raise ValueError unless a task-specificity cache has the current
    schema, belongs to run `aname` and tested its synapse clusters with
    LESION_HEATMAP_MODE lesions (shared by the counts and sharing readers)."""
    if (saved.get("schema_version") != _TASK_SPECIFICITY_SCHEMA_VERSION
            or saved.get("aname") != aname):
        raise ValueError("cache schema or run does not match")
    if ("modulation" in saved["types"]
            and saved.get("modulation_lesion_mode") != LESION_HEATMAP_MODE):
        raise ValueError(f"synapse clusters not tested with {LESION_HEATMAP_MODE} lesions")


def _load_task_specificity(directory, aname, report_missing=True):
    """Load run `aname`'s per-cluster impaired-task counts and their
    dispersion test from lesion_plot.py's task-specificity cache in
    `directory`: {"tasks", "types": {type: {"counts", "p_dispersion",
    "null_count_pmf", "cluster_sizes", "threshold_counts",
    "all_threshold_counts", "size_correlation", "pool_counts"}},
    "control_pool"}, where null_count_pmf is
    the saved exact distribution of one cluster's count (0..T tasks) under
    the mixing null, threshold_counts the saved counts at
    _TASK_SPECIFICITY_FIGURE_THRESHOLD (all_threshold_counts those at every
    saved threshold) and size_correlation the saved Spearman rho of cluster
    size with the significance count ("significant") and with that threshold
    count ("threshold"), pool_counts the saved counts under every control
    pool the run has ({pool: counts}, "all" always among them) and
    control_pool the pool the cache's own statistics used. None with a note
    when the cache is incompatible, and
    when it is missing unless `report_missing` is False. The cache's
    per-relation task-pair sharing statistics are read by _load_task_sharing
    instead."""
    path = resolve_lesion_cache_path(Path(directory) / f"task_specificity_{aname}.pkl")
    if not path.exists():
        if report_missing:
            print(f"  Skipped: {path.name} not found. Run multiple_task/lesion_plot.py first.")
        return None
    try:
        saved = load_lesion_pickle(path)
        _check_task_specificity_cache(saved, aname)
        tasks = list(saved["tasks"])
        types = {}
        for type_name, entry in saved["types"].items():
            if type_name not in _TASK_SPECIFICITY_TYPES:
                raise ValueError(f"unknown cluster type {type_name!r}")
            dispersion = entry["dispersion"]
            counts = np.asarray(dispersion["counts"], dtype=int)
            p_disp = float(dispersion["p_perm"])
            pmf = np.asarray(dispersion["null_count_pmf"], dtype=float)
            if (counts.ndim != 1 or counts.size == 0 or counts.min() < 0
                    or counts.max() > len(tasks) or not np.isfinite(p_disp)
                    or dispersion.get("side") != "greater"
                    or pmf.shape != (len(tasks) + 1,) or not np.isfinite(pmf).all()
                    or np.any(pmf < 0) or not np.isclose(pmf.sum(), 1.0)):
                raise ValueError(f"{type_name}: invalid impaired-task counts or dispersion test")
            sizes = np.asarray(entry["cluster_sizes"], dtype=float)
            all_counts = {float(key): np.asarray(value, dtype=int)
                          for key, value in entry["threshold_counts"].items()}
            threshold = [key for key in all_counts
                         if np.isclose(key, _TASK_SPECIFICITY_FIGURE_THRESHOLD)]
            rho_keys = [key for key in entry["size_correlation"] if key != "significant"
                        and np.isclose(float(key), _TASK_SPECIFICITY_FIGURE_THRESHOLD)]
            if len(threshold) != 1 or len(rho_keys) != 1:
                raise ValueError(f"{type_name}: no counts at the effect threshold "
                                 f"{_TASK_SPECIFICITY_FIGURE_THRESHOLD:g}")
            threshold_counts = all_counts[threshold[0]]
            size_rho = {"significant": float(entry["size_correlation"]["significant"]),
                        "threshold": float(entry["size_correlation"][rho_keys[0]])}
            if (sizes.shape != counts.shape or not np.isfinite(sizes).all() or np.any(sizes <= 0)
                    or any(value.shape != counts.shape or value.min() < 0
                           or value.max() > len(tasks) for value in all_counts.values())):
                raise ValueError(f"{type_name}: invalid cluster sizes or threshold counts")
            pool_counts = {}
            for pool, by_type in saved["pool_counts"].items():
                if type_name not in by_type:
                    continue
                values = np.asarray(by_type[type_name], dtype=int)
                if values.shape != counts.shape or values.min() < 0 or values.max() > len(tasks):
                    raise ValueError(f"{type_name}: invalid counts under the {pool} control pool")
                pool_counts[str(pool)] = values
            if "all" not in pool_counts:
                raise ValueError(f"{type_name}: no counts under the all control pool")
            types[type_name] = {"counts": counts, "p_dispersion": p_disp,
                                "null_count_pmf": pmf, "cluster_sizes": sizes,
                                "threshold_counts": threshold_counts,
                                "all_threshold_counts": all_counts,
                                "size_correlation": size_rho,
                                "pool_counts": pool_counts}
        if not types:
            raise ValueError("no cluster types saved")
        control_pool = str(saved["control_pool"])
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"  Skipped: incompatible {path.name}: {error}. Run multiple_task/lesion_plot.py again.")
        return None
    return {"tasks": tasks, "types": types, "control_pool": control_pool}


def _task_specificity_runs():
    """{aname: _load_task_specificity(...)} over the sibling runs of
    LESION_ANAME whose caches validate and hold the same cluster types and
    were computed with the same control pool as the first such run; a
    disagreeing run is left out with a note. The pool is printed once."""
    runs = {}
    for directory in _sibling_run_dirs():
        saved = _load_task_specificity(directory, directory.name, report_missing=False)
        if saved is None:
            continue
        first = next(iter(runs.values()), None)
        if first is not None and set(saved["types"]) != set(first["types"]):
            print(f"  Skipped {directory.name}: its cluster types differ from the other runs.")
            continue
        if first is not None and saved["control_pool"] != first["control_pool"]:
            print(f"  Skipped {directory.name}: its control pool ({saved['control_pool']}) differs "
                  f"from the other runs ({first['control_pool']}).")
            continue
        runs[directory.name] = saved
    if runs:
        print(f"  Task-specificity caches of {len(runs)} run(s), "
              f"{next(iter(runs.values()))['control_pool']} control pool.")
    return runs


def _tie_offsets(values, step, half_width):
    """x offsets that set the tied values of one column side by side, as in
    a dot histogram (_run_offsets per group of equal values); a value no
    other shares sits on the column."""
    values = np.asarray(values)
    offsets = np.zeros(values.size)
    for value in np.unique(values):
        members = np.flatnonzero(values == value)
        offsets[members] = _run_offsets(members.size, step, half_width)
    return offsets


def plot_task_specificity():
    """
    Figure: multitask_task_specificity_counts_{seed}.png — how many tasks each
    cluster impairs, one row per cluster type.

    For input and hidden neuron clusters and synapse clusters (the
    unresponsive class excluded), every cluster is a dot stacked over the
    number of tasks whose accuracy its lesion significantly lowers (freeze_M
    for the synapse clusters, as in the lesion heatmap), so each row is a dot
    histogram counted in clusters. The gray histogram behind the dots is what
    the saved mixing null expects at each count: it shuffles cluster identity
    within each task, keeping every task's number of impaired clusters, and
    the expectation is the saved exact null distribution of one cluster's
    count times the number of clusters. Dots piling up at both ends, beyond
    the gray hump, mean specialized and hub-like clusters rather than a
    uniform mix; the black line is the median, and the right-hand title the
    saved one-sided permutation p of the count variance exceeding that null.
    The rows share both axes. Everything comes from lesion_plot.py's cache;
    nothing is recomputed. The criterion depends on the control's spread,
    which grows with cluster size: plot_task_specificity_size shows how far
    the counts follow size, and plot_task_specificity_threshold_seeds
    counts by a fixed effect threshold instead.
    """
    _ensure_out_dir()
    saved = _load_task_specificity(LESION_NORM_DIR, LESION_ANAME)
    if saved is None:
        return
    n_tasks = len(saved["tasks"])
    types = [name for name in _TASK_SPECIFICITY_TYPES if name in saved["types"]]
    edges = np.arange(n_tasks + 2) - 0.5
    expected = {name: saved["types"][name]["counts"].size * saved["types"][name]["null_count_pmf"]
                for name in types}
    tallest = max(max(np.bincount(saved["types"][name]["counts"]).max(), expected[name].max())
                  for name in types)
    fig, axs = plt.subplots(len(types), 1, figsize=_TASK_SPECIFICITY_FIGSIZE, sharex=True,
                            sharey=True)
    axs = np.atleast_1d(axs)
    notes = []
    for ax, type_name in zip(axs, types):
        entry = saved["types"][type_name]
        counts = entry["counts"]
        ax.stairs(expected[type_name], edges, fill=True, color=_TASK_SPECIFICITY_NULL_COLOR,
                  linewidth=0, zorder=1)
        values, ties = np.unique(counts, return_counts=True)
        ax.scatter(np.repeat(values, ties), np.concatenate([np.arange(tie) + 0.5 for tie in ties]),
                   s=_TASK_SPECIFICITY_DOT_SIZE, color=_TASK_SPECIFICITY_COLORS[type_name],
                   edgecolors="none", zorder=3)
        ax.axvline(np.median(counts), color=_TREND_LINE_COLOR, linewidth=1.2, zorder=2)
        ax.set_title(f"{_TASK_SPECIFICITY_TICK_LABELS[type_name]} clusters (n = {counts.size})",
                     fontsize=7, loc="left", pad=2)
        ax.set_title(_permutation_p_text(entry["p_dispersion"]), fontsize=6, loc="right", pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        notes.append(f"{type_name}: median {np.median(counts):g} tasks, variance "
                     f"{counts.var():.1f}, dispersion p = {entry['p_dispersion']:.3g}")
    axs[0].set_ylim(0, tallest + 0.5)
    axs[0].yaxis.set_major_locator(mticker.MaxNLocator(3, integer=True))
    axs[0].set_xlim(-0.7, n_tasks + 0.7)
    axs[0].xaxis.set_major_locator(mticker.MultipleLocator(5))
    axs[len(axs) // 2].set_ylabel("Clusters", fontsize=8)
    axs[-1].set_xlabel("Tasks impaired per cluster", fontsize=8)
    dot = mpl.lines.Line2D([], [], marker="o", linestyle="none", color="0.35",
                           markeredgecolor="none", markersize=3.5, label="cluster")
    null = mpl.patches.Patch(color=_TASK_SPECIFICITY_NULL_COLOR, label="mixing null, expected")
    median = mpl.lines.Line2D([], [], color=_TREND_LINE_COLOR, linewidth=1.2, label="median")
    _state_space_figure_legend(fig, [dot, null, median], top=0.95)
    _save_fig(fig, _multitask_out("task_specificity_counts.png", LESION_ANAME),
              extra=f" [{LESION_ANAME}] " + "; ".join(notes))


def plot_task_specificity_seeds():
    """
    Figure: multitask_task_specificity_seeds.png — the median number of tasks
    a cluster impairs, in every sibling run of LESION_ANAME, per cluster type.

    One column per cluster type (input, hidden and synapse clusters, with the
    lesions of the counts figure), one grey point per run at the median of
    its clusters' impaired-task counts: filled when the run's saved
    dispersion permutation p is below 0.05 (counts more spread than the
    mixing null), hollow otherwise. Runs tied on a value spread sideways, and
    a thin line joins each run's points. The black dash and bar are the median
    and interquartile range over runs; each bracket is the two-sided paired
    Wilcoxon signed-rank p of the runs' medians between two neighboring
    columns, computed here from the saved counts. Skipped below two runs.
    plot_task_specificity_threshold_seeds is the same figure counted by a
    fixed effect threshold, plot_task_specificity_size the size check.
    """
    _ensure_out_dir()
    runs = _task_specificity_runs()
    if len(runs) < 2:
        print(f"  Skipped: {len(runs)} run(s) with saved task-specificity caches; need >= 2.")
        return
    types = _task_specificity_types(runs)
    medians = {name: np.array([np.median(saved["types"][name]["counts"])
                               for saved in runs.values()]) for name in types}
    significant = {name: np.array([saved["types"][name]["p_dispersion"] < 0.05
                                   for saved in runs.values()]) for name in types}
    note = ", ".join(f"{name}: median {np.median(medians[name]):g}, "
                     f"{int(significant[name].sum())}/{len(runs)} dispersion p < 0.05"
                     for name in types)
    _draw_task_specificity_seeds(medians, significant, "Median tasks impaired\nper cluster",
                                 "task_specificity_seeds.png", _causal_seeds_legend_handles(),
                                 [note])


def _task_specificity_types(runs):
    """The cluster types of the loaded runs, in the figures' order."""
    first = next(iter(runs.values()))
    return [name for name in _TASK_SPECIFICITY_TYPES if name in first["types"]]


def _task_specificity_run_handles():
    """Legend entries of the task-specificity figures whose runs carry no
    per-run test: the run point and the black median dash with its bar."""
    run = mpl.lines.Line2D([], [], marker="o", linestyle="none", color=_LESION_POINT_COLOR,
                           markeredgecolor="none", markersize=4.5, label="run")
    return [run, _causal_seeds_legend_handles()[-1]]


# Lower y limit of the per-run task-count figures (the seeds renderer and the
# pool figure), in tasks: below zero, so that a run whose median count is 0
# is a whole point instead of one cut by the axis. The ticks start at 0.
_TASK_SPECIFICITY_COUNT_YMIN = -0.7


def _draw_task_specificity_seeds(medians, significant, ylabel, out_name, handles, notes):
    """Renderer of the task-specificity seeds figures: one column per cluster
    type of `medians` ({type: one value per run}), runs tied on a value
    spread sideways and each run's points joined by a thin line, filled or
    hollow by `significant` ({type: bool per run}; None fills every point),
    the median and interquartile range over runs in black, and over each pair
    of neighboring columns a bracket with the two-sided paired Wilcoxon
    signed-rank p of the runs' values. `handles` make the legend; `notes`
    precede the tests in the saved message."""
    types = list(medians)
    n_runs = next(iter(medians.values())).size
    xs = {name: position + _tie_offsets(medians[name], _TASK_SPECIFICITY_SEEDS_TIE_STEP,
                                        _TASK_SPECIFICITY_SEEDS_HALF_WIDTH)
          for position, name in enumerate(types)}

    fig, ax = plt.subplots(1, 1, figsize=_LESION_SCATTER_FIGSIZE)
    for run in range(n_runs):
        ax.plot([xs[name][run] for name in types], [medians[name][run] for name in types],
                color="0.85", linewidth=0.5, zorder=2)
    for position, name in enumerate(types):
        hit = np.ones(n_runs, dtype=bool) if significant is None else significant[name]
        ax.scatter(xs[name][hit], medians[name][hit], s=_CAUSAL_SEEDS_POINT_SIZE,
                   color=_LESION_POINT_COLOR, edgecolors="none", zorder=3)
        ax.scatter(xs[name][~hit], medians[name][~hit], s=_CAUSAL_SEEDS_POINT_SIZE,
                   facecolors="white", edgecolors=_LESION_POINT_COLOR, linewidths=0.8, zorder=3)
        q25, median, q75 = np.percentile(medians[name], [25, 50, 75])
        ax.vlines(position, q25, q75, color=_TREND_LINE_COLOR, linewidth=1.0, zorder=4)
        ax.hlines(median, position - _TASK_SPECIFICITY_SEEDS_HALF_WIDTH,
                  position + _TASK_SPECIFICITY_SEEDS_HALF_WIDTH, color=_TREND_LINE_COLOR,
                  linewidth=1.8, zorder=4)

    # Paired tests of neighboring columns, as brackets above every point.
    base = max(values.max() for values in medians.values()) + 0.8
    top = base + 0.5
    tests = []
    for left, (lower, upper) in enumerate(zip(types[:-1], types[1:])):
        p_value, p_text = _wilcoxon_vs_zero(medians[upper] - medians[lower])
        ax.plot([left + 0.05, left + 0.05, left + 0.95, left + 0.95], [base, top, top, base],
                color="0.3", linewidth=0.7, zorder=4)
        ax.text(left + 0.5, top + 0.15, p_text, ha="center", va="bottom", fontsize=6)
        tests.append(f"{upper} vs {lower} paired Wilcoxon p = {p_value:.2g}")
    ax.set_ylim(_TASK_SPECIFICITY_COUNT_YMIN, top + 1.6)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(5))
    ax.set_yticks([tick for tick in ax.get_yticks() if 0 <= tick <= base])
    ax.set_xticks(np.arange(len(types)))
    ax.set_xticklabels([_TASK_SPECIFICITY_TICK_LABELS[name] for name in types],
                       fontsize=_STAT_SCATTER_TICK_FONTSIZE)
    ax.set_xlim(-0.55, len(types) - 0.45)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=_STAT_SCATTER_TICK_FONTSIZE)
    _seeds_legend(ax, handles, n_runs)
    fig.tight_layout()
    _save_fig(fig, _multitask_out(out_name), extra="  " + "; ".join(list(notes) + tests))


def plot_task_specificity_threshold_seeds():
    """
    Figure: multitask_task_specificity_threshold_seeds.png — the seeds figure
    counted by a fixed effect threshold instead of significance: per run and
    cluster type, the median over clusters of the number of tasks whose
    random-minus-lesion effect exceeds _TASK_SPECIFICITY_FIGURE_THRESHOLD (5
    accuracy points), from the counts lesion_plot.py saves at its
    TASK_SPECIFICITY_EFFECT_THRESHOLDS. The significance criterion depends on
    the control's spread, which grows with cluster size, so this count is the
    same yardstick for every cluster and type. Every point is filled (the
    threshold count has no dispersion test); the rest is as in the seeds
    figure. The saved message gives the medians at every saved threshold.
    """
    _ensure_out_dir()
    runs = _task_specificity_runs()
    if len(runs) < 2:
        print(f"  Skipped: {len(runs)} run(s) with saved task-specificity caches; need >= 2.")
        return
    types = _task_specificity_types(runs)
    medians = {name: np.array([np.median(saved["types"][name]["threshold_counts"])
                               for saved in runs.values()]) for name in types}
    notes = []
    for name in types:
        by_threshold = []
        for thr in sorted(next(iter(runs.values()))["types"][name]["all_threshold_counts"]):
            run_medians = [np.median(saved["types"][name]["all_threshold_counts"][thr])
                           for saved in runs.values()]
            by_threshold.append(f"{np.median(run_medians):g} at > {100 * thr:g} pp")
        notes.append(f"{name}: median " + ", ".join(by_threshold))
    ylabel = f"Median tasks impaired\nper cluster ({_task_specificity_threshold_label()})"
    _draw_task_specificity_seeds(medians, None, ylabel, "task_specificity_threshold_seeds.png",
                                 _task_specificity_run_handles(), notes)


def plot_task_specificity_size():
    """
    Figure: multitask_task_specificity_size.png — whether a cluster's
    impaired-task count follows its size. Per run and cluster type, the saved
    Spearman correlation over the type's clusters between cluster size
    (neurons, or synapses) and the number of tasks the cluster impairs, under
    the two counting rules side by side: significance (the counts figure's
    criterion) and the fixed effect threshold of the threshold seeds figure.
    One grey point per run, a run's two rules joined, the median and
    interquartile range over runs in black, 0 marked, and over each column the
    two-sided Wilcoxon signed-rank p of the runs' correlations against zero,
    computed here from the saved per-run values. A negative correlation under
    the significance rule alone means that small clusters reach significance
    more easily, because their size-matched random controls spread less. A
    run whose correlation is undefined under either rule (a constant count)
    is left out with a note; skipped below two runs.
    """
    _ensure_out_dir()
    runs = _task_specificity_runs()
    types = _task_specificity_types(runs) if runs else []
    # Short column labels: the type's two columns sit one unit apart.
    rules = (("significant", "Signif."),
             ("threshold", f"> {100 * _TASK_SPECIFICITY_FIGURE_THRESHOLD:g} pp"))
    kept = {aname: saved for aname, saved in runs.items()
            if all(np.isfinite(saved["types"][name]["size_correlation"][rule])
                   for name in types for rule, _ in rules)}
    dropped = sorted(set(runs) - set(kept))
    if dropped:
        print(f"  Left out {len(dropped)} run(s) with an undefined size correlation: "
              + ", ".join(dropped))
    if len(kept) < 2:
        print(f"  Skipped: {len(kept)} run(s) with saved size correlations; need >= 2.")
        return
    groups = [[(label, np.array([saved["types"][name]["size_correlation"][rule]
                                 for saved in kept.values()]))
               for rule, label in rules] for name in types]
    fig, ax = plt.subplots(1, 1, figsize=_TASK_SPECIFICITY_SIZE_FIGSIZE)
    positions = _draw_sibling_cohort(ax, groups, len(kept), color=_LESION_POINT_COLOR)
    ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
    ax.set_ylim(-1.05, 1.3)
    below_ticks = mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for name, first in zip(types, positions[::len(rules)]):
        ax.text(first + (len(rules) - 1) / 2, -0.2, _TASK_SPECIFICITY_TICK_LABELS[name],
                transform=below_ticks, ha="center", va="top", fontsize=7)
    notes = []
    columns = [(name, label, values) for name, group in zip(types, groups)
               for (label, values) in group]
    for position, (name, label, values) in zip(positions, columns):
        p_value, _ = _wilcoxon_vs_zero(values)
        ax.text(position, 1.08, _short_p(p_value), ha="center", va="bottom", fontsize=6)
        notes.append(f"{name}/{label}: median rho {np.median(values):+.2f}, "
                     f"{int(np.sum(values < 0))}/{values.size} < 0, Wilcoxon p = {p_value:.2g}")
    ax.set_ylabel("Spearman ρ, cluster size\nvs tasks impaired", fontsize=7)
    _seeds_legend(ax, _task_specificity_run_handles(), len(kept))
    fig.tight_layout()
    _save_fig(fig, _multitask_out("task_specificity_size.png"),
              extra=f"  {len(kept)} runs; " + "; ".join(notes))


# Control pools whose counts the pool figure draws, in column order, and
# their labels: lesion.py's controls from every unit (All units),
# lesion_controls.py's from the responsive units on a seeded test set
# (Responsive) and, when it was also run with --pool all, from every unit on
# those same trials.
_TASK_SPECIFICITY_POOL_ORDER = ("all", "responsive", "all_same_trials")
_TASK_SPECIFICITY_POOL_LABELS = {"all": "All units", "responsive": "Responsive",
                                 "all_same_trials": "All units, same trials"}
# Three columns per type share 3.6 in, so the pool labels slant.
_TASK_SPECIFICITY_POOL_TICK_ROTATION = 30


def plot_task_specificity_pool_seeds():
    """
    Figure: multitask_task_specificity_pool_seeds.png — the seeds figure's
    median impaired-task count under each random-control pool, per cluster
    type. lesion.py draws its size-matched random controls from every unit,
    more than half of which are unresponsive, so those controls barely hurt
    the network and a cluster is "significant" against a half-silent set;
    lesion_controls.py draws them from the responsive units only, on a
    seeded test set (and, run with --pool all, from every unit on those same
    trials). lesion_plot.py saves every cluster's count under each pool the
    run has (`pool_counts`); this figure draws, per cluster type, one column
    per pool present in every run (_TASK_SPECIFICITY_POOL_ORDER), each run a
    grey point at the median of its clusters' counts, a run's columns joined,
    the median and interquartile range over runs in black, and over each type
    the two-sided paired Wilcoxon signed-rank p of the runs' medians between
    the second pool and the first, computed here. Skipped below two runs, or
    when the runs hold counts for one pool only (run lesion_controls.py and
    lesion_plot.py --control-pool responsive first).
    """
    _ensure_out_dir()
    runs = _task_specificity_runs()
    if len(runs) < 2:
        print(f"  Skipped: {len(runs)} run(s) with saved task-specificity caches; need >= 2.")
        return
    types = _task_specificity_types(runs)
    pools = [pool for pool in _TASK_SPECIFICITY_POOL_ORDER
             if all(pool in saved["types"][name]["pool_counts"]
                    for saved in runs.values() for name in types)]
    if len(pools) < 2:
        print(f"  Skipped: the runs hold counts for the {', '.join(pools)} control pool only; "
              "run multiple_task/lesion_controls.py and lesion_plot.py --control-pool "
              "responsive first.")
        return
    groups = [[(_TASK_SPECIFICITY_POOL_LABELS[pool],
                np.array([np.median(saved["types"][name]["pool_counts"][pool])
                          for saved in runs.values()]))
               for pool in pools] for name in types]
    fig, ax = plt.subplots(1, 1, figsize=_TASK_SPECIFICITY_SIZE_FIGSIZE)
    positions = _draw_sibling_cohort(ax, groups, len(runs), color=_LESION_POINT_COLOR)
    plt.setp(ax.get_xticklabels(), rotation=_TASK_SPECIFICITY_POOL_TICK_ROTATION, ha="right",
             rotation_mode="anchor", fontsize=6)
    top = max(values.max() for group in groups for _, values in group)
    # Room above the points for the type name and, under it, the p text; the
    # slanted pool labels take the space below the axis. The axis starts
    # below zero so that the runs whose median is 0 (most hidden clusters
    # under the responsive pool) are whole points, not ones cut by the axis.
    ax.set_ylim(_TASK_SPECIFICITY_COUNT_YMIN, top + 3.2)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.set_yticks([tick for tick in ax.get_yticks() if 0 <= tick <= top + 0.5])
    notes, tests = [], []
    for name, group, first in zip(types, groups, positions[::len(pools)]):
        center = first + (len(pools) - 1) / 2
        ax.text(center, top + 2.3, _TASK_SPECIFICITY_TICK_LABELS[name], ha="center",
                va="bottom", fontsize=7)
        values = dict(zip(pools, [column for _, column in group]))
        p_value, p_text = _wilcoxon_vs_zero(values[pools[1]] - values[pools[0]])
        ax.text(center, top + 1.0, p_text, ha="center", va="bottom", fontsize=6)
        notes.append(f"{name}: median " + ", ".join(f"{np.median(values[pool]):g} ({pool})"
                                                     for pool in pools))
        tests.append(f"{name} {pools[1]} vs {pools[0]} paired Wilcoxon p = {p_value:.2g}")
    ax.set_ylabel("Median tasks impaired\nper cluster", fontsize=7)
    _seeds_legend(ax, _task_specificity_run_handles(), len(runs))
    fig.tight_layout()
    _save_fig(fig, _multitask_out("task_specificity_pool_seeds.png"),
              extra=f"  {len(runs)} runs; " + "; ".join(notes + tests))


# ─── Figure: Transfer speed ──────────────────────────────────────────────────

PRETRAINING_ANALYSIS_DIR = Path("pretraining_analysis")
# Every pretraining figure reads the dmpn runs with hidden 200, L2 1e-3 and
# batch 128. pretraining.py appends two optional tags to that feature: the M
# bound when it is not the default [-1, 1] ("mb2") and the M retention per
# 40 ms step when it is not the historical 0.99 ("lam0.9", m_time_scale 400 ms
# instead of 4000 ms), giving L21e3, L21e3mb2, L21e3lam0.9 and L21e3mb2lam0.9.
_PRETRAINING_HIDDEN = 200
_PRETRAINING_FEATURE = "L21e3"
_PRETRAINING_BOUND_TAGS = {
    "mb1": "",
    "mb2": "mb2",
}
_PRETRAINING_BOUND_LIMITS = {
    "mb1": (-1, 1),
    "mb2": (-2, 2),
}
# CLI spelling of lambda -> (feature tag, m_time_scale in ms).
_PRETRAINING_LAMBDA_TAGS = {
    "0.99": "",
    "0.9": "lam0.9",
}
_PRETRAINING_LAMBDA_TIME_SCALES_MS = {
    "0.99": 4000,
    "0.9": 400,
}
_PRETRAINING_RULESET_STYLES = {
    "fdgo_delaygo": ("Irrelevant motif", _SCATTER_POINT_COLOR),
    "fdanti_delaygo": ("Relevant motif", "#e53e3e"),
    "fdanti": ("DelayAnti", "#dd6b20"),
    "fdgo": ("DelayPro", "#4c51bf"),
}
_PRETRAINING_GROUPS = {
    "motifs": ("fdgo_delaygo", "fdanti_delaygo"),
    "all": tuple(_PRETRAINING_RULESET_STYLES),
}
PRETRAINING_GROUPS = "all"
_PRETRAINING_TRAJECTORY_FIGSIZE = (3.0, 2.2 * 2 / 3)
# rule_vectors with --pretraining-groups motifs: the two pairs of bars are set
# apart by this many bar steps and separated by a dark divider, so the break
# between the two comparisons is read before the bars are.
_RULE_VECTORS_PAIR_GAP = 0.5
_RULE_VECTORS_DIVIDER_STYLE = dict(color="0.3", linewidth=1.0, zorder=1)
# x extent of that layout in bar steps (two pairs plus the gap); it is drawn at
# exactly _PRETRAINING_TRAJECTORY_FIGSIZE and other layouts scale their width
# from it so every layout keeps the same height and width per bar.
_RULE_VECTORS_MOTIFS_EXTENT = 4 + _RULE_VECTORS_PAIR_GAP
# The two-line "MemoryAnti / <-> partner" tick labels sit one bar step (about
# 0.5 in) apart at that width, which only a 5 pt font fits without overlap.
_RULE_VECTORS_TICK_FONTSIZE = 5
# Fraction of the x range left free of bars at each end; the default 0.05 is
# halved to give the tick labels room.
_RULE_VECTORS_X_MARGIN = 0.025
_TRANSFER_SPEED_FIGSIZE = (3.3, 2.2 * 2 / 3 * 1.1)
_TRANSFER_SPEED_YTICKS = (50, 75, 100)
_LEARNING_TRAJECTORY_YTICKS = (0, 50, 100)
# learning_trajectory resamples every seed on a log-spaced iteration grid of
# this many points, so its log axis is evenly sampled.
_LEARNING_TRAJECTORY_LOG_GRID_POINTS = 400
# learning_trajectory_linear draws one linear iteration axis up to
# _LEARNING_TRAJECTORY_LINEAR_XMAX and an inset of the first
# _LEARNING_TRAJECTORY_LINEAR_SPLIT iterations, where the relevant motif
# saturates and the irrelevant one does most of its climbing: on the full axis
# that phase is the first 5 % of the width. Each range is resampled on its
# own linear grid of this many points.
# The axis ends at 20000 of the 80000 training iterations (the user's choice,
# 2026-11-14; it was 40000), which shows the slow phase at twice the width but
# stops before the irrelevant motif's mean levels off: at lambda 0.99 that
# mean is 87.3 % at 20000, 91.6 % at 40000 and 92.7 % at the end of training
# (83.4, 93.2 and 96.4 % at lambda 0.9), so the gap to the relevant motif at
# the right edge is wider than the final one.
_LEARNING_TRAJECTORY_LINEAR_GRID_POINTS = 300
_LEARNING_TRAJECTORY_LINEAR_SPLIT = 1000
_LEARNING_TRAJECTORY_LINEAR_XMAX = 20000
# The inset, in axes fractions (left, bottom, width, height): the lower right
# of the panel, under the condition means once they are past their climb
# (it covers the lowest dips of single seeds), clear of the main axis by the
# height of its own tick labels and ending below the slowest condition's
# mean, DelayPro at about 57 % and above.
_LEARNING_TRAJECTORY_INSET_BOUNDS = (0.42, 0.17, 0.55, 0.33)
# Its frame and the box and connectors that tie it to the first iterations
# of the main axis.
_LEARNING_TRAJECTORY_INSET_EDGE = dict(edgecolor="0.5", linewidth=0.5)
# Taller than the log figure (_PRETRAINING_TRAJECTORY_FIGSIZE, same width):
# the panel holds the inset and its legend sits above the axes.
_LEARNING_TRAJECTORY_LINEAR_FIGSIZE = (3.0, 2.0)
# backbone_probe holds one column of dots per condition (two with
# --pretraining-groups motifs, four with all): about as tall as the other
# pretraining panels and only as wide as its columns need. It was a fixed
# 3.4 x 2.0 in, mostly empty with two columns.
_BACKBONE_PROBE_HEIGHT_IN = 1.6
_BACKBONE_PROBE_MARGIN_IN = 0.75
_BACKBONE_PROBE_COLUMN_IN = 0.5


def _backbone_probe_figsize(n_columns):
    """Size of the backbone-probe figure for `n_columns` conditions."""
    return (_BACKBONE_PROBE_MARGIN_IN + _BACKBONE_PROBE_COLUMN_IN * n_columns,
            _BACKBONE_PROBE_HEIGHT_IN)
PRETRAINING_BOUND = "mb1"
PRETRAINING_LAMBDA = "0.99"


def _pretraining_addon_name(bound, lam):
    """Filename suffix of the pretraining runs with this M bound and retention."""
    feature = (f"{_PRETRAINING_FEATURE}{_PRETRAINING_BOUND_TAGS[bound]}"
               f"{_PRETRAINING_LAMBDA_TAGS[lam]}")
    return variant_addon(_PRETRAINING_HIDDEN, feature)


PRETRAINING_ADDON_NAME = _pretraining_addon_name(PRETRAINING_BOUND, PRETRAINING_LAMBDA)


def _parse_pretraining_bound(value):
    """Normalize the user-facing mod1/mod2 aliases to repository mb1/mb2."""
    import argparse as _argparse

    normalized = str(value).strip().lower()
    aliases = {"mod1": "mb1", "mod2": "mb2", "mb1": "mb1", "mb2": "mb2"}
    if normalized not in aliases:
        raise _argparse.ArgumentTypeError(
            "expected mod1/mb1 for [-1,1] or mod2/mb2 for [-2,2]")
    return aliases[normalized]


def _set_pretraining_bound(bound):
    """Select the M bound of the pretraining runs read by every plot."""
    global PRETRAINING_BOUND, PRETRAINING_ADDON_NAME

    if bound not in _PRETRAINING_BOUND_TAGS:
        raise ValueError(f"Unknown pretraining bound: {bound!r}")
    PRETRAINING_BOUND = bound
    PRETRAINING_ADDON_NAME = _pretraining_addon_name(bound, PRETRAINING_LAMBDA)


def _set_pretraining_lambda(lam):
    """Select the M retention (lambda per step) of the pretraining runs read by every plot."""
    global PRETRAINING_LAMBDA, PRETRAINING_ADDON_NAME

    if lam not in _PRETRAINING_LAMBDA_TAGS:
        raise ValueError(f"Unknown pretraining lambda: {lam!r}")
    PRETRAINING_LAMBDA = lam
    PRETRAINING_ADDON_NAME = _pretraining_addon_name(PRETRAINING_BOUND, lam)


def _set_pretraining_groups(groups):
    """Select motif-only or motif-plus-single-task comparisons for all plots."""
    global PRETRAINING_GROUPS

    if groups not in _PRETRAINING_GROUPS:
        raise ValueError(f"Unknown pretraining groups: {groups!r}")
    PRETRAINING_GROUPS = groups


def _select_pretraining_rulesets(entries):
    """Keep selected conditions in their existing order without changing values."""
    selected = _PRETRAINING_GROUPS[PRETRAINING_GROUPS]
    return {ruleset: entry for ruleset, entry in entries.items() if ruleset in selected}


def _pretraining_combined_pkls(suffix):
    """Return combined pickles strictly matched to the selected M bound and retention."""
    pattern = f"*_dmpn_{PRETRAINING_ADDON_NAME}_{suffix}.pkl"
    return sorted(PRETRAINING_ANALYSIS_DIR.glob(pattern))


def _pretraining_result_pkls():
    """Return per-seed results matching the M bound, the retention and the selected groups."""
    pattern = f"*_dmpn_seed*_{PRETRAINING_ADDON_NAME}_result.pkl"
    selected = _PRETRAINING_GROUPS[PRETRAINING_GROUPS]
    return [path for path in sorted(PRETRAINING_ANALYSIS_DIR.glob(pattern))
            if _pretraining_ruleset_from_result_name(path.name) in selected]


def _pretraining_ruleset_from_result_name(filename):
    """Extract the stage-1 ruleset from a configured pretraining result filename."""

    pattern = rf"(.+)_dmpn_seed\d+_{re.escape(PRETRAINING_ADDON_NAME)}_result\.pkl"
    match = re.match(pattern, filename)
    return match.group(1) if match else None


def _transfer_speed_summary(per_seed_iters):
    """Summarize positive first-hit times among reaching seeds; NaN means not reached."""
    values = np.asarray(per_seed_iters, dtype=float)
    if values.ndim != 2 or np.isinf(values).any() or np.any(values <= 0):
        raise ValueError("Expected a seed-by-threshold matrix of positive times or NaN")
    reached = np.sum(np.isfinite(values), axis=0)
    quartiles = np.full((3, values.shape[1]), np.nan)
    for column, count in enumerate(reached):
        if count:
            quartiles[:, column] = np.percentile(values[np.isfinite(values[:, column]), column],
                                                  [25, 50, 75])
    return quartiles[1], quartiles[0], quartiles[2], reached, values.shape[0]


def plot_transfer_speed():
    """
    Figure: Transfer speed — iterations to reach accuracy thresholds during
    post-training, comparing both motifs and both single-task controls.

    Loads from the combined transfer_speed.pkl if available; otherwise falls
    back to loading individual per-seed result pickles.
    Points show individual reaching seeds, lines their median, and bands their
    25th-75th percentiles. Non-reaching seeds are excluded from these summaries;
    this is conditional on reaching, not a survival estimate.
    """
    _ensure_out_dir()
    if not PRETRAINING_ANALYSIS_DIR.exists():
        print("  Skipped: pretraining_analysis/ not found.")
        return

    # Try loading the combined pickle first (saved by pretraining_analysis.py)
    ts_pkl = _pretraining_combined_pkls("transfer_speed")
    if ts_pkl:
        with open(ts_pkl[0], "rb") as f:
            ts_data = pickle.load(f)
        thresholds = ts_data["thresholds"]
        by_ruleset_mats = ts_data["by_ruleset"]
    else:
        # Fallback: load individual seed pickles
        pkls = _pretraining_result_pkls()
        if not pkls:
            print("  Skipped: no pretraining result pickles found.")
            return

        by_ruleset_raw = {}
        for p in pkls:
            ruleset = _pretraining_ruleset_from_result_name(p.name)
            if ruleset is not None:
                with open(p, "rb") as f:
                    by_ruleset_raw.setdefault(ruleset, []).append(pickle.load(f))

        if not by_ruleset_raw:
            print("  Skipped: no valid results loaded.")
            return

        def _first_iter_to(iters, acc, threshold):
            iters = np.asarray(iters)
            acc = np.asarray(acc)
            hits = np.where(acc >= threshold)[0]
            return float(iters[hits[0]]) if hits.size else np.nan

        thresholds = np.array([0.50, 0.70, 0.80, 0.90, 0.95, 0.99])
        by_ruleset_mats = {}
        for rs, seed_results in by_ruleset_raw.items():
            per_seed_mat = np.asarray([
                [_first_iter_to(sr["learning"]["acc_iter_post"],
                                sr["learning"]["acc_post"], th)
                 for th in thresholds]
                for sr in seed_results
            ], dtype=float)
            by_ruleset_mats[rs] = {"per_seed_iters": per_seed_mat, "n_seeds": len(seed_results)}

    by_ruleset_mats = _select_pretraining_rulesets(by_ruleset_mats)
    if not by_ruleset_mats:
        print("  Skipped: no transfer-speed data for the selected pretraining groups.")
        return
    ys = thresholds * 100
    fig, ax = plt.subplots(figsize=_TRANSFER_SPEED_FIGSIZE)

    for rs, rs_data in by_ruleset_mats.items():
        label, color = _PRETRAINING_RULESET_STYLES.get(
            rs, (rs, "#718096"))
        per_seed_mat = np.asarray(rs_data["per_seed_iters"], dtype=float)
        medians, lower, upper, _, n_seeds = _transfer_speed_summary(per_seed_mat)
        if per_seed_mat.shape[1] != len(ys) or rs_data["n_seeds"] != n_seeds:
            raise ValueError(f"{rs}: transfer-speed shape or seed count mismatch")
        for column, threshold in enumerate(ys):
            times = per_seed_mat[:, column]
            times = times[np.isfinite(times)]
            ax.scatter(times, np.full(len(times), threshold), color=color,
                       s=12, alpha=0.55, linewidths=0, zorder=3)
        ax.plot(medians, ys, "s-", color=color, linewidth=1.5,
                markersize=5, label=label)
        ax.fill_betweenx(ys, lower, upper,
                         color=color, alpha=0.15)

    ax.set_xlabel("Iterations to reach threshold")
    ax.set_ylabel("Accuracy\nthreshold (%)", ha="center")
    ax.set_xscale("log")
    ax.set_yticks(_TRANSFER_SPEED_YTICKS)
    ax.set_ylim(float(np.min(ys)) - 3, float(np.max(ys)) + 3)
    ax.set_title("Reaching seeds: median and IQR", fontsize=8)
    _legend(ax, fontsize=6, frameon=True)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    out_path = _pretraining_out("transfer_speed.png")
    _save_fig(fig, out_path)


def plot_backbone_probe():
    """Random-rule backbone probe: seed-mean accuracy with adaptive y limits.

    Reads the per-checkpoint JSONs in pretraining_analysis/ written by pretraining_post.py's
    --backbone-probe experiment (accuracy_pct is already in percent).
    Points average random rule initializations within each seed; diamonds show
    the across-seed mean with population SD for both motifs and both single-task
    controls. This is not the exact stage-2 init. A two-sided independent-seed
    permutation test compares the relevant and irrelevant motif means, assuming
    exchangeability under the null; random initializations are not replicates.
    """
    from scipy.stats import permutation_test

    groups = {
        ruleset: (label.replace(" motif", "\nmotif"), color)
        for ruleset, (label, color) in _select_pretraining_rulesets(
            _PRETRAINING_RULESET_STYLES).items()
    }
    values = {ruleset: [] for ruleset in groups}
    pattern = re.compile(
        rf"backbone_probe_({'|'.join(map(re.escape, groups))})_dmpn_seed\d+_"
        rf"{re.escape(PRETRAINING_ADDON_NAME)}\.json")
    paths = sorted(PRETRAINING_ANALYSIS_DIR.glob(
        f"backbone_probe_*_dmpn_seed*_{PRETRAINING_ADDON_NAME}.json"))
    for path in paths:
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        ruleset = match.group(1)
        with path.open() as handle:
            run = json.load(handle)
        if run.get("ruleset") != ruleset:
            raise ValueError(f"{path.name}: ruleset metadata does not match filename")
        samples = np.asarray(run.get("random_probe", {}).get("accuracy_pct", []),
                             dtype=float)
        if samples.size == 0 or not np.isfinite(samples).all():
            print(f"  Note: {path.name}: missing or non-finite backbone probe acc; omitted.")
            continue
        values[ruleset].append(float(samples.mean()))

    if not any(values.values()):
        print("  Skipped: no usable backbone probe results; run "
              "pretrain/pretraining_post.py --backbone-probe first.")
        return

    _ensure_out_dir()
    fig, axis = plt.subplots(figsize=_backbone_probe_figsize(len(groups)))
    counts = []
    bounds = []
    for position, (ruleset, (_, color)) in enumerate(groups.items()):
        samples = np.asarray(values[ruleset])
        counts.append(f"{ruleset} acc n={samples.size}")
        if samples.size == 0:
            continue
        mean, std = samples.mean(), samples.std()
        bounds.extend([samples.min(), samples.max(), mean - std, mean + std])
        jitter = np.linspace(-0.10, 0.10, samples.size) if samples.size > 1 else np.zeros(1)
        axis.scatter(position + jitter, samples, color=color, s=18,
                     alpha=0.7, edgecolors="k", linewidths=0.4, zorder=3)
        axis.errorbar(position, mean, yerr=std,
                      fmt="D", color="k", markerfacecolor="white",
                      markersize=4, capsize=3, linewidth=1.0, zorder=4)
    axis.set_xticks(np.arange(len(groups)))
    axis.set_xticklabels([label for label, _ in groups.values()])
    axis.set_xlim(-0.5, len(groups) - 0.5)
    # The small panel has no room for a title: the label names the probe.
    axis.set_ylabel("Random-rule probe\naccuracy (%)", fontsize=8)
    axis.tick_params(labelsize=6.5)
    axis.spines[["top", "right"]].set_visible(False)
    lower, upper = min(bounds), max(bounds)
    padding = max((upper - lower) * 0.1, 0.5)
    axis.set_ylim(lower - padding, upper + padding)
    # Round steps; six bins because the locator counts the padded range
    # (a 0 to 8 % span with its margins needs five steps of 2).
    axis.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    irrelevant = np.asarray(values["fdgo_delaygo"], dtype=float)
    relevant = np.asarray(values["fdanti_delaygo"], dtype=float)
    if min(irrelevant.size, relevant.size) >= 2:
        test = permutation_test(
            (relevant, irrelevant),
            lambda first, second: np.mean(first) - np.mean(second),
            permutation_type="independent", alternative="two-sided",
            n_resamples=9999, random_state=0,
        )
        stats_label = (
            f"Two-sided permutation p={test.pvalue:.3g}\n"
            f"Relevant - Irrelevant = {test.statistic:+.2f} pp\n"
            f"Seeds: relevant={relevant.size}, irrelevant={irrelevant.size}"
        )
    else:
        stats_label = "Permutation test unavailable: need >=2 seeds/group"
    print(f"  Backbone probe statistics ({PRETRAINING_ADDON_NAME}; groups "
          f"{PRETRAINING_GROUPS}; bound {PRETRAINING_BOUND}; lambda {PRETRAINING_LAMBDA}): "
          f"{stats_label.replace(chr(10), '; ')}")
    fig.tight_layout(pad=0.4)
    _save_fig(fig, _pretraining_out("backbone_probe.png"), extra=f" ({'; '.join(counts)})")


def _load_learning_trajectories():
    """Per-seed post-training learning curves of the selected rulesets.

    Reads learning.acc_iter_post / learning.acc_post from every result pickle
    and returns {ruleset: [(iterations, accuracy), ...]}, empty (after printing
    why) when there is nothing to plot.
    """
    if not PRETRAINING_ANALYSIS_DIR.exists():
        print("  Skipped: pretraining_analysis/ not found.")
        return {}
    pkls = _pretraining_result_pkls()
    if not pkls:
        print("  Skipped: no pretraining result pickles found.")
        return {}

    by_ruleset_traj = {}  # rs -> list of (iters, acc)
    for p in pkls:
        rs = _pretraining_ruleset_from_result_name(p.name)
        if rs is None:
            continue
        with open(p, "rb") as f:
            data = pickle.load(f)
        learn = data.get("learning", {})
        if "acc_iter_post" not in learn or "acc_post" not in learn:
            continue
        iters = np.asarray(learn["acc_iter_post"], dtype=float)
        acc = np.asarray(learn["acc_post"], dtype=float)
        by_ruleset_traj.setdefault(rs, []).append((iters, acc))
    if not by_ruleset_traj:
        print("  Skipped: no learning trajectories found.")
    return by_ruleset_traj


def _learning_trajectory_span(trajs):
    """Iteration range every seed of a ruleset covers (from 1 at the earliest)."""
    lo = max(t[0].min() for t in trajs)
    hi = min(t[0].max() for t in trajs)
    return max(lo, 1.0), hi


def _learning_trajectory_grid(lo, hi, n_points, *, spacing):
    """Integer iteration grid over [lo, hi], "log"- or "linear"-spaced."""
    space = {"log": np.geomspace, "linear": np.linspace}[spacing]
    grid = np.unique(np.round(space(lo, hi, n_points)).astype(int))
    return grid[grid >= 1].astype(float)


def _draw_learning_trajectories(ax, trajs, grid, color, label, scale=1.0):
    """Every seed's curve (transparent) and their mean (thick), resampled on
    `grid` so seeds with slightly different logging cadences average cleanly.
    `scale` thins both line widths, for an inset."""
    resampled = np.array([np.interp(grid, it, ac) for (it, ac) in trajs])
    for seed_curve in resampled:
        ax.plot(grid, seed_curve * 100, "-", color=color,
                linewidth=0.9 * scale, alpha=0.18)
    ax.plot(grid, resampled.mean(axis=0) * 100, "-", color=color,
            linewidth=2.2 * scale, label=label)


def _style_learning_trajectory_axes(ax):
    """Accuracy axis shared by the two learning-trajectory figures."""
    # ylim tops at 105 for headroom; explicit ticks stop at 100 so no >100% tick.
    ax.set_yticks(_LEARNING_TRAJECTORY_YTICKS)
    ax.set_ylim([0, 105])
    ax.tick_params(axis="both", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)


def plot_learning_trajectory():
    """
    Figure: post-training learning trajectory — accuracy vs training iteration
    on a log axis, comparing the relevant and irrelevant motifs plus the
    DelayAnti and DelayPro single-task controls. Transparent lines are
    individual seeds and thick lines are condition means.

    Reads per-seed result pickles (learning.acc_iter_post / learning.acc_post).
    Seeds are resampled onto a shared log-spaced iteration grid before
    averaging, so it is robust to slightly different logging cadences across
    seeds. `learning_trajectory_linear` draws the same seeds on a linear axis
    with an inset of the first iterations.
    """
    _ensure_out_dir()
    by_ruleset_traj = _load_learning_trajectories()
    if not by_ruleset_traj:
        return

    fig, ax = plt.subplots(
        1, 1, figsize=_PRETRAINING_TRAJECTORY_FIGSIZE)
    for rs in sorted(by_ruleset_traj.keys()):
        trajs = by_ruleset_traj[rs]
        label, color = _PRETRAINING_RULESET_STYLES.get(
            rs, (rs, "#718096"))
        # Shared iteration grid = intersection of every seed's [min, max] range,
        # log-spaced so the (log-x) curve is evenly sampled.
        lo, hi = _learning_trajectory_span(trajs)
        grid = _learning_trajectory_grid(
            lo, hi, _LEARNING_TRAJECTORY_LOG_GRID_POINTS, spacing="log")
        _draw_learning_trajectories(ax, trajs, grid, color, label)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xscale("log")
    _style_learning_trajectory_axes(ax)
    _legend(ax, fontsize=6, frameon=True)
    fig.tight_layout()
    _save_fig(fig, _pretraining_out("learning_trajectory.png"))


def plot_learning_trajectory_linear():
    """
    Figure: the `learning_trajectory` curves on a linear iteration axis.

    The axis runs to _LEARNING_TRAJECTORY_LINEAR_XMAX, a quarter of training:
    the slow conditions are still climbing at its right edge (see the
    constant). On it the first
    _LEARNING_TRAJECTORY_LINEAR_SPLIT iterations, where the relevant motif
    saturates and the irrelevant motif does most of its climbing, are a sliver
    at the left edge, so an inset draws them at full scale on the same accuracy
    axis; a box around that range and two connectors tie it to the inset.
    Both ranges are resampled on their own linear grids, and the main curves
    on the two together; the seeds, colors and means are those of the log
    figure.
    """
    _ensure_out_dir()
    by_ruleset_traj = _load_learning_trajectories()
    if not by_ruleset_traj:
        return

    split, xmax = _LEARNING_TRAJECTORY_LINEAR_SPLIT, _LEARNING_TRAJECTORY_LINEAR_XMAX
    fig, ax = plt.subplots(1, 1, figsize=_LEARNING_TRAJECTORY_LINEAR_FIGSIZE)
    inset = ax.inset_axes(_LEARNING_TRAJECTORY_INSET_BOUNDS)
    for rs in sorted(by_ruleset_traj.keys()):
        trajs = by_ruleset_traj[rs]
        label, color = _PRETRAINING_RULESET_STYLES.get(
            rs, (rs, "#718096"))
        lo, hi = _learning_trajectory_span(trajs)
        grids = [_learning_trajectory_grid(start, stop, _LEARNING_TRAJECTORY_LINEAR_GRID_POINTS,
                                           spacing="linear")
                 for start, stop in ((lo, min(hi, split)), (split, min(hi, xmax)))
                 if stop > start]          # the seeds may end before a range begins
        if not grids:
            continue
        # The main curves keep the fine grid of the first iterations, so
        # their climb is the one the inset shows.
        _draw_learning_trajectories(ax, trajs, np.unique(np.concatenate(grids)), color, label)
        if lo < split:
            _draw_learning_trajectories(inset, trajs, grids[0], color, label, scale=0.6)

    ax.set_xlim(0, xmax)
    _style_learning_trajectory_axes(ax)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Accuracy (%)")

    inset.set_xlim(0, split)
    inset.set_ylim(ax.get_ylim())
    inset.set_xticks([0, split // 2, split])
    inset.set_yticks(_LEARNING_TRAJECTORY_YTICKS)
    inset.tick_params(axis="both", labelsize=5.5, length=2, pad=1.5)
    for spine in inset.spines.values():
        spine.set(**_LEARNING_TRAJECTORY_INSET_EDGE)
    indicator = ax.indicate_inset_zoom(inset, alpha=1.0, **_LEARNING_TRAJECTORY_INSET_EDGE)
    # Connect the box to the inset's near (left) corners: matplotlib's own
    # choice runs to the far ones, across the whole panel. The connectors come
    # in the order lower left, upper left, lower right, upper right (a tuple
    # after the box before matplotlib 3.10, an attribute from then on).
    connectors = getattr(indicator, "connectors", None) or indicator[1]
    for index, connector in enumerate(connectors):
        connector.set_visible(index < 2)

    # Above the axes: the inset takes the corner the log figure's legend uses.
    _legend(ax, loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.0, ncol=2,
            columnspacing=1.0, handlelength=1.5, fontsize=6, frameon=False)
    fig.tight_layout()
    _save_fig(fig, _pretraining_out("learning_trajectory_linear.png"),
              extra=f" (iterations 0-{xmax}, inset 0-{split})")

# ─── Figure: Rule vectors ────────────────────────────────────────────────────

def plot_rule_vectors():
    """
    Figure: Pairwise cosine similarity between rule-input vectors.

    Shows how the novel task's learned rule vector relates to every available
    pretrained rule vector, including the DelayAnti and DelayPro single-task
    controls.
    """
    _ensure_out_dir()
    if not PRETRAINING_ANALYSIS_DIR.exists():
        print("  Skipped: pretraining_analysis/ not found.")
        return

    # Try combined pkl first
    rv_pkls = _pretraining_combined_pkls("rule_vectors")
    if rv_pkls:
        with open(rv_pkls[0], "rb") as f:
            rv_data = pickle.load(f)
        by_ruleset = rv_data["by_ruleset"]
    else:
        # Fallback: load from individual seed pickles
        pkls = _pretraining_result_pkls()
        if not pkls:
            print("  Skipped: no pretraining result pickles found.")
            return

        stage1_tasks_map = {
            "fdgo_delaygo": ["fdgo", "delaygo"],
            "fdanti_delaygo": ["fdanti", "delaygo"],
            "fdanti": ["fdanti"],
        }
        final_task = "delayanti"

        by_ruleset = {}
        for p in pkls:
            rs = _pretraining_ruleset_from_result_name(p.name)
            if rs is not None:
                with open(p, "rb") as f:
                    data = pickle.load(f)
                if "rule_vectors" in data:
                    rv = data["rule_vectors"]
                    stage1_tasks = list(rv.get(
                        "pretrained_tasks", stage1_tasks_map.get(rs, [rs])))
                    entry = by_ruleset.setdefault(rs, {
                        "cos_novel_by_task": {task: [] for task in stage1_tasks},
                        "cos_pretrained_pairs": {},
                        "in_span_fraction": [],
                        "stage1_tasks": stage1_tasks,
                        "final_task": rv.get("novel_task", final_task),
                    })
                    if entry["stage1_tasks"] != stage1_tasks:
                        raise ValueError(
                            f"{p}: inconsistent Stage-1 task list for {rs}")
                    named_novel = rv.get("cos_novel_by_task", {})
                    for task_index, task in enumerate(stage1_tasks):
                        value = named_novel.get(task, rv.get(f"cos_novel_pre{task_index}"))
                        if value is None:
                            raise KeyError(f"{p}: missing novel cosine for {task}")
                        entry["cos_novel_by_task"][task].append(value)
                    named_pairs = rv.get("cos_pretrained_pairs", {})
                    for pair, value in named_pairs.items():
                        entry["cos_pretrained_pairs"].setdefault(pair, []).append(value)
                    if (not named_pairs and len(stage1_tasks) == 2
                            and "cos_pre0_pre1" in rv):
                        pair = f"{stage1_tasks[0]}__{stage1_tasks[1]}"
                        entry["cos_pretrained_pairs"].setdefault(pair, []).append(
                            rv["cos_pre0_pre1"])
                    entry["in_span_fraction"].append(rv["in_span_fraction"])

    by_ruleset = _select_pretraining_rulesets(by_ruleset)
    if not by_ruleset:
        print("  Skipped: no rule vector data found.")
        return

    ruleset_colors = {
        ruleset: color
        for ruleset, (_, color) in _PRETRAINING_RULESET_STYLES.items()
    }
    ruleset_labels = {
        ruleset: label
        for ruleset, (label, _) in _PRETRAINING_RULESET_STYLES.items()
    }

    task_display_names = {
        "delayanti": "MemoryAnti",
        "fdanti": "DelayAnti",
        "fdgo": "DelayPro",
        "delaygo": "MemoryPro",
    }

    rs_list = sorted(by_ruleset.keys())

    # Drop the within-pretraining baseline (pre0 ↔ pre1) so each motif keeps
    # the two novel-vs-pretrained comparisons:
    #   relevant   (fdanti_delaygo): MemoryAnti↔DelayAnti + MemoryAnti↔MemoryPro
    #   irrelevant (fdgo_delaygo):   MemoryAnti↔DelayPro  + MemoryAnti↔MemoryPro
    # Dropped: DelayAnti↔MemoryPro (fdanti↔delaygo), DelayPro↔MemoryPro (fdgo↔delaygo).
    excluded_pairs = {
        frozenset(("fdanti", "delaygo")),
        frozenset(("fdgo", "delaygo")),
    }

    # All bars are evenly spaced; only the motifs layout opens a gap between
    # its two column groups so the divider drawn below reads as a break.
    bar_step = 1.0
    bar_width = 0.8
    group_gap = _RULE_VECTORS_PAIR_GAP if PRETRAINING_GROUPS == "motifs" else 0.0

    # Build the per-ruleset bar list first, then interleave columns across
    # rulesets instead of grouping all of one ruleset's bars together.
    per_rs_bars = {}  # rs -> list of (label, mean, std)
    for rs in rs_list:
        s1_tasks = by_ruleset[rs].get("stage1_tasks", [rs])
        final_task = by_ruleset[rs].get("final_task", "novel")

        ft = task_display_names.get(final_task, final_task)
        if not s1_tasks:
            raise ValueError(f"{rs}: rule-vector data has no Stage-1 tasks")

        # (values, label, underlying raw task pair) for every comparison that
        # exists. The named schema supports the one-parent DelayAnti condition;
        # legacy flat keys remain a fallback for older two-parent pickles.
        bar_specs = []
        named_novel = by_ruleset[rs].get("cos_novel_by_task", {})
        for task_index, task in enumerate(s1_tasks):
            values = named_novel.get(
                task, by_ruleset[rs].get(f"cos_novel_pre{task_index}"))
            if values is None:
                raise KeyError(f"{rs}: missing novel cosine for {task}")
            task_label = task_display_names.get(task, task)
            bar_specs.append((values, f"{ft}\n↔ {task_label}",
                              (final_task, task)))

        named_pairs = by_ruleset[rs].get("cos_pretrained_pairs", {})
        for left_index, left_task in enumerate(s1_tasks):
            for right_index in range(left_index + 1, len(s1_tasks)):
                right_task = s1_tasks[right_index]
                pair_key = f"{left_task}__{right_task}"
                values = named_pairs.get(pair_key)
                if values is None and left_index == 0 and right_index == 1:
                    values = by_ruleset[rs].get("cos_pre0_pre1")
                if values is None:
                    raise KeyError(f"{rs}: missing pretrained cosine for {pair_key}")
                left_label = task_display_names.get(left_task, left_task)
                right_label = task_display_names.get(right_task, right_task)
                bar_specs.append((values, f"{left_label}\n↔ {right_label}",
                                  (left_task, right_task)))
        # Drop the excluded task pairs; keep remaining bars packed (no gaps).
        bar_specs = [
            (values, label, pair) for values, label, pair in bar_specs
            if frozenset(pair) not in excluded_pairs
        ]
        per_rs_bars[rs] = [
            (label, float(np.mean(values)), float(np.std(values)))
            for values, label, _ in bar_specs
        ]

    # Match learning_trajectory: the motifs layout (two pairs and their gap)
    # takes exactly its size; the six-bar layout keeps the same height and
    # the same width per bar step, so its labels stay as legible.
    n_bars_total = sum(len(bars) for bars in per_rs_bars.values())
    figure_width, figure_height = _PRETRAINING_TRAJECTORY_FIGSIZE
    figure_width *= (n_bars_total + group_gap) / _RULE_VECTORS_MOTIFS_EXTENT
    fig, ax = plt.subplots(1, 1, figsize=(figure_width, figure_height))

    # Interleave: for each column index, emit one bar per ruleset; a group_gap
    # separates successive columns.
    all_x, all_labels = [], []
    labeled = set()  # ensure each ruleset appears once in the legend
    n_cols = max((len(bars) for bars in per_rs_bars.values()), default=0)
    x = 0.0
    for col in range(n_cols):
        for rs in rs_list:
            bars = per_rs_bars[rs]
            if col >= len(bars):
                continue
            lbl, mean, std = bars[col]
            color = ruleset_colors.get(rs, "#718096")
            legend_label = None if rs in labeled else ruleset_labels.get(rs, rs)
            labeled.add(rs)

            ax.bar(x, mean, bar_width, yerr=std, capsize=2,
                   color=color, alpha=0.8, edgecolor="k", linewidth=0.5,
                   label=legend_label)

            all_x.append(x)
            all_labels.append(lbl)
            x += bar_step
        x += group_gap  # gap between successive interleaved column groups

    ax.margins(x=_RULE_VECTORS_X_MARGIN)
    ax.set_xticks(all_x)
    ax.set_xticklabels(all_labels, rotation=0, ha="center",
                       fontsize=_RULE_VECTORS_TICK_FONTSIZE)
    ax.tick_params(axis="y", labelsize=7)
    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    if PRETRAINING_GROUPS == "motifs" and len(all_x) == 4:
        ax.axvline((all_x[1] + all_x[2]) / 2, **_RULE_VECTORS_DIVIDER_STYLE)
    ax.set_ylabel("Cosine similarity")
    # Upper right is free in both layouts: the bars there are negative.
    _legend(ax, fontsize=6, frameon=True, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    out_path = _pretraining_out("rule_vectors.png")
    _save_fig(fig, out_path)


# ─── Figure: Aggregate CVE ───────────────────────────────────────────────────

def _load_aggregate_cve_by_ruleset(analysis_types, periods):
    """
    Load aggregate CVE curves keyed by ruleset.

    Prefers the combined `*_aggregate.pkl` files written by
    pretraining_analysis.py; falls back to reconstructing the aggregate from
    the per-seed `*_result.pkl` files. Returns a dict {ruleset: agg_dict}
    where agg_dict holds `{dtype}_{period}_self` / `_cross` lists of per-seed
    curves. Returns {} if no data is available.
    """
    if not PRETRAINING_ANALYSIS_DIR.exists():
        return {}

    # Try combined aggregate pkls first
    agg_pkls = _pretraining_combined_pkls("aggregate")

    by_ruleset = {}
    if agg_pkls:
        for p in agg_pkls:
            with open(p, "rb") as f:
                data = pickle.load(f)
            rs = data["ruleset"]
            by_ruleset[rs] = data
        return _select_pretraining_rulesets(by_ruleset)

    # Fallback: reconstruct from individual seed pickles
    pkls = _pretraining_result_pkls()
    if not pkls:
        return {}

    raw_by_rs = {}
    for p in pkls:
        rs = _pretraining_ruleset_from_result_name(p.name)
        if rs is not None:
            with open(p, "rb") as f:
                raw_by_rs.setdefault(rs, []).append(pickle.load(f))

    for rs, seed_results in raw_by_rs.items():
        agg = {"ruleset": rs}
        for dtype in analysis_types:
            for period in periods:
                all_self, all_cross = [], []
                for sr in seed_results:
                    if dtype not in sr:
                        continue
                    if period not in sr[dtype]:
                        continue
                    res = sr[dtype][period]
                    all_self.append(res["cev_Y_self"])
                    all_cross.append(res["cev_Y"])
                if all_self:
                    min_len = min(min(len(c) for c in all_self),
                                  min(len(c) for c in all_cross))
                    agg[f"{dtype}_{period}_self"] = [c[:min_len] for c in all_self]
                    agg[f"{dtype}_{period}_cross"] = [c[:min_len] for c in all_cross]
        by_ruleset[rs] = agg

    return by_ruleset


def _plot_aggregate_cve_panel(ax, by_ruleset, dtype, period, ruleset_colors,
                              ruleset_labels, x_lim, x_ticks, show_legend):
    """
    Draw one CVE panel: novel-in-own-PCs (self, black) plus novel-in-
    pretraining-PCs (cross, colored per ruleset), with per-seed thin lines
    and seed-mean thick lines. Shared by the stimulus and response figures.
    """
    key_self = f"{dtype}_{period}_self"
    key_cross = f"{dtype}_{period}_cross"
    seed_width = 0.9
    mean_width = 2.2
    self_alpha = 0.18
    cross_alpha = 0.18
    cross_style = "-"

    ruleset_order = (
        "fdanti", "fdgo", "fdanti_delaygo", "fdgo_delaygo")
    self_ruleset_order = (
        "fdanti_delaygo", "fdgo_delaygo", "fdanti", "fdgo")

    # Plot self (black) — use one available ruleset as the shared reference.
    self_plotted = False
    for rs in self_ruleset_order:
        if rs not in by_ruleset:
            continue
        agg = by_ruleset[rs]
        if key_self not in agg:
            continue
        if not self_plotted:
            all_self = np.array(agg[key_self])
            min_len = all_self.shape[1]
            xs = np.arange(1, min_len + 1)
            for i in range(all_self.shape[0]):
                ax.plot(xs, all_self[i], color="black", linewidth=seed_width, alpha=self_alpha)
            mean_self = np.mean(all_self, axis=0)
            ax.plot(xs, mean_self, color="black", linewidth=mean_width,
                    label="Self" if show_legend else None)
            self_plotted = True

    # Plot cross (colored by ruleset)
    for rs in ruleset_order:
        if rs not in by_ruleset:
            continue
        agg = by_ruleset[rs]
        if key_cross not in agg:
            continue

        color = ruleset_colors.get(rs, "#718096")
        label = ruleset_labels.get(rs, rs)

        all_cross = np.array(agg[key_cross])
        min_len = all_cross.shape[1]
        xs = np.arange(1, min_len + 1)

        for i in range(all_cross.shape[0]):
            ax.plot(xs, all_cross[i], color=color, linewidth=seed_width,
                    alpha=cross_alpha, linestyle=cross_style)

        mean_cross = np.mean(all_cross, axis=0)
        ax.plot(xs, mean_cross, color=color, linewidth=mean_width, linestyle=cross_style,
                label=label if show_legend else None)

    if dtype == "modulation_weighted":
        ax.set_xscale("log")
        ax.set_xlim(1, x_lim)
        ax.set_xticks([1, 10, 100, 1000])
        ax.set_xticklabels(["1", "10", "100", "1000"])
    else:
        ax.set_xlim(1, x_lim)
        ax.set_xticks(x_ticks)
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="both", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    if show_legend:
        _legend(ax, fontsize=7, frameon=True)


def _plot_aggregate_cve_period(period):
    """
    Draw a one-row aggregate-CVE figure for a single task period.

    Supported periods are "stimulus" and "response". Single row, two columns:
    hidden (left) and effective modulation (right), overlaying the relevant
    and irrelevant motifs plus the DelayAnti and DelayPro single-task
    controls.
    """
    if period not in {"stimulus", "response"}:
        raise ValueError(f"Unsupported aggregate CVE period: {period}")

    _ensure_out_dir()

    analysis_types = ["hidden", "modulation", "modulation_weighted"]
    periods = ["stimulus", "response"]

    by_ruleset = _load_aggregate_cve_by_ruleset(analysis_types, periods)
    if not by_ruleset:
        print("  Skipped: no aggregate data found.")
        return

    ruleset_colors = {
        ruleset: color
        for ruleset, (_, color) in _PRETRAINING_RULESET_STYLES.items()
    }
    ruleset_labels = {
        ruleset: label
        for ruleset, (label, _) in _PRETRAINING_RULESET_STYLES.items()
    }

    x_lim_map = {"hidden": 20, "modulation_weighted": 1000}
    x_tick_map = {"hidden": np.array([1, 5, 10, 15, 20]),
                  "modulation_weighted": np.arange(0, 1001, 200)}
    dtype_titles = {"hidden": "Hidden", "modulation_weighted": "Effective Modulation"}
    period_title = f"{period.capitalize()} Period"

    col_dtypes = ["hidden", "modulation_weighted"]

    fig, axes = plt.subplots(1, 2, figsize=(6, 2.6 * 2 / 3))

    for col, dtype in enumerate(col_dtypes):
        ax = axes[col]
        _plot_aggregate_cve_panel(
            ax, by_ruleset, dtype, period, ruleset_colors, ruleset_labels,
            x_lim=x_lim_map[dtype], x_ticks=x_tick_map[dtype],
            show_legend=(col == 0))
        ax.set_title(f"{dtype_titles[dtype]} — {period_title}",
                     fontsize=8, pad=4)
        if col > 0:
            ax.set_yticklabels([])

    fig.text(0.5, 0.005, "# PCs", ha="center", fontsize=9)
    fig.text(0.005, 0.5, "MemoryAnti\nVariance Explained", va="center",
             ha="center", rotation="vertical", fontsize=9)
    fig.tight_layout(rect=[0.03, 0.04, 1, 1])
    out_path = _pretraining_out(f"aggregate_cve_{period}.png")
    _save_fig(fig, out_path)


def plot_aggregate_cve_stimulus():
    """
    Figure: stimulus-period-only CVE. Single row, two columns — hidden (left)
    and effective modulation (right) — overlaying both motifs and both
    single-task controls.
    """
    _plot_aggregate_cve_period("stimulus")


def plot_pretraining_principal_angles():
    """Plot saved rank-filtered principal-angle spectra in degrees.

    Rows are periods, columns are representations. Means use the common
    available spectrum length; indices order angles, not individual PCs.
    Regenerate legacy analysis results after the numerical-rank correction.
    """
    groups = _select_pretraining_rulesets(_PRETRAINING_RULESET_STYLES)
    representations = [("hidden", "Hidden"), ("modulation_weighted", "Effective Modulation")]
    periods = ["stimulus", "response"]
    spectra = {(period, dtype, ruleset): [] for period in periods
               for dtype, _ in representations for ruleset in groups}
    for path in _pretraining_result_pkls():
        ruleset = _pretraining_ruleset_from_result_name(path.name)
        if ruleset not in groups:
            continue
        with path.open("rb") as handle:
            result = pickle.load(handle)
        for period in periods:
            for dtype, _ in representations:
                angles = np.asarray(result.get(dtype, {}).get(f"angles_{period}", []), dtype=float)
                if angles.ndim != 1 or angles.size == 0 or not np.isfinite(angles).all():
                    print(f"  Note: {path.name}: missing/invalid {dtype} {period} angles; omitted.")
                    continue
                spectra[period, dtype, ruleset].append(np.degrees(angles))
    if not any(spectra.values()):
        print("  Skipped: no principal angles for the configured pretraining experiment.")
        return

    _ensure_out_dir()
    fig, axes = plt.subplots(2, 2, figsize=(6, 4), sharey=True)
    counts = []
    for row, period in enumerate(periods):
        for column, (dtype, title) in enumerate(representations):
            axis = axes[row, column]
            max_length = 1
            for ruleset, (label, color) in groups.items():
                curves = spectra[period, dtype, ruleset]
                if not curves:
                    continue
                common_length = min(map(len, curves))
                max_length = max(max_length, max(map(len, curves)))
                for curve in curves:
                    axis.plot(np.arange(1, len(curve) + 1), curve, "-",
                              color=color, linewidth=0.9, alpha=0.18)
                mean = np.mean([curve[:common_length] for curve in curves], axis=0)
                axis.plot(np.arange(1, common_length + 1), mean, "-",
                          color=color, linewidth=2.2, label=label)
                counts.append(f"{period}/{dtype}/{ruleset}: n={len(curves)}, common k={common_length}")
            axis.set_xlim(0.5, max_length + 0.5)
            axis.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5, integer=True))
            axis.set_ylim(-2, 92)
            axis.set_yticks([0, 30, 60, 90])
            axis.set_title(f"{title} ({period.capitalize()})", fontsize=8)
            axis.tick_params(labelsize=7)
            axis.spines[["top", "right"]].set_visible(False)
            if column == 0:
                axis.set_ylabel("Principal angle (deg)", fontsize=8)
            if row == 1:
                axis.set_xlabel("Angle index (ascending)", fontsize=8)
            if axis.get_legend_handles_labels()[0]:
                _legend(axis, fontsize=6, frameon=False)
    fig.tight_layout()
    _save_fig(fig, _pretraining_out("principal_angles.png"), extra=f" ({'; '.join(counts)})")


def plot_aggregate_cve_response():
    """
    Figure: response-period-only CVE. Single row, two columns — hidden (left)
    and effective modulation (right) — overlaying both motifs and both
    single-task controls, with the same conventions as
    plot_aggregate_cve_stimulus.
    """
    _plot_aggregate_cve_period("response")


# ─── One-task figures ─────────────────────────────────────────────────────────
# (Run identifiers ONETASK_ANAME / ONETASK_INPUT_ANAME / ONETASK_OUTPUT_ANAME and
# ONETASK_DIR are defined in the Paths & run identifiers block at the top.)


def plot_onetask_example_trial():
    """
    Figures: one representative single-task trial, saved as TWO files:
      onetask_example_trial_input.png  — 4 vertically-stacked input subplots:
        Fixation, Modality 1 (sin+cos), Modality 2 (sin+cos), Task cue.
        Read from ONETASK_INPUT_ANAME.
      onetask_example_trial_output.png — network vs target output.
        Read from ONETASK_OUTPUT_ANAME (may be a different seed than the input).
    Reloaded from the pickles saved by one_task_analysis.py. Y-ticks are just
    [-1, 1] on every panel.

    Input channel layout (low_dim, no fixate_off): 0=Fixation, 1-2=Modality 1
    (sin,cos), 3-4=Modality 2 (sin,cos), 5=Task cue.
    """
    _ensure_out_dir()

    def _load_example(aname):
        """Load an example-trial pickle for the given run, or None if missing."""
        p = ONETASK_DIR / aname / f"example_trial_{aname}.pkl"
        if not p.exists():
            print(f"  Skipped: {p} not found. Run one_task_analysis.py first.")
            return None
        with open(p, "rb") as f:
            return pickle.load(f)

    def _period_spans(d):
        """Build the (start, end, color) period bar spans from a trial dict."""
        stimulus_start = d.get("stimulus_start")
        stimulus_end = d.get("stimulus_end")
        response_start = d.get("response_start")
        if stimulus_start is None or stimulus_end is None or response_start is None:
            return []
        fix_c, stim_c, mem_c, resp_c = _ONETASK_PERIOD_COLORS
        return [
            (0, stimulus_start, fix_c),
            (stimulus_start, stimulus_end, stim_c),
            (stimulus_end, response_start, mem_c),
            (response_start, None, resp_c),
        ]

    def _add_period_lines(ax, spans):
        """Draw a thin dashed vertical line at each period boundary (the start
        of every period after the first), so the epoch changes are marked on
        the trace panel itself as well as in the top color strip."""
        for span in spans:
            start = span[0]
            if start and start > 0:
                ax.axvline(start, color="0.5", lw=0.8, linestyle="--", zorder=1.5)

    def _style(ax, ylabel, last_row, T, dt=1):
        ax.set_xlim(0, T - 1)
        ax.set_ylim(-1.2, 1.2)
        ax.set_yticks([-1, 1])          # only -1 and 1, as requested
        ax.set_ylabel(ylabel, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        # Thin dashed zero baseline behind the traces.
        ax.axhline(0, color="0.6", lw=0.6, linestyle="--", zorder=1)
        # Traces are plotted against step index; relabel x ticks in ms (index *
        # dt), so the axis reads real time (see SCHEME.md). Halve the tick
        # frequency by doubling the auto-chosen spacing (fewer, less crowded
        # ticks), then format each tick's index as ms.
        auto_ticks = mticker.AutoLocator().tick_values(0, T - 1)
        if len(auto_ticks) >= 2:
            ax.xaxis.set_major_locator(
                mticker.MultipleLocator((auto_ticks[1] - auto_ticks[0]) * 2))
        ax.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _pos: f"{x * dt:.0f}"))
        # x tick labels only on the bottom subplot. NB: with sharex=True, calling
        # set_xticklabels([]) on a non-last axis blanks the shared tick text for
        # the bottom row too, so toggle visibility via tick_params instead.
        ax.tick_params(axis="x", labelbottom=last_row)
        if last_row:
            ax.set_xlabel("Time (ms)", fontsize=10)

    # ── Input figure: 4 stacked subplots ────────────────────────────────────
    d = _load_example(ONETASK_INPUT_ANAME)
    if d is None:
        return
    inp = np.asarray(d["input"])              # (T, n_input)
    T = inp.shape[0]
    # Simulation step in ms (see SCHEME.md); older pickles predate it, fall back
    # to the project default so the time axis stays in ms.
    dt_in = d.get("dt", 40)
    period_spans = _period_spans(d)

    # (channel indices, per-channel colors+labels, panel ylabel). Colors: sin/cos
    # of a modality share a hue (dark/light); the Fixation color is reused in
    # the output figure for its fixation channel.
    n_in = inp.shape[1]
    input_groups = [
        ([0], [_IO_FIXATION], ["Fixation"], "Fixation"),
        ([1, 2], [_IO_MOD1[0], _IO_MOD1[1]], ["Mod1 sin", "Mod1 cos"], "Stimulus\nModality 1"),
        ([3, 4], [_IO_MOD2[0], _IO_MOD2[1]], ["Mod2 sin", "Mod2 cos"], "Stimulus\nModality 2"),
        ([5], [_IO_TASK], ["Task cue"], "Rule"),
    ]
    # keep only groups whose channels exist in this input
    input_groups = [(chs, cols, labs, ylab) for chs, cols, labs, ylab in input_groups
                    if all(ch < n_in for ch in chs)]

    figin, axin = plt.subplots(len(input_groups), 1, figsize=(3.4, 1.0 * len(input_groups)),
                               sharex=True, squeeze=False)
    for row, (chs, cols, labs, ylab) in enumerate(input_groups):
        ax = axin[row, 0]
        for ch, col, lab in zip(chs, cols, labs):
            ax.plot(inp[:, ch], color=col, label=lab, zorder=2)
        # On the Rule panel, add a flat placeholder line at y=0 for a second
        # (inactive) task cue, in a lighter orange than the active cue.
        n_leg = len(chs)
        if ylab == "Rule":
            ax.plot(np.zeros(T), color=_IO_TASK2, label="Task cue 2", zorder=2)
            n_leg += 1
        _add_period_lines(ax, period_spans)
        _style(ax, ylab, last_row=(row == len(input_groups) - 1), T=T, dt=dt_in)
        _legend(ax, fontsize=6, frameon=True, loc="upper right", ncol=n_leg)
    # Period colorbar above the top subplot (colors only, no shading behind traces).
    if period_spans:
        _add_period_strip(axin[0, 0], period_spans, xmax=T - 1)
    figin.tight_layout()
    out_in = OUT_DIR / "onetask_example_trial_input.png"
    _save_fig(figin, out_in)

    # ── Output figure: one stacked subplot per output channel ────────────────
    # Loaded from ONETASK_OUTPUT_ANAME (independent of the input run), with its
    # own trial timing for the period bar.
    d_out = _load_example(ONETASK_OUTPUT_ANAME)
    if d_out is None:
        return
    net_out = np.asarray(d_out["net_output"]).copy()   # (T, n_output)
    target = np.asarray(d_out["target_output"])        # (T, n_output)
    out_labels = d_out["output_labels"]
    T_out = net_out.shape[0]
    dt_out = d_out.get("dt", 40)          # sim step in ms (see SCHEME.md)
    period_spans_out = _period_spans(d_out)

    # Illustrative transient error: for the first couple of timesteps of the
    # RESPONSE period, add an offset to the plotted Output Cos channel (channel 2)
    # that DECREASES to zero over those steps — so the cos readout starts slightly
    # off target at response onset and converges. Display-only; does not touch the
    # saved data or the target trace.
    ONETASK_OUT_ERR_STEPS = 2            # number of response steps to perturb
    ONETASK_OUT_ERR_MAG = 0.5            # initial additive error on Output Cos
    r0 = d_out.get("response_start")
    if r0 is not None and net_out.shape[-1] >= 3 and ONETASK_OUT_ERR_STEPS > 0:
        r0 = int(r0)
        cos_i = 2
        # Decaying weights 1 → 0 over the perturbed steps (linear ramp-down).
        weights = np.linspace(1.0, 0.0, ONETASK_OUT_ERR_STEPS, endpoint=False)
        for k in range(ONETASK_OUT_ERR_STEPS):
            t = r0 + k
            if t >= T_out:
                break
            net_out[t, cos_i] = net_out[t, cos_i] + ONETASK_OUT_ERR_MAG * weights[k]

    # Output channels are [Fixation, Output Sin, Output Cos]. Fixation shares the
    # input figure's fixation color; the response Sin/Cos get their OWN purple hue
    # (_IO_RESPONSE), distinct from the stimulus modalities so the readout isn't
    # confused with an input modality. Extra channels (if any) fall back to the
    # stimulus greens.
    out_colors = [_IO_FIXATION, _IO_RESPONSE[0], _IO_RESPONSE[1],
                  _IO_MOD1[0], _IO_MOD1[1]]
    # Panel y-labels by output-channel meaning. The response sinθ and cosθ
    # channels are drawn TOGETHER on one panel (labeled "Response"); Fixation
    # keeps its own panel. Mathtext $\sin\theta$ keeps sin/cos tight against θ.
    out_ylabels = ["Fixation", "Response\n" + r"$\sin\theta$",
                   "Response\n" + r"$\cos\theta$"]
    # Legend labels: the full "Response sinθ" wording when a channel stands
    # alone, and short sin/cos inside the shared Response panel (where the panel
    # y-label already says "Response").
    out_leglabels = ["Fixation", "Response " + r"$\sin\theta$",
                     "Response " + r"$\cos\theta$"]
    out_shortlabels = ["Fixation", r"$\sin\theta$", r"$\cos\theta$"]

    # Group output channels into panels: Fixation (channel 0) on its own, and
    # the response sin/cos channels (1, 2) together on a single panel so the
    # readout's two components share a figure. Extra channels fall back to their
    # own panel each.
    n_out = net_out.shape[-1]
    if n_out >= 3:
        panels = [[0], [1, 2]] + [[c] for c in range(3, n_out)]
    else:
        panels = [[c] for c in range(n_out)]

    figout, axout = plt.subplots(len(panels), 1,
                                 figsize=(3.4, 1.5 * len(panels)),
                                 sharex=True, squeeze=False)
    for row, chans in enumerate(panels):
        ax = axout[row, 0]
        combined = len(chans) > 1
        for j, ch in enumerate(chans):
            col = out_colors[ch % len(out_colors)]
            # Faded target "shadow" behind the network trace; not in the legend.
            ax.plot(target[:, ch], color=_lighten(col), linewidth=4,
                    alpha=0.7, zorder=2, label="_nolegend_")
            leglabels = out_shortlabels if combined else out_leglabels
            lab = (leglabels[ch] if ch < len(leglabels)
                   else (out_labels[ch] if ch < len(out_labels) else f"out {ch}"))
            ax.plot(net_out[:, ch], color=col, zorder=3, label=lab)
        _add_period_lines(ax, period_spans_out)
        # Panel y-label: per-channel meaning when alone, "Response" when the
        # sin/cos components are combined on one panel.
        if combined:
            ylab = "Response"
        else:
            ch0 = chans[0]
            ylab = (out_ylabels[ch0] if ch0 < len(out_ylabels)
                    else (out_labels[ch0] if ch0 < len(out_labels) else f"out {ch0}"))
        _style(ax, ylab, last_row=(row == len(panels) - 1), T=T_out, dt=dt_out)
        _legend(ax, fontsize=6, frameon=True, loc="upper right", ncol=2)
    # Period colorbar above the top subplot (colors only, no shading behind traces).
    if period_spans_out:
        _add_period_strip(axout[0, 0], period_spans_out, xmax=T_out - 1)
    figout.tight_layout()
    out_out = OUT_DIR / "onetask_example_trial_output.png"
    _save_fig(figout, out_out)


def _draw_modulation_magnitude(series, period_spans, dt, out_path):
    """Shared renderer for the one-/two-task modulation-magnitude figures.

    `series`       : list of (label, mean(T,), std(T,), color); each drawn as a
                     line with a ±std band.
    `period_spans` : list of (start, end_or_None, color) in STEP-INDEX units; used
                     for both the dashed period-boundary lines and the top color
                     strip. Boundaries are scaled to ms (× dt) to match the axis.
    `dt`           : simulation step in ms (see SCHEME.md); the time axis is ms.

    Styling matches the example-trial illustration: dashed period lines, a period
    color strip above the panel, and x ticks at the illustration's frequency (the
    auto spacing doubled). Saves to `out_path`.
    """
    T = len(series[0][1]) if series else 0
    t_ms = np.arange(T) * dt
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for lab, mean, std, col in series:
        ax.plot(t_ms, mean, "-", color=col, label=lab, zorder=2)
        ax.fill_between(t_ms, mean - std, mean + std,
                        color=col, alpha=0.2, lw=0, zorder=1)
    # Dashed vertical lines at each period boundary (in ms).
    for span in period_spans:
        start = span[0]
        if start and start > 0:
            ax.axvline(start * dt, color="0.5", lw=0.8, linestyle="--", zorder=1.5)
    ax.set_xlim(0, (T - 1) * dt)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Time (ms)", fontsize=10)
    ax.set_ylabel("Modulation magnitude", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    # X ticks at the same frequency as the input/output illustration: take the
    # auto-chosen ms spacing and double it (fewer, less crowded ticks); the axis
    # is already in ms so no per-tick rescale is needed (see SCHEME.md).
    auto_ticks = mticker.AutoLocator().tick_values(0, (T - 1) * dt)
    if len(auto_ticks) >= 2:
        ax.xaxis.set_major_locator(
            mticker.MultipleLocator((auto_ticks[1] - auto_ticks[0]) * 2))
    _legend(ax, fontsize=6, frameon=True, loc="upper right", ncol=2)
    # Period colorbar above the panel (colors only). The x-axis is in ms, so scale
    # the step-index span boundaries by dt to match (None runs to the axis end).
    if period_spans:
        spans_ms = [(s * dt, (None if e is None else e * dt), c)
                    for s, e, c in period_spans]
        _add_period_strip(ax, spans_ms, xmax=(T - 1) * dt)
    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_onetask_modulation_magnitude():
    """
    Figure: modulation-computation magnitude across trial time, one curve per
    input MEANING. For each input channel c, the plastic matrix M's modulation of
    that channel is the hidden-unit vector M · W_input[:, c]; its L2 magnitude over
    hidden units (mean ± std across trials) shows how strongly each input drives
    the plastic weights over the trial. The two stimulus modalities' sin/cos
    channels are combined into a SINGLE "Stimulus" trajectory (per-trial mean over
    that block), so the figure shows three curves — Fixation, Stimulus, Task cue —
    colored to match the example-trial input figure. Each curve carries a ±std
    band. Reloaded from modulation_magnitude_{aname}.pkl written by
    one_task_analysis.py.
    """
    _ensure_out_dir()
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"modulation_magnitude_{ONETASK_ANAME}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d is None:
        return

    channels = list(d["channels"])                 # raw input indices, in order
    labels = list(d["labels"])
    mag_mean = np.asarray(d["mag_mean"])            # (T, n_raw)
    dt = int(d.get("dt", 40))                       # sim step in ms (see SCHEME.md)
    T = mag_mean.shape[0]
    # Across-trial std band. Older pickles stored SEM (std/√n) under mag_sem; fall
    # back to it (approximate) so a stale pickle still renders.
    if "mag_std" in d:
        mag_std = np.asarray(d["mag_std"])          # (T, n_raw)
    else:
        mag_std = np.asarray(d.get("mag_sem", np.zeros_like(mag_mean)))

    fix_ch = 0
    task_ch = max(channels)
    # Combined stimulus trajectory: prefer the per-trial mean series (and its std)
    # saved by one_task_analysis.py. Older pickles predate it — fall back to the
    # (approximate) mean of the per-channel MEANS over the stimulus channels
    # (every component that is neither Fixation nor the Task cue), std unavailable.
    stim_cols = [i for i, (ch, lab) in enumerate(zip(channels, labels))
                 if lab not in ("Fixation", "Task cue")]
    if "stim_mag_mean" in d:
        stim_mean = np.asarray(d["stim_mag_mean"])
        stim_std = np.asarray(d.get("stim_mag_std", d.get("stim_mag_sem", np.zeros(T))))
    else:
        stim_mean = mag_mean[:, stim_cols].mean(axis=1) if stim_cols else np.zeros(T)
        stim_std = np.zeros(T)

    # Colors matched to the example-trial input figure: Fixation gray, the
    # combined Stimulus in the shared stimulus green, Task cue orange.
    series = [
        ("Fixation", mag_mean[:, fix_ch], mag_std[:, fix_ch], _IO_FIXATION),
        ("Stimulus", stim_mean, stim_std, _IO_MOD2[0]),
        ("Task cue", mag_mean[:, task_ch], mag_std[:, task_ch], _IO_TASK),
    ]

    # Period boundaries (stimulus / memory / response onsets), in step-index units.
    ss = d.get("stimulus_start")
    se = d.get("stimulus_end")
    rs = d.get("response_start")
    fix_c, stim_c, mem_c, resp_c = _ONETASK_PERIOD_COLORS
    period_spans = []
    if ss is not None and se is not None and rs is not None:
        period_spans = [(0, ss, fix_c), (ss, se, stim_c),
                        (se, rs, mem_c), (rs, None, resp_c)]

    _draw_modulation_magnitude(series, period_spans, dt,
                               OUT_DIR / "onetask_modulation_magnitude.png")


def plot_onetask_stimulus_colorwheel():
    """
    Illustration: the stimulus color convention used throughout the one-task
    figures. Each of the N ring stimulus directions (angle = 2*pi*k/N) is drawn
    as a dot on the unit circle in its stim_color(k, N) color — the same mapping
    used to color trajectories/rings by stimulus. A pure legend/illustration; uses no
    saved data. Also saves the DMC category companion
    (`_plot_dmc_category_colorwheel`).
    """
    _ensure_out_dir()
    n = ONETASK_N_STIM

    fig, ax = plt.subplots(1, 1, figsize=(2.6, 2.6))
    # Faint guide circle.
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), "-", color="0.8", lw=1.0, zorder=1)
    # Draw one dot per trained direction, but cap the number of drawn dots for
    # dense (`morestimulus`) runs so the wheel stays legible; colors still span
    # the full ring (0..n-1) so the ramp matches the trajectories.
    n_draw = n if n <= 24 else 24
    draw_k = np.linspace(0, n, n_draw, endpoint=False).astype(int)
    dot_size = 180 if n <= 24 else 60
    for k in draw_k:
        a = 2 * np.pi * k / n
        ax.scatter(np.cos(a), np.sin(a), color=stim_color(int(k), n), s=dot_size,
                   edgecolors="k", linewidths=0.5, zorder=3)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.tight_layout()
    out_path = OUT_DIR / "onetask_stimulus_colorwheel.png"
    _save_fig(fig, out_path)
    _plot_dmc_category_colorwheel()


def _plot_dmc_category_colorwheel():
    """
    Illustration: the DMC stimulus categories on the stimulus colorwheel
    (onetask_stimulus_colorwheel_dmc_category.png). The eight DMC locations
    (`_DMC_STIMULUS_LOCATIONS`) keep their direction colors; the guide circle
    is split into the two categories in the DMC figures' category colors
    (`_CUE_INTERP_CLUSTER_COLORS`): the upper half (location < pi) is
    category 1, which a DMCGo trial responds to as "category 1", the lower
    half category 2. The dashed line is the category boundary through 0 and
    pi. Uses no saved data.
    """
    _ensure_out_dir()
    fig, ax = plt.subplots(1, 1, figsize=(2.6, 2.9))
    ax.plot([-1.15, 1.15], [0.0, 0.0], "--", color="0.5", lw=0.8, zorder=0)
    for label, name, (start, stop), y, va in (
            (1, "Category 1", (0.0, np.pi), 1.2, "bottom"),
            (0, "Category 2", (np.pi, 2 * np.pi), -1.2, "top")):
        theta = np.linspace(start, stop, 100)
        ax.plot(np.cos(theta), np.sin(theta), "-", lw=4.0,
                color=_CUE_INTERP_CLUSTER_COLORS[label], solid_capstyle="butt",
                zorder=1)
        ax.text(0.0, y, name, ha="center", va=va, fontsize=8,
                color=_CUE_INTERP_CLUSTER_COLORS[label])
    for k, loc in enumerate(_DMC_STIMULUS_LOCATIONS):
        ax.scatter(np.cos(loc), np.sin(loc), color=stim_color(k, _SIBLING_N_STIM),
                   s=180, edgecolors="k", linewidths=0.5, zorder=3)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.tight_layout()
    _save_fig(fig, OUT_DIR / "onetask_stimulus_colorwheel_dmc_category.png")


def plot_onetask_show():
    """
    Figure: per-stimulus fixon / task / combine modulation-component traces of
    the first response output, sin θ (the single-task "cancellation" figure),
    reloaded from the pickle saved by one_task_analysis.py. Shows how the fixon
    and task contributions cancel until the response period.
    """
    _ensure_out_dir()
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"show_{ONETASK_ANAME}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d is None:
        return

    per_stim = d["per_stimulus"]
    stimulus_start = d.get("stimulus_start")
    stimulus_end = d.get("stimulus_end")
    response_start = d.get("response_start")
    stim_labels = sorted(per_stim.keys())
    # Show stimulus 5 and 2 (in that order), by label value.
    ONETASK_SHOW_STIM = [5, 2]
    sel_labels = [s for s in ONETASK_SHOW_STIM if s in per_stim]
    if len(sel_labels) < len(ONETASK_SHOW_STIM):
        missing = [s for s in ONETASK_SHOW_STIM if s not in per_stim]
        print(f"  Skipped: requested stimuli {ONETASK_SHOW_STIM} but "
              f"{missing} not saved (available: {stim_labels}).")
        return

    # Simulation step in ms (see SCHEME.md); the show pickle predates a saved dt,
    # so read it from the run's param json to relabel the x-axis in ms.
    dt = _read_onetask_dt()

    # Trial periods: Context | Stimulus | Memory | Response, bounded by the
    # saved break times, drawn as a top colorbar (colors only, no shading).
    period_spans = []
    if stimulus_start is not None and stimulus_end is not None and response_start is not None:
        fix_c, stim_c, mem_c, resp_c = _ONETASK_PERIOD_COLORS
        period_spans = [
            (0, stimulus_start, fix_c, "Context"),
            (stimulus_start, stimulus_end, stim_c, "Stimulus"),
            (stimulus_end, response_start, mem_c, "Memory"),
            (response_start, None, resp_c, "Response"),
        ]

    # Panels laid out HORIZONTALLY (one column per stimulus), styled like the
    # example-trial illustration: each panel gets the period color strip and
    # dashed period-boundary lines; the x-axis is relabeled in ms.
    fig, axes = plt.subplots(1, len(sel_labels),
                             figsize=(3.0 * len(sel_labels), 2.0),
                             sharey=True, squeeze=False)
    for i, lab in enumerate(sel_labels):
        ax = axes[0, i]
        tr = per_stim[lab]
        T = len(tr["combine"])
        # Colors + names matched to onetask_example_trial's input channels:
        # Fixation → _IO_FIXATION (dark gray), Rule → _IO_TASK (orange).
        # Combine uses _IO_COMBINE (deep blue), a hue used by no input channel.
        ax.plot(tr["fixon"], color=_IO_FIXATION, label="Fixation", zorder=2)
        ax.plot(tr["task"], color=_IO_TASK, label="Rule", zorder=2)
        ax.plot(tr["combine"], color=_IO_COMBINE, linewidth=2.5, label="Combine", zorder=3)
        ax.axhline(0, color="0.6", lw=0.8, zorder=1)
        # Dashed vertical lines at each period boundary (stimulus/memory/response
        # onsets), matching the example-trial illustration.
        for span in period_spans:
            start = span[0]
            if start and start > 0:
                ax.axvline(start, color="0.5", lw=0.8, linestyle="--", zorder=1.5)
        ax.set_xlim(0, T - 1)
        ax.set_ylim([-1.5, 1.5])
        ax.set_yticks([-1, 0, 1])       # only -1, 0, 1 ticklabels
        ax.set_xlabel("Time (ms)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        # X ticks at the same frequency as the input/output illustration: take
        # the auto-chosen spacing and double it (fewer, less crowded ticks), then
        # relabel each tick's step index in ms (index * dt); see SCHEME.md.
        auto_ticks = mticker.AutoLocator().tick_values(0, T - 1)
        if len(auto_ticks) >= 2:
            ax.xaxis.set_major_locator(
                mticker.MultipleLocator((auto_ticks[1] - auto_ticks[0]) * 2))
        ax.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _pos: f"{x * dt:.0f}"))
        # Period colorbar above every panel.
        if period_spans:
            _add_period_strip(ax, period_spans, xmax=T - 1)
        if i == 0:
            _legend(ax, frameon=True, fontsize=6, loc="best")
            ax.set_ylabel("Output sin θ", fontsize=9)

    fig.tight_layout()
    out_path = OUT_DIR / "onetask_show.png"
    _save_fig(fig, out_path)


def plot_onetask_modulation_snapshot():
    """
    Figure: full plasticity matrix M (hidden x input) at a single timepoint,
    laid out as a 2x2 grid — rows = stimulus (labels 1 and 5), columns =
    trial period (middle of the stimulus period / middle of the response
    period). Each cell is a hidden x input heatmap on a shared symmetric color
    scale. Reloaded from the pickle saved by one_task_analysis.py.
    """
    _ensure_out_dir()
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"modulation_snapshot_{ONETASK_ANAME}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d is None:
        return

    stims = d["stims"]
    snapshots = d["snapshots"]
    if len(stims) < 2:
        print(f"  Skipped: need 2 stimuli, only {stims} available.")
        return

    periods = [("stimulus", "Mid stimulus"), ("response", "Mid response")]

    # Shared symmetric color limit across all four cells. Clip to the 99th
    # percentile of |M| so a few extreme entries don't wash out the structure.
    all_vals = np.concatenate([
        np.abs(np.asarray(snapshots[s][pkey]).ravel())
        for s in stims for pkey, _ in periods
    ])
    vmax = float(np.percentile(all_vals, 99))

    fig, axes = plt.subplots(2, 2, figsize=(6, 6),
                             gridspec_kw={"wspace": 0.12, "hspace": 0.18})
    im = None
    for r, s in enumerate(stims):
        for c, (pkey, ptitle) in enumerate(periods):
            ax = axes[r, c]
            mat = np.asarray(snapshots[s][pkey], dtype=float)   # (hidden, input)
            im = ax.imshow(mat, cmap="coolwarm", vmin=-vmax, vmax=vmax,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.6)
                sp.set_edgecolor("0.4")
            if r == 0:
                ax.set_title(ptitle, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"Stimulus {s}\nHidden", fontsize=9)
            if r == len(stims) - 1:
                ax.set_xlabel("Input", fontsize=9)

    cbar = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.04)
    cbar.set_label("Modulation (M)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    out_path = OUT_DIR / "onetask_modulation_snapshot.png"
    _save_fig(fig, out_path)


# Which single stimulus to show in plot_onetask_modulation_snapshot_single
# (must be one of the labels saved in the snapshot pickle, e.g. 1 or 5).
ONETASK_SNAPSHOT_SINGLE_STIM = 1


def _onetask_hcbar(vmax, out_name):
    """Save a standalone short/wide horizontal bwr colorbar (ticks only, no
    label) spanning [-vmax, vmax], to OUT_DIR/out_name."""
    _save_standalone_colorbar(
        OUT_DIR / out_name, cmap="bwr", vmin=-vmax, vmax=vmax,
        ticks=[-vmax, 0, vmax],
        ticklabels=[f"{-vmax:.2g}", "0", f"{vmax:.2g}"])


def _plot_onetask_snapshot_single(mat, out_name, cbar_out_name):
    """Render a single-stimulus mid-response snapshot matrix as a square bwr
    heatmap (no colorbar), plus a SEPARATE small figure holding just a
    horizontal colorbar. `mat` is (hidden, input); color scale is symmetric,
    clipped to the 99th percentile of |mat|."""
    vmax = float(np.percentile(np.abs(mat).ravel(), 99))

    # Smaller panel so the axis labels/title read relatively larger.
    fig, ax = plt.subplots(1, 1, figsize=(2.2, 2.2))
    ax.imshow(mat, cmap="bwr", vmin=-vmax, vmax=vmax,
              aspect="equal", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
        sp.set_edgecolor("0.4")
    ax.set_xlabel("Input", fontsize=12)
    ax.set_ylabel("Hidden", fontsize=12)
    fig.tight_layout()
    out_path = OUT_DIR / out_name
    _save_fig(fig, out_path)

    _onetask_hcbar(vmax, cbar_out_name)


def _plot_onetask_hidden_single(hidden_vec, out_name, cbar_out_name):
    """Render the hidden-state vector at a single step as a thin vertical bwr
    strip (its own figure), plus a SEPARATE horizontal colorbar. Symmetric color
    scale clipped to the 99th percentile of |hidden|."""
    hv = np.asarray(hidden_vec, dtype=float).reshape(-1, 1)   # (hidden, 1)
    vmax = float(np.percentile(np.abs(hv).ravel(), 99)) or 1.0

    # Smaller panel so the axis label/title read relatively larger.
    fig, ax = plt.subplots(1, 1, figsize=(0.55, 2.2))
    ax.imshow(hv, cmap="bwr", vmin=-vmax, vmax=vmax,
              aspect="auto", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
        sp.set_edgecolor("0.4")
    ax.set_ylabel("Hidden", fontsize=12)
    fig.tight_layout()
    out_path = OUT_DIR / out_name
    _save_fig(fig, out_path)

    _onetask_hcbar(vmax, cbar_out_name)


def plot_onetask_modulation_snapshot_single():
    """
    Figures (each for a SINGLE stimulus, ONETASK_SNAPSHOT_SINGLE_STIM, at the
    middle of the response period), all as bwr heatmaps with a separate
    horizontal colorbar each:
      onetask_modulation_snapshot_single   — raw plasticity matrix M (hidden×input)
      onetask_emodulation_snapshot_single  — effective modulation W⊙M
      onetask_hidden_snapshot_single       — hidden-state vector (its own colorbar)
    Reuses the snapshot pickle saved by one_task_analysis.py.
    """
    _ensure_out_dir()
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"modulation_snapshot_{ONETASK_ANAME}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d is None:
        return

    stim = ONETASK_SNAPSHOT_SINGLE_STIM

    # Raw modulation M.
    if stim in d.get("snapshots", {}):
        _plot_onetask_snapshot_single(
            np.asarray(d["snapshots"][stim]["response"], dtype=float),
            out_name="onetask_modulation_snapshot_single.png",
            cbar_out_name="onetask_modulation_snapshot_single_cbar.png",
        )
    else:
        print(f"  Skipped raw M: stimulus {stim} not in snapshot pickle "
              f"(available: {d.get('stims')}).")

    # Effective modulation W⊙M (only if the analysis saved it).
    if stim in d.get("snapshots_eff", {}):
        _plot_onetask_snapshot_single(
            np.asarray(d["snapshots_eff"][stim]["response"], dtype=float),
            out_name="onetask_emodulation_snapshot_single.png",
            cbar_out_name="onetask_emodulation_snapshot_single_cbar.png",
        )
    else:
        print("  Skipped W⊙M: 'snapshots_eff' not in pickle "
              "(re-run one_task_analysis.py to add it).")

    # Hidden state at the same (mid-response) step — its own figure + colorbar.
    if stim in d.get("hidden_snapshots", {}):
        _plot_onetask_hidden_single(
            np.asarray(d["hidden_snapshots"][stim]["response"], dtype=float),
            out_name="onetask_hidden_snapshot_single.png",
            cbar_out_name="onetask_hidden_snapshot_single_cbar.png",
        )
    else:
        print("  Skipped hidden: 'hidden_snapshots' not in pickle "
              "(re-run one_task_analysis.py to add it).")


# Marker cycle for the full-trial PCA phases (matches one_task_analysis.py's
# markers_vals so the replotted figure uses the same per-phase markers).
_ONETASK_MARKERS = ['o', 'v', '*', '+', '>', '1', '2', '3', '4', 's',
                    'p', '*', 'h', 'H', '+', 'x', 'D', 'd', '|', '_']


def _plot_onetask_fulltrial_panel(d, ylabel):
    """Render a single-panel full-trial PCA figure (PC1-PC2 only) from a
    fulltrial pickle dict written by one_task_analysis.py. Mirrors the original
    two-task style: per-trial trajectory line + per-phase markers + large solid
    transition markers at each period boundary. The panel carries no legend
    (_save_onetask_fulltrial_legend saves it separately). Returns the figure."""
    proj = np.asarray(d["lowd"])              # (batch, T, n_pc)
    labels = np.asarray(d["labels"]).reshape(-1)
    phases = [(n, int(t0), int(t1), int(mk)) for (n, t0, t1, mk) in d["phases"]]
    a, bb = 0, 1  # PC1-PC2 plane only

    # Transition timepoints = each non-fixation phase's start (its marker index).
    stimulus_start = int(d["stimulus_start"])
    stimulus_end = int(d["stimulus_end"])
    response_start = int(d["response_start"])
    # Marker index for a boundary = marker of the phase that starts at it.
    start_to_mk = {t0: mk for (_n, t0, _t1, mk) in phases}
    transition_ts = [(t, start_to_mk.get(t, 0))
                     for t in (stimulus_start, stimulus_end, response_start)]

    n_stim = int(np.max(labels)) + 1 if len(labels) else ONETASK_N_STIM
    figd, ax = plt.subplots(1, 1, figsize=(5, 5))
    for i in range(proj.shape[0]):
        db = proj[i, :, :]
        color = stim_color(labels[i], n_stim)
        ax.plot(db[:, a], db[:, bb], c=color, alpha=0.25, zorder=2)
        for _name, t0, t1, mk in phases:
            sl = slice(t0, t1)
            ax.scatter(db[sl, a], db[sl, bb], color=color,
                       marker=_ONETASK_MARKERS[mk], alpha=0.5, zorder=3)
        for t, mk in transition_ts:
            tt = min(max(t - 1, 0), db.shape[0] - 1)
            ax.scatter([db[tt, a]], [db[tt, bb]], color=color,
                       marker=_ONETASK_MARKERS[mk], alpha=0.8, s=60,
                       linewidths=0.6, zorder=10)
    ax.set_xlabel(f"PC{a+1}", fontsize=18)
    ax.set_ylabel(f"PC{bb+1}", fontsize=18)
    ax.set_title(ylabel, fontsize=15)
    # Hide tick marks and numeric labels (PC axes are unitless here).
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)
    figd.tight_layout()
    return figd


def _save_onetask_fulltrial_legend(d, out_name):
    """Save a STANDALONE per-phase legend figure (the same handles the fulltrial
    panels would draw), so the trajectory panels can stay legend-free."""
    phases = [(n, int(t0), int(t1), int(mk)) for (n, t0, t1, mk) in d["phases"]]
    handles = [
        plt.Line2D([0], [0], marker=_ONETASK_MARKERS[mk], linestyle="None",
                   markersize=10, markerfacecolor="k", markeredgecolor="k",
                   label=_period_display(name))
        for name, _t0, _t1, mk in phases
    ]
    figL = plt.figure(figsize=(1.6, 0.3 * max(len(handles), 1)))
    figL.legend(handles=handles, loc="center", frameon=True, fontsize=10)
    _save_fig(figL, OUT_DIR / out_name)


def plot_onetask_pca_fulltrial():
    """
    Figures: full-trial PCA trajectories (PC1-PC2 only) for the single-task
    network, replotted from the pickles written by one_task_analysis.py — one
    figure each for hidden activity and effective modulation:
      onetask_h_pca_fulltrial.png     — hidden activity, whole-trial PCA basis
      onetask_e_mod_pca_fulltrial.png — effective modulation W⊙M, whole-trial PCA
    Each is a single PC1-PC2 panel, colored by stimulus, with per-phase markers
    and period-boundary transition markers. The per-phase legend is emitted as a
    SEPARATE figure (onetask_pca_fulltrial_legend.png), not drawn on the panels.
    """
    _ensure_out_dir()
    specs = [
        ("h", "Hidden activity", "onetask_h_pca_fulltrial.png"),
        ("e_mod", "Effective modulation", "onetask_e_mod_pca_fulltrial.png"),
    ]
    legend_saved = False
    for tag, ylabel, out_name in specs:
        pkl_path = ONETASK_DIR / ONETASK_ANAME / f"{tag}_pca_fulltrial_{ONETASK_ANAME}.pkl"
        if not pkl_path.exists():
            print(f"  Skipped: {pkl_path} not found. Run one_task_analysis.py first.")
            continue
        with open(pkl_path, "rb") as f:
            d = pickle.load(f)
        fig = _plot_onetask_fulltrial_panel(d, ylabel)
        out_path = OUT_DIR / out_name
        _save_fig(fig, out_path)
        # Emit the shared per-phase legend once, as its own figure.
        if not legend_saved:
            _save_onetask_fulltrial_legend(d, "onetask_pca_fulltrial_legend.png")
            legend_saved = True


def plot_onetask_cancel():
    """
    Figure: fixon/task readout-cancellation across training, replotted from the
    pickle saved by one_task_analysis.py. Three curves — |Fix − Task| (combined
    residual, incl. bias), |Fix|, |Task| — of the mean readout-projection
    magnitude over the STIMULUS + MEMORY period, vs number of training datasets
    (log x). Each curve shows a mean line with a ±1 SEM (std/sqrt(n) across
    trials) shaded band.
    """
    _ensure_out_dir()
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"cancel_{ONETASK_ANAME}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d is None:
        return

    counter = np.asarray(d["counter_lst"], dtype=float)
    cancel_mean = np.asarray(d["cancel_mean"], dtype=float)   # (stages, 3)
    # SEM band; fall back to the older "cancel_std" key for pre-SEM pickles.
    cancel_sem = np.asarray(d.get("cancel_sem", d.get("cancel_std")), dtype=float)
    labels = d["labels"]

    # Light palette for the ±SEM bands (matches one_task_analysis c_vals_l).
    c_vals_l = ["#feb2b2", "#90cdf4", "#9ae6b4", "#d6bcfa", "#fbd38d",
                "#81e6d9", "#e2e8f0", "#fbb6ce", "#faf089"] * 10

    fig, ax = plt.subplots(1, 1, figsize=(2.5, 2.5))
    for k in range(cancel_mean.shape[1]):
        ax.plot(counter, cancel_mean[:, k], "-o", color=c_vals[k],
                markersize=3, label=labels[k])
        ax.fill_between(counter, cancel_mean[:, k] - cancel_sem[:, k],
                        cancel_mean[:, k] + cancel_sem[:, k],
                        color=c_vals_l[k], alpha=0.2)
    ax.set_xscale("log")
    ax.set_xlabel("# Dataset", fontsize=9)
    ax.set_ylabel("Readout projection magnitude", fontsize=9)
    # Fewer y-ticks for a cleaner axis.
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
    _legend(ax, loc="best", fontsize=6, frameon=True)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    out_path = OUT_DIR / "onetask_cancel.png"
    _save_fig(fig, out_path)


def plot_onetask_d_combine():
    """
    Figure: cross-period PCA explained-variance heatmaps for the single-task
    network — one panel each for hidden activity and effective modulation (W⊙M).
    Each 4x4 matrix (Context/Stimulus/Memory/Response) shows how well each
    period's top-k PCA subspace captures every other period's variance.
    Single-task analog of plot_two_task_d_combine; same color scheme (perceptually
    uniform `mako` cmap, shared 0-1 range, one shared colorbar). Reads
    d_combine_{aname}.pkl written by one_task_analysis.py.
    """
    _ensure_out_dir()
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"d_combine_{ONETASK_ANAME}.pkl"
    d_combine = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d_combine is None:
        return

    names = [n for n in ("hidden", "w_modulation") if n in d_combine]
    if not names:
        print("  Skipped: no series in d_combine pickle.")
        return
    # Shared color range across panels so a single colorbar applies to all.
    vmin = min(d_combine[n].get("vmin", 0.0) for n in names)
    vmax = max(d_combine[n].get("vmax", 1.0) for n in names)

    # Panels STACKED VERTICALLY, one representation per row, so the two share one
    # x axis: the period tick labels are identical on both, and printing them once
    # under the bottom panel leaves the columns aligned down the figure.
    # constrained layout, not tight: it reserves room for the figure-level
    # supxlabel/supylabel, which tight_layout ignores — they would otherwise be
    # painted straight over the period tick labels.
    # No per-panel titles: the row order is fixed (hidden, then effective
    # modulation) and the caption names them, so the titles only cost height that
    # the matrices themselves can use.
    # Height per panel is matched to what `square=True` actually draws (the axes
    # box is as tall as it is wide, and the width is the figure minus the y tick
    # labels): any more and the squares float in vertical slack, opening a gap
    # between the two panels. The +0.55 is the rotated x tick labels plus supxlabel.
    fig, axs = plt.subplots(len(names), 1,
                            figsize=(1.9, 1.15 * len(names) + 0.55),
                            layout="constrained", squeeze=False)
    axs = axs[:, 0]
    for row, (ax, name) in enumerate(zip(axs, names)):
        e = d_combine[name]
        # Period names, in the display vocabulary (older pickles say "Fixation").
        plabels = [_period_display(v) for v in e["labels"]]
        last_row = row == len(names) - 1
        # No per-cell values (annot=False) — the color carries the FVE, and the
        # standalone colorbar reads it. Matches plot_two_task_d_combine.
        sns.heatmap(np.asarray(e["fve_k_all"]), ax=ax,
                    xticklabels=plabels if last_row else False,
                    yticklabels=plabels,
                    annot=False,
                    vmin=vmin, vmax=vmax, square=True,
                    cmap="mako", cbar=False)
        if last_row:
            ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right",
                               rotation_mode="anchor", fontsize=6)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=6)
        # Highlight each period tick label with that period's own bar color, so a
        # row/column can be tied to the period strip of the input/output figure
        # without reading the word. Applied AFTER set_x/yticklabels, which
        # replaces the label artists. Same treatment plot_two_task_d_combine uses.
        if last_row:
            _color_period_ticklabels(ax, plabels, axis="x")
        _color_period_ticklabels(ax, plabels, axis="y")

    # One shared pair of axis labels for the stack. fve_k[i, j] is period i's
    # variance captured by the top-k subspace fit on period j, so COLUMNS are the
    # period the subspace was fit on and ROWS are the period it is then tested
    # against — hence x = Fit, y = Test, not the other way round.
    fig.supxlabel("Fit", fontsize=9)
    fig.supylabel("Test", fontsize=9)
    out_path = OUT_DIR / "onetask_d_combine.png"
    _save_fig(fig, out_path)

    # The colorbar goes out as its OWN figure rather than beside the panels: both
    # panels share one 0-1 scale, so a bar inside the stack would either squeeze
    # the heatmaps or be drawn twice, and a standalone bar can be placed and sized
    # in the manuscript independently of them.
    _save_standalone_colorbar(
        OUT_DIR / "onetask_d_combine_colorbar.png", cmap="mako",
        vmin=vmin, vmax=vmax, label="Frac. var. explained", labelsize=7)


def plot_onetask_pc_cumvar():
    """
    Figure: cumulative variance explained vs number of PCs, per trial period
    (the right panel of the cross-period dimensionality analysis). For each
    representation (hidden, effective modulation) a single panel plots, for each
    period, the fraction of that period's variance captured by its own top 1..N
    PCs — one curve per period (Context / Stimulus / Memory / Response), colored
    with the period-bar palette.

    Reads the `cumvar` array saved in d_combine_{aname}.pkl by
    one_task_analysis.py's cross_period_dimensionality. Skips gracefully if the
    pickle predates that field.
    """
    _ensure_out_dir()
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"d_combine_{ONETASK_ANAME}.pkl"
    d_combine = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d_combine is None:
        return

    names = [n for n in ("hidden", "w_modulation") if n in d_combine
             and d_combine[n].get("cumvar") is not None]
    if not names:
        print("  Skipped: 'cumvar' not in d_combine pickle "
              "(re-run one_task_analysis.py to add it).")
        return

    # Period name -> period-bar color (Context/Stimulus/Memory/Response order).
    period_color = dict(zip(["Context", "Stimulus", "Memory", "Response"],
                            _ONETASK_PERIOD_COLORS))

    # Panels STACKED VERTICALLY, one representation per row, sharing the x axis:
    # both plot the same 1..N PC index, so the ticks and the "No. of PCs" label
    # are drawn once under the bottom panel (sharex hides the upper row's).
    # No per-panel titles (same as onetask_d_combine: fixed row order, named in
    # the caption). Panel height is HALF the previous ~1.13 in of drawn axes; the
    # additive 0.45 is the shared x tick labels plus the supxlabel, which is fixed
    # overhead and must stay out of the per-panel term or "half" would shrink it too.
    fig, axs = plt.subplots(len(names), 1,
                            figsize=(1.7, 0.57 * len(names) + 0.45),
                            sharex=True, layout="constrained", squeeze=False)
    # Remember the period label/color order so the standalone legend below
    # matches the drawn curves exactly.
    legend_labels, legend_colors = None, None
    for ax, name in zip(axs[:, 0], names):
        e = d_combine[name]
        cumvar = np.asarray(e["cumvar"], dtype=float)      # (n_period, max_pc)
        # Normalize to the period vocabulary BEFORE the color lookup: pickles
        # written before the Context rename store "Fixation", which would miss
        # `period_color` and drop that curve onto the categorical fallback (red).
        labels = [_period_display(v)
                  for v in e.get("labels",
                                 ["Context", "Stimulus", "Memory", "Response"])]
        n_pc = cumvar.shape[1]
        xs = np.arange(1, n_pc + 1)
        cols = [period_color.get(lab, c_vals[i % len(c_vals)])
                for i, lab in enumerate(labels)]
        for i, lab in enumerate(labels):
            ax.plot(xs, cumvar[i], "-o", color=cols[i], markersize=3, label=lab)
        if legend_labels is None:
            legend_labels, legend_colors = labels, cols
        # Pad the limits a touch so the first x/y ticks sit off the origin corner.
        x_pad = 0.04 * (n_pc - 1)
        ax.set_xlim(1 - x_pad, n_pc + x_pad)
        ax.set_ylim(-0.04, 1.04)
        ax.set_xticks([1, n_pc])          # only endpoints (1 and 11)
        ax.set_yticks([0, 1])             # only 0 and 1
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        # No on-panel legend — the short figure has no room for it; the legend is
        # emitted as a separate figure below (when legends are enabled).

    # Shared x/y labels for both panels (y aligned to the leftmost panel), instead
    # of duplicating them on each subplot.
    fig.supxlabel("No. of PCs", fontsize=9)
    fig.supylabel("Var expl.", fontsize=9)
    out_path = OUT_DIR / "onetask_pc_cumvar.png"
    _save_fig(fig, out_path)

    # Standalone legend figure (only when legends are enabled, i.e. not
    # --no-legend), so the compact panels above stay uncluttered.
    if SHOW_LEGEND and legend_labels:
        handles = [plt.Line2D([0], [0], marker="o", linestyle="-", color=c,
                              markersize=4, label=lab)
                   for lab, c in zip(legend_labels, legend_colors)]
        leg_fig = plt.figure(figsize=(1.4, 1.2))
        leg_fig.legend(handles=handles, loc="center", frameon=True, fontsize=8,
                       title="Period", title_fontsize=9)
        # This figure IS the legend; save it directly (bypass _save_fig's _n
        # suffix so its name is clean and it isn't gated on the flag again).
        leg_path = OUT_DIR / "onetask_pc_cumvar_legend.png"
        leg_fig.savefig(leg_path, dpi=300, bbox_inches="tight")
        plt.close(leg_fig)
        print(f"Saved: {leg_path}")


def plot_onetask_long_fixed_points():
    """
    Figure: per-period trajectory + fixed point (last frame) of the single-task
    network, in each period's own top-2 PCA. One grid: top row = hidden, bottom
    row = e_modulation; columns = periods (Context/Stimulus/Memory/Response).
    Color = stimulus. Reloaded from the pickle saved by one_task_analysis.py's
    long_period_fixed_points.
    """
    _ensure_out_dir()
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"long_fixed_points_{ONETASK_ANAME}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d is None:
        return
    present = d["present"]
    period_title = d["period_title"]
    data = d["data"]
    reps = [r for r in ("hidden", "e_modulation") if r in data]
    if not reps or not present:
        print("  Skipped: no rep/period data in pickle.")
        return

    # Stimulus count, for the red→purple stimulus color ramp.
    n_stim = 1 + max(int(s) for rep in reps for v in present
                     for s in np.asarray(data[rep][v]["stim"]))

    n_row, n_col = len(reps), len(present)
    fig, axs = plt.subplots(n_row, n_col, figsize=(2.1 * n_col, 2.1 * n_row),
                            squeeze=False)
    # Track per-row (x, y) data ranges so every panel in a row shares one range.
    row_xy = {r: [] for r in range(n_row)}
    for r, rep in enumerate(reps):
        for cidx, v in enumerate(present):
            ax = axs[r][cidx]
            ent = data[rep].get(v)
            if ent is None:
                ax.axis("off")
                continue
            proj = np.asarray(ent["proj"])      # (batch, win_T, 2)
            stim = np.asarray(ent["stim"])
            # Hidden starts strictly at the period boundary (drop the leading
            # transition-in frame stored in the pickle); modulation keeps it.
            # `lead` = number of leading frames prepended by the analysis.
            lead = int(ent.get("lead", 0))
            disp_start = lead if rep == "hidden" else 0

            # For the hidden Stimulus panel, prepend each trial's fixation-period
            # endpoint so the stimulus trajectory literally continues from where
            # fixation ended. Trials share order and the delay PCA basis across
            # variants, so trial i's coordinates are directly comparable.
            fix_end = None
            if rep == "hidden" and v == "longstimulus":
                fix_ent = data.get("hidden", {}).get("longfixation")
                if fix_ent is not None:
                    fix_proj = np.asarray(fix_ent["proj"])   # (batch, win_T, 2)
                    if fix_proj.shape[0] == proj.shape[0]:
                        fix_end = fix_proj[:, -1, :]         # (batch, 2)

            def _dir_arrow(p, head_idx, color, filled=False):
                """Draw a directional arrowhead on trajectory p at head_idx,
                pointing along the direction of travel APPROACHING that point.
                `filled` uses a solid black-edged head for the endpoint; else a
                lighter head for the mid-trajectory direction cue.

                The tail is walked back until the head-to-tail displacement is a
                meaningful fraction of the trajectory's extent — otherwise a
                settled endpoint (where consecutive frames barely move) would
                yield an arbitrary/noisy direction. Falls back to a dot if the
                whole path is essentially stationary."""
                nP = p.shape[0]
                hi = head_idx % nP
                # Minimum meaningful step = a small fraction of the path extent.
                extent = float(np.linalg.norm(p.max(axis=0) - p.min(axis=0)))
                min_step = max(extent * 0.05, 1e-9)
                ti = hi - 1
                while ti > 0 and np.linalg.norm(p[hi] - p[ti]) < min_step:
                    ti -= 1
                if ti < 0 or np.linalg.norm(p[hi] - p[ti]) < min_step:
                    ax.scatter(p[hi, 0], p[hi, 1], color=color, s=12, zorder=3)
                    return
                # Endpoint and mid arrows are the same (small) size; the endpoint
                # is only slightly more opaque to read as the terminus. Use an
                # open ">"-style chevron head ("->") rather than a filled triangle.
                ax.annotate(
                    "", xy=(p[hi, 0], p[hi, 1]), xytext=(p[ti, 0], p[ti, 1]),
                    zorder=3,
                    arrowprops=dict(
                        arrowstyle="->",
                        color=color,
                        lw=0.8,
                        alpha=0.9 if filled else 0.6,
                        mutation_scale=9,
                    ),
                )

            for i in range(proj.shape[0]):
                col = stim_color(int(stim[i]), n_stim)
                p = proj[i, disp_start:, :]
                if fix_end is not None:
                    p = np.vstack([fix_end[i][None, :], p])  # prepend fixation end
                row_xy[r].append(p)
                ax.plot(p[:, 0], p[:, 1], color=col,
                        alpha=0.4, linewidth=0.8, zorder=2)
                # Mid-trajectory direction cue + endpoint arrow (replaces the
                # end circle) so each path's direction of travel is clear. The
                # mid arrow is placed at the ARC-LENGTH midpoint (50% of the
                # distance travelled), which is robust to non-uniform speed —
                # these trajectories jump most of their distance in the first few
                # frames and then settle, so a plain time- or nearest-to-centroid
                # midpoint would land right next to the start or the endpoint.
                # Skip the mid arrow where the trajectory barely moves / is not
                # informative: the fixation panels (both reps) and the hidden
                # delay/response panels (near-stationary settled points).
                show_mid = not (
                    v == "longfixation"
                    or (rep == "hidden" and v in ("longdelay", "longresponse"))
                )
                if show_mid and p.shape[0] >= 3:
                    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
                    cum = np.concatenate([[0.0], np.cumsum(seg)])
                    total = cum[-1]
                    if total > 0:
                        mid_idx = int(np.searchsorted(cum, 0.5 * total))
                    else:
                        mid_idx = p.shape[0] // 2
                    # keep off the endpoints so a forward arrow is always drawn
                    mid_idx = min(max(mid_idx, 1), p.shape[0] - 2)
                    _dir_arrow(p, mid_idx, col, filled=False)
                _dir_arrow(p, -1, col, filled=True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="both", labelsize=7)
            if r == 0:
                ax.set_title(_period_display(period_title.get(v, v)), fontsize=11)

    # Give every panel in a row a common x/y range (padded), so panels within a
    # row are directly comparable and equally sized.
    for r in range(n_row):
        if not row_xy[r]:
            continue
        allp = np.vstack(row_xy[r])
        allp = allp[np.isfinite(allp).all(axis=1)]
        if allp.size == 0:
            continue
        (x0, y0), (x1, y1) = allp.min(axis=0), allp.max(axis=0)
        px = (x1 - x0) * 0.06 or 1e-3
        py = (y1 - y0) * 0.06 or 1e-3
        for cidx in range(n_col):
            ax = axs[r][cidx]
            if ax.has_data():
                ax.set_xlim(x0 - px, x1 + px)
                ax.set_ylim(y0 - py, y1 + py)

    # Shared x/y labels for the whole grid (all panels share the same axes).
    fig.supxlabel("Memory PC1", fontsize=11)
    fig.supylabel("Memory PC2", fontsize=11)

    fig.tight_layout()
    out_path = OUT_DIR / "onetask_long_fixed_points.png"
    _save_fig(fig, out_path)


def _grad_fp_2d_project(d, rep_key, pca):
    """Project a loaded grad-fp pickle's fixed points into the 2-PC `pca` for the
    2D figure of representation `rep_key`. Returns
    (periods, overlay, proj_by_period, traj_by_period, angle0_pt, n_stim):
      periods           : the trial periods that get a panel (see
                          _grad_fp_period_panels)
      overlay[period]   : other probes solved under that period's input, drawn in
                          the SAME panel
      proj_by_period[v] : (batch, 2) PCA coords of that probe's fixed points —
                          keyed by probe, so it covers the overlaid ones too
      traj_by_period[v] : (win_T, 2) exemplar (angle-0) within-period trajectory,
                          present only where the pickle saved it (period probes)
      angle0_pt[v]      : (2,) the exemplar-stimulus fixed point, where the
                          period's trajectory is drawn to end
      n_stim            : stimulus-color count (dense ring size)
    Pure data prep — drawing lives in _draw_grad_fp_2d_row so several rules can
    share one figure."""
    results = d["results"]
    periods, overlay = _grad_fp_period_panels(results)
    drawn = periods + [n for p in periods for n in overlay.get(p, [])]

    def _flat(arr):
        arr = np.asarray(arr, dtype=float)
        return arr.reshape(arr.shape[0], -1)

    n_stim = 1 + max(int(s) for v in drawn for s in np.asarray(results[v]["stim"]))
    proj_by_period = {v: pca.transform(_flat(results[v][rep_key])) for v in drawn}

    # Exemplar stimulus (angle 0): its within-period RECORDED trajectory and its
    # fixed point per period, for the anchored connector.
    _TRAJ_STIM = _GRAD_FP_TRAJ_STIM
    _traj_field = {"fixed_M": "traj_M", "fixed_WM": "traj_WM",
                   "fixed_hidden": "traj_hidden"}.get(rep_key)
    traj_by_period = {}
    angle0_pt = {}
    for v in periods:
        tr = results[v].get(_traj_field) if _traj_field else None
        if tr is not None and int(results[v].get("traj_stim", _TRAJ_STIM)) == _TRAJ_STIM:
            traj_by_period[v] = pca.transform(_flat(tr))   # (win_T, 2)
        st = np.asarray(results[v]["stim"], dtype=int)
        idx = np.where(st == _TRAJ_STIM)[0]
        if idx.size:
            angle0_pt[v] = proj_by_period[v][int(idx[0])]  # (2,) current FP

    return periods, overlay, proj_by_period, traj_by_period, angle0_pt, n_stim


def _draw_grad_fp_2d_row(axs_row, results, periods, proj_by_period, traj_by_period,
                         angle0_pt, n_stim, lim, show_period_titles=True,
                         row_label=None, overlay=None):
    """Draw one rule's four per-period 2D panels into the pre-created axes
    `axs_row` (length = n_col), using precomputed projections. Shared symmetric
    limit `lim` is passed in so multiple rows use IDENTICAL axes.
    `show_period_titles` prints the Context/Stimulus/… titles (typically only
    the top row); `row_label` writes a rotated label (e.g. the task rule) to the
    left of the row's first panel.

    `overlay[period]` (from _grad_fp_period_panels) lists further probes solved
    under that period's input — they are drawn into the SAME panel, marker-coded,
    so every fixed point belonging to a period appears in that period's panel."""
    _TRAJ_STIM = _GRAD_FP_TRAJ_STIM
    _traj_col = stim_color(_TRAJ_STIM, n_stim)
    overlay = overlay or {}
    for j, (ax, v) in enumerate(zip(axs_row, periods)):
        e = results[v]
        # This period's own probe first, then any probe solved under the same
        # input from a different starting state (memory-seeded, naive seeds).
        panel_probes = [v] + list(overlay.get(v, []))
        for name in panel_probes:
            pe = results[name]
            xy = proj_by_period[name]               # (batch, 2)
            # Naive-seeded probes have no stimulus label, so they are colored by
            # the reference angle they landed on (gray if they landed nowhere near
            # it) rather than by a `stim` that is only a seed index.
            cols, _ = _grad_fp_point_colors(pe, np.asarray(pe["stim"]), n_stim)
            _scatter_grad_fp(ax, xy, _grad_fp_probe_style(pe, name, base_s=18),
                             cols, _fixed_point_mask(pe, xy.shape[0]))
        _grad_fp_overlay_legend(ax, results, panel_probes)
        # Exemplar trajectory: the state the trial is in when the period begins
        # (cross; see _grad_fp_traj_start) → recorded within-period path → this
        # period's fixed point (arrowhead).
        tp = traj_by_period.get(v)
        if tp is not None and tp.shape[0] >= 1 and j >= 1 and v in angle0_pt:
            p0 = _grad_fp_traj_start(traj_by_period, periods, v)
            if p0 is None:          # the period before saved no trajectory
                p0 = tp[0]
            p1 = angle0_pt[v]
            xs = np.concatenate([[p0[0]], tp[:, 0], [p1[0]]])
            ys = np.concatenate([[p0[1]], tp[:, 1], [p1[1]]])
            ax.plot(xs, ys, color=_traj_col, linewidth=1.1, alpha=0.8, zorder=4)
            # Start = cross, end = arrowhead. The two ends used to be told
            # apart by their outline (dashed vs solid black), but fixed-point
            # markers carry no outline any more, so the distinction moves to
            # SHAPE — the same treatment the 3D renderer uses.
            ax.scatter([p0[0]], [p0[1]], color=_traj_col, marker="x", s=26,
                       linewidth=1.4, zorder=5)
            _pts = np.column_stack([xs, ys])
            # Aim the head from 85% of the way along the path, not from the
            # final segment: these paths cover most of their distance in the
            # first few steps and then creep, so the last segment alone can
            # point almost anywhere.
            _sl = np.linalg.norm(np.diff(_pts, axis=0), axis=1)
            _tot = float(_sl.sum())
            if _tot > 1e-9:
                _cum = np.concatenate([[0.0], np.cumsum(_sl)])
                _k = int(np.clip(np.searchsorted(_cum, 0.85 * _tot),
                                 0, len(_pts) - 2))
                ax.annotate("", xy=(p1[0], p1[1]), xytext=tuple(_pts[_k]),
                            arrowprops=dict(arrowstyle="-|>", color=_traj_col,
                                            lw=1.1, shrinkA=0, shrinkB=0),
                            zorder=5)
        if show_period_titles:
            ax.set_title(_period_display(e.get("period_title", v)), fontsize=11)
        if j == 0 and row_label is not None:
            ax.set_ylabel(row_label, fontsize=11)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")   # so a ring reads as circular, not stretched
        ax.tick_params(axis="both", labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)


def _render_grad_fixed_points(d, rep_key, out_path, basis=None):
    """Single-rule 2D grad fixed-point figure (one row of period panels) from an
    already-loaded pickle dict `d`, laid out like onetask_long_fixed_points.
    Used by the one-task grad fixed-point figures. `rep_key` selects which saved
    view to plot:
      "fixed_M"      raw modulation matrix M*        (the actual solved state)
      "fixed_WM"     effective modulation W⊙M*       (transform of M*)
      "fixed_hidden" hidden state produced by M*     (transform of M*)
    Each period's points (one per stimulus) are flattened and projected into a
    SHARED delay-period PCA; points are colored by stimulus.

    `basis`: an optional stored 2-component PCA to project into. When None (the
    normal one-task path), load this pickle's saved delay-period basis. A supplied
    basis keeps this low-level renderer reusable without fitting PCA here."""
    _ensure_out_dir()
    results = d["results"]
    periods = list(results.keys())
    if not periods:
        print("  Skipped: no periods in grad fixed-point pickle.")
        return
    if any(results[v].get(rep_key) is None for v in periods):
        print(f"  Skipped '{rep_key}': not in pickle "
              f"(re-run one_task_analysis.py to add it).")
        return

    if basis is None:
        basis = _load_period_grad_fp_basis(d, rep_key)
    if basis is None:
        return

    periods, overlay, proj, traj, angle0_pt, n_stim = _grad_fp_2d_project(
        d, rep_key, basis)
    lim = max(np.abs(np.vstack(list(proj.values()))).max() * 1.08, 1e-9)

    n_col = len(periods)
    # Match onetask_long_fixed_points' compact panel size.
    fig, axs = plt.subplots(1, n_col, figsize=(2.1 * n_col, 2.1), squeeze=False)
    _draw_grad_fp_2d_row(axs[0], results, periods, proj, traj, angle0_pt, n_stim,
                         lim, show_period_titles=True, row_label=None,
                         overlay=overlay)

    # Shared x/y labels for the whole grid (all panels share the delay basis).
    fig.supxlabel("Memory PC1", fontsize=11)
    fig.supylabel("Memory PC2", fontsize=11)

    # (equal-aspect panels are incompatible with tight_layout; bbox_inches on
    # save handles trimming.)
    _save_fig(fig, out_path)


def _plot_onetask_grad_fixed_points(rep_key, out_name):
    """One-task wrapper: load the single-task grad-fp pickle and render `rep_key`."""
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"fixed_points_grad_{ONETASK_ANAME}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d is None:
        return
    _render_grad_fixed_points(d, rep_key, OUT_DIR / out_name)


def plot_onetask_grad_fixed_points():
    """
    Figures: gradient-solved fixed points for the single-task network, one figure
    per representation (each laid out like onetask_long_fixed_points, shared
    delay-period PCA, one panel per period, colored by stimulus). The filename
    suffix names the representation:
      onetask_grad_fixed_points_modulation.png   — raw modulation M* (solved state)
      onetask_grad_fixed_points_emodulation.png  — effective modulation W⊙M*
      onetask_grad_fixed_points_hidden.png       — hidden state produced by M*
    The W⊙M and hidden views are transforms of the same fixed points (not
    re-solved). Reads fixed_points_grad_{aname}.pkl.
    """
    _plot_onetask_grad_fixed_points("fixed_M", "onetask_grad_fixed_points_modulation.png")
    _plot_onetask_grad_fixed_points("fixed_WM", "onetask_grad_fixed_points_emodulation.png")
    _plot_onetask_grad_fixed_points("fixed_hidden", "onetask_grad_fixed_points_hidden.png")


# ─── Grouping several probes into ONE period panel ────────────────────────────
# The solver's battery has more entries than there are trial periods: besides each
# period's own ("diagonal") probe it holds probes solved under the SAME period
# input from a different starting state. Those belong in that period's subplot, so
# every fixed point of a period is drawn together and the panel layout stays one
# panel per period.
#
# Hue is reserved for stimulus direction (see SCHEME.md), so within a panel the
# probe is distinguished by MARKER. In 2D, fill denotes convergence (filled =
# strict, hollow = over threshold); the 3D figures deliberately render every
# candidate solid (one-task: ONETASK_GRAD_FP_3D_SOLID_CANDIDATES). Stroke markers
# have no face, so they take a plain `color=` and ignore the fill/edge distinction.
_GRAD_FP_STROKE_MARKERS = ("x", "+", "1", "2", "3", "4", "|", "_")
# A naive-seeded point farther than this relative distance from its reference
# fixed points did not land on them, so the ring angle it is labelled with is
# meaningless and it is drawn gray instead (matches the solver's 10% log line).
_GRAD_FP_RING_TOL = 0.1


def _grad_fp_probe_style(entry, name="", base_s=18):
    """Marker spec for one probe drawn inside its period's panel.

    The period's OWN probe keeps the original look — a small filled circle — so
    panels are pixel-identical wherever no extra probe exists. An overlaid probe
    gets a distinct shape: a large OPEN circle when it was seeded from another
    period's state (its points should be seen landing ON the structure they came
    from), an × for stimulus-free naive seeds. `base_s` scales to each figure's
    own point size (the 3D panels draw smaller)."""
    if entry.get("is_diagonal", True):
        return dict(marker="o", s=base_s, fill=True, z=3)
    if entry.get("seed_source") == "naive_rank1" or name.endswith("_naiveseed"):
        return dict(marker="x", s=base_s * 1.4, fill=True, z=2)
    return dict(marker="o", s=base_s * 4.0, fill=False, z=2)


# Synthesized seed sources of the fixed-point pickles -> legend wording.
_SYNTH_SEED_LABELS = {"naive_rank1": "naive seeds", "naive_random": "naive seeds",
                      "traj_noise": "trajectory seeds"}


def _grad_fp_seed_label(entry):
    """Short legend label naming where a probe's optimizer STARTED, which is the
    only thing that differs between the probes sharing a panel."""
    if entry.get("is_diagonal", True):
        return "own state"
    src = str(entry.get("seed_source", "") or "other")
    return _SYNTH_SEED_LABELS.get(src, f"{_period_key_display(src)} seed")


def _grad_fp_same_input(results, a, b, tol=0.0):
    """Whether probes `a` and `b` were solved under the same constant input,
    measured from the saved `const_input` (False when a pickle predates it). Two
    probes at distance 0 pose the same fixed-point problem, so a result about one
    is a result about the other."""
    ca, cb = results[a].get("const_input"), results[b].get("const_input")
    if ca is None or cb is None:
        return False
    ca, cb = np.asarray(ca, dtype=float), np.asarray(cb, dtype=float)
    if ca.shape != cb.shape:
        return False
    return float(np.abs(ca - cb).max()) <= tol


def _grad_fp_period_panels(results):
    """Split a grad-fp pickle's probes into (panels, overlay).

    `panels` is the list of trial periods that each get their own subplot — the
    original figure layout. `overlay[panel]` lists the OTHER probes drawn in that
    panel (e.g. the memory-seeded and naive-seeded fixation probes both belong to
    the Context panel), so a period's fixed points are drawn together rather than
    spread over extra panels.

    A naive-seeded probe characterizes its INPUT's whole fixed-point set, and
    periods can share an input — fixation and delay do in the delaygo family, which
    is why the solver only solves that probe once. It is therefore mirrored into
    every panel with an identical input: the naive fixed points of the fixation
    input ARE the naive fixed points of the delay input. State-seeded probes are not
    mirrored, because their points already appear in the panel they were seeded
    from, as that panel's own probe.

    Probes name their period in `input_period`; a pickle predating the probe
    battery has exactly one entry per period and yields an empty overlay, leaving
    every figure unchanged. A probe whose period has no panel of its own (its
    diagonal probe was disabled) becomes its own panel rather than being dropped."""
    panels, overlay = [], {}
    for name, entry in results.items():
        panel = entry.get("input_period", name)
        if panel == name:
            panels.append(name)
        else:
            overlay.setdefault(panel, []).append(name)
    for panel in list(overlay):
        if panel not in panels:
            panels.extend(overlay.pop(panel))

    # Synthesized-seed probes (naive, and the RNN's trajectory-seeded family)
    # characterize their INPUT's whole fixed-point set rather than one recorded
    # state, so each is mirrored into every panel sharing that input.
    synth = [n for names in overlay.values() for n in names
             if results[n].get("seed_source") in ("naive_rank1", "traj_noise")
             or n.endswith(("_naiveseed", "_trajseed"))]
    for name in synth:
        home = results[name].get("input_period", name)
        for panel in panels:
            if panel == home or name in overlay.get(panel, []):
                continue
            if _grad_fp_same_input(results, name, panel):
                overlay.setdefault(panel, []).append(name)
    return panels, overlay


def _scatter_grad_fp(ax, xy, style, cols, good, z_vals=None, alpha=0.85):
    """Scatter one probe's fixed points: 2D, or 3D when `z_vals` is given.

    Converged points are filled and over-threshold ones hollow — the long-standing
    convention. Filled points carry NO outline: an outline on a small marker eats
    into the fill, and at 64 points a ring of hairlines reads as its own texture.
    The hollow markers keep their colored edge because there the edge IS the
    marker. `alpha` defaults to the long-standing 0.85."""
    stroke = style["marker"] in _GRAD_FP_STROKE_MARKERS
    # zorder is meaningless for 3D axes, and the 3D panels never set it.
    zkw = {} if z_vals is not None else {"zorder": style["z"]}
    for i in range(xy.shape[0]):
        pos = ((xy[i, 0], xy[i, 1]) if z_vals is None
               else (xy[i, 0], xy[i, 1], z_vals[i]))
        if stroke:
            ax.scatter(*pos, marker=style["marker"], s=style["s"], color=cols[i],
                       linewidth=0.9, alpha=alpha, **zkw)
        elif style["fill"] and good[i]:
            ax.scatter(*pos, marker=style["marker"], s=style["s"], color=cols[i],
                       edgecolor="none", alpha=alpha, **zkw)
        else:
            ax.scatter(*pos, marker=style["marker"], s=style["s"],
                       facecolor="none", edgecolor=cols[i], linewidth=0.9,
                       alpha=alpha, **zkw)


def _grad_fp_overlay_legend(ax, results, names, base_s=18, fontsize=6):
    """Marker legend for a panel holding more than one probe. Handles are gray so
    the legend reads the MARKER; hue belongs to the stimulus scale."""
    if len(names) < 2:
        return
    handles = []
    for name in names:
        entry = results[name]
        style = _grad_fp_probe_style(entry, name, base_s=base_s)
        stroke = style["marker"] in _GRAD_FP_STROKE_MARKERS
        label = _grad_fp_seed_label(entry)
        n_on_ring = entry.get("ring_dist")
        if n_on_ring is not None:
            rd = np.asarray(n_on_ring, dtype=float)
            ring = entry.get("ring_ref")
            label += (f" [{int((rd <= _GRAD_FP_RING_TOL).sum())}/{rd.size} on "
                      f"{_period_key_display(ring) if ring else 'reference'}]")
        handles.append(plt.Line2D(
            [0], [0], marker=style["marker"], linestyle="None",
            markerfacecolor=("0.35" if (style["fill"] and not stroke) else "none"),
            markeredgecolor="0.35", markersize=np.sqrt(style["s"]) * 0.9,
            label=label))
    _legend(ax, handles=handles, frameon=True, fontsize=fontsize, loc="best")


# Added probes keep the SAME circle marker and size as every other fixed point in
# the 3D figures and are told apart by color alone (gray), because a 3D panel
# already spends its budget on a z axis and a viewing angle; extra marker shapes
# and point clouds there only obscure it. The 2D figures keep the full battery,
# marker-coded.
#
# Which added probes each 3D panel draws, named explicitly rather than derived, so
# the content of every panel is decided in exactly one place:
#   Context — the ring-alike memory-seeded ring (the point-and-ring coexistence),
#              plus the trajectory- and naive-seeded shells.
#   Delay    — the same two shells. Delay shares fixation's input (the solver
#              measures the distance as 0), so those solves are this panel's
#              result too — see _grad_fp_period_panels. This sharing is
#              licensed by that measurement, which is why it does not extend to the
#              response panel: its input differs by construction (fixation off), so
#              the fixation-input solutions are NOT fixed points of its map.
#   Response — its OWN trajectory- and naive-seeded solves, actually solved under
#              the response input.
# Being solid does not mean converged: most of the trajectory- and naive-seeded
# candidates did not (ready_figure/README.md: counts for the paper figures).
#   Stimulus — none; its own added ring is a second lower-amplitude branch that the
#              2D figures carry.
_GRAD_FP_3D_OVERLAY_PROBES = {
    "longfixation": ("longfixation_memseed", "longfixation_trajseed",
                     "longfixation_naiveseed"),
    "longdelay": ("longfixation_trajseed", "longfixation_naiveseed"),
    "longresponse": ("longresponse_trajseed", "longresponse_naiveseed"),
}
_GRAD_FP_3D_OVERLAY_COLOR = "0.55"

# Which stimulus is the exemplar whose within-period trajectory the 2D and 3D
# panels draw.
# Module-level so the renderers' axis-limit computation and _draw_grad_fp_3d_row
# pick the SAME anchor point (they must, or a panel can draw a point outside its
# own axes box).
_GRAD_FP_TRAJ_STIM = 0

# Marker fill of the one-task 3D fixed-point figures (onetask_grad_fixed_points_3d
# and its RNN control). True draws every candidate solid, as the two-task 3D
# figures do, and leaves convergence quality to onetask_interp_fixed_points
# (residual per angle) and onetask_fixed_point_classification; False fills only
# the strict fixed points (leak-normalized residual <= rel_tol_undamped) and
# draws the approximate and failed candidates hollow, the 2D figures' encoding.
ONETASK_GRAD_FP_3D_SOLID_CANDIDATES = True


def _grad_fp_traj_start(traj_by_period, periods, v):
    """Where period `v`'s exemplar trajectory starts: the last recorded frame of
    the period before it, the state the trial is in when `v` begins. Returns the
    (2,) x-y point, or None when `v` is the first period or the period before it
    saved no trajectory.

    That period's fixed point is not used: a period that is short against the
    network's time constant ends far from the fixed point of its input. The
    two-task Context period (0.3 to 0.6 s against 4 s) ends at the centre of the
    Memory ring, while the fixed point its input leads to is one of the Memory
    points."""
    i = periods.index(v)
    prev_traj = traj_by_period.get(periods[i - 1]) if i >= 1 else None
    if prev_traj is None or prev_traj.shape[0] < 1:
        return None
    return prev_traj[-1, :2]


def _grad_fp_3d_traj_start(results, periods, v, traj_by_period, z_by_period):
    """`_grad_fp_traj_start` for a 3D panel: (x, y, z) with z the ideal output of
    the exemplar stimulus in the period before `v`, or None when there is no such
    start (first period, no saved trajectory, no exemplar point in that period)."""
    xy = _grad_fp_traj_start(traj_by_period, periods, v)
    if xy is None:
        return None
    prev = periods[periods.index(v) - 1]
    idx = np.where(np.asarray(results[prev]["stim"], dtype=int) == _GRAD_FP_TRAJ_STIM)[0]
    if prev not in z_by_period or not idx.size:
        return None
    return (float(xy[0]), float(xy[1]),
            float(np.asarray(z_by_period[prev], dtype=float)[int(idx[0])]))


def _grad_fp_3d_anchor_xyz(results, periods, draw_periods, traj_by_period,
                           z_by_period):
    """The trajectory starts of the drawn panels, for the figure's shared limits.

    `_draw_grad_fp_3d_row` starts every panel's exemplar trajectory at the state
    the previous period ended in (`_grad_fp_3d_traj_start`) and draws that point
    inside the panel. It is not one of the panel's fixed points, and the previous
    period may have no panel of its own (fixation, delay), so a caller that
    computes limits from the drawn fixed points must fold these back in, or the
    start is drawn outside the axes box.

    Returns (xy, z) as ((k, 2), (k,)) arrays over the drawn panels that have one."""
    starts = [_grad_fp_3d_traj_start(results, periods, v, traj_by_period, z_by_period)
              for v in draw_periods]
    starts = [s for s in starts if s is not None]
    if not starts:
        return np.zeros((0, 2)), np.zeros(0)
    starts = np.asarray(starts, dtype=float)
    return starts[:, :2], starts[:, 2]


def _grad_fp_3d_overlay(period, results):
    """Which added probes get drawn in `period`'s 3D panel, per
    _GRAD_FP_3D_OVERLAY_PROBES (a period absent from it shows none). Names missing
    from this pickle are skipped, so an older or reduced battery still renders.
    A period absent from the table intentionally receives no added probe."""
    wanted = _GRAD_FP_3D_OVERLAY_PROBES.get(period)
    if wanted is None:
        return []
    return [n for n in wanted if n in results]


def _grad_fp_3d_colors(period, entry, stim, n_stim):
    """Point colors for one probe in a 3D panel. Gray when the probe is an ADDED
    one (its points are not fixed points the trial itself reaches) or when the
    panel is FIXATION — that input carries no stimulus at all, so no hue in that
    panel would be earned. Contrast the Delay panel: the SAME input, but its points
    are seeded from a state that remembers the angle, so there the rainbow is
    earned. Every other panel colors its own probe by stimulus as always."""
    if "fixation" in period.lower() or not entry.get("is_diagonal", True):
        return [_GRAD_FP_3D_OVERLAY_COLOR] * len(stim)
    return _grad_fp_point_colors(entry, stim, n_stim)[0]


def _grad_fp_point_colors(entry, stim, n_stim):
    """(colors, n_on_ring) for one probe entry's points.

    Period-seeded probes are colored by stimulus direction. A naive-seeded probe
    has no stimulus — its `stim` is only a seed index — so its points take the
    color of the reference angle they LANDED on (`ring_angle_idx`), and gray when
    they landed nowhere near the reference (`ring_dist` > tol) or when the pickle
    predates that annotation. `n_on_ring` is None for period-seeded probes."""
    if entry.get("stim_is_stimulus", True):
        return [stim_color(int(s), n_stim) for s in stim], None
    ring_idx, ring_dist = entry.get("ring_angle_idx"), entry.get("ring_dist")
    if ring_idx is None:
        return ["0.55"] * len(stim), None
    ring_idx = np.asarray(ring_idx, dtype=int)
    ring_dist = (np.asarray(ring_dist, dtype=float) if ring_dist is not None
                 else np.zeros(ring_idx.size))
    cols = [stim_color(int(a), n_stim) if dd <= _GRAD_FP_RING_TOL else "0.55"
            for a, dd in zip(ring_idx, ring_dist)]
    return cols, int((ring_dist <= _GRAD_FP_RING_TOL).sum())


def _load_fixed_point_pca_record(data, rep_key, period):
    """Read a matching analysis-exported PCA record, never fitting a substitute."""
    source_name = data.get("_fixed_point_source")
    if source_name is None:
        print("  Skipped: fixed-point PCA source path unavailable; load through _load_pkl_or_skip.")
        return None
    source = Path(source_name)
    sidecar = source.with_suffix(".pca.npz")
    try:
        stat = source.stat()
        signature = {"name": source.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        artifact = data.get("_fixed_point_pca")
        if artifact is None:
            with np.load(sidecar, allow_pickle=True) as saved:
                artifact = saved["artifact"].item()
        if artifact.get("schema_version") != 1 or artifact.get("source") != signature:
            raise ValueError("PCA sidecar is outdated or belongs to a different source")
        record = artifact["bases"][period][rep_key]
        values = data["results"][period][rep_key]
        if (tuple(record["source_shape"]) != np.shape(values)
                or record["source_period"] != period or record["representation"] != rep_key
                or record["source_aname"] != data.get("aname")
                or record["source_rule"] != data.get("rule")):
            raise ValueError("PCA provenance does not match the requested fixed points")
        data["_fixed_point_pca"] = artifact
        return record
    except (OSError, KeyError, ValueError, TypeError) as error:
        print(f"  Skipped {period}/{rep_key}: missing or incompatible {sidecar} ({error}). "
              f"Run: python core/fixed_point_pca.py '{source}' --force")
        return None


def _load_period_grad_fp_basis(data, rep_key, period="longdelay"):
    """Load the requested period's two-PC basis from its fixed-point PCA sidecar."""
    record = _load_fixed_point_pca_record(data, rep_key, period)
    return _StoredPCABasis(record) if record is not None else None


class _StoredPCABasis:
    """Minimal transform-only PCA reconstructed from an analysis artifact."""

    def __init__(self, record, n_components=2):
        self.mean_ = np.asarray(record["mean"], dtype=float)
        components = np.asarray(record["components"], dtype=float)
        n_components = int(n_components)
        if components.ndim != 2 or components.shape[0] < n_components:
            raise ValueError(f"expected at least {n_components} PCA components, "
                             f"got {components.shape}")
        self.components_ = components[:n_components]
        if self.mean_.shape != (self.components_.shape[1],):
            raise ValueError(f"PCA mean/components disagree: {self.mean_.shape} "
                             f"vs {self.components_.shape}")

    def transform(self, values):
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.mean_.size:
            raise ValueError(f"PCA expected (*, {self.mean_.size}), got "
                             f"{values.shape}")
        return (values - self.mean_) @ self.components_.T


def _grad_fp_3d_project(d, rep_key, pca):
    """Project a loaded grad-fp pickle's fixed points into the 2-PC `pca` for the
    3D figure of representation `rep_key`. Returns
    (periods, proj_by_period, z_by_period, traj_by_period, n_stim):
      proj_by_period[v] : (batch, 2) x-y PCA coords of that period's fixed points
      z_by_period[v]    : (batch,) ideal cos-output target (cos θ in response,
                          else 0 — the task only demands an output in Response)
      traj_by_period[v] : (win_T, 2) exemplar (angle-0) within-period trajectory,
                          present only where the pickle saved it
      n_stim            : stimulus-color count (dense ring size)
    Pure data prep — the actual drawing lives in _draw_grad_fp_3d_row so several
    rules can share one figure. The projection/z dictionaries are keyed by probe
    so they cover both the period probes and the explicitly selected 3D
    overlays."""
    results = d["results"]
    periods, _ = _grad_fp_period_panels(results)
    drawn = periods + [n for p in periods
                       for n in _grad_fp_3d_overlay(p, results)]

    def _flat(arr):
        arr = np.asarray(arr, dtype=float)
        return arr.reshape(arr.shape[0], -1)

    n_stim = 1 + max(int(s) for v in drawn for s in np.asarray(results[v]["stim"]))
    # Dense stimulus angles (radians), indexed by each fixed point's `stim`. Fall
    # back to evenly-spaced trained directions if the pickle lacks dense angles.
    dense_angles = np.asarray(d.get("angles", []), dtype=float)
    # Response offset: the required saccade angle is the stimulus angle for a PRO
    # rule but the OPPOSITE (stim + π) for an ANTI rule — see delaygo_ in
    # mpn_tasks.py (response_locs = stim_locs+π when anti_response). So the ideal
    # cos-output target is cos θ for pro and cos(θ+π) = −cos θ for anti. Keying off
    # the pickle's own rule keeps the delaygo and delayanti panels each correct.
    resp_offset = np.pi if "anti" in str(d.get("rule", "")).lower() else 0.0

    def _target_cos(v, e):
        """Ideal cos-output target: cos(response angle) in the response period,
        else 0 (the task only demands an output during Response).

        The period comes from the entry's `input_period`, not from the probe name:
        an overlaid probe such as "longresponse_naiveseed" is solved under the
        response input but its `stim` is only a seed index, so its angle is taken
        from the reference point it LANDED on (ring_angle_idx) — the same source
        as its color — and a point that landed nowhere near the reference gets 0
        rather than a fabricated height."""
        stim = np.asarray(e["stim"], dtype=int)
        period = str(e.get("input_period", v))
        if "response" not in period.lower():
            return np.zeros(stim.shape[0], dtype=float)
        if e.get("stim_is_stimulus", True):
            idx, valid = stim, np.ones(stim.shape[0], dtype=bool)
        else:
            ring_idx, ring_dist = e.get("ring_angle_idx"), e.get("ring_dist")
            if ring_idx is None:
                return np.zeros(stim.shape[0], dtype=float)
            idx = np.asarray(ring_idx, dtype=int)
            valid = (np.asarray(ring_dist, dtype=float) <= _GRAD_FP_RING_TOL
                     if ring_dist is not None
                     else np.ones(idx.shape[0], dtype=bool))
        if dense_angles.size and int(idx.max()) < dense_angles.size:
            ang = dense_angles[idx]
        else:
            ang = 2.0 * np.pi * idx / max(n_stim, 1)
        return np.where(valid, np.cos(ang + resp_offset), 0.0)

    proj_by_period = {v: pca.transform(_flat(results[v][rep_key])) for v in drawn}
    z_by_period = {v: _target_cos(v, results[v]) for v in drawn}

    # Within-period RECORDED trajectory of the exemplar stimulus (how the state
    # moves and converges during each period), projected into the same basis.
    _TRAJ_STIM = _GRAD_FP_TRAJ_STIM
    _traj_field = {"fixed_M": "traj_M", "fixed_WM": "traj_WM",
                   "fixed_hidden": "traj_hidden"}.get(rep_key)
    traj_by_period = {}
    for v in periods:
        tr = results[v].get(_traj_field) if _traj_field else None
        # Only the exemplar stimulus's trajectory is saved (traj_stim); ensure it
        # matches _TRAJ_STIM so it lines up with the connector endpoints.
        if tr is not None and int(results[v].get("traj_stim", _TRAJ_STIM)) == _TRAJ_STIM:
            traj_by_period[v] = pca.transform(_flat(tr))   # (win_T, 2)

    return periods, proj_by_period, z_by_period, traj_by_period, n_stim


def _rotate_hidden_3d_content(rep_key, proj, traj):
    """For the hidden-state representation only, rotate the horizontal (PC1-PC2)
    content 90° about the z-axis. We rotate the DATA (both fixed-point `proj` and
    trajectory `traj`, each {period: (N, 2)}) rather than the camera azimuth, so
    the xyz axis box and labels stay in their original position and only the
    plotted content turns. Rotation preserves norms, so downstream shared limits
    are unaffected. Non-hidden representations are returned unchanged."""
    if rep_key != "fixed_hidden":
        return proj, traj
    rot = np.deg2rad(90.0)
    R = np.array([[np.cos(rot), -np.sin(rot)],
                  [np.sin(rot), np.cos(rot)]])
    proj = {v: xy @ R.T for v, xy in proj.items()}
    traj = {v: xy @ R.T for v, xy in traj.items()}
    return proj, traj


def _draw_grad_fp_3d_row(fig, results, periods, proj_by_period, z_by_period,
                         traj_by_period, n_stim, lim, zmax, n_rows, row_idx,
                         n_col, show_period_titles=True, row_label=None,
                         draw_periods=None, transpose=False,
                         pc_label=None, solid_candidates=False):
    """Draw one rule's per-period 3D panels into row `row_idx` of an
    (n_rows x n_col) subplot grid on `fig`, using precomputed projections. Shared
    x-y limit `lim` and symmetric z-limit `zmax` are passed in so that multiple
    rows/figures can use IDENTICAL axes (the two-task combined figure stacks
    delaygo over delayanti and shares both). `show_period_titles` prints the
    Context/Stimulus/… titles (typically only the top row); `row_label` writes a
    rotated label (e.g. the task rule) to the left of the row's first panel.

    `transpose` swaps what the grid's two directions mean. Default (False): this
    call fills ROW `row_idx` with the rule's periods, so periods run along x and
    each rule is a row — periods get the panel titles and the rule gets the side
    label. With True it fills COLUMN `row_idx` instead, so RULES run along x and
    periods run down y; the labels swap with the axes they name — the rule titles
    its column (top row only) and each period labels its row (first column only).
    `show_period_titles` is then unused: which labels appear follows from the
    panel's own position in the grid.

    `draw_periods` selects which periods get their OWN panel (defaults to all of
    `periods`). The state a period omitted from `draw_periods` ends in is still
    where the next drawn panel's trajectory starts — so e.g. the Stimulus panel
    can keep its fixation→stimulus trajectory even when the Context panel itself
    is not drawn.

    Unlike the 2D figures, which draw the whole battery marker-coded, the 3D
    panels use `_grad_fp_3d_overlay` to select a small, explicit probe subset,
    drawn in gray with the same circle marker and size as everything else. The
    dashed candidate-ring line and trajectory connector stay tied to the period's
    own probe, which is the only one the trial actually traversed."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (enables 3d projection)
    if draw_periods is None:
        draw_periods = periods

    # Angle-0 exemplar fixed point (x,y,z) per period, where the period's
    # trajectory is drawn to end.
    _TRAJ_STIM = _GRAD_FP_TRAJ_STIM
    angle0_pt = {}
    for v in periods:
        st = np.asarray(results[v]["stim"], dtype=int)
        idx = np.where(st == _TRAJ_STIM)[0]
        if idx.size:
            i0 = int(idx[0])
            angle0_pt[v] = (proj_by_period[v][i0, 0], proj_by_period[v][i0, 1],
                            float(z_by_period[v][i0]))
    # NB no per-stimulus trajectory color here: the path is drawn in black (see
    # the trajectory block below), not in its stimulus's color.

    for j, v in enumerate(draw_periods):
        # `row_idx` indexes the row normally, the COLUMN when transposed; `j` (the
        # period) indexes the other direction.
        cell = (j * n_col + row_idx if transpose else row_idx * n_col + j) + 1
        ax = fig.add_subplot(n_rows, n_col, cell, projection="3d")
        e = results[v]
        xy = proj_by_period[v]                       # (batch, 2)
        z = z_by_period[v]
        stim = np.asarray(e["stim"])
        # Faint z=0 reference plane (drawn first so the colored fixed points sit
        # on top; low alpha keeps it a shadow, not an occluder).
        _pg = np.array([[-lim, lim], [-lim, lim]])
        ax.plot_surface(_pg, _pg.T, np.zeros((2, 2)), color="0.5", alpha=0.12,
                        edgecolor="none", shade=False, zorder=0)
        good = _fixed_point_mask(e, xy.shape[0])
        # The two-task paper figures request solid candidates; their convergence
        # quality is reported by the dedicated residual/classification figures
        # instead of by hollow markers here. Other callers retain filled=strict
        # and hollow=over-threshold. In either case `good` remains authoritative
        # for the dashed ring, which connects strict fixed points only.
        _fp_style = dict(marker="o", s=14, fill=True, z=3)
        # Same 0.85 as everywhere else. It was briefly dropped to 0.55 to keep the
        # exemplar trajectory the subject of these panels, but the trajectory now
        # carries its own weight (black, bold, white-cased), so the fixed points do
        # not need to be faded to make room for it. Lower this to demote them again.
        _FP_ALPHA = 0.85
        # This period's own probe.
        shown_good = (np.ones(xy.shape[0], dtype=bool)
                      if solid_candidates else good)
        _scatter_grad_fp(ax, xy, _fp_style,
                         _grad_fp_3d_colors(v, e, stim, n_stim), shown_good,
                         z_vals=np.asarray(z, dtype=float), alpha=_FP_ALPHA)
        # Plus this period's added fixed points, in gray (Context: the ring-alike
        # memory-seeded ring; Response: the naive-seeded solve — see
        # _GRAD_FP_3D_OVERLAY_PROBES).
        for name in _grad_fp_3d_overlay(v, results):
            if name not in proj_by_period:      # not projected for this figure
                continue
            pe = results[name]
            pxy = proj_by_period[name]
            probe_good = (_fixed_point_mask(pe, pxy.shape[0])
                          if not solid_candidates
                          else np.ones(pxy.shape[0], dtype=bool))
            _scatter_grad_fp(ax, pxy, _fp_style,
                             _grad_fp_3d_colors(v, pe, np.asarray(pe["stim"]),
                                                n_stim),
                             probe_good,
                             z_vals=np.asarray(z_by_period[name], dtype=float),
                             alpha=_FP_ALPHA)
        # Connect strict fixed points into a stimulus-ordered candidate ring with
        # a thin dashed black line. This visualizes geometry only; it does not by
        # itself establish a continuous attractor. One representative point per
        # stimulus is ordered by stimulus index and closed into a loop.
        stim_int = stim.astype(int)
        z_arr = np.asarray(z, dtype=float)
        ring_pts = []
        for s in sorted(set(stim_int.tolist())):
            sel = (stim_int == s) & good
            if np.any(sel):
                ring_pts.append((xy[sel, 0].mean(), xy[sel, 1].mean(),
                                 z_arr[sel].mean()))
        if len(ring_pts) >= 2:
            rx = [p[0] for p in ring_pts] + [ring_pts[0][0]]
            ry = [p[1] for p in ring_pts] + [ring_pts[0][1]]
            rz = [p[2] for p in ring_pts] + [ring_pts[0][2]]
            ax.plot(rx, ry, rz, color="black", linewidth=0.45, linestyle="--",
                    alpha=0.45, zorder=2)
        # Exemplar-stimulus trajectory: it starts at the state the trial is in
        # when the period begins (the last recorded frame of the PREVIOUS period,
        # see _grad_fp_traj_start), follows the recorded within-period path, and
        # ends at THIS period's fixed point, the state the period's input leads
        # to. z sits at this period's level along the path; the leading segment
        # shows the jump from the previous period's z.
        tp = traj_by_period.get(v)
        if tp is not None and tp.shape[0] >= 1 and v in angle0_pt:
            p1 = angle0_pt[v]                                # this period's FP
            z_lvl = p1[2]                                    # current period z
            # Previous period = the one before `v` in the FULL period order (which
            # may be an undrawn fixation panel), so the first DRAWN panel still
            # gets its incoming trajectory.
            p0 = _grad_fp_3d_traj_start(results, periods, v, traj_by_period,
                                        z_by_period)
            if p0 is None:
                # FIRST period (or no trajectory saved for the one before): there
                # is no earlier state to come from, so start at the first RECORDED
                # frame rather than skipping the panel — one panel in four with no
                # path at all reads as an omission.
                p0 = (float(tp[0, 0]), float(tp[0, 1]), z_lvl)
            pts = np.column_stack([
                np.concatenate([[p0[0]], tp[:, 0], [p1[0]]]),
                np.concatenate([[p0[1]], tp[:, 1], [p1[1]]]),
                np.concatenate([[p0[2]], np.full(tp.shape[0], z_lvl), [p1[2]]]),
            ])
            # BLACK and BOLD, over a white casing. Black is the one ink that no
            # stimulus hue can be confused with (the old stimulus-0 red was the
            # same hue as the fixed points the path runs between, so the line read
            # as part of the ring); the casing is what keeps it legible where it
            # crosses the markers, since 3D zorder is advisory at best.
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="white", linewidth=4.6,
                    alpha=0.95, solid_capstyle="round", zorder=4)
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="black", linewidth=2.4,
                    solid_capstyle="round", zorder=5)

            # START: a cross. END: a bold arrowhead — so the two ends are told
            # apart by SHAPE, and the direction of travel is on the figure rather
            # than in the caption.
            # All of the arrow geometry is done in units of the DRAWN BOX, not in
            # data units. x/y are PCA units while z is output cos θ, and their
            # half-ranges differ by up to ~35x (raw M: lim 38 vs zmax 1.1), so a
            # length taken from `lim` and applied to a direction with any z
            # component overshoots the z axis by hundreds of percent and the arrow
            # shoots off the panel. Normalizing per axis makes the arrow a fixed
            # fraction of the box whatever the representation's scale.
            axis_half = np.array([lim, lim, zmax], dtype=float)
            pts_n = pts / axis_half
            seg_len = np.linalg.norm(np.diff(pts_n, axis=0), axis=1)
            total = float(seg_len.sum())
            if total > 1e-9:
                cum = np.concatenate([[0.0], np.cumsum(seg_len)])
                # Approach direction from 85% of the ARC LENGTH, not from the last
                # segment: these paths cover most of their distance in the first
                # few steps and then creep, so the final segment alone can point
                # almost anywhere.
                i_b = int(np.clip(np.searchsorted(cum, 0.85 * total),
                                  0, len(pts) - 2))
                j, d_n = i_b, pts_n[-1] - pts_n[i_b]
                while float(np.linalg.norm(d_n)) < 1e-9 and j > 0:
                    j -= 1
                    d_n = pts_n[-1] - pts_n[j]
                nrm = float(np.linalg.norm(d_n))
                if nrm > 1e-9:
                    # 20% of the box, but never longer than the path it terminates,
                    # so a barely-moving path (the delay one) does not sprout an
                    # arrow bigger than itself.
                    d = (d_n / nrm) * min(0.20, 0.9 * total) * axis_half
                    ax.quiver(pts[-1, 0] - d[0], pts[-1, 1] - d[1],
                              pts[-1, 2] - d[2], d[0], d[1], d[2],
                              color="black", arrow_length_ratio=0.62,
                              linewidth=2.4, zorder=6)
            # Start cross, over its own white casing for the same reason as the path.
            for _c, _s, _lw in (("white", 78, 3.8), ("black", 56, 2.0)):
                ax.scatter([pts[0, 0]], [pts[0, 1]], [pts[0, 2]], color=_c,
                           marker="x", s=_s, linewidth=_lw, zorder=6)
        # Titles name whichever quantity runs along x: the period normally, the
        # task rule when transposed (and then only above the grid's first row).
        if transpose:
            if j == 0 and row_label is not None:
                ax.set_title(row_label, fontsize=11, pad=-6)
        elif show_period_titles:
            ax.set_title(_period_display(e.get("period_title", v)), fontsize=11, pad=-6)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-zmax, zmax)
        # Force the drawn box to a cube so all three axes have equal on-screen
        # length (overrides matplotlib's default 4:4:3 box aspect); the data
        # ranges still differ per axis, this only equalizes the visual box.
        ax.set_box_aspect((1, 1, 1))
        # No tick labels, so pull the axis labels in tight against each axis.
        # `pc_label` names which period supplied the shared x-y PCA basis. The
        # same basis is used by every panel, so the axis label records that
        # provenance explicitly (for example, "Stimulus PC1").
        _pc = f"{pc_label} " if pc_label else ""
        ax.set_xlabel(f"{_pc}PC1", fontsize=7, labelpad=-15)
        ax.set_ylabel(f"{_pc}PC2", fontsize=7, labelpad=-15)
        # z-axis label on EVERY panel, same small size/tight pad as x & y (was a
        # single larger shared label on the rightmost panel only).
        ax.set_zlabel("Output cos θ", fontsize=7, labelpad=-15)
        # Side label, just to the left of the leftmost panel (a small negative x
        # keeps it close to the 3D box rather than far out): it names whichever
        # quantity runs down y — the task rule normally, the PERIOD when transposed,
        # and then only on the grid's first column.
        _side = (_period_display(e.get("period_title", v)) if transpose else row_label)
        if (row_idx == 0 if transpose else j == 0) and _side is not None:
            ax.text2D(-0.10, 0.5, _side, transform=ax.transAxes,
                      rotation=90, va="center", ha="right", fontsize=11)
        # Hide numeric tick labels on all three axes (keep the tick marks).
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.tick_params(axis="both", labelsize=8, pad=-2)
        ax.view_init(elev=18, azim=-60)
        # Remove the grey background panes and gridlines.
        ax.grid(False)
        for _pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            _pane.pane.set_visible(False)


def _render_grad_fixed_points_3d(d, rep_key, out_path, basis=None, solid_candidates=None):
    """Single-rule 3D grad fixed-point figure (one row of period panels) from an
    already-loaded pickle dict `d`: the x-y plane is a memory-period PCA of the
    fixed points, and the z-axis is the TARGET (expected) cos-output for each
    fixed point's stimulus, cos θ. z is ~0 for context/stimulus/memory and equals
    cos θ only in the Response panel — the ring lifts off the z=0 plane only
    there.

    `basis`: an optional stored 2-component PCA to project into. When None (the
    normal one-task path), load this pickle's saved memory-period basis. A supplied
    basis is used by the vanilla-RNN control so it can share the MPN coordinates.
    `solid_candidates`: draw every candidate solid (True) or only the strict fixed
    points, the rest hollow (False); None takes ONETASK_GRAD_FP_3D_SOLID_CANDIDATES."""
    if solid_candidates is None:
        solid_candidates = ONETASK_GRAD_FP_3D_SOLID_CANDIDATES
    _ensure_out_dir()
    results = d["results"]
    periods = list(results.keys())
    if not periods:
        print("  Skipped: no periods in grad fixed-point pickle.")
        return
    if any(results[v].get(rep_key) is None for v in periods):
        print(f"  Skipped '{rep_key}': not in pickle "
              f"(re-run one_task_analysis.py to add it).")
        return

    pc_label = None
    if basis is None:
        basis_period = "longdelay"
        basis = _load_period_grad_fp_basis(d, rep_key, period=basis_period)
        if basis is None:
            return
        pc_label = _period_display(
            results[basis_period].get("period_title", basis_period))

    periods, proj, zc, traj, n_stim = _grad_fp_3d_project(d, rep_key, basis)
    # Rotate the hidden-state content 90° (see _rotate_hidden_3d_content); a no-op
    # for the modulation / eff-modulation representations.
    proj, traj = _rotate_hidden_3d_content(rep_key, proj, traj)

    # Limits span exactly what the panels draw: the period probes plus the
    # overlaid ones the 3D figures keep (_GRAD_FP_3D_OVERLAY_PROBES).
    drawn_3d = [v for p in periods
                for v in [p] + _grad_fp_3d_overlay(p, results)
                if v in proj]
    lim = max(np.abs(np.vstack([proj[v] for v in drawn_3d])).max() * 1.08, 1e-9)
    zmax = max(np.abs(np.concatenate([zc[v].ravel() for v in drawn_3d])).max() * 1.1,
               1e-6)

    n_col = len(periods)
    # Compact panels: no tick labels, so each panel can be small and packed close.
    fig = plt.figure(figsize=(1.8 * n_col, 1.8))
    _draw_grad_fp_3d_row(fig, results, periods, proj, zc, traj, n_stim, lim, zmax,
                         n_rows=1, row_idx=0, n_col=n_col,
                         show_period_titles=True, row_label=None,
                         pc_label=pc_label, solid_candidates=solid_candidates)
    # Per-panel z-labels now (no shared right-margin label), so use full width.
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.92, wspace=0.12)
    _save_fig(fig, out_path)


def _plot_onetask_grad_fixed_points_3d(rep_key, out_name):
    """One-task wrapper: load the single-task grad-fp pickle and render `rep_key`
    in 3D."""
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"fixed_points_grad_{ONETASK_ANAME}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d is None:
        return
    _render_grad_fixed_points_3d(d, rep_key, OUT_DIR / out_name)


def plot_onetask_grad_fixed_points_3d():
    """
    3D versions of the gradient fixed-point figures: x-y = shared delay-period
    PCA of the fixed points, z = the target cos-output of each point's stimulus
    (response cos θ), 0 except in the response period. One figure per
    representation:
      onetask_grad_fixed_points_3d_modulation.png
      onetask_grad_fixed_points_3d_emodulation.png
      onetask_grad_fixed_points_3d_hidden.png
    Reads fixed_points_grad_{aname}.pkl. Every candidate is drawn solid when
    ONETASK_GRAD_FP_3D_SOLID_CANDIDATES is True (the default; convergence is
    reported by onetask_interp_fixed_points and
    onetask_fixed_point_classification), else only the strict fixed points.
    """
    _plot_onetask_grad_fixed_points_3d("fixed_M", "onetask_grad_fixed_points_3d_modulation.png")
    _plot_onetask_grad_fixed_points_3d("fixed_WM", "onetask_grad_fixed_points_3d_emodulation.png")
    _plot_onetask_grad_fixed_points_3d("fixed_hidden", "onetask_grad_fixed_points_3d_hidden.png")


def plot_onetask_rnn_fixed_points_3d():
    """
    3D hidden-state fixed points of the single-task VANILLA RNN — the control for
    onetask_grad_fixed_points_3d_hidden, drawn by the same renderer so the two can
    be laid side by side: x-y = delay-period PCA of h*, z = the ideal cos-output
    target (0 outside Response), points colored by stimulus direction.

    The RNN has no modulation matrix, so `fixed_hidden` is its ONLY representation
    — there is no modulation/eff-modulation counterpart to draw.

      onetask_rnn_fixed_points_3d_hidden.png
    Reads onetask_rnn/{aname}/fixed_points_hidden_{aname}.pkl.
    """
    pkl_path = (ONETASK_RNN_DIR / ONETASK_RNN_ANAME
                / f"fixed_points_hidden_{ONETASK_RNN_ANAME}.pkl")
    d = _load_pkl_or_skip(pkl_path, "Run one_task/one_task_rnn_analysis.py first.")
    if d is None:
        return
    _render_grad_fixed_points_3d(
        d, "fixed_hidden", OUT_DIR / "onetask_rnn_fixed_points_3d_hidden.png")


def _render_interp_fixed_points(d, out_path, n_trained=ONETASK_N_STIM,
                                period="longdelay", src_name=""):
    """Continuous-attractor probe from an already-loaded pickle dict `d`. Shared
    by the one-task and two-task interp figures.

    Two panels (for the delay period by default):
      left  — fixed-point candidates in a 2-PC PCA of the solved M*, colored by
              stimulus angle. Strict candidates are filled, approximate ones are
              hollow, and failed solves use x markers. Connecting segments are
              solid only when both endpoints are strict.
      right — leak-normalized relative residual versus angle (log y), with the
              strict and approximate thresholds. Uniformly below the strict line
              means every angle is stationary at the requested precision.
    `n_trained` sets how many dashed trained-direction guide lines to draw;
    `src_name` names the pickle in the skip message."""
    _ensure_out_dir()
    angles = np.asarray(d.get("angles", []), dtype=float)
    results = d.get("results", {})
    if period not in results or angles.size == 0:
        print(f"  Skipped: period '{period}' or dense angles not in "
              f"{src_name} (re-run the analysis).")
        return
    e = results[period]
    fixed = np.asarray(e["fixed_M"], dtype=float)
    n = len(angles)
    # Prefer the leak-normalized residual, whose scale is comparable across
    # modulation time constants. Reconstruct it from a legacy raw residual when
    # the pickle records its leak; only truly old files remain on the raw scale.
    rel_step = e.get("rel_step_undamped")
    normalized = rel_step is not None
    if rel_step is None and e.get("rel_step") is not None:
        rel_step = np.asarray(e["rel_step"], dtype=float)
        if e.get("leak") is not None:
            rel_step = rel_step / max(float(e["leak"]), 1e-12)
            normalized = True
    if rel_step is None:
        step_norm = np.sqrt(2.0 * np.asarray(e["final_speeds"], dtype=float))
        m_norm = np.maximum(np.linalg.norm(fixed.reshape(n, -1), axis=1), 1e-12)
        rel_step = step_norm / m_norm
    rel_step = np.asarray(rel_step, dtype=float)
    if normalized:
        rel_tol = float(e.get(
            "rel_tol_undamped", d.get("rel_tol_undamped", 1e-2)))
        approx_tol = float(e.get(
            "approx_rel_tol_undamped",
            d.get("approx_rel_tol_undamped", 5e-2)))
    else:
        rel_tol = float(e.get("rel_tol", d.get("rel_tol", 0.05)))
        approx_tol = float(e.get("approx_rel_tol", 5.0 * rel_tol))
    if approx_tol < rel_tol:
        raise ValueError("approximate residual threshold must be >= strict threshold")
    finite = np.isfinite(rel_step)
    strict = finite & (rel_step <= rel_tol)
    approximate = finite & (rel_step > rel_tol) & (rel_step <= approx_tol)
    failed = ~(strict | approximate)

    record = _load_fixed_point_pca_record(d, "fixed_M", period)
    if record is None:
        return
    proj = np.asarray(record["fit_projection"], dtype=float)
    if proj.shape != (n, 2):
        raise ValueError("Saved dense-angle PCA projection does not match the stimulus grid")

    # Color each angle by its position on the ring (continuous rainbow ramp).
    cols = [stim_color(k, n) for k in range(n)]

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.4),
                            gridspec_kw={"wspace": 0.35})

    # Left: candidates in PCA, connected in angle order. A segment is solid only
    # when both endpoints pass the strict residual criterion; approximate and
    # failed portions cannot silently complete an apparently strict ring.
    ax = axs[0]
    for i in range(n):
        j = (i + 1) % n
        linestyle = "-" if strict[i] and strict[j] else "--"
        ax.plot(proj[[i, j], 0], proj[[i, j], 1], linestyle,
                color="0.7", linewidth=0.8, alpha=0.6, zorder=1)
    for i in range(n):
        if strict[i]:
            ax.scatter(proj[i, 0], proj[i, 1], color=cols[i], s=30,
                       edgecolor="none", zorder=3)
        elif approximate[i]:
            ax.scatter(proj[i, 0], proj[i, 1], facecolor="none", edgecolor=cols[i],
                       s=30, linewidth=1.1, zorder=3)
        else:
            ax.scatter(proj[i, 0], proj[i, 1], color=cols[i], marker="x",
                       s=32, linewidth=1.1, zorder=3)
    ax.set_xlabel("Candidate PC1", fontsize=10)
    ax.set_ylabel("Candidate PC2", fontsize=10)
    ax.set_title("Fixed-point candidates\n"
                 f"{strict.sum()} strict / {approximate.sum()} approximate / "
                 f"{failed.sum()} failed", fontsize=10)
    quality_handles = [
        mpl.lines.Line2D([], [], marker="o", linestyle="None", color="0.3",
                         markerfacecolor="0.3", markeredgecolor="none",
                         label="Strict"),
        mpl.lines.Line2D([], [], marker="o", linestyle="None", color="0.3",
                         markerfacecolor="none", markeredgecolor="0.3",
                         label="Approximate"),
        mpl.lines.Line2D([], [], marker="x", linestyle="None", color="0.3",
                         label="Failed"),
    ]
    _legend(ax, handles=quality_handles, fontsize=7, loc="best", frameon=False)
    ax.set_aspect("equal")   # so a ring reads as circular, not stretched
    ax.spines[["top", "right"]].set_visible(False)

    # Right: normalized residual vs angle (continuity diagnostic). Mark the
    # trained angles and both quality thresholds.
    ax = axs[1]
    deg = np.degrees(angles)
    ax.plot(deg, rel_step, "-", color="0.65", linewidth=0.8, zorder=1)
    quality_specs = (
        (strict, "#009E73", "o", f"Strict ({strict.sum()})"),
        (approximate, "#E69F00", "o",
         f"Approximate ({approximate.sum()})"),
        (failed, "#D55E00", "x", f"Failed ({failed.sum()})"),
    )
    for mask, color, marker, label in quality_specs:
        visible = mask & finite
        if np.any(visible):
            scatter_kw = {"edgecolor": "none"} if marker == "o" else {}
            ax.scatter(deg[visible], rel_step[visible], s=14, color=color,
                       marker=marker, linewidth=0.8, label=label, zorder=3,
                       **scatter_kw)
    # Dashed lines at the trained ring directions — only when few enough to be
    # legible (a dense/`morestimulus` run has too many to mark).
    if n_trained <= 16:
        for k in range(n_trained):
            ax.axvline(360.0 * k / n_trained, color="0.8", lw=0.6,
                       linestyle="--", zorder=0)
    ax.axhline(rel_tol, color="#374151", lw=1.0, linestyle="-",
               label=f"Strict threshold = {rel_tol:g}", zorder=2)
    ax.axhline(approx_tol, color="#6B7280", lw=1.0, linestyle="--",
               label=f"Approx. threshold = {approx_tol:g}", zorder=2)
    ax.set_yscale("log")
    ax.set_xlabel("Stimulus angle (deg)", fontsize=10)
    ylabel = (r"Normalized relative step"
              if normalized else r"Relative step  $\|F(M^*)-M^*\|/\|M^*\|$")
    ax.set_ylabel(ylabel, fontsize=9)
    _dash_note = (f"\n(dashed = {n_trained} trained dirs)"
                  if n_trained <= 16 else "")
    metric_title = "Normalized residual" if normalized else "Relative step"
    ax.set_title(f"{metric_title} vs angle{_dash_note}", fontsize=9)
    _legend(ax, fontsize=7, loc="best")
    ax.spines[["top", "right"]].set_visible(False)

    # (equal-aspect left panel is incompatible with tight_layout; bbox_inches on
    # save handles trimming.)
    _save_fig(fig, out_path)


def plot_onetask_interp_fixed_points(period="longdelay"):
    """One-task continuous-attractor probe. Reads the shared
    fixed_points_grad_{aname}.pkl (written by one_task_analysis.py's
    _solve_period_modulation_fixed_points) and renders it."""
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"fixed_points_grad_{ONETASK_ANAME}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d is None:
        return
    _render_interp_fixed_points(d, OUT_DIR / "onetask_interp_fixed_points.png",
                                n_trained=ONETASK_N_STIM, period=period,
                                src_name=pkl_path.name)


def _render_fixed_point_stability(d, out_path, n_trained=ONETASK_N_STIM):
    """Linear-stability spectrum of the gradient fixed points, per period, from an
    already-loaded one-task pickle dict `d`. Reads the Jacobian eigenvalues saved
    in the grad-fp pickle (written by the stability pass in
    core/grad_fixed_points.py). Candidates that fail the strict fixed-point
    residual criterion are excluded from both rows. Two rows:

      top  — leading Jacobian eigenvalues of F(M*) in the COMPLEX PLANE, one panel
             per period, colored by stimulus angle, with the unit circle. As a
             discrete map: points inside the circle are contracting, outside are
             expanding; an eigenvalue sitting AT (1, 0) is a marginal/neutral
             direction and a necessary, but not sufficient, ring-attractor sign.
      bottom — spectral radius ρ = max|λ| vs stimulus angle, per period, with the
             ρ = 1 stability line. For a converged fixed point, ρ < 1 means
             locally attracting.

    `n_trained` sets how many dashed trained-direction guide lines to draw.
    Skips gracefully if the pickle predates the stability pass.
    """
    _ensure_out_dir()
    results = d.get("results", {})
    periods = list(results.keys())
    if not periods or any(results[v].get("eigenvalues") is None for v in periods):
        print("  Skipped: 'eigenvalues' not in pickle "
              "(re-run the analysis to add the stability pass).")
        return

    angles = np.asarray(d.get("angles", []), dtype=float)
    deg = np.degrees(angles) if angles.size else None
    marg_tol = _fixed_point_marginal_tol(results[periods[0]])
    n_col = len(periods)

    # Stimulus color count (dense ring); eigenvalues share the stimulus of their
    # fixed point.
    n_stim = 1 + max(int(s) for v in periods for s in np.asarray(results[v]["stim"]))

    theta = np.linspace(0, 2 * np.pi, 200)
    fig, axs = plt.subplots(2, n_col, figsize=(2.6 * n_col, 5.0), squeeze=False)

    for j, v in enumerate(periods):
        e = results[v]
        eig = np.asarray(e["eigenvalues"])              # (batch, k) complex
        stim = np.asarray(e["stim"])
        rad = np.asarray(e["spectral_radius"], dtype=float)
        is_fixed = _fixed_point_mask(e, rad.size)

        # ── Top row: eigenvalues in the complex plane ────────────────────────
        ax = axs[0][j]
        ax.plot(np.cos(theta), np.sin(theta), "-", color="0.7", lw=0.8, zorder=1)
        ax.axhline(0, color="0.85", lw=0.5, zorder=0)
        ax.axvline(0, color="0.85", lw=0.5, zorder=0)
        for i in np.flatnonzero(is_fixed):
            col = stim_color(int(stim[i]), n_stim)
            ax.scatter(eig[i].real, eig[i].imag, color=col, s=6, alpha=0.6,
                       edgecolor="none", zorder=3)
        ax.set_title(_period_display(e.get("period_title", v)), fontsize=11)
        ax.set_aspect("equal")
        ax.set_xlabel("Re(λ)", fontsize=9)
        if j == 0:
            ax.set_ylabel("Im(λ)", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)

        # ── Bottom row: spectral radius vs stimulus angle ────────────────────
        ax = axs[1][j]
        x = deg if deg is not None and deg.size == rad.size else np.arange(rad.size)
        ax.plot(x[is_fixed], rad[is_fixed], "-o", color=c_vals[0],
                markersize=3, zorder=3)
        ax.axhline(1.0, color=c_vals[3], lw=1.0, zorder=2,
                   label="ρ = 1")
        # Shade the marginal band [1-tol, 1+tol].
        ax.axhspan(1.0 - marg_tol, 1.0 + marg_tol, color="0.85", alpha=0.5, zorder=0)
        if deg is not None and n_trained <= 16:
            for kk in range(n_trained):
                ax.axvline(360.0 * kk / n_trained, color="0.9", lw=0.5,
                           linestyle="--", zorder=0)
        ax.set_xlabel("Stimulus angle (deg)" if deg is not None else "Stimulus index",
                      fontsize=9)
        if j == 0:
            ax.set_ylabel(r"Spectral radius  $\rho=\max|\lambda|$", fontsize=9)
            _legend(ax, fontsize=7, loc="best")
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_onetask_fixed_point_stability():
    """One-task linear-stability spectrum. Reads the Jacobian eigenvalues saved
    in fixed_points_grad_{aname}.pkl and renders them."""
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"fixed_points_grad_{ONETASK_ANAME}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d is None:
        return
    _render_fixed_point_stability(
        d, OUT_DIR / "onetask_fixed_point_stability.png", n_trained=ONETASK_N_STIM)


# Stable / marginal / unstable colors use a colorblind-safe Okabe-Ito subset;
# gray remains the natural visual middle for the near-neutral marginal class.
_FP_CLASS_COLORS = {
    "stable": "#009E73",
    "marginal": "#9CA3AF",
    "unstable": "#D55E00",
    "approximate": "#56B4E9",
    "unconverged": "#E69F00",
}


def _fixed_point_classification_counts(entry):
    """Return counts with the approximate-residual band represented explicitly.

    New classification pickles already contain this category. For older ones,
    reconstruct it from the saved normalized residual without changing the file
    on disk. The strict and approximate defaults mirror core.grad_fixed_points.
    """
    counts = dict(entry.get("counts", {}))
    if "approximate" in counts:
        return counts
    residual = entry.get("rel_step_undamped")
    if residual is None:
        counts["approximate"] = 0
        return counts
    residual = np.asarray(residual, dtype=float)
    strict_tol = float(entry.get("rel_tol_undamped", 1e-2))
    approx_tol = float(entry.get("approx_rel_tol_undamped", 5e-2))
    finite = np.isfinite(residual)
    counts["approximate"] = int(np.sum(
        finite & (residual > strict_tol) & (residual <= approx_tol)))
    counts["unconverged"] = int(np.sum(
        ~finite | (residual > approx_tol)))
    return counts

_STABILITY_PHASE_ORDER = {
    "longfixation": 0,
    "longstimulus": 1,
    "longdelay": 2,
    "longresponse": 3,
}
_STABILITY_PHASE_LABELS = {
    "longfixation": "Context",
    "longstimulus": "Stimulus",
    "longdelay": "Memory",
    "longresponse": "Response",
}
_STABILITY_PROBE_SUFFIXES = (
    ("_memseed", "Memory seed", 1),
    ("_trajseed", "Trajectory seed", 2),
    ("_naiveseed", "Naive seed", 3),
)


def _stability_condition_parts(period, entry=None):
    """Return sortable group/phase metadata and a compact display label."""
    base, group, group_order = period, "Task epoch", 0
    for suffix, candidate_group, candidate_order in _STABILITY_PROBE_SUFFIXES:
        if period.endswith(suffix):
            base = period[:-len(suffix)]
            group, group_order = candidate_group, candidate_order
            break
    raw_title = ((entry or {}).get("period_title", base))
    phase = _STABILITY_PHASE_LABELS.get(base, _period_display(raw_title))
    # Saved probe titles may already include the seed description. Derive the
    # phase from the canonical key so the grouped y labels stay short.
    if group_order:
        phase = _STABILITY_PHASE_LABELS.get(base, _period_display(base))
    return group_order, _STABILITY_PHASE_ORDER.get(base, 99), group, phase


def _ordered_stability_periods(per_period):
    return sorted(
        per_period,
        key=lambda period: (*_stability_condition_parts(
            period, per_period[period])[:2], period),
    )


def _stability_condition_label(period, entry=None):
    _, _, group, phase = _stability_condition_parts(period, entry)
    return f"{group} · {phase}"


def _fixed_point_class(radius, tol):
    """Classify spectral radii with the same thresholds as the analysis."""
    radius = np.asarray(radius, dtype=float)
    classes = np.full(radius.shape, "marginal", dtype=object)
    classes[radius < 1.0 - tol] = "stable"
    classes[radius > 1.0 + tol] = "unstable"
    return classes


def _render_twotask_fixed_point_stability(d, out_path, rule,
                                           n_trained=TWOTASK_N_STIM):
    """Compact two-task stability diagnostic.

    The four task epochs retain eigenvalue-plane panels. All task epochs and
    initialization probes are then aligned as rows of one spectral-radius
    heatmap, replacing the former 2-by-N strip whose eleven narrow columns were
    difficult to compare.
    """
    _ensure_out_dir()
    results = d.get("results", {})
    periods = _ordered_stability_periods(results)
    if not periods or any(results[v].get("eigenvalues") is None for v in periods):
        print("  Skipped: 'eigenvalues' not in pickle "
              "(re-run the analysis to add the stability pass).")
        return

    main_periods = [v for v in periods
                    if _stability_condition_parts(v, results[v])[0] == 0]
    if not main_periods:
        print("  Skipped: no task-epoch stability entries in pickle.")
        return

    tol = _fixed_point_marginal_tol(results[periods[0]])
    max_stim = max(
        int(np.max(np.asarray(results[v]["stim"], dtype=int)))
        for v in periods
    )
    n_stim = max_stim + 1
    radius_grid = np.full((len(periods), n_stim), np.nan, dtype=float)
    for row, period in enumerate(periods):
        entry = results[period]
        stim = np.asarray(entry["stim"], dtype=int)
        radius = np.asarray(entry["spectral_radius"], dtype=float)
        is_fixed = _fixed_point_mask(entry, radius.size)
        for stimulus in np.unique(stim):
            selected = (stim == stimulus) & is_fixed & np.isfinite(radius)
            if np.any(selected):
                # If a future run stores several magnitudes for one direction,
                # show the least-stable fixed point rather than hiding it in an
                # average.
                radius_grid[row, stimulus] = np.max(radius[selected])

    all_eigenvalues = [
        np.asarray(results[v]["eigenvalues"])
        for v in main_periods
    ]
    finite_eigenvalues = np.concatenate([
        eig[np.isfinite(eig)] for eig in all_eigenvalues
    ])
    eig_extent = max(1.08, float(np.max(np.abs(finite_eigenvalues))) * 1.05)

    fig = plt.figure(figsize=(7.4, 6.2))
    grid = fig.add_gridspec(
        2, len(main_periods), height_ratios=(1.0, 1.45),
        hspace=0.42, wspace=0.30)
    theta = np.linspace(0.0, 2.0 * np.pi, 256)

    for col, period in enumerate(main_periods):
        entry = results[period]
        eig = np.asarray(entry["eigenvalues"])
        radius = np.asarray(entry["spectral_radius"], dtype=float)
        is_fixed = _fixed_point_mask(entry, radius.size)
        classes = _fixed_point_class(radius, tol)
        ax = fig.add_subplot(grid[0, col])

        # Remaining modes recede; the leading-|lambda| mode carries the actual
        # fixed-point verdict and receives the semantic class color.
        if eig.shape[1] > 1:
            other = eig[is_fixed, 1:].reshape(-1)
            ax.scatter(other.real, other.imag, s=5, color="#CBD5E1",
                       alpha=0.28, edgecolor="none", rasterized=True, zorder=1)
        leading = eig[:, 0]
        for class_name in ("stable", "marginal", "unstable"):
            selected = is_fixed & (classes == class_name)
            if np.any(selected):
                ax.scatter(leading[selected].real, leading[selected].imag,
                           s=14, color=_FP_CLASS_COLORS[class_name], alpha=0.85,
                           edgecolor="white", linewidth=0.25, zorder=3)

        ax.plot(np.cos(theta), np.sin(theta), color="#374151", lw=0.9, zorder=2)
        ax.plot((1.0 + tol) * np.cos(theta), (1.0 + tol) * np.sin(theta),
                color="#D55E00", lw=0.65, ls="--", alpha=0.65, zorder=2)
        ax.axhline(0, color="0.88", lw=0.5, zorder=0)
        ax.axvline(0, color="0.88", lw=0.5, zorder=0)
        ax.set_xlim(-eig_extent, eig_extent)
        ax.set_ylim(-eig_extent, eig_extent)
        ax.set_aspect("equal")
        _, _, _, phase = _stability_condition_parts(period, entry)
        ax.set_title(phase, fontsize=9.5)
        ax.set_xlabel(r"Re($\lambda$)", fontsize=8)
        if col == 0:
            ax.set_ylabel(r"Im($\lambda$)", fontsize=8)
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=6.5, length=2)
        ax.spines[["top", "right"]].set_visible(False)

    heat_ax = fig.add_subplot(grid[1, :])
    finite_radius = radius_grid[np.isfinite(radius_grid)]
    vmin = min(1.0 - tol, float(np.min(finite_radius)))
    vmax = max(1.0 + tol, float(np.max(finite_radius)))
    norm = mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
    cmap = mpl.colormaps["RdBu_r"].copy()
    cmap.set_bad("#F3F4F6")
    image = heat_ax.imshow(
        radius_grid, aspect="auto", interpolation="nearest", cmap=cmap,
        norm=norm, extent=(0.0, 360.0, len(periods), 0.0))

    heat_ax.set_yticks(np.arange(len(periods)) + 0.5)
    heat_ax.set_yticklabels([
        _stability_condition_label(v, results[v]) for v in periods
    ], fontsize=7.5)
    heat_ax.set_xticks([0, 90, 180, 270, 360])
    heat_ax.set_xlabel("Stimulus angle (deg)", fontsize=9)
    heat_ax.set_ylabel("Condition", fontsize=9)
    heat_ax.tick_params(axis="x", labelsize=7)
    if n_trained <= 16:
        for direction in range(n_trained):
            heat_ax.axvline(360.0 * direction / n_trained, color="white",
                            lw=0.45, ls=":", alpha=0.75)

    previous_group = _stability_condition_parts(periods[0], results[periods[0]])[0]
    for row, period in enumerate(periods[1:], start=1):
        group = _stability_condition_parts(period, results[period])[0]
        if group != previous_group:
            heat_ax.axhline(row, color="white", lw=2.0)
        previous_group = group
    heat_ax.spines[["top", "right"]].set_visible(False)
    cbar = fig.colorbar(image, ax=heat_ax, fraction=0.025, pad=0.02)
    cbar.set_label(r"Spectral radius $\rho$", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    for threshold in (1.0 - tol, 1.0, 1.0 + tol):
        if vmin <= threshold <= vmax:
            cbar.ax.axhline(threshold, color="black", lw=0.55,
                            ls="-" if threshold == 1.0 else "--")

    handles = [
        mpl.lines.Line2D([], [], marker="o", linestyle="", markersize=5,
                         color=_FP_CLASS_COLORS[name], label=name.capitalize())
        for name in ("stable", "marginal", "unstable")
    ]
    handles.append(mpl.lines.Line2D([], [], marker="o", linestyle="",
                                    markersize=4, color="#CBD5E1",
                                    label="Other eigenmodes"))
    if SHOW_LEGEND:
        fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
                   fontsize=7.5, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"{_TASK_DISPLAY.get(rule, rule)} fixed-point stability",
                 fontsize=11, y=0.995)
    fig.subplots_adjust(left=0.18, right=0.94, top=0.88, bottom=0.09)
    _save_fig(fig, out_path)


def _draw_classification_bars(ax, per_period, class_names, add_legend=True):
    """Draw a per-period stacked bar of stable / marginal / unstable fixed-point
    counts onto `ax` (segments colored by _FP_CLASS_COLORS). `per_period` maps a
    period key -> {"period_title", "counts": {class: n}}. Used by the one-task
    classification figure."""
    periods = list(per_period.keys())
    titles = [_period_display(per_period[v].get("period_title", v)) for v in periods]
    x = np.arange(len(periods))
    bottom = np.zeros(len(periods))
    for cname in class_names:
        counts = np.array([per_period[v]["counts"].get(cname, 0) for v in periods],
                          dtype=float)
        ax.bar(x, counts, bottom=bottom, width=0.7,
               color=_FP_CLASS_COLORS.get(cname, "0.5"), label=cname,
               edgecolor="white", linewidth=0.4)
        bottom += counts
    ax.set_xticks(x)
    ax.set_xticklabels(titles, rotation=20, ha="right", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    if add_legend:
        _legend(ax, fontsize=7, frameon=True, loc="upper right",
                ncol=len(class_names))


def _render_fixed_point_classification(d, out_path):
    """Per-period stacked-bar count of stable / marginal / unstable fixed points,
    from the classification pickle written by
    one_task_analysis.classify_fixed_point_stability. One bar per trial period; the
    bar segments are the class counts over the dense stimulus grid (converged
    points only). A compact 'result' view of the stability verdict, complementary
    to the eigenvalue/spectral-radius spectrum figure."""
    _ensure_out_dir()
    per_period = d.get("per_period", {})
    class_names = d.get("class_names", ["stable", "marginal", "unstable"])
    if not per_period:
        print("  Skipped: no periods in classification pickle.")
        return

    fig, ax = plt.subplots(figsize=(1.1 * len(per_period) + 1.2, 2.6))
    _draw_classification_bars(ax, per_period, class_names)
    ax.set_ylabel("Fixed-point count", fontsize=9)
    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_onetask_fixed_point_classification():
    """One-task fixed-point stability classification: per-period stable / marginal
    / unstable counts. Reads fixed_point_classification_{aname}.pkl written by
    one_task_analysis.classify_fixed_point_stability."""
    pkl_path = ONETASK_DIR / ONETASK_ANAME / f"fixed_point_classification_{ONETASK_ANAME}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run one_task_analysis.py first.")
    if d is None:
        return
    _render_fixed_point_classification(
        d, OUT_DIR / "onetask_fixed_point_classification.png")


# Reference rule whose stimulus-period PCA defines the SHARED x-y basis for both
# the 2D and 3D two-task gradient fixed-point figures. Every rule is projected
# into this one reference basis so their geometry is directly comparable rather
# than each rule using its own, incomparable PCA coordinates.
_TWOTASK_FP_BASIS_RULE = "delayanti"

# Rule order for the combined two-task fixed-point figures. It runs top-to-bottom
# in 2D and left-to-right in 3D.
_TWOTASK_FP_RULE_ORDER = ["delaygo", "delayanti"]


def _twotask_shared_fp_bases(paths, label, period="longdelay"):
    """Load ONE shared 2-PC basis per representation from the reference rule's
    (_TWOTASK_FP_BASIS_RULE) PCA sidecar, for the combined grad fixed-point figures.
    `period` selects which trial epoch's fixed points define the basis
    ("longdelay" or "longstimulus"). `paths` is a (rule, path) list; `label` tags
    the log line.

    Returns rep_key -> stored PCA. Missing bases skip the corresponding figures;
    no per-rule fallback is allowed, because that would change the comparison."""
    basis_rule = _TWOTASK_FP_BASIS_RULE
    ref_paths = [p for (r, p) in paths if r == basis_rule]
    shared = {}
    if ref_paths:
        d_ref = _load_pkl_or_skip(ref_paths[0], "Run two_task_analysis.py first.")
        if d_ref is not None:
            for rep_key in ("fixed_M", "fixed_WM", "fixed_hidden"):
                b = _load_period_grad_fp_basis(d_ref, rep_key, period=period)
                if b is not None:
                    shared[rep_key] = b
        print(f"  [{label}] shared x-y basis = '{basis_rule}' {period} "
              f"({len(shared)}/3 representations).")
    else:
        print(f"  [{label}] reference rule '{basis_rule}' pickle not "
              f"found; shared {period} figures will be skipped.")
    return shared


def _load_two_task_grad_fp_rules(paths):
    """Load each rule's grad-fp pickle once in `_TWOTASK_FP_RULE_ORDER` (rules
    absent from the list are appended in discovery order). Returns an ordered
    list of (rule, loaded-pickle-dict), skipping missing or unreadable files.
    The 2D renderer maps this order to rows; the 3D renderer maps it to columns."""
    rule_order = _TWOTASK_FP_RULE_ORDER
    by_rule = dict(paths)
    ordered_rules = ([r for r in rule_order if r in by_rule]
                     + [r for r in by_rule if r not in rule_order])
    rule_data = []
    for rule in ordered_rules:
        d = _load_pkl_or_skip(by_rule[rule], "Run two_task_analysis.py first.")
        if d is not None:
            rule_data.append((rule, d))
    return rule_data


def _render_two_task_grad_fp_2d_combined(rule_data, rep_key, out_path, basis,
                                         pc_label="Stimulus"):
    """Draw ALL two-task rules as stacked rows of a SINGLE 2D figure for one
    representation. `rule_data` is an ordered list of (rule, loaded-pickle-dict)
    (row order = top→bottom); every rule is projected into the shared `basis` and
    the rows share one symmetric x-y limit so panels are directly comparable
    across rows. Period titles print only on the top row; each row is labeled on
    the left (y-axis) by its task rule. `pc_label` names the stimulus-period
    shared PCA basis on the figure's x/y labels."""
    # Project every rule first, so a shared axis limit can span all rows.
    per_rule = []   # (rule, results, periods, proj, traj, angle0_pt, n_stim)
    for rule, d in rule_data:
        results = d["results"]
        periods = list(results.keys())
        if not periods or any(results[v].get(rep_key) is None for v in periods):
            print(f"  Skipped '{rep_key}' for rule '{rule}': not in pickle.")
            continue
        periods, ovl, proj, traj, a0, n_stim = _grad_fp_2d_project(d, rep_key, basis)
        per_rule.append((rule, results, periods, ovl, proj, traj, a0, n_stim))
    if not per_rule:
        print(f"  Skipped '{rep_key}': no rule had it.")
        return

    # Shared symmetric x-y limit across ALL rows (so rows are comparable).
    lim = max(np.abs(np.vstack([p for (_, _, _, _, proj, _, _, _) in per_rule
                                for p in proj.values()])).max() * 1.08, 1e-9)
    n_col = max(len(periods) for (_, _, periods, _, _, _, _, _) in per_rule)
    n_rows = len(per_rule)

    fig, axs = plt.subplots(n_rows, n_col, figsize=(2.1 * n_col, 2.1 * n_rows),
                            squeeze=False)
    for row_idx, (rule, results, periods, ovl, proj, traj, a0,
                  n_stim) in enumerate(per_rule):
        _draw_grad_fp_2d_row(
            axs[row_idx], results, periods, proj, traj, a0, n_stim, lim,
            show_period_titles=(row_idx == 0),
            row_label=_TASK_DISPLAY.get(rule, rule), overlay=ovl)

    # Shared x/y labels for the whole grid (all panels share the same basis).
    fig.supxlabel(f"{pc_label} PC1", fontsize=11)
    fig.supylabel(f"{pc_label} PC2", fontsize=11)
    # (equal-aspect panels are incompatible with tight_layout; bbox_inches on
    # save handles trimming.)
    _save_fig(fig, out_path)


# The two-task grad fixed-point figures use one shared x-y PCA basis: the
# reference rule's stimulus-period activity. The delay-PCA duplicate was removed
# because it showed the same fixed points in a second projection without adding
# a distinct analysis. Tuple fields: (period key, filename infix, axis label).
_TWOTASK_FP_BASIS = ("longstimulus", "stimpc", "Stimulus")

# Periods the two-task 3D figure does NOT give a panel to, matched as substrings of
# the period key. Both are still kept in `periods`, so the state each ends in is
# where the next drawn panel's incoming trajectory starts (fixation → Stimulus,
# delay → Response) — they are dropped as panels, not as data.
#   Context — its fixed points carry no stimulus structure at all.
#   Delay    — its geometry is already shown in full by the 2D figure and its
#              ideal-output z coordinate is zero. The 3D figure keeps the two
#              periods where the added z axis is most informative: where the
#              stimulus structure forms and where the response leaves z=0.
# Shared with the task-INTERPOLATION 3D figure (_render_interp_alpha_fp_3d), so both
# two-task 3D figures show the same two epochs and read as a pair; there the skipped
# periods are dropped outright, nothing being anchored across periods. The 2D and
# one-task 3D figures still draw every period.
_TWOTASK_FP_3D_SKIP_PANELS = ("fixation", "delay")


def _plot_two_task_grad_fp_combined(stem_prefix, log_label, render_fn):
    """Shared driver for the combined two-task grad fixed-point figures (2D and
    3D). Loads each rule's pickle once, then for every representation (raw M*,
    W⊙M*, hidden) loads the shared delayanti stimulus-period basis and calls
    `render_fn` to draw all rules into ONE figure. The 2D renderer stacks rules
    as rows; the 3D renderer places rules in columns and periods in rows. Output:
      {stem_prefix}_{seed}_stimpc_{suffix}.png

    stem_prefix   : filename stem before the seed tag ("twotask_grad_fixed_points"
                    for 2D, that + "_3d" for 3D).
    log_label     : short tag for the shared-basis log line ("twotask-2d"/"-3d").
    render_fn     : the combined renderer (_render_two_task_grad_fp_2d_combined or
                    _..._3d_combined); called as
                    render_fn(rule_data, rep_key, out_path, basis, pc_label=...),
                    the label naming the shared PCA basis on the axes."""
    paths = _twotask_grad_fp_paths()
    if not paths:
        print("  Skipped: no fixed_points_grad_*_{rule}.pkl in "
              f"{TWOTASKS_DIR / TWOTASK_ANAME}. Run two_task_analysis.py first.")
        return
    tag = _twotask_seed_tag()
    rule_data = _load_two_task_grad_fp_rules(paths)
    if not rule_data:
        return

    period, infix, pc_label = _TWOTASK_FP_BASIS
    shared_bases = _twotask_shared_fp_bases(paths, f"{log_label}/{infix}",
                                            period=period)
    for rep_key, suffix in (("fixed_M", "modulation"),
                            ("fixed_WM", "emodulation"),
                            ("fixed_hidden", "hidden")):
        basis = shared_bases.get(rep_key)
        if basis is None:
            print(f"  Skipped '{rep_key}' ({period}): no saved reference-rule basis.")
            continue
        out_path = OUT_DIR / f"{stem_prefix}_{tag}_{infix}_{suffix}.png"
        render_fn(rule_data, rep_key, out_path, basis, pc_label=pc_label)


def plot_two_task_grad_fixed_points():
    """
    2D two-task gradient fixed-point figures — BOTH rules stacked as rows of a
    SINGLE figure per representation (top → bottom = _TWOTASK_FP_RULE_ORDER, i.e.
    delaygo over delayanti), colored by stimulus; period titles on the top row,
    task-rule labels down the left.

    STIMULUS PCA BASIS: the `_TWOTASK_FP_BASIS_RULE` (delayanti) stimulus period
    defines the shared x-y PCA basis. Outputs are:
      twotask_grad_fixed_points_{seed}_stimpc_modulation.png
      twotask_grad_fixed_points_{seed}_stimpc_emodulation.png
      twotask_grad_fixed_points_{seed}_stimpc_hidden.png

    SHARED BASIS: all rows are projected into one delayanti stimulus-period x-y
    plane (fit once per representation) and share one symmetric x-y limit, so the
    delaygo and delayanti geometry is directly comparable point-for-point. If the
    reference-rule pickle or saved basis is missing, that representation is
    skipped; no per-rule fallback is used.
    Reads twotasks/{aname}/fixed_points_grad_{aname}_{rule}.pkl.
    """
    _plot_two_task_grad_fp_combined(
        "twotask_grad_fixed_points", "twotask-2d",
        _render_two_task_grad_fp_2d_combined)


def _render_two_task_grad_fp_3d_combined(rule_data, rep_key, out_path, basis,
                                         pc_label=None):
    """Draw ALL two-task rules as columns of a SINGLE 3D figure for one
    representation. `rule_data` is an ordered list of (rule, loaded-pickle-dict)
    (column order follows `_TWOTASK_FP_RULE_ORDER`); every rule is projected into
    the shared `basis`. Columns share one x-y limit and one z-limit, and trial
    periods run down the rows."""
    # Project every rule first, so shared axis limits can span all rows.
    per_rule = []   # (rule, results, periods, draw_periods, proj, zc, traj, n_stim)
    for rule, d in rule_data:
        results = d["results"]
        periods = list(results.keys())
        if not periods or any(results[v].get(rep_key) is None for v in periods):
            print(f"  Skipped '{rep_key}' for rule '{rule}': not in pickle.")
            continue
        periods, proj, zc, traj, n_stim = _grad_fp_3d_project(d, rep_key, basis)
        # Draw only the Stimulus and Response panels; the fixation and delay panels
        # are skipped (_TWOTASK_FP_3D_SKIP_PANELS) but KEPT in `periods`, so each
        # still anchors the next drawn panel's incoming trajectory.
        # `draw_periods` = the panels actually drawn.
        draw_periods = [v for v in periods
                        if not any(skip in v.lower()
                                   for skip in _TWOTASK_FP_3D_SKIP_PANELS)]
        # NB: unlike the one-task figure, the two-task hidden panels are NOT
        # rotated — they use the same viewing angle as modulation / e_modulation.
        per_rule.append((rule, results, periods, draw_periods, proj, zc, traj,
                         n_stim))
    if not per_rule:
        print(f"  Skipped '{rep_key}': no rule had it.")
        return
    if not any(draw for (_, _, _, draw, _, _, _, _) in per_rule):
        print(f"  Skipped '{rep_key}': no period survived "
              f"_TWOTASK_FP_3D_SKIP_PANELS as a panel.")
        return

    # Shared symmetric x-y and z limits across ALL rows (so rows are comparable);
    # computed over the DRAWN periods only (the fixation and delay panels are not
    # drawn). Spans the drawn panels' own probes AND the probes actually overlaid
    # into them (the 3D figures keep only their explicitly selected subset), so an
    # overlaid point is never silently outside the axes and an undrawn one never
    # stretches them.
    def _panel_probes(draw_periods, results, proj):
        return [v for p in draw_periods
                for v in [p] + _grad_fp_3d_overlay(p, results)
                if v in proj]

    # ... plus the single point each panel draws as its trajectory's start: the
    # state the period BEFORE it ended in. It is not one of the panel's fixed
    # points and can sit outside their extent, so it has to be in the limits.
    def _anchor_xyz(rows):
        pts = [_grad_fp_3d_anchor_xyz(res, periods, draw_periods, traj, zc)
               for (_, res, periods, draw_periods, _, zc, traj, _) in rows]
        pts = [p for p in pts if p[0].size]
        if not pts:
            return np.zeros((0, 2)), np.zeros(0)
        return (np.vstack([xy for xy, _ in pts]),
                np.concatenate([z for _, z in pts]))

    anchor_xy, anchor_z = _anchor_xyz(per_rule)
    lim = max(np.abs(np.vstack(
        [proj[v] for (_, res, _, draw_periods, proj, _, _, _) in per_rule
         for v in _panel_probes(draw_periods, res, proj)]
        + [anchor_xy])).max() * 1.08, 1e-9)
    zmax = max(np.abs(np.concatenate(
        [zc[v].ravel() for (_, res, _, draw_periods, _, zc, _, _) in per_rule
         for v in _panel_probes(draw_periods, res, zc)]
        + [anchor_z])).max() * 1.1, 1e-6)
    # TASK RULE runs along x (one column per rule, named by the column title) and
    # TRIAL PERIOD down y (one row per period, named by the row's side label) — the
    # transpose of the original layout, so the two rules sit side by side for
    # comparison and the trial unfolds downward.
    n_col = len(per_rule)
    n_rows = max(len(draw_periods)
                 for (_, _, _, draw_periods, _, _, _, _) in per_rule)

    fig = plt.figure(figsize=(1.8 * n_col, 1.8 * n_rows))
    for col_idx, (rule, results, periods, draw_periods, proj, zc, traj,
                  n_stim) in enumerate(per_rule):
        _draw_grad_fp_3d_row(
            fig, results, periods, proj, zc, traj, n_stim, lim, zmax,
            n_rows=n_rows, row_idx=col_idx, n_col=n_col,
            row_label=_TASK_DISPLAY.get(rule, rule),
            draw_periods=draw_periods, transpose=True,
            pc_label=pc_label, solid_candidates=True)
    # hspace sets the vertical gap between the period rows (3D axes carry large
    # internal margins, so this is negative but less so than the tightest pack).
    # Per-panel z-labels now (no shared right-margin label), so use full width.
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.02, top=0.94,
                        wspace=0.12, hspace=-0.05)
    _save_fig(fig, out_path)


def plot_two_task_grad_fixed_points_3d():
    """
    3D two-task gradient fixed-point figures — BOTH rules placed as columns of a
    SINGLE figure per representation (left → right follows
    _TWOTASK_FP_RULE_ORDER). Trial periods run down the rows; x-y is the shared PCA
    basis and z is the ideal cos-output target.

    STIMULUS PCA BASIS: as in the 2D figures, the `_TWOTASK_FP_BASIS_RULE`
    (delayanti) stimulus period defines the shared x-y PCA basis. Outputs are:
      twotask_grad_fixed_points_3d_{seed}_stimpc_modulation.png
      twotask_grad_fixed_points_3d_{seed}_stimpc_emodulation.png
      twotask_grad_fixed_points_3d_{seed}_stimpc_hidden.png

    SHARED BASIS: all rows are projected into one delayanti stimulus-period x-y
    plane (fit once per representation) and share one x-y/z limit, so the delaygo
    and delayanti geometry is directly comparable point-for-point. If the
    reference-rule pickle or saved basis is missing, that representation is
    skipped; no per-rule fallback is used.
    Reads twotasks/{aname}/fixed_points_grad_{aname}_{rule}.pkl.
    """
    _plot_two_task_grad_fp_combined(
        "twotask_grad_fixed_points_3d", "twotask-3d",
        _render_two_task_grad_fp_3d_combined)


def _two_task_driscoll_fixed_points(rules):
    """Fixed-point pickles of the published network of Driscoll et al. 2024 as
    [(rule, data)] in the order of `rules`, or None (after a "Skipped" message)
    when one of them is missing."""
    rule_data = []
    for rule in rules:
        d = _load_pkl_or_skip(
            TWOTASK_RNN_DIR / f"fixed_points_hidden_{TWOTASK_DRISCOLL_ANAME}_{rule}.pkl",
            "Run paper_network/convert_to_project_rnn.py and "
            "two_task_rnn/rnn_two_task_fixed_points.py first.")
        if d is None:
            return None
        rule_data.append((rule, d))
    return rule_data


def _plot_two_task_driscoll_grad_fp(stem, render_fn):
    """Shared driver of the published network's fixed-point figures (2D and 3D):
    both rules through `render_fn`, the combined renderer of the MPN figure, in
    the MemoryAnti stimulus-period plane of h*. Saves {stem}_stimpc_hidden.png.

    The RNN has no modulation matrix, so `fixed_hidden` is its only
    representation. Skipped when a rule's pickle or the saved plane is missing."""
    rule_data = _two_task_driscoll_fixed_points(_TWOTASK_FP_RULE_ORDER)
    if rule_data is None:
        return
    period, infix, pc_label = _TWOTASK_FP_BASIS
    basis = _load_period_grad_fp_basis(dict(rule_data)[_TWOTASK_FP_BASIS_RULE],
                                       "fixed_hidden", period=period)
    if basis is None:
        return
    _ensure_out_dir()
    render_fn(rule_data, "fixed_hidden", OUT_DIR / f"{stem}_{infix}_hidden.png", basis,
              pc_label=pc_label)


def plot_two_task_driscoll_fixed_points():
    """
    2D hidden-state fixed points of the published MemoryPro / MemoryAnti RNN of
    Driscoll et al. 2024 (their Fig. 2 network), drawn by the renderer of
    twotask_grad_fixed_points_{seed}_stimpc_hidden: one row per rule, one panel
    per period, all in the MemoryAnti stimulus-period PCA of h*.

      twotask_driscoll_fixed_points_stimpc_hidden.png
    Reads twotasks_rnn/fixed_points_hidden_{aname}_{rule}.pkl.
    """
    _plot_two_task_driscoll_grad_fp("twotask_driscoll_fixed_points",
                                    _render_two_task_grad_fp_2d_combined)


def plot_two_task_driscoll_fixed_points_3d():
    """
    3D hidden-state fixed points of the published MemoryPro / MemoryAnti RNN of
    Driscoll et al. 2024 (their Fig. 2 network), drawn by the renderer of
    twotask_grad_fixed_points_3d_{seed}_stimpc_hidden so the two can be laid side
    by side: rules in columns, the Stimulus and Response periods in rows, x-y =
    the MemoryAnti stimulus-period PCA of h*, z = the ideal cos-output target,
    every candidate drawn solid.

      twotask_driscoll_fixed_points_3d_stimpc_hidden.png
    Reads twotasks_rnn/fixed_points_hidden_{aname}_{rule}.pkl.
    """
    _plot_two_task_driscoll_grad_fp("twotask_driscoll_fixed_points_3d",
                                    _render_two_task_grad_fp_3d_combined)


def _plot_two_task_driscoll_interp_alpha_fp(stem, render_fn):
    """Shared driver of the published network's task-interpolation figures (3D
    and its 2D view): the fixed points of the rule-cue sweep through `render_fn`,
    the alpha renderer of the MPN figure, in the MemoryAnti Memory-period plane
    of h* (the plane those figures use). Saves {stem}_hidden.png.

    Skipped when the sweep, the MemoryAnti fixed points or their saved plane are
    missing."""
    d = _load_pkl_or_skip(
        TWOTASK_RNN_DIR / f"interp_fixed_points_{TWOTASK_DRISCOLL_ANAME}.pkl",
        "Run two_task_rnn/rnn_two_task_interp_fixed_points.py first.")
    if d is None:
        return
    reference = _two_task_driscoll_fixed_points([_TWOTASK_FP_BASIS_RULE])
    if reference is None:
        return
    basis = _load_period_grad_fp_basis(reference[0][1], "fixed_hidden", period="longdelay")
    if basis is None:
        return
    render_fn(d, "fixed_hidden", OUT_DIR / f"{stem}_hidden.png", basis)


def plot_two_task_driscoll_interp_alpha_fixed_points_2d():
    """
    2D view of the task-interpolation fixed points of the published RNN of
    Driscoll et al. 2024, drawn by the renderer of
    twotask_interp_alpha_fixed_points_2d_{seed}_hidden: per trial period,
    x = the rule-cue level alpha (0 MemoryAnti, 1 MemoryPro), y = PC1 of the
    MemoryAnti Memory-period plane, one line per stimulus direction.

      twotask_driscoll_interp_alpha_fixed_points_2d_hidden.png
    Reads twotasks_rnn/interp_fixed_points_{aname}.pkl.
    """
    _plot_two_task_driscoll_interp_alpha_fp(
        "twotask_driscoll_interp_alpha_fixed_points_2d", _render_interp_alpha_fp_2d)


def plot_two_task_driscoll_interp_alpha_fixed_points_3d():
    """
    3D task-interpolation fixed points of the published RNN of Driscoll et al.
    2024, drawn by the renderer of
    twotask_interp_alpha_fixed_points_3d_{seed}_hidden: per trial period, x = the
    rule-cue level alpha (0 MemoryAnti, 1 MemoryPro), y/z = the two PCs of the
    MemoryAnti Memory-period plane, one line per stimulus direction.

      twotask_driscoll_interp_alpha_fixed_points_3d_hidden.png
    Reads twotasks_rnn/interp_fixed_points_{aname}.pkl.
    """
    _plot_two_task_driscoll_interp_alpha_fp(
        "twotask_driscoll_interp_alpha_fixed_points_3d", _render_interp_alpha_fp_3d)


# ═════════════════════════════════════════════════════════════════════════════
# Multi-task sibling-family fixed-point geometry
# ═════════════════════════════════════════════════════════════════════════════
# The single-run two_in_multiple figures. They read both gradient fixed-point
# and long-delay-endpoint artifacts in each family's joint six-PC
# delay-trajectory basis; paper_plot never refits PCA on fixed points. The
# cohort figures (plot_sibling_cohort_*) follow further down.
# The DelayDM and DMC sibling figures read the first memory period (delay1), which
# the heatmaps of the same networks call "Memory 1"; DelayDM has a second one.
_SIBLING_DELAY_PERIOD_NAME = _PHASE_DISPLAY["delay1"]
_MULTITASK_SIBLING_FAMILIES = {
    "delaydm1": ("delaydm1", "delaydm2"),
    "dmcgo": ("dmcgo", "dmcnogo"),
}
_MULTITASK_SIBLING_OUTPUT_NAMES = {
    "delaydm1": "delaydm",
    "dmcgo": "dmcgo",
}
_MULTITASK_SIBLING_PC_PLANES = {
    family: {
        "hidden": (1, 2),
        "e_modulation": (1, 2),
    }
    for family in _MULTITASK_SIBLING_FAMILIES
}
_MULTITASK_SIBLING_ENDPOINT_DEFAULT_PC_PLANE = (1, 2)
_MULTITASK_RULE_MARKERS = ("s", "^")
_MULTITASK_ENDPOINT_LIMIT_PADDING = 0.13
_MULTITASK_DELAYDM_EMODULATION_LIMIT_PADDING = 0.18


def _pinned_sibling_aname(family):
    """The run DELAYDM_ANAME / DMCGO_ANAME pins for `family`, or None."""
    return {"delaydm1": DELAYDM_ANAME, "dmcgo": DMCGO_ANAME}[family]


def _multitask_sibling_aname(family, plot_name, figure="endpoint"):
    """Return the training run behind one sibling-family figure: `figure`
    ("endpoint" or "sweep", `_SIBLING_FIGURES`) of representation `plot_name`
    (`_SIBLING_REPRESENTATIONS`). The family's pinned run, or with None the
    run selected for that figure (resolved once per family)."""
    pinned = _pinned_sibling_aname(family)
    if pinned is not None:
        return pinned
    if family not in _SIBLING_SELECTED_RUNS:
        _SIBLING_SELECTED_RUNS[family] = _select_sibling_runs(family)
    return _SIBLING_SELECTED_RUNS[family][f"{figure} {plot_name}"]


# ─── Automatic choice of the sibling example runs ────────────────────────────
# The sibling figures are illustrations, so with DELAYDM_ANAME / DMCGO_ANAME =
# None each figure shows the cached SIBLING_L2 run whose drawn fixed points
# separate best in their best PC pair, chosen on its own. The endpoint figure
# of each representation is scored on its endpoints
# (`_best_sibling_endpoint_pc_pair`: stimulus directions for DelayDM, response
# categories for DMC, both tasks pooled) and the rule-cue sweep figure on the
# sweep's own fixed points (`_sibling_sweep_pc_pair`). A DelayDM sweep figure
# weighs that score by how smoothly its drawn trials follow the cue and ranks
# last the runs whose drawn directions collapse onto one line
# (`_cue_interp_drawn_legibility`, `_sibling_sweep_ranked_score`): the score
# is a ratio to the spread within a direction, so a run whose trials all land
# on one attractor can score well while drawing nothing apart. Figures of one
# family can therefore come from different networks. The endpoint figure's run also
# serves its `_cue_interp` overlay (the overlaid sweep shares that run's basis)
# and the gradient-method geometry figures; the sweep figure's run serves its
# 2d and 3d views. The whole ranking is printed; paper_plot writes figures
# only, no ranking or log file.
# The cohort figures (plot_sibling_cohort_*) put every run in the full state
# space, with no plane and no run chosen, behind these illustrations.
_SIBLING_SELECTED_RUNS = {}
_SIBLING_REPRESENTATIONS = ("hidden", "e_modulation")
_SIBLING_FIGURES = ("endpoint", "sweep")


def _dmc_sweep_metric_name():
    """Name of the DMC sweep score under SIBLING_DMC_KEEP_AT_EVERY_ALPHA."""
    return (DMC_SWEEP_KEEP_EVERY_ALPHA_METRIC_NAME if SIBLING_DMC_KEEP_AT_EVERY_ALPHA
            else DMC_SWEEP_METRIC_NAME)


def _sibling_sweep_pc_pair(family, sweeps):
    """((pc_x, pc_y), score, metric_name) of the plane a rule-cue sweep is
    drawn in, chosen on the sweep's own fixed points.

    DelayDM: the pair whose fixed points stay best separated by stimulus
    direction at every alpha (`best_sweep_pc_pair`). DMC: the PC on which the
    response clusters keep their order from alpha = 0 to 1 beside the PC on
    which they swap under the sibling's cue (`best_dmc_sweep_pc_pair`; the
    kept PC at both ends, or at every alpha with
    SIBLING_DMC_KEEP_AT_EVERY_ALPHA), so each row of the figure shows the
    clusters: what was seen is kept, the response flips. That is the
    figure's reading of its chosen plane; whether the state codes the
    response is the cohort check (plot_sibling_cohort_category_axis).
    `sweeps` maps each base rule to its sweep.
    """
    projections = [np.asarray(sweep["proj"], dtype=float) for sweep in sweeps.values()]
    if family == "dmcgo":
        rules = _MULTITASK_SIBLING_FAMILIES[family]
        return best_dmc_sweep_pc_pair(
            projections,
            [_cue_interp_sweep_groups(family, rules, base_rule, sweep)
             for base_rule, sweep in sweeps.items()],
            keep_at_every_alpha=SIBLING_DMC_KEEP_AT_EVERY_ALPHA)
    return best_sweep_pc_pair(
        projections,
        [np.asarray(sweep["stim_idx"], dtype=int) for sweep in sweeps.values()])


def _require_sibling_converged(is_fixed, context):
    """Raise unless a saved convergence mask exists and is all True."""
    if is_fixed is None:
        raise ValueError(f"{context} predate settling (no is_fixed mask); rerun "
                         "multiple_task/sibling_fixed_point_analysis.py")
    mask = np.asarray(is_fixed, dtype=bool)
    if not mask.all():
        raise ValueError(f"{context}: {int((~mask).sum())}/{mask.size} points "
                         "above the fixed-point criterion")


def _sibling_run_scores(family, aname):
    """({figure: {representation: best-pair score}},
    {representation: sweep legibility}) of one cached run.

    Each figure is scored with the metric it picks its PC pair with, on the
    fixed points it draws: "endpoint" by `_best_sibling_endpoint_pc_pair`,
    "sweep" by `_sibling_sweep_pc_pair` on the long-delay rule-cue sweep; the
    sweep's drawn trials in that pair's panels also get their legibility
    (`_cue_interp_drawn_legibility`, None for DMC).
    Raises ValueError when a cache is missing, predates settling or holds a
    point above the fixed-point criterion, so such a run is never shown.
    """
    run_dir = TWO_IN_MULTIPLES_DIR / aname
    paths = {
        "endpoint": (run_dir
                     / f"{family}_long_delay_endpoint_pc_projections_{aname}.pkl"),
        "sweep": _multitask_cue_interp_projection_path(
            run_dir, family, aname, "long_delay_endpoint"),
    }
    caches = {}
    for kind, path in paths.items():
        if not path.exists():
            raise ValueError(f"no {path.name}")
        with path.open("rb") as stream:
            caches[kind] = pickle.load(stream)
    if caches["sweep"].get("kind") != "cue_interp":
        raise ValueError(f"{paths['sweep'].name} is not a rule-cue sweep projection")

    scores = {figure: {} for figure in _SIBLING_FIGURES}
    legibility = {}
    for plot_name in _SIBLING_REPRESENTATIONS:
        entry = caches["endpoint"].get("representations", {}).get(plot_name)
        sweeps = (caches["sweep"].get("representations", {})
                  .get(plot_name, {}).get("sweeps"))
        if entry is None or not sweeps:
            raise ValueError(f"no {plot_name} endpoints or rule-cue sweep")
        _require_sibling_converged(entry.get("is_fixed"), f"{plot_name} endpoints")
        for base_rule, sweep in sweeps.items():
            _require_sibling_converged(sweep.get("is_fixed"),
                                       f"{plot_name} sweep points from {base_rule}")
        scores["endpoint"][plot_name] = float(
            _best_sibling_endpoint_pc_pair(entry, family)[1])
        pair, sweep_score, _ = _sibling_sweep_pc_pair(family, sweeps)
        scores["sweep"][plot_name] = float(sweep_score)
        legibility[plot_name] = _cue_interp_drawn_legibility(sweeps, family, pair)
    return scores, legibility


def _sibling_sweep_ranked_score(score, legibility):
    """A sweep figure's best-pair `score` weighed by the smoothness of its
    drawn trials: times min(1, _SIBLING_ATTRACTOR_SWITCH_FRACTION / largest
    drawn switch score), so a run whose drawn lines jump no further than
    the switch threshold keeps its score. `legibility` None (DMC) leaves the
    score as is."""
    if legibility is None:
        return score
    largest = legibility["largest_attractor_switch"]
    if largest <= _SIBLING_ATTRACTOR_SWITCH_FRACTION:
        return score
    return score * _SIBLING_ATTRACTOR_SWITCH_FRACTION / largest


def _sibling_run_rank_key(row, figure, plot_name):
    """Sort key of one scored run for one figure, best first: a DelayDM sweep
    figure ranks the runs whose drawn directions collapse
    (direction spread below _SIBLING_MIN_DIRECTION_SPREAD) after the rest
    and orders each group by `_sibling_sweep_ranked_score`; every other
    figure by its score. Ties go to the lowest seed."""
    score = row["scores"][figure][plot_name]
    legibility = row["sweep_legibility"][plot_name] if figure == "sweep" else None
    if legibility is None:
        return (False, -score, row["seed"])
    return (legibility["direction_spread"] < _SIBLING_MIN_DIRECTION_SPREAD,
            -_sibling_sweep_ranked_score(score, legibility), row["seed"])


def _sibling_run_ranking(family):
    """Score every cached SIBLING_L2 run of `family` and rank them for every
    figure and representation (`_sibling_run_rank_key`). Runs that cannot be
    scored are listed with the reason."""

    pattern = re.compile(r"everything_seed(\d+)_" + re.escape(
        f"{multitask_feature(SIBLING_L2)}{_MULTITASK_RUN_SUFFIX}"))
    runs, skipped = [], []
    for run_dir in TWO_IN_MULTIPLES_DIR.glob(multitask_aname("*", SIBLING_L2)):
        match = pattern.fullmatch(run_dir.name)
        if match is None or not run_dir.is_dir():
            continue
        seed = int(match.group(1))
        try:
            scores, legibility = _sibling_run_scores(family, run_dir.name)
        except (KeyError, ValueError, OSError, EOFError,
                pickle.UnpicklingError) as exc:
            skipped.append({"aname": run_dir.name, "seed": seed, "reason": str(exc)})
            continue
        runs.append({"aname": run_dir.name, "seed": seed, "scores": scores,
                     "sweep_legibility": legibility})
    runs.sort(key=lambda row: row["seed"])
    skipped.sort(key=lambda row: row["seed"])
    choices = {}
    for figure in _SIBLING_FIGURES:
        for plot_name in _SIBLING_REPRESENTATIONS:
            ranked = sorted(runs, key=lambda row: _sibling_run_rank_key(
                row, figure, plot_name))
            ranking = []
            for row in ranked:
                entry = {"seed": row["seed"],
                         "score": row["scores"][figure][plot_name]}
                legible = row["sweep_legibility"][plot_name]
                if figure == "sweep" and legible is not None:
                    entry.update(legible)
                    entry["ranked_score"] = _sibling_sweep_ranked_score(
                        entry["score"], legible)
                ranking.append(entry)
            choices[f"{figure} {plot_name}"] = {
                "best_aname": ranked[0]["aname"] if ranked else None,
                "ranking": ranking,
            }
    dmc = family == "dmcgo"
    smoothness = ""
    if family in _SIBLING_ATTRACTOR_SWITCH_FAMILIES:
        smoothness = (
            f" x min(1, {_SIBLING_ATTRACTOR_SWITCH_FRACTION:g} / largest drawn "
            "attractor switch); runs whose drawn directions span less than "
            f"{_SIBLING_MIN_DIRECTION_SPREAD:g} of a panel last")
    return {
        "family": family,
        "cohort": multitask_feature(SIBLING_L2),
        "metrics": {
            "endpoint": "best-pair " + (DMCGO_METRIC_NAME if dmc else DELAYDM_METRIC_NAME),
            "sweep": ("best-pair "
                      + (_dmc_sweep_metric_name() if dmc else SWEEP_METRIC_NAME)
                      + smoothness),
        },
        "n_candidates": len(runs) + len(skipped),
        "choices": choices,
        "runs": runs,
        "skipped": skipped,
    }


def _select_sibling_runs(family):
    """Rank `family`'s cached runs for every figure, report the rankings and
    return {"<figure> <representation>": run}.

    The rankings are printed, not saved (`_sibling_run_ranking` returns the
    whole report). With no scorable run every figure gets the cohort's
    seed-0 name, so the figures print their usual "Skipped" messages.
    """
    report = _sibling_run_ranking(family)
    metrics = "; ".join(f"{figure}: {metric}"
                        for figure, metric in report["metrics"].items())
    print(f"  {family} sibling runs: {len(report['runs'])}/"
          f"{report['n_candidates']} cached {report['cohort']} runs scored "
          f"({metrics})")
    for row in report["runs"]:
        scores = ", ".join(f"{figure} {plot_name} {value:.3f}"
                           for figure, by_rep in row["scores"].items()
                           for plot_name, value in by_rep.items())
        legibility = "".join(
            f"; sweep {plot_name} largest switch "
            f"{legible['largest_attractor_switch']:.2f}, direction spread "
            f"{legible['direction_spread']:.3f}"
            for plot_name, legible in row["sweep_legibility"].items()
            if legible is not None)
        print(f"    seed {row['seed']}: {scores}{legibility}")
    for row in report["skipped"]:
        print(f"    Skipped seed {row['seed']}: {row['reason']}")
    if not report["runs"]:
        print(f"  {family}: no scorable {report['cohort']} run under "
              f"{TWO_IN_MULTIPLES_DIR}/. Run: python "
              "multiple_task/sibling_fixed_point_analysis.py --seed <seed> "
              f"--feature {report['cohort']} --families {family} "
              "--method long_delay_endpoint")
        return {key: multitask_aname(0, SIBLING_L2) for key in report["choices"]}
    for key, choice in report["choices"].items():
        best = choice["ranking"][0]
        ranked = ("" if "ranked_score" not in best else
                  f", {best['ranked_score']:.3f} weighed by its largest drawn "
                  f"switch {best['largest_attractor_switch']:.2f}")
        print(f"  {family} {key} run selected automatically: seed {best['seed']} "
              f"(score {best['score']:.3f}{ranked})")
    return {key: choice["best_aname"] for key, choice in report["choices"].items()}


def _multitask_sibling_hint(family, method="gradient", aname=None):
    """Reconstruct the upstream command for one sibling run: `aname`, or by
    default the family's pinned run (a generic hint when none is pinned)."""

    if aname is None:
        aname = _pinned_sibling_aname(family) or ""
    match = re.fullmatch(
        r"everything_seed(\d+)_(.+)\+hidden\d+\+batch\d+\+angle", aname)
    if match is None:
        return "Run multiple_task/sibling_fixed_point_analysis.py first."
    if method not in ("gradient", "long_delay_endpoint"):
        raise ValueError(f"unknown sibling fixed-point method {method!r}")
    seed, feature = match.groups()
    return ("Run: python multiple_task/sibling_fixed_point_analysis.py "
            f"--seed {seed} --feature {feature} --families {family} "
            f"--method {method}")


def _paper_pc_indices(pair, projection, context):
    """Validate one 1-based paper PC pair and return NumPy column indices."""
    pc_x, pc_y = pair
    n_components = projection.shape[1]
    if not (1 <= pc_x <= n_components and 1 <= pc_y <= n_components
            and pc_x != pc_y):
        raise ValueError(f"invalid paper PC pair {(pc_x, pc_y)} for {context}; "
                         f"available PCs are 1..{n_components}")
    return pc_x, pc_y, pc_x - 1, pc_y - 1


def _adaptive_pc_limits(projection, pc_x, pc_y, padding=0.10):
    """Independent x/y limits from the joint extent of the drawn points."""
    xy = np.asarray(projection[:, [pc_x, pc_y]], dtype=float)
    finite = np.isfinite(xy).all(axis=1)
    if not np.any(finite):
        return (-1.0, 1.0), (-1.0, 1.0)
    lo = xy[finite].min(axis=0)
    hi = xy[finite].max(axis=0)
    center = 0.5 * (lo + hi)
    span = hi - lo
    fallback = max(float(np.max(span)), float(np.max(np.abs(center))), 1e-9) * 0.1
    span = np.where(span > np.finfo(float).eps, span, fallback)
    half = 0.5 * span * (1.0 + 2.0 * padding)
    return ((center[0] - half[0], center[0] + half[0]),
            (center[1] - half[1], center[1] + half[1]))


def _ordered_delaydm_conditions(stim_idx, magnitude, context):
    """Return a stable stimulus×magnitude order and reject ambiguous matches."""
    stim_idx = np.asarray(stim_idx, dtype=int)
    magnitude = np.asarray(magnitude, dtype=float)
    if stim_idx.shape != magnitude.shape:
        raise ValueError(f"{context}: stimulus and magnitude shapes disagree: "
                         f"{stim_idx.shape} vs {magnitude.shape}")
    order = np.lexsort((magnitude, stim_idx))
    keys = np.column_stack((stim_idx[order], np.round(magnitude[order], 8)))
    if np.unique(keys, axis=0).shape[0] != keys.shape[0]:
        raise ValueError(f"{context}: stimulus×magnitude conditions are not unique")
    return order, stim_idx[order], magnitude[order]


def _matched_delaydm_projection_indices(entry):
    """Indices pairing identical angle×magnitude conditions across modalities."""
    task_idx = np.asarray(entry["task_idx"], dtype=int)
    stim_idx = np.asarray(entry["stim_idx"], dtype=int)
    magnitude = np.asarray(
        entry.get("stimulus_magnitude", np.ones(stim_idx.size)), dtype=float)
    if task_idx.shape != stim_idx.shape or magnitude.shape != stim_idx.shape:
        raise ValueError("delayDM projection labels must have identical shapes")

    paired = []
    for task in (0, 1):
        idx = np.flatnonzero(task_idx == task)
        order, stim, mag = _ordered_delaydm_conditions(
            stim_idx[idx], magnitude[idx], f"delayDM task {task}")
        paired.append((idx[order], stim, mag))
    if (not np.array_equal(paired[0][1], paired[1][1])
            or not np.allclose(paired[0][2], paired[1][2], atol=1e-8, rtol=0)):
        raise ValueError("delayDM modalities do not contain the same "
                         "stimulus×magnitude conditions")
    return paired[0][0], paired[1][0]


def _sibling_alignment_metrics(family, rules, aname, rep_key="fixed_WM",
                               probe="longdelay"):
    """Quantify sibling-task translation and geometry before PCA, from the
    gradient fixed points of run `aname`
    (core.sibling_geometry.translation_metrics).

    Translation explained is the fraction of the mean squared paired
    cross-task displacement accounted for by one shared displacement vector.
    Geometry correlation compares the two within-task pairwise-distance
    matrices and is therefore translation invariant. These metrics are computed
    before PCA; the trajectory-PC panels below only visualize them.
    """
    run_dir = TWO_IN_MULTIPLES_DIR / aname
    records = []
    for rule in rules:
        path = run_dir / f"fixed_points_grad_{aname}_{rule}.pkl"
        data = _load_pkl_or_skip(path, _multitask_sibling_hint(family, aname=aname))
        if data is None:
            return None
        entry = data.get("results", {}).get(probe)
        if entry is None or entry.get(rep_key) is None:
            raise KeyError(f"{path}: missing {probe!r}/{rep_key!r}")
        values = np.asarray(entry[rep_key], dtype=float)
        values = values.reshape(values.shape[0], -1)
        stim = np.asarray(entry["stim"], dtype=int)
        magnitude = np.asarray(
            entry.get("stimulus_magnitude", np.ones(stim.size)), dtype=float)
        order, ordered_stim, ordered_mag = _ordered_delaydm_conditions(
            stim, magnitude, f"{rule}/{probe}")
        records.append((values[order], ordered_stim, ordered_mag))

    if (not np.array_equal(records[0][1], records[1][1])
            or not np.allclose(records[0][2], records[1][2],
                               atol=1e-8, rtol=0)):
        raise ValueError(f"{family} fixed-point pickles do not contain matching "
                         "stimulus×magnitude conditions")
    metrics = translation_metrics(records[0][0], records[1][0])
    metrics.pop("translation")
    return metrics


def _plot_multitask_sibling_fixed_point_geometry_representation(
        data, family, rules, plot_name, rep_key, output_suffix):
    """Render one sibling-family representation before/after translation.

    Both panels use that representation's configured joint delay-trajectory PC
    plane. Panel B subtracts only the mean paired modality displacement from
    modality 2. It never refits PCA and performs no rotation or scaling.
    Quantitative annotations are computed in the corresponding original
    high-dimensional representation, before PCA. `data` is the gradient
    projection cache of the run of this representation's endpoint figure.
    """
    aname = _multitask_sibling_aname(family, plot_name)
    pc_label = f"Joint {_SIBLING_DELAY_PERIOD_NAME}"
    path = (TWO_IN_MULTIPLES_DIR / aname
            / f"{family}_delay_pc_projections_{aname}.pkl")
    entry = data.get("representations", {}).get(plot_name)
    if entry is None:
        raise KeyError(f"{path}: missing representation {plot_name!r}")

    projection = np.asarray(entry["proj"], dtype=float)
    task_idx = np.asarray(entry["task_idx"], dtype=int)
    first_idx, second_idx = _matched_delaydm_projection_indices(entry)
    if first_idx.size < 3:
        print(f"  Skipped {family}: only {first_idx.size} matched fixed-point "
              "pair(s); at least 3 are required for geometry metrics.")
        return False

    try:
        pc_x, pc_y = _MULTITASK_SIBLING_PC_PLANES[family][plot_name]
    except KeyError as exc:
        raise KeyError(f"Set _MULTITASK_SIBLING_PC_PLANES[{family!r}]"
                       f"[{plot_name!r}] "
                       "in paper_plot.py") from exc
    pc_x, pc_y, bx, by = _paper_pc_indices(
        (pc_x, pc_y), projection,
        f"delayDM fixed-point geometry/joint/{plot_name}")

    # Because PCA projection is linear, subtracting this six-PC translation is
    # exactly the projection of subtracting its high-dimensional counterpart.
    translation = np.mean(
        projection[second_idx] - projection[first_idx], axis=0)
    aligned = projection.copy()
    aligned[task_idx == 1] -= translation
    metrics = _sibling_alignment_metrics(
        family, rules, aname, rep_key=rep_key, probe="longdelay")
    if metrics is None:
        return False

    task_names = list(entry.get("task_names", rules))
    # Colored as the endpoint and sweep figures are: DelayDM by stimulus
    # direction, DMC by response category.
    labels, _ = _sibling_fixed_point_color_labels(family, entry)
    color_for = _sibling_color_for(family, int(labels.max()) + 1)
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.75), squeeze=False)
    panels = (projection, aligned)
    for panel_index, (ax, shown) in enumerate(zip(axs[0], panels)):
        # Matched-condition connectors expose the displacement field in panel A
        # and the remaining non-translational mismatch in panel B.
        for i, j in zip(first_idx, second_idx):
            ax.plot([shown[i, bx], shown[j, bx]],
                    [shown[i, by], shown[j, by]],
                    color="0.55", linewidth=0.45,
                    alpha=(0.18 if panel_index == 0 else 0.28), zorder=1)

        for task, rule in enumerate(task_names):
            sel_task = task_idx == task
            for label in np.unique(labels[sel_task]):
                sel = sel_task & (labels == label)
                ax.scatter(shown[sel, bx], shown[sel, by], color=color_for(label),
                           edgecolor="white", linewidth=0.25,
                           marker=_MULTITASK_RULE_MARKERS[task % 2],
                           s=31, alpha=0.88, zorder=3)

        if panel_index == 0:
            c0 = shown[first_idx][:, [bx, by]].mean(axis=0)
            c1 = shown[second_idx][:, [bx, by]].mean(axis=0)
            ax.annotate("", xy=c1, xytext=c0,
                        arrowprops=dict(arrowstyle="-|>", color="0.18",
                                        linewidth=1.2, mutation_scale=9),
                        zorder=4)
            midpoint = 0.5 * (c0 + c1)
            ax.annotate(r"$\Delta_{\mathrm{task}}$", xy=midpoint,
                        xytext=(3, 4), textcoords="offset points",
                        fontsize=8, color="0.18")
        else:
            trans_pct = 100.0 * metrics["translation_explained"]
            ax.text(0.03, 0.97,
                    f"Translation explained: {trans_pct:.0f}%\n"
                    f"Geometry correlation: $r$ = {metrics['geometry_r']:.2f}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=7.2,
                    color="0.18",
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="white",
                              edgecolor="0.82", linewidth=0.6, alpha=0.92),
                    zorder=5)

        xlim, ylim = _adaptive_pc_limits(shown, bx, by, padding=0.13)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_box_aspect(1)
        ax.set_xlabel(f"{pc_label} PC{pc_x}", fontsize=8.5)
        if panel_index == 0:
            ax.set_ylabel(f"{pc_label} PC{pc_y}", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)

    handles = [plt.Line2D([], [],
                          marker=_MULTITASK_RULE_MARKERS[t % 2],
                          markerfacecolor="0.45", markeredgecolor="white",
                          color="none", markersize=5.5,
                          label=_TASK_DISPLAY.get(rule, rule))
               for t, rule in enumerate(task_names)]
    handles += _sibling_category_handles(family, labels)
    _legend(axs[0, 0], handles=handles, frameon=False, fontsize=6.5,
            loc="best", handletextpad=0.3)
    fig.tight_layout(w_pad=1.5)
    _save_fig(
        fig,
        _two_in_multiple_out(
            f"{_MULTITASK_SIBLING_OUTPUT_NAMES[family]}_fixed_point_geometry_"
            f"{output_suffix}.png", aname),
        extra=(f"  ({pc_label} PC{pc_x}-PC{pc_y}; "
               f"representation={rep_key}; "
               f"translation={100 * metrics['translation_explained']:.1f}%; "
               f"geometry r={metrics['geometry_r']:.3f}; "
               f"n={metrics['n_pairs']})"))
    return True


def _sibling_fixed_point_color_labels(family, entry):
    """(labels, name) that color the fixed points of a sibling projection
    (long-delay endpoints or gradient fixed points), matching the lines of the
    rule-cue sweep figures: the stimulus direction for DelayDM, the response
    category for DMC ("respond to category 1 / 2", the saved `group_labels`,
    or derived from task and stimulus as
    `sibling_fixed_point_analysis._dmc_category_labels` derives them)."""
    if family not in ("delaydm1", "dmcgo"):
        raise ValueError(f"no long-delay clustering criterion for {family!r}")
    if "stim_idx" not in entry:
        raise KeyError(f"{family} endpoint projection has no stim_idx labels")
    stim = np.asarray(entry["stim_idx"], dtype=int)
    if family == "delaydm1":
        return stim, "stimulus direction"
    if "group_labels" in entry:
        return np.asarray(entry["group_labels"], dtype=int), "response category"
    task = np.asarray(entry["task_idx"], dtype=int)
    half = max(_SIBLING_N_STIM, int(stim.max()) + 1) // 2
    return ((task == 0) == (stim < half)).astype(int), "response category"


def _sibling_color_for(family, n_colors):
    """label -> color of the sibling fixed-point figures: the response
    cluster's color for DMC (`_CUE_INTERP_CLUSTER_COLORS`), the stimulus
    rainbow over `n_colors` directions for DelayDM."""
    if family == "dmcgo":
        return lambda label: _CUE_INTERP_CLUSTER_COLORS[int(label)]
    return lambda label: stim_color(int(label), n_colors)


def _sibling_category_handles(family, labels):
    """Legend lines for the response categories coloring a DMC figure, in the
    sweep figures' order and colors; none for DelayDM, whose stimulus colors
    are keyed by the stimulus colorwheel."""
    if family != "dmcgo":
        return []
    categories = sorted({int(label) for label in np.unique(labels)}, reverse=True)
    return [plt.Line2D([], [], color=_CUE_INTERP_CLUSTER_COLORS[label],
                       linewidth=1.4, label=_CUE_INTERP_CLUSTER_NAMES[label])
            for label in categories]


def _sibling_sweep_color_labels(family, rules, base_rule, sweep):
    """Per-trial labels coloring a sweep overlaid on the endpoint figure: the
    trial's response cluster at alpha = 0 for DMC
    (`_cue_interp_sweep_groups`), its stimulus direction for DelayDM."""
    groups = _cue_interp_sweep_groups(family, rules, base_rule, sweep)
    return np.asarray(sweep["stim_idx"], dtype=int) if groups is None else groups


def _best_sibling_endpoint_pc_pair(entry, family):
    """Select the six-PC pair that best separates the fixed points, both
    sibling tasks pooled (`best_task_specific_pc_pair`): by stimulus direction
    for DelayDM once each task's mean is removed, by response category for
    DMC."""
    projection = np.asarray(entry["proj"], dtype=float)
    return best_task_specific_pc_pair(
        projection, family,
        stim_idx=entry.get("stim_idx"),
        group_labels=entry.get("group_labels"),
        task_idx=entry.get("task_idx"))


# Families whose endpoint figure draws its selected plane task-aligned (each
# task's mean removed), the coordinates its PC pair is scored in.
_SIBLING_TASK_ALIGNED_FAMILIES = ("delaydm1",)


# Overlay the long-delay rule-cue sweep (see plot_multitask_sibling_cue_interp)
# on the endpoint figure when its projection cache exists. The sweep is
# projected onto the same joint basis, so its points sit in the same plane.
_MULTITASK_ENDPOINT_OVERLAY_CUE_INTERP = True


def _cue_interp_endpoint_overlay(family, plot_name):
    """(alphas, sweeps) of `family`'s long-delay rule-cue sweep, or None.

    Reads the endpoint-method projection written by
    `sibling_fixed_point_analysis.save_cue_interp_pc_projections` from the run of
    the `plot_name` endpoint figure, whose basis the sweep shares; a missing
    or foreign cache only drops the overlay, never the endpoint figure."""
    if not _MULTITASK_ENDPOINT_OVERLAY_CUE_INTERP:
        return None
    aname = _multitask_sibling_aname(family, plot_name)
    path = _multitask_cue_interp_projection_path(
        TWO_IN_MULTIPLES_DIR / aname, family, aname, "long_delay_endpoint")
    if not path.exists():
        print(f"  {family} long-delay {plot_name}: no rule-cue sweep cache "
              f"({path.name}); drawing endpoints only.")
        return None
    with open(path, "rb") as f:
        sweep_data = pickle.load(f)
    entry = sweep_data.get("representations", {}).get(plot_name)
    if sweep_data.get("kind") != "cue_interp" or not entry or not entry.get("sweeps"):
        print(f"  {family} long-delay {plot_name}: {path.name} holds no "
              "rule-cue sweep for this representation; drawing endpoints only.")
        return None
    return (np.asarray(sweep_data["alphas"], dtype=float),
            _cue_interp_sweeps(entry, family))


def _draw_cue_interp_endpoint_overlay(ax, alphas, sweeps, task_names, bx, by,
                                      color_for, sweep_labels, offsets=None):
    """Overlay every sweep trial's path across alpha on one endpoint panel.

    Hue follows the panel's convention, `color_for` of each trial's entry in
    `sweep_labels` (base rule -> labels, `_sibling_sweep_color_labels`: the
    stimulus direction for DelayDM, the alpha = 0 response cluster for DMC),
    so the cue is carried by marker shape as it is for the endpoints. The
    alpha = 0 start gets no marker of its own: the sweep reruns the base
    rule's endpoint trials (same generator state, unchanged input at
    alpha = 0), so each path starts on that trial's endpoint, already drawn,
    up to the drift between the two runs' settle times. The alpha = 1 end
    takes the sibling's marker, hollow, marking where the sweep ends rather
    than an endpoint of the sibling's own trials. For
    DelayDM that end is an input never seen in training (each rule presents
    its stimulus on its own modality); for DMC it is an ordinary DMCNoGo
    input for the same stimulus, so the hollow marker lands on DMCNoGo's own
    endpoint. Intermediate alphas are dots along a dotted path. On a
    task-aligned panel `offsets` (task -> mean endpoint, as `task_offsets`
    returns) shifts each path by its base task's offset, the frame its
    alpha = 0 start shares with that task's endpoints."""
    for base_rule, sweep in sweeps.items():
        base_task = task_names.index(base_rule)
        target_task = task_names.index(sweep["target_rule"])
        proj = np.asarray(sweep["proj"], dtype=float)      # (n_alpha, n_points, n_pc)
        if offsets is not None:
            proj = proj - offsets[base_task]
        labels = sweep_labels[base_rule]
        for s in range(proj.shape[1]):
            path = proj[:, s][:, [bx, by]]
            finite = np.isfinite(path).all(axis=1)
            if np.count_nonzero(finite) < 2:
                continue
            color = color_for(labels[s])
            ax.plot(path[finite, 0], path[finite, 1], linestyle=":",
                    color=color, linewidth=0.7, alpha=0.7, zorder=2)
            if alphas.size > 2:
                mid = path[1:-1][finite[1:-1]]
                ax.scatter(mid[:, 0], mid[:, 1], color=color, marker=".",
                           s=7, edgecolor="none", alpha=0.7, zorder=2)
            end = path[-1]
            if np.isfinite(end).all():
                ax.scatter(end[0], end[1], facecolor="none", edgecolor=color,
                           marker=_MULTITASK_RULE_MARKERS[target_task % 2],
                           s=31, linewidth=0.8, alpha=0.95, zorder=4)


def _plot_multitask_long_delay_endpoint_representation(
        data, family, rules, plot_name, output_suffix, cue_sweep=None):
    """Plot default PC1-PC2 beside the best long-delay endpoint PC pair.

    Endpoints and trajectories are colored as the sweep figures' lines are
    (`_sibling_fixed_point_color_labels`): DelayDM by stimulus direction, DMC
    by response category (`_CUE_INTERP_CLUSTER_COLORS`); marker shape and
    trajectory line style give the task. For DelayDM the best pair is scored
    and drawn task-aligned, each task's mean endpoint removed, so the same
    stimulus of both tasks overlaps; PC1-PC2 stays raw and shows the offset.
    `cue_sweep` is the family's long-delay rule-cue sweep as returned by
    `_cue_interp_endpoint_overlay` (the caller loads it); when given, each
    sweep trial's path across alpha is overlaid in the same plane
    (`_draw_cue_interp_endpoint_overlay`), the limits include its points, and
    the figure and its legend are saved under a `_cue_interp` suffix so the
    plain figure keeps its name."""
    name_suffix = "" if cue_sweep is None else "_cue_interp"
    entry = data.get("representations", {}).get(plot_name)
    if entry is None:
        print(f"  Skipped {family} long-delay {plot_name}: representation "
              "not available.")
        return False
    if "trajectory_proj" not in entry:
        print(f"  Skipped {family} long-delay {plot_name}: projected delay "
              "trajectories are not available. Regenerate with "
              + _multitask_sibling_hint(
                  family, "long_delay_endpoint",
                  aname=_multitask_sibling_aname(family, plot_name)))
        return False
    try:
        pair, score, metric_name = _best_sibling_endpoint_pc_pair(
            entry, family)
    except (KeyError, ValueError) as exc:
        print(f"  Skipped {family} long-delay {plot_name}: {exc}")
        return False

    projection = np.asarray(entry["proj"], dtype=float)
    trajectories = np.asarray(entry["trajectory_proj"], dtype=float)
    task_idx = np.asarray(entry["task_idx"], dtype=int)
    labels, _ = _sibling_fixed_point_color_labels(family, entry)
    if (task_idx.shape != labels.shape
            or trajectories.ndim != 3
            or trajectories.shape[0] != projection.shape[0]
            or trajectories.shape[2] != projection.shape[1]):
        print(f"  Skipped {family} long-delay {plot_name}: endpoint and "
              "trajectory shapes disagree.")
        return False
    best_pc_x, best_pc_y, best_bx, best_by = _paper_pc_indices(
        pair, projection, f"{family}/long-delay-endpoint/{plot_name}")
    default_pc_x, default_pc_y, default_bx, default_by = _paper_pc_indices(
        _MULTITASK_SIBLING_ENDPOINT_DEFAULT_PC_PLANE, projection,
        f"{family}/long-delay-endpoint/{plot_name}/default")
    task_names = list(entry.get("task_names", rules))
    if len(task_names) != len(rules):
        task_names = list(rules)

    overlay = cue_sweep
    n_colors = int(labels.max()) + 1
    if overlay is not None:
        alphas, sweeps = overlay
        unknown = [rule for rule in sweeps if rule not in task_names]
        if unknown:
            print(f"  {family} long-delay {plot_name}: sweep base rules "
                  f"{unknown} are not in {task_names}; drawing endpoints only.")
            overlay = None
        else:
            sweep_labels = {
                base_rule: _sibling_sweep_color_labels(family, rules, base_rule, sweep)
                for base_rule, sweep in sweeps.items()}
            n_colors = max(n_colors, 1 + max(
                int(np.max(trial_labels)) for trial_labels in sweep_labels.values()))
    color_for = _sibling_color_for(family, n_colors)

    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0), squeeze=False)
    trajectory_linestyles = ("-", "--")
    evr = np.asarray(entry.get("explained_variance_ratio", []), dtype=float)
    # The selected plane of a task-aligned family is drawn as it is scored,
    # each task's mean endpoint removed (paths and the sweep shifted with
    # their task); the default PC1-PC2 plane keeps the raw coordinates, which
    # show the task offset itself.
    aligned = family in _SIBLING_TASK_ALIGNED_FAMILIES
    offsets = task_offsets(projection, task_idx) if aligned else None
    panel_specs = (
        (axs[0, 0], default_pc_x, default_pc_y, default_bx, default_by, None),
        (axs[0, 1], best_pc_x, best_pc_y, best_bx, best_by, offsets),
    )
    for ax, pc_x, pc_y, bx, by, panel_offsets in panel_specs:
        shift = (np.zeros_like(projection) if panel_offsets is None
                 else np.stack([panel_offsets[task] for task in task_idx]))
        points = projection - shift
        paths = trajectories - shift[:, None, :]
        limit_points = points
        if overlay is not None:
            limit_points = np.vstack([points] + [
                (np.asarray(sweep["proj"], dtype=float)
                 - (0.0 if panel_offsets is None
                    else panel_offsets[task_names.index(base_rule)])
                 ).reshape(-1, projection.shape[1])
                for base_rule, sweep in sweeps.items()])
        for trial_index in range(projection.shape[0]):
            path = paths[trial_index][:, [bx, by]]
            finite = np.isfinite(path).all(axis=1)
            if np.count_nonzero(finite) < 2:
                continue
            task = int(task_idx[trial_index])
            ax.plot(
                path[finite, 0], path[finite, 1],
                color=color_for(labels[trial_index]), linewidth=0.65,
                alpha=0.24,
                linestyle=trajectory_linestyles[task % 2], zorder=1)
            ax.scatter(
                path[finite, 0][0], path[finite, 1][0],
                color=color_for(labels[trial_index]), edgecolor="none",
                marker=".", s=8, alpha=0.35, zorder=2)

        finite_endpoints = np.isfinite(points[:, [bx, by]]).all(axis=1)
        for task, rule in enumerate(task_names):
            for label in np.unique(labels[task_idx == task]):
                selected = ((task_idx == task) & (labels == label)
                            & finite_endpoints)
                if np.any(selected):
                    ax.scatter(
                        points[selected, bx], points[selected, by],
                        color=color_for(label), edgecolor="white",
                        linewidth=0.25,
                        marker=_MULTITASK_RULE_MARKERS[task % 2], s=31,
                        alpha=0.88, zorder=3)
        if overlay is not None:
            _draw_cue_interp_endpoint_overlay(
                ax, alphas, sweeps, task_names, bx, by, color_for, sweep_labels,
                offsets=panel_offsets)

        x_var = f" ({100 * evr[bx]:.1f}%)" if evr.size > bx else ""
        y_var = f" ({100 * evr[by]:.1f}%)" if evr.size > by else ""
        aligned_note = "" if panel_offsets is None else ", task-aligned"
        ax.set_xlabel(f"Joint {_SIBLING_DELAY_PERIOD_NAME} PC{pc_x}{x_var}{aligned_note}")
        ax.set_ylabel(f"Joint {_SIBLING_DELAY_PERIOD_NAME} PC{pc_y}{y_var}{aligned_note}")
        limit_padding = _MULTITASK_ENDPOINT_LIMIT_PADDING
        if family == "delaydm1" and plot_name == "e_modulation":
            limit_padding = _MULTITASK_DELAYDM_EMODULATION_LIMIT_PADDING
        xlim, ylim = _adaptive_pc_limits(
            limit_points, bx, by, padding=limit_padding)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_box_aspect(1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)

    if SHOW_LEGEND and plot_name == "e_modulation":
        handles = [
            plt.Line2D([], [], marker=_MULTITASK_RULE_MARKERS[task % 2],
                       markerfacecolor="0.45", markeredgecolor="white",
                       color="0.45", linewidth=0.7,
                       linestyle=trajectory_linestyles[task % 2], markersize=5.5,
                       label=_TASK_DISPLAY.get(rule, rule))
            for task, rule in enumerate(task_names)
        ]
        category_handles = _sibling_category_handles(family, labels)
        handles += category_handles
        legend_height = 0.65 + 0.3 * len(category_handles)
        if overlay is not None:
            # One entry per sweep direction: the hollow end marker is the
            # sibling's shape, so each direction needs its own handle.
            for base_rule, sweep in sweeps.items():
                target_task = task_names.index(sweep["target_rule"])
                handles.append(plt.Line2D(
                    [], [], marker=_MULTITASK_RULE_MARKERS[target_task % 2],
                    markerfacecolor="none", markeredgecolor="0.45",
                    color="0.45", linewidth=0.7, linestyle=":", markersize=5.5,
                    label=(f"{_TASK_DISPLAY.get(base_rule, base_rule)} stimulus, "
                           f"{_TASK_DISPLAY.get(sweep['target_rule'], sweep['target_rule'])} "
                           r"cue ($\alpha$ 0 $\to$ 1)")))
            legend_height += 0.3 * len(sweeps)
        legend_fig = plt.figure(figsize=(2.0, legend_height))
        legend_fig.legend(handles=handles, loc="center", frameon=False,
                          fontsize=8, handletextpad=0.5)
        _save_fig(
            legend_fig,
            _two_in_multiple_out(
                f"{_MULTITASK_SIBLING_OUTPUT_NAMES[family]}_long_delay_endpoint_"
                f"legend{name_suffix}.png"))
    fig.tight_layout(w_pad=1.5)
    overlay_note = ("" if overlay is None else
                    f"; cue sweep overlaid: {alphas.size} alphas, bases {list(sweeps)}"
                    f"{_cue_interp_view_note(sweeps)}")
    # Hollow markers here already mean the sweep's alpha = 1 end, so endpoints
    # left above the residual criterion are reported rather than drawn hollow.
    unsettled = int(np.sum(~np.asarray(
        entry.get("is_fixed", np.ones(projection.shape[0], bool)), dtype=bool)))
    unsettled_note = ("" if unsettled == 0 else
                      f"; {unsettled} endpoints above the fixed-point criterion")
    _save_fig(
        fig,
        _two_in_multiple_out(
            f"{_MULTITASK_SIBLING_OUTPUT_NAMES[family]}_long_delay_endpoint_"
            f"{output_suffix}{name_suffix}.png",
            _multitask_sibling_aname(family, plot_name)),
        extra=(f"  (default PC1-PC2; best PC{best_pc_x}-PC{best_pc_y}"
               f"{', task-aligned' if aligned else ''}; "
               f"metric={metric_name}; score={score:.3f}{overlay_note}"
               f"{unsettled_note})"))
    return True


def plot_multitask_delaydm_fixed_point_geometry():
    """Sibling-task translation analysis for DelayDM and DMCGo families.

    Produces effective-modulation and hidden-state figures for each family.
    All use their own family's joint delay-trajectory PCA only for
    visualization; quantitative metrics use the original high-dimensional
    representation. Each representation reads the run of its endpoint figure
    (`_multitask_sibling_aname`); a run's cache is loaded once however many
    representations use it.
    """
    for family, rules in _MULTITASK_SIBLING_FAMILIES.items():
        loaded = {}
        for plot_name, rep_key, output_suffix in (
                ("e_modulation", "fixed_WM", "emodulation"),
                ("hidden", "fixed_hidden", "hidden")):
            aname = _multitask_sibling_aname(family, plot_name)
            if aname not in loaded:
                path = (TWO_IN_MULTIPLES_DIR / aname
                        / f"{family}_delay_pc_projections_{aname}.pkl")
                loaded[aname] = _load_pkl_or_skip(
                    path, _multitask_sibling_hint(family, aname=aname))
            if loaded[aname] is None:
                continue
            rendered = _plot_multitask_sibling_fixed_point_geometry_representation(
                loaded[aname], family, rules, plot_name, rep_key, output_suffix)
            if rendered is False:
                break

    # Long-delay endpoints are an additional visualization, not a replacement
    # for the gradient fixed-point geometry above. Missing endpoint artifacts
    # skip only these panels so gradient-only runs remain fully supported.
    for family, rules in _MULTITASK_SIBLING_FAMILIES.items():
        loaded = {}
        for plot_name, output_suffix in (
                ("e_modulation", "emodulation"),
                ("hidden", "hidden")):
            aname = _multitask_sibling_aname(family, plot_name)
            if aname not in loaded:
                path = (TWO_IN_MULTIPLES_DIR / aname
                        / f"{family}_long_delay_endpoint_pc_projections_{aname}.pkl")
                loaded[aname] = _load_pkl_or_skip(
                    path, _multitask_sibling_hint(
                        family, "long_delay_endpoint", aname=aname))
            data = loaded[aname]
            if data is None:
                continue
            # The plain figure first, then, when the rule-cue sweep is
            # cached, a second copy with the sweep overlaid (`_cue_interp`).
            _plot_multitask_long_delay_endpoint_representation(
                data, family, rules, plot_name, output_suffix)
            cue_sweep = _cue_interp_endpoint_overlay(family, plot_name)
            if cue_sweep is not None:
                _plot_multitask_long_delay_endpoint_representation(
                    data, family, rules, plot_name, output_suffix,
                    cue_sweep=cue_sweep)


# ─── Rule-cue interpolation between the sibling rules ────────────────────────
# The multi-task counterpart of the two-task alpha figures
# (`twotask_interp_alpha_fixed_points_3d` / `_2d`): the stimulus is held at one
# base rule's trials while its cue fades into the sibling's over alpha, and the
# delay fixed point (gradient) or long-delay endpoint is traced across alpha in
# the family's joint delay basis. The markers take the alpha ramp (SCHEME
# family 5), dark at alpha=0 -> light at alpha=1, filled = converged, hollow =
# over the residual threshold (long-delay endpoints settle until they meet it,
# so they are hollow only past the settling cap; caches written before
# settling carry no mask and draw filled); the connecting
# lines carry the plain endpoint figure's grouping instead, or nothing for
# the pro / anti families (see `_cue_interp_line_colors`). Read from the
# projections that sibling_fixed_point_analysis.save_cue_interp_pc_projections
# writes.
_MULTITASK_CUE_INTERP_METHODS = ("gradient", "long_delay_endpoint")
_MULTITASK_CUE_INTERP_PANEL_IN = 1.8      # in; matches the two-task alpha figures
_MULTITASK_CUE_INTERP_LIMIT_PADDING = 0.12   # 3D view, shared over panels
_MULTITASK_CUE_INTERP_Y_PADDING = 0.08       # `2d` view, per panel, below the line range
_MULTITASK_CUE_INTERP_Y_PADDING_TOP = 0.25   # `2d` view, per panel, above the line range


def _multitask_cue_interp_projection_path(run_dir, family, aname, method):
    """Projection pickle of one family's rule-cue sweep for `method`."""
    if method == "gradient":
        return run_dir / f"{family}_cue_interp_delay_pc_projections_{aname}.pkl"
    if method == "long_delay_endpoint":
        return (run_dir / f"{family}_cue_interp_long_delay_endpoint_"
                          f"pc_projections_{aname}.pkl")
    raise ValueError(f"unknown sibling fixed-point method {method!r}")


def _multitask_cue_interp_plane(family, plot_name, method, run_dir, aname,
                                entry=None):
    """1-based PC pair the sweep is drawn in.

    The plane is chosen on the sweep itself when `entry` (the
    representation's sweeps) is given (`_sibling_sweep_pc_pair`: for DelayDM
    the pair whose fixed points stay best separated by stimulus direction at
    every alpha, for DMC the PC on which the response clusters keep their
    order beside the PC on which they swap, in that row order). When the
    sweep cannot be scored, the base figure's plane is used: the configured
    joint plane for the gradient method (`_MULTITASK_SIBLING_PC_PLANES`) and,
    for the endpoint method, the pair that best separates the run's fixed
    points (`_best_sibling_endpoint_pc_pair`), read from its cached base
    endpoint projections, with the default PC1-PC2 plane when those are
    missing (announced). Returns (pair, note) where the note names how the
    plane was chosen.
    """
    if entry and entry.get("sweeps"):
        try:
            pair, score, metric_name = _sibling_sweep_pc_pair(family, entry["sweeps"])
            return tuple(pair), f"best {metric_name} = {score:.3f}"
        except ValueError as exc:
            print(f"  {family}/{plot_name}: sweep-based PC pair unavailable "
                  f"({exc}); falling back to the base figure's plane.")
    if method == "gradient":
        return tuple(_MULTITASK_SIBLING_PC_PLANES[family][plot_name]), "configured"
    base_path = (run_dir
                 / f"{family}_long_delay_endpoint_pc_projections_{aname}.pkl")
    if base_path.exists():
        with open(base_path, "rb") as f:
            base = pickle.load(f)
        entry = base.get("representations", {}).get(plot_name)
        if entry is not None:
            try:
                pair, _, metric_name = _best_sibling_endpoint_pc_pair(
                    entry, family)
                return tuple(pair), f"best {metric_name}"
            except (KeyError, ValueError) as exc:
                print(f"  {family}/{plot_name}: best endpoint PC pair "
                      f"unavailable ({exc}); using the default plane.")
    return tuple(_MULTITASK_SIBLING_ENDPOINT_DEFAULT_PC_PLANE), "default"


def _one_trial_per_stimulus(stim_idx, magnitude, switch_scores=None):
    """Indices of one trial per stimulus direction at matched magnitudes,
    preferring trials that stay on one attractor along the sweep.

    Against a target magnitude a trial costs its distance from the target
    plus, if it switches attractor (score above
    _SIBLING_ATTRACTOR_SWITCH_FRACTION), _SIBLING_SMOOTHNESS_WEIGHT times its
    attractor-switch score (`switch_scores`, from
    `_cue_interp_attractor_switch_scores`; none counts as 0). A score at or
    below the threshold is drift, not a jump, and costs nothing: on the
    DelayDM magnitude grid every direction has a trial at every level, and
    letting that drift break the tie between exact matches would move the
    target off 1.0. The target is the trials' own magnitude at which the
    costliest direction pays least for its cheapest trial (ties broken toward
    1.0); each direction then contributes its cheapest trial (lowest index on
    ties). Returns (indices in direction order, target). Without switch
    scores the magnitudes alone decide; DMC trials all have magnitude 1 and
    are not scored, so this simply deduplicates them."""
    stim = np.asarray(stim_idx, dtype=int)
    magnitude = np.asarray(magnitude, dtype=float)
    if stim.shape != magnitude.shape or stim.size == 0:
        raise ValueError("stimulus indices and magnitudes must be non-empty "
                         "and of equal length")
    penalty = np.zeros(stim.shape)
    if switch_scores is not None:
        scores = np.asarray(switch_scores, dtype=float)
        if scores.shape != stim.shape:
            raise ValueError(f"{scores.size} switch scores for {stim.size} trials")
        penalty = np.where(scores > _SIBLING_ATTRACTOR_SWITCH_FRACTION,
                           _SIBLING_SMOOTHNESS_WEIGHT * scores, 0.0)
    members = [np.flatnonzero(stim == d) for d in np.unique(stim)]
    best = None
    for target in np.unique(magnitude):
        worst = max(float(np.min(np.abs(magnitude[m] - target) + penalty[m]))
                    for m in members)
        key = (worst, abs(float(target) - 1.0))
        if best is None or key < best[0]:
            best = (key, float(target))
    target = best[1]
    chosen = [int(m[np.argmin(np.abs(magnitude[m] - target) + penalty[m])])
              for m in members]
    return np.asarray(chosen, dtype=int), target


# A sweep trial switches attractor when, between two consecutive alphas, it
# moves away from the common motion of all trials by more than this fraction
# of a PC's span over the sweep (in any of the six cached PCs). On the
# 2026-10-22 seed 62 hidden sweep the trials it flags score 0.10-0.28 and all
# hop in the full hidden space too; the rest score 0.008-0.1. On the magnitude
# grid caches (2026-10-26) it flags 11/40 and 22/40 of that sweep's trials,
# which depart from the common motion by 0.08-0.29 in the full hidden space
# against a median of 0.05-0.08 for the rest.
_SIBLING_ATTRACTOR_SWITCH_FRACTION = 0.1
# How much a switching trial's attractor-switch score costs in the one-trial
# view against its magnitude's distance from the target
# (`_one_trial_per_stimulus`; scores at or below
# _SIBLING_ATTRACTOR_SWITCH_FRACTION cost nothing): a jump just over a tenth
# of a PC's span weighs as much as a magnitude 0.2 off. On the seed 62 hidden
# sweep of the magnitude grid caches (2026-10-26), where a DelayDM2 direction
# has no trial that stays, the magnitudes alone draw jumps of 0.21 and 0.24
# (DelayDM1 and DelayDM2 bases), 1 draws 0.14 and 0.19, and 2 leaves DelayDM1
# without a switching trial (largest score 0.09) and DelayDM2 at 0.19, every
# direction within 0.2 of its target.
_SIBLING_SMOOTHNESS_WEIGHT = 2.0
# Families whose sweeps are scored for attractor switches: the one-trial view
# weighs them and the sweep figure's run ranking weighs and checks the drawn
# trials (`_cue_interp_drawn_legibility`). DMC is not, as every trial takes
# the response-cluster swap.
_SIBLING_ATTRACTOR_SWITCH_FAMILIES = ("delaydm1",)
# A DelayDM sweep run whose drawn direction means span less than this
# fraction of a `2d` panel's range is ranked after every other run: its
# directions draw as one line. On the magnitude grid caches (2026-10-26) the
# one-trial hidden sweeps of seeds 177, 42 and 510 span under 0.01 (every
# drawn trial on one attractor) and seed 62 0.91.
_SIBLING_MIN_DIRECTION_SPREAD = 0.05


def _cue_interp_attractor_switch_scores(proj):
    """Each sweep trial's largest departure from the common motion.

    `proj` is (n_alpha, n_points, n_pc). Between consecutive alphas the
    median step over all trials is the motion the cue gives every endpoint;
    what a trial moves beyond it, per PC, is divided by that PC's span over
    the sweep (the y range of a `2d` panel). A trial that stays on its
    attractor scores near zero; one that hops to a neighboring attractor
    scores its jump as a fraction of the panel. Returns (n_points,)."""
    proj = np.asarray(proj, dtype=float)
    if proj.ndim != 3 or proj.shape[0] < 2:
        raise ValueError(f"expected (n_alpha >= 2, n_points, n_pc) sweep "
                         f"coordinates, got {proj.shape}")
    steps = np.diff(proj, axis=0)
    departure = steps - np.median(steps, axis=1, keepdims=True)
    span = proj.max(axis=(0, 1)) - proj.min(axis=(0, 1))
    span = np.where(span > 0, span, 1.0)   # a flat PC has no departure either
    return (np.abs(departure) / span).max(axis=(0, 2))


def _cue_interp_sweep_view(sweep, family):
    """The sweep as drawn: every trial, or, with SIBLING_ONE_TRIAL_PER_STIMULUS,
    one trial per stimulus direction (`_one_trial_per_stimulus`). For a
    `family` in _SIBLING_ATTRACTOR_SWITCH_FAMILIES that choice weighs each
    trial's attractor-switch score against its magnitude, and the view keeps
    the drawn trials' scores (`attractor_switch_scores`). The view is a
    shallow copy with the per-point arrays subset."""
    if not SIBLING_ONE_TRIAL_PER_STIMULUS:
        return sweep
    scores = (_cue_interp_attractor_switch_scores(sweep["proj"])
              if family in _SIBLING_ATTRACTOR_SWITCH_FAMILIES else None)
    indices, target = _one_trial_per_stimulus(
        sweep["stim_idx"], sweep["stimulus_magnitude"], scores)
    view = dict(sweep)
    view["proj"] = np.asarray(sweep["proj"])[:, indices]
    for key in ("stim_idx", "stimulus_magnitude", "group_labels"):
        if key in sweep:
            view[key] = np.asarray(sweep[key])[indices]
    for key in ("is_fixed", "rel_step_undamped"):
        if key in sweep:
            view[key] = np.asarray(sweep[key])[:, indices]
    view["one_trial_target_magnitude"] = target
    if scores is not None:
        view["attractor_switch_scores"] = scores[indices]
    return view


def _cue_interp_drawn_legibility(sweeps, family, pair):
    """How legible the `2d` panels of `sweeps` ({base rule: sweep}) are in
    the 1-based PC `pair`, over the trials the current view draws
    (`_cue_interp_sweep_view`), or None for a family whose sweeps are not
    scored for attractor switches (DMC).

    Returns {"largest_attractor_switch": the largest drawn
    `_cue_interp_attractor_switch_scores` value, each trial scored against
    its whole sweep; "direction_spread": per panel (base rule x PC) the
    median over alpha of the range of the drawn direction means over the
    panel's range, smallest over the panels}. A spread near 0 means the
    directions draw as one line, however well the separation ratio scores
    them."""
    if family not in _SIBLING_ATTRACTOR_SWITCH_FAMILIES:
        return None
    largest, spread = 0.0, np.inf
    for sweep in sweeps.values():
        view = _cue_interp_sweep_view(sweep, family)
        scores = view.get("attractor_switch_scores")
        if scores is None:   # every trial is drawn
            scores = _cue_interp_attractor_switch_scores(sweep["proj"])
        largest = max(largest, float(np.max(scores)))
        proj = np.asarray(view["proj"], dtype=float)
        stim = np.asarray(view["stim_idx"], dtype=int)
        for pc in pair:
            y = proj[:, :, pc - 1]
            means = np.stack([y[:, stim == d].mean(axis=1) for d in np.unique(stim)],
                             axis=1)
            span = float(y.max() - y.min())
            apart = means.max(axis=1) - means.min(axis=1)
            spread = min(spread, float(np.median(apart / span)) if span > 0 else 0.0)
    return {"largest_attractor_switch": largest, "direction_spread": spread}


def _cue_interp_sweeps(entry, family):
    """`entry["sweeps"]` with `_cue_interp_sweep_view` applied to each."""
    return {base_rule: _cue_interp_sweep_view(sweep, family)
            for base_rule, sweep in entry["sweeps"].items()}


def _cue_interp_view_note(sweeps):
    """Saved-message note when the sweeps show one trial per stimulus: the
    target magnitudes and, where the trials were scored for attractor
    switches, the largest drawn score and how many drawn trials switch."""
    targets = [sweep["one_trial_target_magnitude"] for sweep in sweeps.values()
               if "one_trial_target_magnitude" in sweep]
    if not targets:
        return ""
    note = ("; one trial per stimulus, magnitude ≈ "
            + ", ".join(f"{t:g}" for t in targets))
    scores = [np.asarray(sweep["attractor_switch_scores"], dtype=float)
              for sweep in sweeps.values() if "attractor_switch_scores" in sweep]
    if scores:
        drawn = np.concatenate(scores)
        n_switching = int(np.sum(drawn > _SIBLING_ATTRACTOR_SWITCH_FRACTION))
        note += (f"; largest attractor switch drawn {drawn.max():.2f}, "
                 f"{n_switching} of {drawn.size} drawn trials above "
                 f"{_SIBLING_ATTRACTOR_SWITCH_FRACTION:g}")
    return note


def _cue_interp_sweep_arrays(sweep, context):
    """(proj (n_alpha, n_points, n_pc), converged mask (n_alpha, n_points))."""
    proj = np.asarray(sweep["proj"], dtype=float)
    if proj.ndim != 3:
        raise ValueError(f"{context}: expected (n_alpha, n_points, n_pc) "
                         f"coordinates, got {proj.shape}")
    good = np.asarray(
        sweep.get("is_fixed", np.ones(proj.shape[:2], dtype=bool)), dtype=bool)
    if good.shape != proj.shape[:2]:
        raise ValueError(f"{context}: convergence mask {good.shape} does not "
                         f"match coordinates {proj.shape[:2]}")
    return proj, good


# Line colors of the sweep figures follow the clusters of each family's plain
# endpoint figure, while the markers keep the alpha ramp, so hue on the line
# and hue on the markers carry different things.
#   DMC: the plain figure separates two memory clusters that cut across task
#   and stimulus (`sibling_fixed_point_analysis._dmc_category_labels`). Stimulus
#   category 1 is locations 0-3 (< pi), category 2 locations 4-7. DMCGo
#   responds when the second stimulus matches the first, DMCNoGo when it does
#   not, so a DMCGo trial with a category-1 stimulus and a DMCNoGo trial with
#   a category-2 stimulus both respond to a category-1 second stimulus. The
#   cluster is therefore the category the network must respond to: "respond
#   to category 1" = DMCGo 0-3 with DMCNoGo 4-7 (label 1), "respond to
#   category 2" = the complement (label 0). A line takes the cluster of its
#   base trial (alpha = 0), categorical c_vals colors (SCHEME family 4), so
#   the swap under the sibling's cue is visible.
#   DelayDM: the plain figure's clusters are the stimulus directions, so a
#   line takes its direction's rainbow color (family 1), as the endpoints do.
#   MemoryPro / MemoryAnti and DelayPro / DelayAnti: no color for the
#   stimulus. Every line is the connector of the two-task alpha figures
#   (`_render_interp_alpha_fp_2d`), the ramp's mid tone, so hue carries alpha
#   only.
_CUE_INTERP_CLUSTER_COLORS = {1: c_vals[1], 0: c_vals[2]}   # blue, green
_CUE_INTERP_CLUSTER_NAMES = {1: "Respond to category 1",
                             0: "Respond to category 2"}
_CUE_INTERP_PLAIN_LINE_FAMILIES = ("delaygo", "fdgo")   # drawn as the two-task alpha figures
_SIBLING_N_STIM = 8      # the task generator's eight stimulus directions
# The eight DMC stimulus locations (`core.mpn_tasks.dmc_`), offset from the
# ring directions 2 pi k / 8 so none lies on the category boundary at 0 / pi;
# location k maps to direction index k, and location < pi is category 1.
_DMC_STIMULUS_LOCATIONS = np.array(
    [0.05, 0.30, 0.55, 0.80, 1.05, 1.30, 1.55, 1.80]) * np.pi


def _cue_interp_sweep_groups(family, rules, base_rule, sweep):
    """Per-point cluster labels of one sweep, or None for families without.

    Saved `group_labels` are used when the projection cache carries them;
    otherwise the DMC labels are derived from the base rule and stimulus
    exactly as the plain endpoint figure derives them."""
    if "group_labels" in sweep:
        return np.asarray(sweep["group_labels"], dtype=int)
    if family != "dmcgo":
        return None
    stim = np.asarray(sweep["stim_idx"], dtype=int)
    base_task = list(rules).index(base_rule)
    half = max(_SIBLING_N_STIM, int(stim.max()) + 1) // 2
    return ((base_task == 0) == (stim < half)).astype(int)


def _cue_interp_line_colors(family, groups, sweep):
    """One line color per sweep point: the memory cluster when the family has
    clusters (`groups`), else the stimulus direction's rainbow color. None for
    a family whose lines show neither (_CUE_INTERP_PLAIN_LINE_FAMILIES)."""
    if family in _CUE_INTERP_PLAIN_LINE_FAMILIES:
        return None
    if groups is not None:
        return [_CUE_INTERP_CLUSTER_COLORS[int(label)] for label in groups]
    stim = np.asarray(sweep["stim_idx"], dtype=int)
    n_stim = max(_SIBLING_N_STIM, int(stim.max()) + 1)
    return [stim_color(int(s), n_stim) for s in stim]


def _cue_interp_cluster_handles(groups_by_sweep):
    """Legend entries for the clusters present in a figure's sweeps."""
    present = sorted({int(label) for groups in groups_by_sweep.values()
                      if groups is not None for label in np.unique(groups)},
                     reverse=True)
    return [mpl.lines.Line2D([], [], color=_CUE_INTERP_CLUSTER_COLORS[label],
                             linewidth=1.4,
                             label=f"{_CUE_INTERP_CLUSTER_NAMES[label]} "
                                   r"($\alpha$ = 0)")
            for label in present]


def _cue_interp_legend_handles(family, rules, method, entry):
    """Legend entries of one family's sweep figures for `method`.

    The cluster lines when the family has memory clusters (DMC), and the
    filled / hollow convergence markers for the gradient method, or for an
    endpoint sweep with a point left above the residual criterion; the
    stimulus-direction lines of DelayDM are documented by the stimulus
    colorwheel instead. Empty when nothing needs explaining."""
    groups_by_sweep = {
        base_rule: _cue_interp_sweep_groups(family, rules, base_rule, sweep)
        for base_rule, sweep in entry["sweeps"].items()}
    handles = _cue_interp_cluster_handles(groups_by_sweep)
    unconverged = any(not np.all(sweep.get("is_fixed", True))
                      for sweep in entry["sweeps"].values())
    if method == "gradient" or unconverged:
        handles += [
            mpl.lines.Line2D([], [], marker="o", linestyle="None",
                             markerfacecolor="0.3", markeredgecolor="none",
                             markersize=4, label="Converged"),
            mpl.lines.Line2D([], [], marker="o", linestyle="None",
                             markerfacecolor="none", markeredgecolor="0.3",
                             markersize=4, label="Not converged"),
        ]
    return handles


def _save_cue_interp_legend(handles, out_path):
    """Save the sweep figures' legend as its own small figure."""
    if not SHOW_LEGEND or not handles:
        return False
    legend_fig = plt.figure(figsize=(2.0, 0.35 + 0.3 * len(handles)))
    legend_fig.legend(handles=handles, loc="center", frameon=False,
                      fontsize=8, handletextpad=0.5, handlelength=1.6)
    _save_fig(legend_fig, out_path)
    return True


def _draw_cue_interp_sweep(ax, alphas, y, good, line_colors, z=None):
    """Trace every sweep trial across alpha on `ax`.

    x is alpha; `y` (and `z` for a 3D axes) are (n_alpha, n_points)
    coordinates of the trials along alpha. Each line takes its entry of
    `line_colors` (cluster or stimulus direction, see
    `_cue_interp_line_colors`), or, when that is None, the connector of the
    two-task alpha figures (the ramp's mid tone, fainter, so the markers carry
    the gradient); each alpha's markers take the ramp color at that alpha,
    filled when converged and hollow otherwise.
    """
    t = _alpha_ramp_norm(alphas)
    line_alpha = 0.75
    if line_colors is None:
        line_colors, line_alpha = [_alpha_ramp_color(0.5)] * y.shape[1], 0.5
    for s in range(y.shape[1]):
        coords = (alphas, y[:, s]) if z is None else (alphas, y[:, s], z[:, s])
        ax.plot(*coords, "-", color=line_colors[s], linewidth=1.1, alpha=line_alpha,
                zorder=2)
    for ai in range(alphas.size):
        col = _alpha_ramp_color(t[ai])
        for mask, style in ((good[ai], dict(color=col, edgecolor="none")),
                            (~good[ai], dict(facecolor="none", edgecolor=col,
                                             linewidth=0.7))):
            if not np.any(mask):
                continue
            x_at = np.full(int(mask.sum()), alphas[ai])
            coords = ((x_at, y[ai, mask]) if z is None
                      else (x_at, y[ai, mask], z[ai, mask]))
            ax.scatter(*coords, marker="o", s=12, alpha=0.9, zorder=3, **style)


def _cue_interp_panel_ylim(values):
    """Axis limits hugging the lines drawn in one panel: their finite range
    padded by `_MULTITASK_CUE_INTERP_Y_PADDING` of that range below and by
    `_MULTITASK_CUE_INTERP_Y_PADDING_TOP` above."""
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (-1.0, 1.0)
    lo, hi = float(values.min()), float(values.max())
    span = max(hi - lo, 1e-9)
    return (lo - _MULTITASK_CUE_INTERP_Y_PADDING * span,
            hi + _MULTITASK_CUE_INTERP_Y_PADDING_TOP * span)


def _cue_interp_column_title(base_rule, target_rule):
    """Two-line panel title: whose stimulus is held, whose cue it fades to."""
    return (f"{_TASK_DISPLAY.get(base_rule, base_rule)} stimulus\n"
            f"→ {_TASK_DISPLAY.get(target_rule, target_rule)} cue")


def _cue_interp_axis_limits(sweeps, index):
    """Shared limits of one PC over every base rule's sweep."""
    values = np.concatenate([
        np.asarray(sweep["proj"], dtype=float)[:, :, index].ravel()
        for sweep in sweeps.values()])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (-1.0, 1.0)
    lo, hi = float(values.min()), float(values.max())
    span = max(hi - lo, 1e-9)
    pad = _MULTITASK_CUE_INTERP_LIMIT_PADDING * span
    return (lo - pad, hi + pad)


def _render_multitask_cue_interp_2d(entry, alphas, family, method, pair,
                                    out_path, plane_note, rules=None,
                                    period_name=_SIBLING_DELAY_PERIOD_NAME):
    """x = alpha, y = one joint PC (`period_name` names the period the
    basis was fitted on); rows are the plane's two PCs and
    columns the base rules whose stimulus is held (two for DelayDM, one for
    DMC). Each panel's y limits hug its own lines (`_cue_interp_panel_ylim`),
    so columns are not on a shared scale; the 3D view below uses the same
    plane. Lines are colored by the plain endpoint figure's clusters (the
    base trial's memory cluster for DMC, the stimulus direction for DelayDM),
    or all alike for the pro / anti families (`_cue_interp_line_colors`)."""
    _ensure_out_dir()
    rules = _MULTITASK_SIBLING_FAMILIES[family] if rules is None else rules
    sweeps = _cue_interp_sweeps(entry, family)
    n_cols = len(sweeps)
    first = next(iter(sweeps.values()))
    pc_x, pc_y, bx, by = _paper_pc_indices(
        pair, np.asarray(first["proj"])[0], f"{family}/cue-interp/{method}")
    groups_by_sweep = {
        base_rule: _cue_interp_sweep_groups(family, rules, base_rule, sweep)
        for base_rule, sweep in sweeps.items()}
    # No shared x axis: every panel keeps its own 0 / 1 tick labels, so a
    # panel read on its own still shows where the sweep starts and ends.
    # Square panels (box aspect 1), as in the other association figures; the
    # figure is tall enough for two squares plus titles and the alpha label.
    fig, axs = plt.subplots(
        2, n_cols,
        figsize=(_MULTITASK_CUE_INTERP_PANEL_IN * n_cols,
                 2 * _MULTITASK_CUE_INTERP_PANEL_IN + 0.9),
        squeeze=False, layout="constrained")
    xpad = 0.1 * max(alphas.max() - alphas.min(), 1e-9)
    for row, (pc, index) in enumerate(((pc_x, bx), (pc_y, by))):
        for col, (base_rule, sweep) in enumerate(sweeps.items()):
            ax = axs[row, col]
            proj, good = _cue_interp_sweep_arrays(
                sweep, f"{family}/cue-interp/{method}/{base_rule}")
            colors = _cue_interp_line_colors(family, groups_by_sweep[base_rule], sweep)
            drawn = proj[:, :, index]
            _draw_cue_interp_sweep(ax, alphas, drawn, good, line_colors=colors)
            ax.set_xlim(alphas.min() - xpad, alphas.max() + xpad)
            # y limits hug the lines of THIS panel, not shared across columns.
            ax.set_ylim(*_cue_interp_panel_ylim(drawn))
            ax.set_xticks([alphas.min(), alphas.max()])
            ax.set_xticklabels([f"{alphas.min():g}", f"{alphas.max():g}"])
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
            ax.tick_params(axis="x", labelsize=7, labelbottom=True)
            ax.tick_params(axis="y", labelleft=False)
            ax.set_box_aspect(1)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(f"Joint {period_name} PC{pc}", fontsize=7)
            if row == 0:
                ax.set_title(_cue_interp_column_title(
                    base_rule, sweep["target_rule"]), fontsize=6.5)
            else:
                ax.set_xlabel(r"Rule cue $\alpha$", fontsize=8, labelpad=-2)
    # The legend is a separate figure (`_save_cue_interp_legend`), so the
    # panels hold nothing but the sweep.
    fig.get_layout_engine().set(w_pad=0.005, h_pad=0.005, hspace=0.15,
                                wspace=0.05)
    if family in _CUE_INTERP_PLAIN_LINE_FAMILIES:
        coloring = "all lines in one color"
    elif all(g is None for g in groups_by_sweep.values()):
        coloring = "lines colored by stimulus direction"
    else:
        coloring = "lines colored by alpha = 0 cluster"
    _save_fig(fig, out_path,
              extra=(f"  ({method}; Joint {period_name} PC{pc_x}-PC{pc_y}, {plane_note}; "
                     f"{alphas.size} alphas; bases {list(sweeps)}; "
                     f"{coloring}{_cue_interp_view_note(sweeps)})"))


def _render_multitask_cue_interp_3d(entry, alphas, family, method, pair,
                                    out_path, plane_note, rules=None,
                                    period_name=_SIBLING_DELAY_PERIOD_NAME):
    """3D view of `_render_multitask_cue_interp_2d`: x = alpha, y/z = the two
    joint PCs of the same plane, one panel per base rule. Panel geometry
    and axis styling follow the two-task alpha 3D figure so the two read as a
    pair; lines are colored as in the 2D view."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (enables 3d projection)
    _ensure_out_dir()
    rules = _MULTITASK_SIBLING_FAMILIES[family] if rules is None else rules
    sweeps = _cue_interp_sweeps(entry, family)
    n_cols = len(sweeps)
    first = next(iter(sweeps.values()))
    pc_x, pc_y, bx, by = _paper_pc_indices(
        pair, np.asarray(first["proj"])[0], f"{family}/cue-interp/{method}")
    ylim = _cue_interp_axis_limits(sweeps, bx)
    zlim = _cue_interp_axis_limits(sweeps, by)
    fig = plt.figure(figsize=(_MULTITASK_CUE_INTERP_PANEL_IN * n_cols, 1.9))
    for col, (base_rule, sweep) in enumerate(sweeps.items()):
        ax = fig.add_subplot(1, n_cols, col + 1, projection="3d")
        proj, good = _cue_interp_sweep_arrays(
            sweep, f"{family}/cue-interp/{method}/{base_rule}")
        _draw_cue_interp_sweep(
            ax, alphas, proj[:, :, bx], good, z=proj[:, :, by],
            line_colors=_cue_interp_line_colors(
                family, _cue_interp_sweep_groups(family, rules, base_rule, sweep),
                sweep))
        ax.set_xlim(alphas.min(), alphas.max())
        ax.set_ylim(*ylim)
        ax.set_zlim(*zlim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel(r"$\alpha$", fontsize=7, labelpad=-15)
        ax.set_ylabel(f"{period_name} PC{pc_x}", fontsize=7, labelpad=-17)
        ax.set_zlabel(f"{period_name} PC{pc_y}", fontsize=7, labelpad=-17)
        ax.set_xticks([alphas.min(), alphas.max()])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.tick_params(axis="both", labelsize=7, pad=-2)
        ax.view_init(elev=18, azim=-60)
        ax.grid(False)
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane.pane.set_visible(False)
        ax.patch.set_alpha(0.0)
        ax.set_title(_cue_interp_column_title(base_rule, sweep["target_rule"]),
                     fontsize=6.5, y=0.97)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.02, top=0.9, wspace=0.12)
    _save_fig(fig, out_path,
              extra=(f"  ({method}; Joint {period_name} PC{pc_x}-PC{pc_y}, {plane_note}; "
                     f"{alphas.size} alphas; bases {list(sweeps)}"
                     f"{_cue_interp_view_note(sweeps)})"))


def plot_multitask_sibling_cue_interp():
    """
    Figures: the rule cue interpolated between the two sibling rules of each
    family, for both sibling methods, in the family's joint delay basis:
      2inm_{delaydm,dmcgo}_cue_interp_{gradient,long_delay_endpoint}_{emodulation,hidden}_{2d,3d}_{seed}.png
      2inm_{delaydm,dmcgo}_cue_interp_{gradient,long_delay_endpoint}_legend.png
    `2d` draws one line per trial against alpha for each PC of the plane and
    `3d` the trial lines in the plane against alpha, both colored by the
    trial's group (stimulus direction for DelayDM, memory cluster for DMC).
    The legend is its own figure per family and method, holding the DMC
    cluster lines and the gradient method's converged / hollow markers
    (absent when nothing needs explaining).
    The stimulus is held at a base rule's trials (both DelayDM rules in turn,
    since they use different modalities; DMCGo alone, since DMCGo and DMCNoGo
    share one stimulus structure) while the cue moves from the base rule
    (alpha=0) to the sibling (alpha=1). Gradient sweeps trace TRUE delay fixed
    points solved by optimization; endpoint sweeps trace each trial's long
    delay settled to the same residual criterion. The plane is chosen on the
    sweep itself (`_multitask_cue_interp_plane`); for DMC its first PC keeps
    the response clusters' order along the sweep and its second swaps them,
    so the `2d` rows read "what was seen" and "what to respond to". With
    SIBLING_ONE_TRIAL_PER_STIMULUS (on by default) every view shows one trial
    per stimulus direction, which for DelayDM weighs matched magnitudes
    against trials that stay on one attractor along the sweep. Each
    representation reads the run selected for its sweep figure
    (`_multitask_sibling_aname`) from
    two_in_multiples/{aname}/{family}_cue_interp_*pc_projections_{aname}.pkl,
    loaded once per run; a representation or method without that cache is
    skipped.
    """
    for family, rules in _MULTITASK_SIBLING_FAMILIES.items():
        for method in _MULTITASK_CUE_INTERP_METHODS:
            loaded = {}
            legend_handles = {}
            for plot_name, output_suffix in (
                    ("e_modulation", "emodulation"),
                    ("hidden", "hidden")):
                aname = _multitask_sibling_aname(family, plot_name, "sweep")
                run_dir = TWO_IN_MULTIPLES_DIR / aname
                path = _multitask_cue_interp_projection_path(
                    run_dir, family, aname, method)
                if aname not in loaded:
                    loaded[aname] = _load_pkl_or_skip(
                        path,
                        _multitask_sibling_hint(family, method, aname=aname)
                        + " (its rule-cue sweep writes this file).")
                    if (loaded[aname] is not None
                            and loaded[aname].get("kind") != "cue_interp"):
                        print(f"  Skipped {path.name}: not a rule-cue sweep "
                              "projection.")
                        loaded[aname] = None
                data = loaded[aname]
                if data is None:
                    continue
                alphas = np.asarray(data["alphas"], dtype=float)
                entry = data.get("representations", {}).get(plot_name)
                if not entry or not entry.get("sweeps"):
                    print(f"  Skipped {family}/{method}/{plot_name}: no sweep "
                          "in the projection cache.")
                    continue
                pair, plane_note = _multitask_cue_interp_plane(
                    family, plot_name, method, run_dir, aname, entry=entry)
                stem = (f"{_MULTITASK_SIBLING_OUTPUT_NAMES[family]}_cue_interp_"
                        f"{method}_{output_suffix}")
                _render_multitask_cue_interp_2d(
                    entry, alphas, family, method, pair,
                    _two_in_multiple_out(f"{stem}_2d.png", aname), plane_note)
                _render_multitask_cue_interp_3d(
                    entry, alphas, family, method, pair,
                    _two_in_multiple_out(f"{stem}_3d.png", aname), plane_note)
                for handle in _cue_interp_legend_handles(family, rules, method, entry):
                    legend_handles.setdefault(handle.get_label(), handle)
            # One legend per family and method, shared by both
            # representations (whose runs may differ, so it holds every entry
            # either needs) and all views; nothing to save when the sweep
            # needs no explanation (DelayDM endpoints).
            if legend_handles:
                _save_cue_interp_legend(
                    list(legend_handles.values()),
                    _two_in_multiple_out(
                        f"{_MULTITASK_SIBLING_OUTPUT_NAMES[family]}_cue_interp_"
                        f"{method}_legend.png"))


# ─── Figures: sibling-task cohort statistics ─────────────────────────────────
# multiple_task/sibling_cohort.py reads every cached SIBLING_L2 run's settled
# endpoints (long delay; long stimulus for MemoryPro / MemoryAnti; long
# response for DelayPro / DelayAnti) and
# rule-cue sweeps in the full state space, with no PC pair and no run chosen,
# and saves one value per run, family and representation. The
# plot_sibling_cohort_* figures below draw those values, one statistic per
# figure, so the sibling illustrations, which show the best plane of the best
# run, have the whole cohort behind them. The names and the schema must agree
# with the script (test_sibling_cohort checks). The illustrations of the
# pro / anti families (endpoints, rule-cue sweep) follow their cohort figure
# at the end of this section; they read the per-run caches, not the cohort
# summary.
SIBLING_COHORT_RESULT_NAME = "sibling_cohort_results.pkl"
_SIBLING_COHORT_SCHEMA_VERSION = 2
_SIBLING_COHORT_REPRESENTATIONS = (("hidden", "Hidden"), ("e_modulation", r"W $\odot$ M"))
_SIBLING_COHORT_FAMILY_LABELS = {"delaydm1": "DelayDM", "dmcgo": "DMC"}
# The pro / anti families: two rules that see one stimulus and answer with its
# direction or with the opposite one, each read and settled in one period.
# MemoryPro / MemoryAnti are read in the stimulus period, before their memory
# delay; DelayPro / DelayAnti, whose stimulus stays on to the end of the
# trial, in the response period. sibling_cohort.py analyzes them only where
# their caches exist (OPTIONAL_FAMILIES). One set of figure functions draws
# both (`_plot_pro_anti_*`); per family: the token of its settled-endpoint
# caches (sibling_fixed_point_analysis.settled_endpoint_tag), the period as
# the axes name it, its name in the saved messages (`label`) and in the skip
# messages (`name`), and the names of its figures (the cohort statistic, the
# endpoints, and the stem of the rule-cue sweep figures).
_MEMORY_FAMILY = "delaygo"
_DELAYPRO_FAMILY = "fdgo"
_PRO_ANTI_FAMILIES = {
    _MEMORY_FAMILY: {
        "endpoint_tag": "long_stimulus_endpoint", "period": "Stimulus",
        "label": "MemoryPro/Anti", "name": "MemoryPro / MemoryAnti",
        "cohort_figure": "sibling_cohort_ring_cosine",
        "endpoint_figure": "memory_stimulus_endpoints",
        "sweep_stem": "memory_cue_interp"},
    _DELAYPRO_FAMILY: {
        "endpoint_tag": "long_response_endpoint", "period": "Response",
        "label": "DelayPro/Anti", "name": "DelayPro / DelayAnti",
        "cohort_figure": "sibling_cohort_ring_cosine_delaypro",
        "endpoint_figure": "delaypro_response_endpoints",
        "sweep_stem": "delaypro_cue_interp"},
}
_SIBLING_COHORT_OPTIONAL_FAMILY_LABELS = {
    family: spec["label"] for family, spec in _PRO_ANTI_FAMILIES.items()}
# A family settled in the response period answers while its stimulus is on,
# so a ring cosine near +1 is what the input drive alone gives. Its hidden
# state is therefore drawn between two references that sibling_cohort.py
# saves for it (`readout_statistics`): the response to the same input through
# the unmodulated weights, and the settled endpoints within the readout plane
# (the hidden directions the response outputs read). (statistic, column
# label), in drawing order; the figure adds them when every run has them.
_PRO_ANTI_REFERENCE_COLUMNS = (("ring_cosine_unmodulated", "Hidden\n(M = 0)"),
                               ("ring_cosine_same", "Hidden"),
                               ("ring_cosine_readout", "Hidden\n(readout)"))
_PRO_ANTI_REFERENCE_NOTE_KEYS = ("ring_cosine_unmodulated", "ring_cosine_readout",
                                 "readout_share")
_SIBLING_COHORT_POINT_SIZE = 20
_SIBLING_COHORT_HALF_WIDTH = 0.27
_SIBLING_COHORT_FIGSIZE = (2.5, 2.5)
_SIBLING_COHORT_WIDE_FIGSIZE = (3.4, 2.5)
# Log-axis limits of the category-memory figure; separations beyond them are
# drawn hollow at the edge. 1/8 catches a rule with no category axis (seed 434
# DMCGo), 64 a rule whose trials of a category collapse onto one point.
_SIBLING_COHORT_MEMORY_LIMITS = (0.125, 64.0)


def _sibling_cohort_hint():
    return (f"Run python multiple_task/sibling_cohort.py --feature "
            f"{multitask_feature(SIBLING_L2)} first.")


def _load_sibling_cohort():
    """The saved per-run entries of the SIBLING_L2 cohort, by seed, or None
    with a note when the results are missing, of another cohort or schema,
    or hold fewer than two runs. Nothing is recomputed here."""
    path = TWO_IN_MULTIPLES_DIR / SIBLING_COHORT_RESULT_NAME
    saved = _load_pkl_or_skip(path, _sibling_cohort_hint())
    if saved is None:
        return None
    cohort = multitask_feature(SIBLING_L2)
    try:
        if saved.get("schema_version") != _SIBLING_COHORT_SCHEMA_VERSION:
            raise ValueError(f"schema_version {saved.get('schema_version')!r}")
        if saved.get("feature") != cohort:
            raise ValueError(f"results of {saved.get('feature')!r}, not the {cohort} cohort")
        runs = sorted(saved["runs"].values(), key=lambda entry: int(entry["seed"]))
        for entry in runs:
            for family in _SIBLING_COHORT_FAMILY_LABELS:
                for representation, _ in _SIBLING_COHORT_REPRESENTATIONS:
                    if not entry["families"][family][representation]:
                        raise ValueError(f"seed {entry['seed']}: empty {family} {representation}")
    except (KeyError, TypeError, ValueError) as error:
        print(f"  Skipped: incompatible {path.name} ({error}). {_sibling_cohort_hint()}")
        return None
    if len(runs) < 2:
        print(f"  Skipped: {len(runs)} run(s) with sibling cohort results; need >= 2.")
        return None
    return runs


def _sibling_cohort_columns(runs, family, key):
    """[(representation label, values over runs)] of one saved statistic."""
    return [(label, np.array([entry["families"][family][representation][key] for entry in runs],
                             dtype=float))
            for representation, label in _SIBLING_COHORT_REPRESENTATIONS]


def _sibling_cohort_note(runs, family, key, decimals=3):
    """'key: hidden <median>, e_modulation <median>' for the saved message."""
    medians = []
    for representation, _ in _SIBLING_COHORT_REPRESENTATIONS:
        median = np.median([entry["families"][family][representation][key] for entry in runs])
        medians.append(f"{representation} {median:.{decimals}f}")
    label = {**_SIBLING_COHORT_FAMILY_LABELS, **_SIBLING_COHORT_OPTIONAL_FAMILY_LABELS}[family]
    return f"{label} {key}: {', '.join(medians)}"


def _draw_sibling_cohort(ax, groups, n_runs, floor=None, ceiling=None,
                         color=_SCATTER_POINT_COLOR):
    """One column per (label, values) of every group in `groups`, the groups
    one column apart behind a dotted divider: every run a point in `color`
    (the statistics blue; the lesion-mode task-specificity size figure
    passes its grey), its points within a group joined by a thin line (one
    network), the median over runs as a black dash with the interquartile
    range as a bar. Values at or beyond `floor` / `ceiling` (a log axis
    whose extremes would squeeze the rest) are drawn hollow at that edge.
    Returns the tick positions."""
    offsets = _run_offsets(n_runs, 0.05, _SIBLING_COHORT_HALF_WIDTH)
    low = -np.inf if floor is None else floor
    high = np.inf if ceiling is None else ceiling
    positions, labels, start = [], [], 0
    for index, columns in enumerate(groups):
        if index:
            ax.axvline(start - 1, color="0.3", linewidth=0.6, linestyle=":", zorder=1)
        xs = [start + k for k in range(len(columns))]
        shown = [(label, np.clip(values, low, high)) for label, values in columns]
        for run in range(n_runs):
            ax.plot([x + offsets[run] for x in xs], [values[run] for _, values in shown],
                    color="0.85", linewidth=0.5, zorder=2)
        for x, (label, values), (_, drawn) in zip(xs, columns, shown):
            hollow = (values <= low) | (values >= high)
            ax.scatter(x + offsets[~hollow], drawn[~hollow], s=_SIBLING_COHORT_POINT_SIZE,
                       color=color, edgecolors="none", zorder=3)
            if hollow.any():
                ax.scatter(x + offsets[hollow], drawn[hollow], s=_SIBLING_COHORT_POINT_SIZE,
                           facecolors="white", edgecolors=color, linewidths=0.8, zorder=3)
            q25, median, q75 = np.percentile(drawn, [25, 50, 75])
            ax.vlines(x, q25, q75, color=_TREND_LINE_COLOR, linewidth=1.0, zorder=4)
            ax.hlines(median, x - _SIBLING_COHORT_HALF_WIDTH, x + _SIBLING_COHORT_HALF_WIDTH,
                      color=_TREND_LINE_COLOR, linewidth=1.8, zorder=4)
            positions.append(x)
            labels.append(label)
        start = xs[-1] + 2
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlim(-0.6, positions[-1] + 0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=7)
    return positions


def _sibling_cohort_figure(groups, n_runs, ylabel, figsize=_SIBLING_COHORT_FIGSIZE, floor=None,
                           ceiling=None):
    """One sibling cohort figure: the columns of `groups` drawn by
    `_draw_sibling_cohort` (`floor` and `ceiling` passed on), `ylabel`, and
    the legend with the run count."""
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    positions = _draw_sibling_cohort(ax, groups, n_runs, floor=floor, ceiling=ceiling)
    ax.set_ylabel(ylabel, fontsize=7)
    handles = [mpl.lines.Line2D([], [], marker="o", linestyle="none", color=_SCATTER_POINT_COLOR,
                                markeredgecolor="none", markersize=4, label="run"),
               mpl.lines.Line2D([], [], color=_TREND_LINE_COLOR, linewidth=1.8,
                                label="median, IQR")]
    _seeds_legend(ax, handles, n_runs)
    return fig, ax, positions


def plot_sibling_cohort_translation():
    """
    Figure: 2inm_sibling_cohort_translation.png — for every cached run
    of the SIBLING_L2 cohort, how far the two DelayDM rules store the same
    stimulus at places that differ by one translation: the fraction of the
    mean squared displacement between the two tasks' matched settled
    endpoints (same direction and magnitude) that one shared vector accounts
    for, in the full hidden-state and W ⊙ M spaces (1: a pure translation;
    core.sibling_geometry.translation_metrics). One point per run, a run's
    two representations joined, the median over runs as a black dash with the
    interquartile range. The DelayDM endpoint figure shows this translation
    in one run's best plane; nothing is recomputed here
    (multiple_task/sibling_cohort.py).
    """
    _ensure_out_dir()
    runs = _load_sibling_cohort()
    if runs is None:
        return
    columns = _sibling_cohort_columns(runs, "delaydm1", "translation_explained")
    fig, ax, _ = _sibling_cohort_figure(
        [columns], len(runs), "Cross-task displacement\nexplained by one translation")
    ax.axhline(1.0, color="0.6", linewidth=0.6, linestyle="--", zorder=1)
    ax.set_ylim(0.0, 1.08)
    _save_fig(fig, _two_in_multiple_out("sibling_cohort_translation.png"),
              extra=f"  {len(runs)} runs; "
                    f"{_sibling_cohort_note(runs, 'delaydm1', 'translation_explained')}; "
                    f"{_sibling_cohort_note(runs, 'delaydm1', 'geometry_r')}")


def plot_sibling_cohort_alignment():
    """
    Figure: 2inm_sibling_cohort_alignment.png — whether the same
    stimulus direction clusters across the two DelayDM rules once that
    translation is removed: per run and representation, the separation of
    the pooled settled endpoints by stimulus direction
    (core.sibling_geometry.separation_score, full space) with each task's
    mean removed, divided by the raw separation, on a log axis with 1
    marked. Above 1 in every run means the raw endpoints separate by task
    first and by direction only once the task-wide offset is gone, which is
    why the DelayDM endpoint figure draws its selected plane task-aligned.
    """
    _ensure_out_dir()
    runs = _load_sibling_cohort()
    if runs is None:
        return
    columns = _sibling_cohort_columns(runs, "delaydm1", "alignment_gain")
    fig, ax, _ = _sibling_cohort_figure(
        [columns], len(runs), "Direction separation,\ntask means removed / raw")
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax.axhline(1.0, color="0.6", linewidth=0.6, linestyle="--", zorder=1)
    low = min(0.8, min(values.min() for _, values in columns) * 0.9)
    ax.set_ylim(low, max(values.max() for _, values in columns) * 1.2)
    counts = "; ".join(f"{representation} {int(np.sum(values > 1))}/{values.size} runs above 1"
                       for (representation, _), (_, values)
                       in zip(_SIBLING_COHORT_REPRESENTATIONS, columns))
    _save_fig(fig, _two_in_multiple_out("sibling_cohort_alignment.png"),
              extra=f"  {len(runs)} runs; "
                    f"{_sibling_cohort_note(runs, 'delaydm1', 'alignment_gain')}; {counts}")


def plot_sibling_cohort_cue_transfer():
    """
    Figure: 2inm_sibling_cohort_cue_transfer.png — whether the rule cue
    alone carries the delay state to the sibling task's endpoint. Per run,
    family and representation, the distance of each sweep trial's settled
    endpoint at alpha = 1 (the base rule's stimulus under the sibling's cue)
    from the sibling task's endpoint of the same stimulus, as a fraction of
    the distance between the two tasks (DelayDM: the matched endpoint and the
    task translation's length; DMC: the DMCNoGo centroid of the trial's
    stimulus category and the Go-NoGo centroid distance of that category),
    median over the trials. 0 means the alpha = 1 endpoint lies on the
    sibling's, 1 that it came no nearer than the task gap. DelayDM's
    alpha = 1 input (its stimulus modality with the other rule's cue) was
    never trained; DMC's is a trained DMCNoGo trial.
    """
    _ensure_out_dir()
    runs = _load_sibling_cohort()
    if runs is None:
        return
    families = ("delaydm1", "dmcgo")
    groups = [_sibling_cohort_columns(runs, family, "cue_end_residual") for family in families]
    fig, ax, positions = _sibling_cohort_figure(
        groups, len(runs), "Distance of the α = 1 end to the\nsibling's endpoint / task distance",
        figsize=_SIBLING_COHORT_WIDE_FIGSIZE)
    ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=1)
    ax.axhline(1.0, color="0.6", linewidth=0.6, linestyle="--", zorder=1)
    highest = max(values.max() for columns in groups for _, values in columns)
    # A little room below 0: endpoints that land on the sibling's sit at 0
    # and would otherwise be cut by the axis.
    ax.set_ylim(-0.04, max(1.1, highest * 1.1))
    below_ticks = mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for family, first in zip(families, positions[::len(_SIBLING_COHORT_REPRESENTATIONS)]):
        ax.text(first + (len(_SIBLING_COHORT_REPRESENTATIONS) - 1) / 2, -0.2,
                _SIBLING_COHORT_FAMILY_LABELS[family], transform=below_ticks,
                ha="center", va="top", fontsize=7)
    _save_fig(fig, _two_in_multiple_out("sibling_cohort_cue_transfer.png"),
              extra=f"  {len(runs)} runs; " + "; ".join(
                  _sibling_cohort_note(runs, family, "cue_end_residual") for family in families)
              + f"; {_sibling_cohort_note(runs, 'delaydm1', 'cue_traversed')}; "
                f"{_sibling_cohort_note(runs, 'dmcgo', 'cue_end_nearer_same')}")


def plot_sibling_cohort_category_axis():
    """
    Figure: 2inm_sibling_cohort_category_axis.png — how the two DMC
    rules code the stimulus category at the settled delay endpoint: per run
    and representation the cosine between the two tasks' category axes
    (within each task, the centroid of the category-1 endpoints minus the
    category-2 one; core.sibling_geometry.category_axis_cosine, full space).
    +1 is one shared code, -1 a code that reverses between the tasks, as
    "respond to category 1 / 2" clusters common to both tasks would give, 0
    a direction of its own per task. This is the cohort check of the DMC
    sweep figure, whose plane is chosen for the swap of the response
    clusters: a swap seen in a chosen plane is a property of the state only
    if the cosine is negative here.
    """
    _ensure_out_dir()
    runs = _load_sibling_cohort()
    if runs is None:
        return
    columns = _sibling_cohort_columns(runs, "dmcgo", "category_axis_cosine")
    fig, ax, _ = _sibling_cohort_figure(
        [columns], len(runs), "Cosine of the two tasks'\ncategory axes")
    ax.set_ylim(-1.15, 1.15)
    # The three reference levels, named on the right so the names never sit
    # on the points, which cluster at 0.
    for level in (1.0, 0.0, -1.0):
        ax.axhline(level, color="0.6", linewidth=0.6, linestyle="--" if level else "-", zorder=1)
    codes = ax.secondary_yaxis("right")
    codes.set_yticks([-1.0, 0.0, 1.0])
    codes.set_yticklabels(["reversed code", "orthogonal", "same code"], fontsize=6, color="0.4")
    codes.tick_params(length=0)
    codes.spines["right"].set_visible(False)
    counts = "; ".join(f"{representation} {int(np.sum(values < 0))}/{values.size} runs below 0"
                       for (representation, _), (_, values)
                       in zip(_SIBLING_COHORT_REPRESENTATIONS, columns))
    _save_fig(fig, _two_in_multiple_out("sibling_cohort_category_axis.png"),
              extra=f"  {len(runs)} runs; "
                    f"{_sibling_cohort_note(runs, 'dmcgo', 'category_axis_cosine')}; {counts}")


def plot_sibling_cohort_category_memory():
    """
    Figure: 2inm_sibling_cohort_category_memory.png — whether each DMC
    rule holds the category of the first stimulus at the settled delay
    endpoint: per run, rule (DMCGo, DMCNoGo) and representation, the
    separation of that rule's own endpoints by stimulus category
    (core.sibling_geometry.separation_score, full space), on a log axis with
    1 marked (the category centroids as far apart as the endpoints spread
    within a category). The axis runs from 1/8 to 64; a rule whose endpoints
    do not separate the categories at all, or whose trials of a category
    collapse onto one point (a separation in the thousands), is a hollow
    point at the edge, so the extremes do not squeeze the rest
    (_SIBLING_COHORT_MEMORY_LIMITS). The saved message adds how many
    runs' category split beats every other balanced split of the eight
    stimulus directions (the endpoints group by the category boundary, not
    by some other half of the ring) and the nearest-centroid accuracy of the
    category; the category-axis figure asks how the two rules' codes relate.
    """
    _ensure_out_dir()
    runs = _load_sibling_cohort()
    if runs is None:
        return
    rules = _MULTITASK_SIBLING_FAMILIES["dmcgo"]
    groups = [_sibling_cohort_columns(runs, "dmcgo", f"category_separation_{rule}")
              for rule in rules]
    floor, ceiling = _SIBLING_COHORT_MEMORY_LIMITS
    fig, ax, positions = _sibling_cohort_figure(
        groups, len(runs), "Separation of the rule's endpoints\nby stimulus category",
        figsize=_SIBLING_COHORT_WIDE_FIGSIZE, floor=floor, ceiling=ceiling)
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_locator(mticker.FixedLocator([0.25, 1.0, 4.0, 16.0, 64.0]))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax.axhline(1.0, color="0.6", linewidth=0.6, linestyle="--", zorder=1)
    ax.set_ylim(floor / 1.4, ceiling * 1.4)
    below_ticks = mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for rule, first in zip(rules, positions[::len(_SIBLING_COHORT_REPRESENTATIONS)]):
        ax.text(first + (len(_SIBLING_COHORT_REPRESENTATIONS) - 1) / 2, -0.2,
                _TASK_DISPLAY.get(rule, rule), transform=below_ticks, ha="center", va="top",
                fontsize=7)
    notes = []
    for rule in rules:
        notes.append(_sibling_cohort_note(runs, "dmcgo", f"category_separation_{rule}"))
        best = []
        for representation, _ in _SIBLING_COHORT_REPRESENTATIONS:
            key = f"category_is_best_split_{rule}"
            n_best = sum(entry["families"]["dmcgo"][representation][key] for entry in runs)
            best.append(f"{representation} {n_best}/{len(runs)}")
        notes.append(f"{rule} category split best of all balanced splits: {', '.join(best)}")
        notes.append(_sibling_cohort_note(runs, "dmcgo",
                                          f"category_nearest_centroid_accuracy_{rule}"))
    _save_fig(fig, _two_in_multiple_out("sibling_cohort_category_memory.png"),
              extra=f"  {len(runs)} runs; " + "; ".join(notes))


def _pro_anti_command(family, cohort=False):
    """The upstream command of a pro / anti family's figures: the per-run
    analysis the illustrations read and, with `cohort`, the cohort summary
    the ring-cosine figure reads."""
    feature = multitask_feature(SIBLING_L2)
    command = ("Run python multiple_task/sibling_fixed_point_analysis.py --seed <seed> "
               f"--feature {feature} --families {family} --method settled_endpoint "
               "for each run")
    if cohort:
        command += f", then python multiple_task/sibling_cohort.py --feature {feature}"
    return command + "."


def _pro_anti_cohort_runs(family):
    """The SIBLING_L2 cohort runs that carry the optional statistics of the
    pro / anti `family`, by seed, or None with the commands to run when fewer
    than two do."""
    runs = _load_sibling_cohort()
    if runs is None:
        return None
    spec = _PRO_ANTI_FAMILIES[family]
    with_family = [entry for entry in runs if entry["families"].get(family)]
    if len(with_family) < 2:
        print(f"  Skipped: {len(with_family)} of {len(runs)} cohort runs have {spec['name']} "
              f"{spec['period'].lower()}-period statistics; need >= 2. "
              f"{_pro_anti_command(family, cohort=True)}")
        return None
    return with_family


def _plot_pro_anti_ring_cosine(family):
    """The ring-cosine cohort figure of one pro / anti family (see
    plot_sibling_cohort_ring_cosine), saved under its `cohort_figure` name;
    with the hidden state's two references when every run's results carry
    them (see plot_sibling_cohort_ring_cosine_delaypro)."""
    _ensure_out_dir()
    runs = _pro_anti_cohort_runs(family)
    if runs is None:
        return
    columns = _sibling_cohort_columns(runs, family, "ring_cosine_same")
    hidden = [entry["families"][family]["hidden"] for entry in runs]
    references = all(key in statistics for statistics in hidden
                     for key in _PRO_ANTI_REFERENCE_NOTE_KEYS)
    groups, reference_note = [columns], ""
    if references:
        # The hidden state between its two references, W ⊙ M behind the divider.
        groups = [[(label, np.array([statistics[key] for statistics in hidden], dtype=float))
                   for key, label in _PRO_ANTI_REFERENCE_COLUMNS], columns[1:]]
        reference_note = f"; {_PRO_ANTI_FAMILIES[family]['label']} hidden " + ", ".join(
            f"{key} {np.median([statistics[key] for statistics in hidden]):.3f}"
            for key in _PRO_ANTI_REFERENCE_NOTE_KEYS)
    fig, ax, _ = _sibling_cohort_figure(
        groups, len(runs), "Cosine of the two rules'\ndirection rings",
        figsize=_SIBLING_COHORT_WIDE_FIGSIZE if references else _SIBLING_COHORT_FIGSIZE)
    ax.set_ylim(-1.15, 1.15)
    # The three reference levels, named on the right as in the DMC
    # category-axis figure.
    for level in (1.0, 0.0, -1.0):
        ax.axhline(level, color="0.6", linewidth=0.6, linestyle="--" if level else "-", zorder=1)
    codes = ax.secondary_yaxis("right")
    codes.set_yticks([-1.0, 0.0, 1.0])
    codes.set_yticklabels(["opposite direction", "orthogonal", "same direction"],
                          fontsize=6, color="0.4")
    codes.tick_params(length=0)
    codes.spines["right"].set_visible(False)
    counts = "; ".join(f"{representation} {int(np.sum(values < 0))}/{values.size} runs below 0"
                       for (representation, _), (_, values)
                       in zip(_SIBLING_COHORT_REPRESENTATIONS, columns))
    _save_fig(fig, _two_in_multiple_out(f"{_PRO_ANTI_FAMILIES[family]['cohort_figure']}.png"),
              extra=f"  {len(runs)} runs; " + "; ".join(
                  _sibling_cohort_note(runs, family, key)
                  for key in ("ring_cosine_same", "ring_cosine_opposite", "translation_to_ring",
                              "cue_end_residual")) + f"; {counts}{reference_note}")


def plot_sibling_cohort_ring_cosine():
    """
    Figure: 2inm_sibling_cohort_ring_cosine.png — where MemoryPro and
    MemoryAnti hold a stimulus direction while it is on. Per run and
    representation, the cosine between the two rules' settled stimulus-period
    endpoints of the eight directions, each rule's mean removed, matched by
    stimulus direction (`ring_cosine_same` of multiple_task/sibling_cohort.py,
    full space). +1: a direction is held at the same place under both rules
    apart from a shift, a code for the stimulus; -1: at the place of the
    opposite direction, the one MemoryAnti answers with, a code for the
    response; 0: the two rules code direction along orthogonal axes. Drawn
    like the other cohort figures, from the runs that have this optional
    family's caches; nothing is recomputed here.
    """
    _plot_pro_anti_ring_cosine(_MEMORY_FAMILY)


def plot_sibling_cohort_ring_cosine_delaypro():
    """
    Figure: 2inm_sibling_cohort_ring_cosine_delaypro.png — where DelayPro and
    DelayAnti hold a stimulus direction while they answer. The DelayPro /
    DelayAnti counterpart of plot_sibling_cohort_ring_cosine, drawn the same
    way from the same statistic (`ring_cosine_same`), here of the two rules'
    settled response-period endpoints: fixation is off, the stimulus is still
    on, and DelayAnti answers with the opposite direction. +1: a direction is
    held at the same place under both rules, a code for the stimulus; -1: at
    the place of the opposite direction, a code for the response.

    Because the stimulus is on, +1 is also what the input drive alone gives,
    so the hidden state is drawn between two references
    (`_PRO_ANTI_REFERENCE_COLUMNS`, the `readout_statistics` of the script):
    on its left the hidden response to the same input through the unmodulated
    weights (M = 0), on its right the settled endpoints within the readout
    plane, the hidden directions the response outputs read; W ⊙ M follows
    behind the divider. The saved message adds the medians of the two
    references and of `readout_share`, the fraction of the endpoints'
    direction variance in that plane. Results without the references (caches
    written before they were saved) draw the two plain columns.
    """
    _plot_pro_anti_ring_cosine(_DELAYPRO_FAMILY)


def _pro_anti_best_run(family, cache_name, score, metric):
    """(aname, cache, note) of the cached SIBLING_L2 run an illustration of
    the pro / anti `family` draws: the one whose
    `{family}_{cache_name}_{aname}.pkl` scores highest under `score(cache)`
    (ties to the lowest seed). These figures are illustrations, so the most
    legible run is shown, as for the DelayDM and DMC figures
    (`_select_sibling_runs`); the cohort figure puts every run behind them.
    A run without the cache, or whose cache `score` rejects (ValueError: a
    point above the fixed-point criterion, nothing to score), is left out.
    `metric` names the score in the saved message, with one `{}` field for
    its magnitude. None, with the commands to run, when no run can be
    scored."""

    feature = multitask_feature(SIBLING_L2)
    pattern = re.compile(rf"everything_seed(\d+)_{re.escape(feature)}\+.*")
    best, n_scored = None, 0
    directories = sorted(TWO_IN_MULTIPLES_DIR.iterdir()) if TWO_IN_MULTIPLES_DIR.is_dir() else []
    for directory in directories:
        match = pattern.fullmatch(directory.name)
        cache_path = directory / f"{family}_{cache_name}_{directory.name}.pkl"
        if match is None or not cache_path.exists():
            continue
        try:
            with cache_path.open("rb") as stream:
                cache = pickle.load(stream)
            value = float(score(cache))
            if not np.isfinite(value):
                raise ValueError("score is not finite")
        except (KeyError, ValueError, OSError, EOFError, pickle.UnpicklingError) as exc:
            print(f"    Skipped {directory.name}: {exc}")
            continue
        n_scored += 1
        key = (-value, int(match.group(1)))
        if best is None or key < best[0]:
            best = (key, directory.name, cache)
    if best is None:
        print(f"  Skipped: no scorable {_PRO_ANTI_FAMILIES[family]['name']} {cache_name} "
              f"cache of the {feature} cohort. {_pro_anti_command(family)}")
        return None
    return best[1], best[2], (f"most legible of {n_scored} cached runs: "
                              + metric.format(f"{abs(best[0][0]):.2f}"))


def _pro_anti_direction_means(entry):
    """(directions, {task: (n_directions, n_pc) mean endpoint per stimulus
    direction}) of one representation of the endpoint projection cache."""
    projection = np.asarray(entry["proj"], dtype=float)
    task_idx = np.asarray(entry["task_idx"], dtype=int)
    stim_idx = np.asarray(entry["stim_idx"], dtype=int)
    directions = np.unique(stim_idx)
    return directions, {
        task: np.stack([projection[(task_idx == task) & (stim_idx == stim)].mean(axis=0)
                        for stim in directions]) for task in (0, 1)}


def _pro_anti_endpoint_legibility(cache):
    """How clearly the endpoint figure of one run reads, the smaller of its
    two panels: in the drawn plane (`_endpoint_spread_pc_pair`), the smallest
    distance between two stimulus directions (each at the midpoint of its two
    rules' points) over the largest distance between the two rules' points of
    one stimulus. Above 1 no stimulus can be mistaken for its neighbor."""
    scores = []
    for plot_name in _SIBLING_REPRESENTATIONS:
        entry = cache["representations"][plot_name]
        _require_sibling_converged(entry.get("is_fixed"), f"{plot_name} endpoints")
        _, means = _pro_anti_direction_means(entry)
        plane = list(_endpoint_spread_pc_pair(np.concatenate([means[0], means[1]])))
        pro, anti = means[0][:, plane], means[1][:, plane]
        centers = (pro + anti) / 2.0
        gaps = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
        direction_gap = gaps[np.triu_indices(centers.shape[0], 1)].min()
        rule_gap = np.linalg.norm(pro - anti, axis=1).max()
        scores.append(direction_gap / max(rule_gap, np.finfo(float).eps))
    return min(scores)


def _endpoint_spread_pc_pair(means):
    """The two of the saved PCs along which the per-direction mean endpoints
    (rows) vary most, as 0-based indices in descending order of variance."""
    order = np.argsort(-np.var(means, axis=0), kind="stable")[:2]
    return int(order[0]), int(order[1])


def _plot_pro_anti_endpoints(family):
    """The settled-endpoint figure of one pro / anti family (see
    plot_multitask_memory_stimulus_endpoints), saved under its
    `endpoint_figure` name; the axes name the family's period."""
    _ensure_out_dir()
    spec = _PRO_ANTI_FAMILIES[family]
    selected = _pro_anti_best_run(
        family, f"{spec['endpoint_tag']}_pc_projections", _pro_anti_endpoint_legibility,
        "smallest direction gap over largest rule gap {}")
    if selected is None:
        return
    aname, data, run_note = selected
    panels = (("hidden", "Hidden state"), ("e_modulation", r"W $\odot$ M"))
    fig, axs = plt.subplots(1, len(panels), figsize=(4.8, 2.7), squeeze=False)
    linestyles = ("-", "--")
    notes = []
    for ax, (plot_name, title) in zip(axs[0], panels):
        entry = data["representations"][plot_name]
        task_idx = np.asarray(entry["task_idx"], dtype=int)
        stim_idx = np.asarray(entry["stim_idx"], dtype=int)
        task_names = list(entry["task_names"])
        directions, means = _pro_anti_direction_means(entry)
        bx, by = _endpoint_spread_pc_pair(np.concatenate([means[0], means[1]]))
        trajectories = entry.get("trajectory_proj")
        for task in (0, 1):
            for row, stim in enumerate(directions):
                color = stim_color(int(stim), _SIBLING_N_STIM)
                if trajectories is not None:
                    trial = int(np.flatnonzero((task_idx == task) & (stim_idx == stim))[0])
                    trace = np.asarray(trajectories[trial], dtype=float)
                    ax.plot(trace[:, bx], trace[:, by], color=color, linewidth=0.65, alpha=0.3,
                            linestyle=linestyles[task], zorder=1)
                ax.scatter(means[task][row, bx], means[task][row, by], color=color,
                           edgecolor="white", linewidth=0.25,
                           marker=_MULTITASK_RULE_MARKERS[task], s=31, alpha=0.9, zorder=3)
        for row in range(directions.size):
            ax.plot([means[0][row, bx], means[1][row, bx]], [means[0][row, by], means[1][row, by]],
                    color="0.45", linewidth=0.7, zorder=2)
        evr = np.asarray(entry.get("explained_variance_ratio", []), dtype=float)
        ax.set_xlabel(f"Joint {spec['period']} PC{bx + 1}"
                      + (f" ({100 * evr[bx]:.1f}%)" if evr.size > bx else ""), fontsize=8)
        ax.set_ylabel(f"Joint {spec['period']} PC{by + 1}"
                      + (f" ({100 * evr[by]:.1f}%)" if evr.size > by else ""), fontsize=8)
        ax.set_title(title, fontsize=9, pad=4)
        xlim, ylim = _adaptive_pc_limits(np.concatenate([means[0], means[1]]), bx, by,
                                         padding=_MULTITASK_ENDPOINT_LIMIT_PADDING)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_box_aspect(1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(False)
        notes.append(f"{plot_name} PC{bx + 1}-PC{by + 1}")
    handles = [mpl.lines.Line2D([], [], marker=_MULTITASK_RULE_MARKERS[task],
                                markerfacecolor="0.45", markeredgecolor="white", color="0.45",
                                linewidth=0.7, linestyle=linestyles[task], markersize=5.5,
                                label=_TASK_DISPLAY.get(rule, rule))
               for task, rule in enumerate(task_names)]
    handles.append(mpl.lines.Line2D([], [], color="0.45", linewidth=0.7, label="same stimulus"))
    _state_space_figure_legend(fig, handles, top=0.9)
    _save_fig(fig, _two_in_multiple_out(f"{spec['endpoint_figure']}.png", aname),
              extra=f"  {aname}: {run_note}; " + ", ".join(notes))


def plot_multitask_memory_stimulus_endpoints():
    """
    Figure: 2inm_memory_stimulus_endpoints_{seed}.png — the settled
    stimulus-period endpoints of MemoryPro and MemoryAnti in one run, the
    illustration behind plot_sibling_cohort_ring_cosine.

    One panel per representation (hidden state, W * M). Each rule's trials
    of one direction settle on one point (the trials are identical), so a
    panel holds eight points per rule: colored by stimulus direction (the
    stimulus rainbow, keyed by the stimulus colorwheel), squares for
    MemoryPro and triangles for MemoryAnti, the two rules' points of one
    stimulus joined by a grey line, and behind them the faint path from
    stimulus onset to the settled endpoint. The plane is the pair of the
    six joint stimulus PCs along which those sixteen points vary most
    (`_endpoint_spread_pc_pair`), so it is chosen for the spread of the
    endpoints, not for how the two rules compare. Short grey lines mean a
    direction is held at nearly the same place under both rules; lines
    crossing the ring would mean it is held at the opposite direction's
    place. The run is the most legible of the cached ones
    (`_pro_anti_best_run` with `_pro_anti_endpoint_legibility`): an
    illustration, behind which the cohort figure gives the full-space
    statistic over every run.
    """
    _plot_pro_anti_endpoints(_MEMORY_FAMILY)


def plot_multitask_delaypro_response_endpoints():
    """
    Figure: 2inm_delaypro_response_endpoints_{seed}.png — the settled
    response-period endpoints of DelayPro and DelayAnti in one run, the
    illustration behind plot_sibling_cohort_ring_cosine_delaypro.

    The DelayPro / DelayAnti counterpart of
    plot_multitask_memory_stimulus_endpoints, drawn the same way: eight
    points per rule and panel, colored by stimulus direction, squares for
    DelayPro and triangles for DelayAnti, the two rules' points of one
    stimulus joined by a grey line, behind them the faint path from the
    onset of the response to the settled endpoint, in the pair of the six
    joint response PCs along which the sixteen points vary most. The
    endpoint is the fixed point of the response period's input (fixation
    off, stimulus and rule cue on); a trial's own response lasts 300 to
    700 ms, so the paths show where the answering network is heading, not
    where a trial ends.
    """
    _plot_pro_anti_endpoints(_DELAYPRO_FAMILY)


def _pro_anti_sweep_pc_pair(sweep):
    """1-based (stimulus PC, rule PC) the pro -> anti cue sweep is
    drawn in: the rule PC is the saved PC along which the trials' common
    displacement from alpha = 0 to alpha = 1 is largest, the stimulus PC the
    other PC along which the alpha = 0 direction means vary most. The two
    rows of the `2d` view then read "the stimulus, held" and "the rule"."""
    proj = np.asarray(sweep["proj"], dtype=float)
    stim = np.asarray(sweep["stim_idx"], dtype=int)
    shift = np.abs((proj[-1] - proj[0]).mean(axis=0))
    rule_pc = int(np.argmax(shift))
    spread = np.var(np.stack([proj[0][stim == direction].mean(axis=0)
                              for direction in np.unique(stim)]), axis=0)
    spread[rule_pc] = -np.inf
    return int(np.argmax(spread)) + 1, rule_pc + 1


def _pro_anti_sweep_legibility(cache, plot_name, family):
    """How clearly one representation's sweep figure of a run reads: minus
    the largest departure of a drawn trial from the common motion of the
    drawn trials between two alphas, as a fraction of its panel's range
    (`_cue_interp_attractor_switch_scores` on the two drawn PCs). Near 0 the
    stimulus PC's lines stay flat and the rule PC's move together."""
    if cache.get("kind") != "cue_interp":
        raise ValueError("not a rule-cue sweep projection")
    sweeps = cache.get("representations", {}).get(plot_name, {}).get("sweeps")
    if not sweeps:
        raise ValueError(f"no {plot_name} rule-cue sweep")
    sweep = next(iter(sweeps.values()))
    _require_sibling_converged(sweep.get("is_fixed"), f"{plot_name} sweep points")
    plane = [pc - 1 for pc in _pro_anti_sweep_pc_pair(sweep)]
    drawn = np.asarray(_cue_interp_sweep_view(sweep, family)["proj"], dtype=float)
    return -float(_cue_interp_attractor_switch_scores(drawn[:, :, plane]).max())


def _pro_anti_sweep_selection(family, plot_name):
    """(aname, cache, run note, sweeps entry, 1-based (stimulus PC, rule PC))
    of the run that representation `plot_name`'s pro -> anti sweep figures of
    `family` draw: the cached run whose drawn lines follow the cue most
    smoothly (`_pro_anti_best_run` with `_pro_anti_sweep_legibility`), in the
    plane of `_pro_anti_sweep_pc_pair`. None, after the skip message, when no
    run can be scored."""
    selected = _pro_anti_best_run(
        family, f"cue_interp_{_PRO_ANTI_FAMILIES[family]['endpoint_tag']}_pc_projections",
        lambda cache: _pro_anti_sweep_legibility(cache, plot_name, family),
        "largest drawn departure from the common motion {} of a panel")
    if selected is None:
        return None
    aname, data, run_note = selected
    entry = data["representations"][plot_name]
    return aname, data, run_note, entry, _pro_anti_sweep_pc_pair(
        next(iter(entry["sweeps"].values())))


def _plot_pro_anti_cue_interp(family):
    """The rule-cue sweep figures of one pro / anti family (see
    plot_multitask_memory_cue_interp), named by its `sweep_stem` and the
    token of its settled-endpoint caches."""
    _ensure_out_dir()
    spec = _PRO_ANTI_FAMILIES[family]
    for plot_name, output_suffix in (("e_modulation", "emodulation"), ("hidden", "hidden")):
        selected = _pro_anti_sweep_selection(family, plot_name)
        if selected is None:
            return
        aname, data, run_note, entry, pair = selected
        stem = f"{spec['sweep_stem']}_{spec['endpoint_tag']}_{output_suffix}"
        for render, view in ((_render_multitask_cue_interp_2d, "2d"),
                             (_render_multitask_cue_interp_3d, "3d")):
            render(entry, np.asarray(data["alphas"], dtype=float), family,
                   spec["endpoint_tag"], pair,
                   _two_in_multiple_out(f"{stem}_{view}.png", aname),
                   f"stimulus PC and rule PC; {aname}, {run_note}",
                   rules=tuple(data["task_names"]), period_name=spec["period"])


def plot_multitask_memory_cue_interp():
    """
    Figures: the rule cue interpolated from MemoryPro's (alpha = 0) to
    MemoryAnti's (alpha = 1) with a MemoryPro stimulus held, each trial
    settled in the stimulus period:
      2inm_memory_cue_interp_long_stimulus_endpoint_{emodulation,hidden}_{2d,3d}_{seed}.png
    The MemoryPro / MemoryAnti counterpart of plot_multitask_sibling_cue_interp,
    drawn by the same renderers (one trial per stimulus direction, markers on
    the alpha ramp). Unlike there the lines do not show the stimulus: they are
    all drawn in one color, as in plot_two_task_interp_alpha_fixed_points_2d /
    _3d, and hue is alpha only (_CUE_INTERP_PLAIN_LINE_FAMILIES). The plane is one
    stimulus PC and the rule PC of the joint stimulus basis
    (`_pro_anti_sweep_pc_pair`), so the `2d` rows show the stimulus staying
    where it is and every trial moving together along the rule PC. Each
    representation draws the cached run whose drawn lines follow the cue
    most smoothly (`_pro_anti_best_run` with `_pro_anti_sweep_legibility`), so
    the two representations, and the endpoint figure, can come from
    different networks. Every drawn point met the fixed-point criterion
    (other runs are not candidates), so there is no legend figure.
    """
    _plot_pro_anti_cue_interp(_MEMORY_FAMILY)


def plot_multitask_delaypro_cue_interp():
    """
    Figures: the rule cue interpolated from DelayPro's (alpha = 0) to
    DelayAnti's (alpha = 1) with a DelayPro stimulus held, each trial settled
    in the response period:
      2inm_delaypro_cue_interp_long_response_endpoint_{emodulation,hidden}_{2d,3d}_{seed}.png
    The DelayPro / DelayAnti counterpart of plot_multitask_memory_cue_interp,
    with the same renderers, plane rule (one stimulus PC and the rule PC, here
    of the joint response basis), line color and run selection.
    """
    _plot_pro_anti_cue_interp(_DELAYPRO_FAMILY)


# Stacked view of a pro -> anti sweep: one panel of the `2d`
# figures from each representation, one under the other, in the footprint of
# ONE panel of those figures. (representation, row label, which PC of its
# sweep plane: 0 the stimulus PC, the top panel of its `2d` figure, 1 the
# rule PC, the bottom one.)
_PRO_ANTI_CUE_STACK_PANELS = (("hidden", "Hidden", 0), ("e_modulation", r"W $\odot$ M", 0))
# Side of the square axes box of one `2d` panel, in inches (constrained layout
# of a _MULTITASK_CUE_INTERP_PANEL_IN wide column with a one-line y label);
# test_sibling_cohort checks it against that figure. The stacked panels are
# as wide and share its height, less the gap between them.
_PRO_ANTI_CUE_STACK_BOX_IN = 1.586
_PRO_ANTI_CUE_STACK_GAP_IN = 0.12
# Room around the stacked panels for the two-line y labels, the title and the
# alpha axis; the saved image is cropped to its content.
_PRO_ANTI_CUE_STACK_MARGINS_IN = dict(left=0.42, right=0.06, bottom=0.34, top=0.34)


def _plot_pro_anti_cue_interp_stacked(family):
    """The stacked rule-cue sweep figure of one pro / anti family (see
    plot_multitask_memory_cue_interp_stacked); the y labels name the family's
    period."""
    _ensure_out_dir()
    spec = _PRO_ANTI_FAMILIES[family]
    panels = []
    for plot_name, label, row in _PRO_ANTI_CUE_STACK_PANELS:
        selected = _pro_anti_sweep_selection(family, plot_name)
        if selected is None:
            return
        panels.append((plot_name, label, row, *selected))
    box, gap, margins = (_PRO_ANTI_CUE_STACK_BOX_IN, _PRO_ANTI_CUE_STACK_GAP_IN,
                         _PRO_ANTI_CUE_STACK_MARGINS_IN)
    panel_height = (box - gap * (len(panels) - 1)) / len(panels)
    width = margins["left"] + box + margins["right"]
    height = margins["bottom"] + box + margins["top"]
    fig = plt.figure(figsize=(width, height))
    notes, drawn_runs = [], []
    for index, (plot_name, label, row, aname, data, run_note, entry, pair) in enumerate(panels):
        below = len(panels) - 1 - index
        ax = fig.add_axes([margins["left"] / width,
                           (margins["bottom"] + below * (panel_height + gap)) / height,
                           box / width, panel_height / height])
        alphas = np.asarray(data["alphas"], dtype=float)
        rules = tuple(data["task_names"])
        base_rule, sweep = next(iter(_cue_interp_sweeps(entry, family).items()))
        proj, good = _cue_interp_sweep_arrays(
            sweep, f"{family}/cue-interp/{plot_name}/{base_rule}")
        pc = pair[row]
        drawn = proj[:, :, pc - 1]
        _draw_cue_interp_sweep(
            ax, alphas, drawn, good,
            line_colors=_cue_interp_line_colors(
                family, _cue_interp_sweep_groups(family, rules, base_rule, sweep), sweep))
        xpad = 0.1 * max(alphas.max() - alphas.min(), 1e-9)
        ax.set_xlim(alphas.min() - xpad, alphas.max() + xpad)
        ax.set_ylim(*_cue_interp_panel_ylim(drawn))
        ax.set_xticks([alphas.min(), alphas.max()])
        ax.set_xticklabels([f"{alphas.min():g}", f"{alphas.max():g}"])
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.tick_params(axis="x", labelsize=7, labelbottom=below == 0)
        ax.tick_params(axis="y", labelleft=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel(f"{label}\n{spec['period']} PC{pc}", fontsize=6.5)
        if index == 0:
            ax.set_title(_cue_interp_column_title(base_rule, sweep["target_rule"]), fontsize=6.5)
        if below == 0:
            ax.set_xlabel(r"Rule cue $\alpha$", fontsize=8, labelpad=-2)
        drawn_runs.append(aname)
        notes.append(f"{plot_name}: Joint {spec['period']} PC{pc} "
                     f"({'stimulus' if row == 0 else 'rule'} PC), {aname}, {run_note}")
    _save_fig(fig, _two_in_multiple_out(
        f"{spec['sweep_stem']}_{spec['endpoint_tag']}_stacked_2d.png", *drawn_runs),
        extra="  (" + "; ".join(notes) + ")")


def plot_multitask_memory_cue_interp_stacked():
    """
    Figure: 2inm_memory_cue_interp_long_stimulus_endpoint_stacked_2d_{seeds}.png —
    the hidden-state and the W * M view of the MemoryPro -> MemoryAnti rule-cue
    sweep in one compact figure.

    Two panels, one under the other, each a panel of the `2d` figures of
    plot_multitask_memory_cue_interp drawn the same way (alpha on x, one line
    per stimulus direction, all in one color, markers on the alpha ramp):
    the top one is the hidden state's panel and the bottom one W * M's
    (_PRO_ANTI_CUE_STACK_PANELS; by default each representation's stimulus PC,
    the top panel of its `2d` figure). The two panels together take the
    footprint of ONE `2d` panel: the same width, about half the height each.
    Each representation draws the run and the plane of its own `2d` figure
    (`_pro_anti_sweep_selection`), so the two panels can come from different
    networks; the saved message names them. The y label names the
    representation and the joint stimulus PC drawn.
    """
    _plot_pro_anti_cue_interp_stacked(_MEMORY_FAMILY)


def plot_multitask_delaypro_cue_interp_stacked():
    """
    Figure: 2inm_delaypro_cue_interp_long_response_endpoint_stacked_2d_{seeds}.png —
    the hidden-state and the W * M view of the DelayPro -> DelayAnti rule-cue
    sweep in one compact figure, the DelayPro / DelayAnti counterpart of
    plot_multitask_memory_cue_interp_stacked: the same two panels, each on
    the stimulus PC of its representation's `2d` figure, here a PC of the
    joint response basis, which the y label names.
    """
    _plot_pro_anti_cue_interp_stacked(_DELAYPRO_FAMILY)


def plot_two_task_interp_fixed_points(period="longdelay"):
    """
    Figure: continuous-attractor probe for the two-task network, one per task
    rule (twotask_interp_fixed_points_{seed}_{rule}.png). Same two-panel layout
    as the one-task version (FP ring in PCA + relative-step-vs-angle continuity
    diagnostic). Reads twotasks/{aname}/fixed_points_grad_{aname}_{rule}.pkl.
    """
    paths = _twotask_grad_fp_paths()
    if not paths:
        print("  Skipped: no fixed_points_grad_*_{rule}.pkl in "
              f"{TWOTASKS_DIR / TWOTASK_ANAME}. Run two_task_analysis.py first.")
        return
    tag = _twotask_seed_tag()
    for rule, pkl_path in paths:
        d = _load_pkl_or_skip(pkl_path, "Run two_task_analysis.py first.")
        if d is None:
            continue
        _render_interp_fixed_points(
            d, OUT_DIR / f"twotask_interp_fixed_points_{tag}_{rule}.png",
            n_trained=TWOTASK_N_STIM, period=period, src_name=pkl_path.name)


# Marker fill of the alpha fixed-point figures (twotask_interp_alpha_fixed_points_2d
# / _3d and their counterparts for the published RNN). True draws every point solid,
# as the 3D fixed-point figures do, and reports the unconverged ones in the save
# message; False draws them hollow.
INTERP_ALPHA_FP_SOLID_CANDIDATES = True


def _interp_alpha_fp_filled(entry, shape):
    """Which points of one period the alpha renderers fill, (n_alpha, n_stim)."""
    if INTERP_ALPHA_FP_SOLID_CANDIDATES:
        return np.ones(shape, dtype=bool)
    return np.asarray(entry.get("is_fixed", np.ones(shape, bool)), dtype=bool)


def _interp_alpha_fp_convergence_note(results, periods):
    """Unconverged points per drawn period, for the save message."""
    counts = []
    for period in periods:
        converged = results[period].get("is_fixed")
        if converged is not None:
            converged = np.asarray(converged, dtype=bool)
            name = _period_display(results[period].get("period_title", period))
            counts.append(f"{name} {int((~converged).sum())}/{converged.size}")
    return f"  (unconverged points: {', '.join(counts)})" if counts else ""


def _interp_alpha_fp_projection(d, rep_key, basis):
    """The data both alpha fixed-point renderers draw, prepared once so the 3D
    figure and its 2D view cannot drift apart: (results, periods, alphas,
    proj_by_period, n_stim, lim), or None with a "Skipped" message when the
    interp pickle lacks `rep_key`.

    Panels are ordered canonically Context -> Stimulus -> Delay -> Response
    (the pickle stores them delay/response/stimulus/fixation; any other
    period follows in pickle order) and the `_TWOTASK_FP_3D_SKIP_PANELS`
    periods are dropped. `proj_by_period[period]` is (n_alpha, n_stim, 2) in
    the shared `basis`, and `lim` the symmetric PC limit shared by the panels
    so they are comparable."""
    results = d.get("results", {})
    canonical = ["longfixation", "longstimulus", "longdelay", "longresponse"]
    periods = ([v for v in canonical if v in results]
               + [v for v in results if v not in canonical])
    periods = [v for v in periods
               if not any(skip in v.lower() for skip in _TWOTASK_FP_3D_SKIP_PANELS)]
    if not periods or any(results[v].get(rep_key) is None for v in periods):
        print(f"  Skipped '{rep_key}': not in interp pickle "
              f"(re-run two_task_analysis.py).")
        return None
    alphas = np.asarray(d["alphas"], dtype=float)

    def project(arr):
        # arr: (n_alpha, n_stim, feat) -> (n_alpha, n_stim, 2) in the shared basis.
        a = np.asarray(arr, dtype=float)
        na, ns = a.shape[0], a.shape[1]
        return basis.transform(a.reshape(na * ns, -1)).reshape(na, ns, 2)

    proj_by_period = {v: project(results[v][rep_key]) for v in periods}
    n_stim = proj_by_period[periods[0]].shape[1]
    lim = max(np.abs(np.concatenate([p.reshape(-1, 2) for p in proj_by_period.values()])).max()
              * 1.08, 1e-9)
    return results, periods, alphas, proj_by_period, n_stim, lim


def _render_interp_alpha_fp_3d(d, rep_key, out_path, basis):
    """3D figure of the TASK-INTERPOLATION fixed points: one panel per trial
    period, x = interpolation level alpha (pro<->anti), y/z = the two PCs of the
    shared `basis` (delayanti delay-period). Each stimulus is one line traced
    across alpha, colored NOT by stimulus but by the universal dark→light alpha
    ramp (`_ALPHA_CMAP`). Reads the interp_fixed_points_{aname}.pkl
    written by two_task_analysis.py, where results[period][rep_key] has shape
    (n_alpha, n_stim, feat).

    Panels: Stimulus and Response only — the same two the two-task grad
    fixed-point 3D figure keeps (`_TWOTASK_FP_3D_SKIP_PANELS`), so the two figures
    show the same epochs at the same width and can be read as a pair. Unlike that
    figure nothing here is anchored across periods (each panel is its own alpha
    sweep), so the skipped periods are dropped outright, including from the shared
    PC limits."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (enables 3d projection)
    _ensure_out_dir()
    prepared = _interp_alpha_fp_projection(d, rep_key, basis)
    if prepared is None:
        return
    results, periods, alphas, proj_by_period, n_stim, lim = prepared

    # TRIAL PERIOD runs down y — one panel per row, named by a rotated label to the
    # left of the panel, exactly as in the transposed grad fixed-point 3D figure, so
    # the two figures read as a pair.
    #
    # Panel geometry is matched to that figure PANEL FOR PANEL: same 1.8 in grid
    # cell, same margins and row spacing, so each subplot rect comes out the same
    # (~1.57 x 1.70 in) and mplot3d therefore draws the cube at the same size in
    # both. The one departure is `left`, widened from that figure's 0.06 to keep the
    # rotated period labels inside the canvas of a figure a third as wide — which
    # happens to land the axes width on the same number, since there is no `wspace`
    # here to take out of it.
    n_rows = len(periods)
    fig = plt.figure(figsize=(1.8, 1.8 * n_rows))
    for j, v in enumerate(periods):
        ax = fig.add_subplot(n_rows, 1, j + 1, projection="3d")
        xy = proj_by_period[v]                       # (n_alpha, n_stim, 2)
        filled = _interp_alpha_fp_filled(results[v], xy.shape[:2])
        # NOT colored by stimulus: every line takes the SAME universal sequential
        # ramp, dark at alpha=0 → light at alpha=1 (_ALPHA_CMAP), so color encodes
        # only the sweep direction. This also retires the old fixation special case
        # (that panel was drawn black because its lines coincide and a rainbow there
        # would be misleading) — with one ramp everywhere, every panel matches.
        na = xy.shape[0]
        t = _alpha_ramp_norm(alphas)
        # Connector in the ramp's mid tone, so the markers carry the gradient.
        line_col = _alpha_ramp_color(0.5)
        for s in range(n_stim):
            # Line across alpha for this stimulus (PC1=y, PC2=z vs alpha=x).
            ax.plot(alphas, xy[:, s, 0], xy[:, s, 1], "-", color=line_col,
                    linewidth=1.1, alpha=0.5, zorder=2)
            # Per-alpha ramp points (fill: INTERP_ALPHA_FP_SOLID_CANDIDATES).
            for ai in range(na):
                col = _alpha_ramp_color(t[ai])
                if filled[ai, s]:
                    ax.scatter(alphas[ai], xy[ai, s, 0], xy[ai, s, 1], color=col,
                               marker="o", s=12, edgecolor="none",
                               alpha=0.9, zorder=3)
                else:
                    ax.scatter(alphas[ai], xy[ai, s, 0], xy[ai, s, 1],
                               facecolor="none", edgecolor=col, marker="o", s=12,
                               linewidth=0.7, alpha=0.9, zorder=3)
        # Period name labels its ROW, to the left of the panel (same placement and
        # size as the grad fixed-point 3D figure's period labels).
        ax.text2D(-0.02, 0.5, _period_display(results[v].get("period_title", v)),
                  transform=ax.transAxes, rotation=90, va="center", ha="right",
                  fontsize=11)
        ax.set_xlim(alphas.min(), alphas.max())
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        # Cube box, same as the grad 3D panels. Stretching it along x (alpha) was
        # tried to spend the column's spare width: mplot3d caps the drawn box by the
        # panel HEIGHT, so a 2:1 stretch bought ~6% width and brought the alpha
        # axis's far tick label into the "Memory PC1" label. Not worth it.
        ax.set_box_aspect((1, 1, 1))
        # More-negative labelpad pulls each axis label in closer to its axis.
        ax.set_xlabel(r"$\alpha$", fontsize=7, labelpad=-15)
        ax.set_ylabel("Memory PC1", fontsize=7, labelpad=-17)
        # z-axis label on EVERY panel, same small size as the other axis labels.
        ax.set_zlabel("Memory PC2", fontsize=7, labelpad=-17)
        ax.set_xticks([alphas.min(), alphas.max()])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.tick_params(axis="both", labelsize=7, pad=-2)
        ax.view_init(elev=18, azim=-60)
        ax.grid(False)
        for _pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            _pane.pane.set_visible(False)
        # Transparent axes background. The rows are packed with a NEGATIVE hspace, so
        # each panel's rect overlaps its neighbor's; an opaque patch on the lower
        # panel would paint over the upper panel's alpha axis labels, which sit low
        # in its rect (this happened — the top panel lost its "0", "α" and "1").
        ax.patch.set_alpha(0.0)

    # Margins/row spacing copied from the grad fixed-point 3D figure (only `left`
    # differs, see above) so the subplot rects match. hspace is negative because 3D
    # axes carry large internal margins.
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.02, top=0.94, hspace=-0.05)
    _save_fig(fig, out_path, extra=_interp_alpha_fp_convergence_note(results, periods))


def _render_interp_alpha_fp_2d(d, rep_key, out_path, basis, pc=0):
    """2D view of `_render_interp_alpha_fp_3d`: the same panels, the same alpha
    sweep, the same shared basis and the same marker conventions, with the z axis
    (Memory PC2) dropped — so this is that figure seen straight down PC2, x = alpha
    and y = Memory PC1. Reading one PC against alpha is what makes a fan
    splitting or merging legible as a curve rather than as depth in a cube.

    Deliberately shares three things with the 3D renderer so the two can be read
    as a pair, and any difference is the projection rather than the plotting:
      * the SAME panel set and order (canonical Context->Response, minus
        `_TWOTASK_FP_3D_SKIP_PANELS`), one period per row with the period named by
        a rotated label to the left;
      * the SAME shared symmetric limit, taken over BOTH PCs rather than only the
        one drawn. That makes the y axis here identical to the 3D figure's y axis,
        and it costs almost nothing: on this run max|PC2| / max|PC1| is 0.96-1.03
        for all three representations, so restricting it to PC1 would widen the
        range by at most ~4%;
      * the alpha ramp (`_ALPHA_CMAP`), the mid-tone connector, and the marker
        fill (`INTERP_ALPHA_FP_SOLID_CANDIDATES`).

    It departs in two places, both because 2D has room the cube did not: the alpha
    axis is SHARED and labelled once at the bottom instead of redrawn per panel,
    and the PC axis keeps its tick labels (the 3D panels hide theirs as
    unreadable), since reading that coordinate is the point of this view.
    """
    _ensure_out_dir()
    prepared = _interp_alpha_fp_projection(d, rep_key, basis)
    if prepared is None:
        return
    results, periods, alphas, proj_by_period, n_stim, lim = prepared

    n_rows = len(periods)
    # Sized to match the 3D figure AS SAVED, which is not the same as matching
    # figsize: both go through _save_fig's bbox_inches="tight", and that CROPS the
    # 3D figure (mplot3d leaves wide margins around each cube, and its rows use a
    # negative hspace so the rects overlap) while it EXPANDS this one by the label
    # margins. Measured at 300 dpi, the 3D figure lands at 1.95 x 3.47 in for two
    # period rows; asking for 1.8 x (1.64 x rows) here lands this one at
    # 1.99 x 3.43 in — same width, same ~1.7 in of height per row — so the pair
    # can sit side by side at one scale.
    # Constrained layout, not subplots_adjust: the shared PC label is vertically
    # CENTERED, which is exactly where the top panel's lowest tick label and the
    # bottom panel's highest one sit, so any hand-placed x either leaves a gap or
    # runs through "-1.5"/"1.5" (both were tried). Constrained layout measures the
    # tick extents and puts each label just outside them, which is what "close to
    # the axes" actually means here.
    fig, axs = plt.subplots(n_rows, 1, figsize=(1.8, 1.64 * n_rows),
                            sharex=True, squeeze=False, layout="constrained")
    t = _alpha_ramp_norm(alphas)
    line_col = _alpha_ramp_color(0.5)
    for j, v in enumerate(periods):
        ax = axs[j][0]
        xy = proj_by_period[v]                       # (n_alpha, n_stim, 2)
        filled = _interp_alpha_fp_filled(results[v], xy.shape[:2])
        for s in range(n_stim):
            ax.plot(alphas, xy[:, s, pc], "-", color=line_col, linewidth=1.1,
                    alpha=0.5, zorder=2)
            for ai in range(xy.shape[0]):
                col = _alpha_ramp_color(t[ai])
                if filled[ai, s]:
                    ax.scatter(alphas[ai], xy[ai, s, pc], color=col, marker="o",
                               s=12, edgecolor="none", alpha=0.9, zorder=3)
                else:
                    ax.scatter(alphas[ai], xy[ai, s, pc], facecolor="none",
                               edgecolor=col, marker="o", s=12, linewidth=0.7,
                               alpha=0.9, zorder=3)
        # No period label on the panel. The rows stay in canonical order
        # (Stimulus above Response), so the epoch is carried by the caption rather
        # than by text competing with the curves for a 1.8 in column.
        #
        # x padded by 10% of the sweep on each side so the alpha=0 and alpha=1
        # markers sit inside the axes instead of being clipped in half by the
        # spines; the ticks stay at the true endpoints. Proportional rather than a
        # hardcoded -0.1/1.1 so a different sweep range pads correctly.
        _xpad = 0.1 * max(alphas.max() - alphas.min(), 1e-9)
        ax.set_xlim(alphas.min() - _xpad, alphas.max() + _xpad)
        ax.set_ylim(-lim, lim)
        ax.set_xticks([alphas.min(), alphas.max()])
        # PC label on EVERY panel and NO y tick labels — both as in the 3D figure,
        # whose y/z tick labels are hidden too. The numbers were also what filled
        # the gap between the panels (only 4 px of it was actually blank), so
        # hiding them is what lets that gap read as a gap.
        ax.set_ylabel(f"Memory PC{pc + 1}", fontsize=7)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelleft=False)
        ax.spines[["top", "right"]].set_visible(False)
    # labelpad = -2, not the default 4: swept and measured on the saved PNG, the
    # blank between the x tick labels and the alpha label goes 31 px (pad 4) ->
    # 14 px (0) -> 6 px (-2), then back up to 14 px at -4 and -6 because by then
    # the label has moved INTO the tick labels and the band being measured is a
    # different one. -2 is therefore the tightest clean setting.
    axs[-1][0].set_xlabel(r"$\alpha$", fontsize=9, labelpad=-2)
    # Tight pads pull the labels in against their axes; `hspace` sets the gap
    # between the panels, and is chosen to MATCH the 3D figure's. That gap cannot
    # be copied from the 3D figure's own `hspace=-0.05`: there the value is
    # negative because mplot3d leaves wide margins inside each rect, so overlapping
    # rects still leave a wide gap between the drawn cubes. Measured on the saved
    # PNGs instead — the 3D panels are separated by 69 px (0.230 in) of blank at
    # 300 dpi — and hspace here is set to reproduce that.
    fig.get_layout_engine().set(w_pad=0.005, h_pad=0.005, hspace=0.15, wspace=0.0)
    _save_fig(fig, out_path, extra=_interp_alpha_fp_convergence_note(results, periods))


def _plot_two_task_interp_alpha_fp(render_fn, stem, log_label, aname=None,
                                   representations=("modulation", "emodulation", "hidden")):
    """Shared driver for the task-interpolation alpha figures (3D and its 2D
    view): load the interp pickle once, fetch the delayanti delay-period basis per
    representation, and render each representation through `render_fn`. This
    alpha-sweep view deliberately retains its delay basis; the gradient
    fixed-point figures now use a separate stimulus basis. `aname` is the run
    drawn (default: the configured one), `representations` the figures made."""
    aname = aname or TWOTASK_ANAME
    d = _load_twotask_glob_or_skip("interp_fixed_points_*.pkl", aname)
    if d is None:
        return
    tag = _seed_tag(aname)
    paths = _twotask_grad_fp_paths(aname)
    shared_bases = _twotask_shared_fp_bases(paths, log_label,
                                            period="longdelay") if paths else {}
    for rep_key, suffix in (("fixed_M", "modulation"),
                            ("fixed_WM", "emodulation"),
                            ("fixed_hidden", "hidden")):
        if suffix not in representations:
            continue
        basis = shared_bases.get(rep_key)
        if basis is None:
            print(f"  Skipped '{rep_key}': no delayanti delay basis "
                  f"(need fixed_points_grad_*_delayanti.pkl).")
            continue
        render_fn(d, rep_key, OUT_DIR / f"{stem}_{tag}_{suffix}.png", basis)


def plot_two_task_interp_alpha_fixed_points_2d():
    """
    2D view of the task-interpolation fixed-point figure: per trial period,
    x = the pro<->anti interpolation level alpha, y = PC1 of the delayanti
    delay-period basis. Exactly `twotask_interp_alpha_fixed_points_3d` seen
    straight down its PC2 axis — same panels, same basis, same alpha ramp
    (dark at alpha=0 -> light at alpha=1), every point solid
    (INTERP_ALPHA_FP_SOLID_CANDIDATES) — so a fan that splits or merges with alpha
    reads as a curve instead of as depth in a cube. One figure per representation:
      twotask_interp_alpha_fixed_points_2d_{seed}_modulation.png  (+ emodulation, hidden)
    Reads interp_fixed_points_{aname}.pkl (which stores all three representations).
    """
    _plot_two_task_interp_alpha_fp(
        _render_interp_alpha_fp_2d,
        "twotask_interp_alpha_fixed_points_2d", "twotask-interp-alpha-2d")


def plot_two_task_interp_alpha_fixed_points_2d_strong_activity_penalty():
    """
    twotask_interp_alpha_fixed_points_2d of a network trained under the second
    setting (TWOTASK_STRONG_PENALTY_ANAME: hidden-activity L2 0.1, weight L2
    1e-6), in the MemoryAnti Memory plane of that network. Hidden activity and
    W ⊙ M:
      twotask_interp_alpha_fixed_points_2d_strong_activity_penalty_{seed}_hidden.png
                                                               (+ emodulation)
    Many Response points of this setting do not meet the fixed-point criterion
    (44 of 88 in seed 353); they are drawn solid like the others and counted
    in the save message.
    """
    _plot_two_task_interp_alpha_fp(
        _render_interp_alpha_fp_2d,
        "twotask_interp_alpha_fixed_points_2d_strong_activity_penalty",
        "twotask-interp-alpha-2d-strong-penalty",
        aname=TWOTASK_STRONG_PENALTY_ANAME, representations=("emodulation", "hidden"))


def plot_two_task_interp_alpha_fixed_points_3d():
    """
    3D figure of the task-interpolation fixed points: per trial period, x = the
    pro<->anti interpolation level alpha, y/z = the two PCs of the delayanti
    delay-period basis. This differs from the stimulus basis used by the
    gradient-fixed-point figures.
    Each of the 8 stimuli is one line traced across alpha, so the figure shows how
    each period's fixed points move as the task cue morphs from anti (alpha=0) to
    pro (alpha=1). Color is NOT stimulus: every line uses one sequential ramp, dark
    at alpha=0 → light at alpha=1 (`_ALPHA_CMAP`), so hue carries the sweep
    direction only. One figure per representation:
      twotask_interp_alpha_fixed_points_3d_{seed}_modulation.png  (+ emodulation, hidden)
    Reads interp_fixed_points_{aname}.pkl (which stores all three representations).
    """
    # Shared y-z basis: delayanti delay-period grad fixed points, one per
    # representation. The 2D alpha view above uses this same driver and basis;
    # the separate gradient-fixed-point figures use the stimulus-period basis.
    _plot_two_task_interp_alpha_fp(
        _render_interp_alpha_fp_3d,
        "twotask_interp_alpha_fixed_points_3d", "twotask-interp-alpha")


# Axes boxes, (width, height) in inches, of the two-task figures that are set side
# by side at one scale. _TWOTASK_PANEL_IN is the panel of
# twotask_interp_alpha_fixed_points_2d as saved (its constrained layout sizes it)
# and is used by twotask_ring_cosine_settings; twotask_w_hurt and
# twotask_outputsubspace_cancel take the same width and half the height.
# test/test_two_task_panel_sizes.py compares them.
_TWOTASK_PANEL_IN = (1.593, 1.347)
_TWOTASK_HALF_PANEL_IN = (_TWOTASK_PANEL_IN[0], _TWOTASK_PANEL_IN[1] / 2)
# Space around those panels for their labels, before the saved file is cropped.
_TWOTASK_PANEL_MARGIN_IN = 0.8


def _twotask_panels(size, n_rows=1, n_cols=1, gap=0.15):
    """(figure, [axes, row by row from the top left]): axes boxes of `size`
    inches, `gap` inches apart, the panels of a column on one x axis and those of
    a row on one y axis, whose tick labels stand at the lowest row and the first
    column only. The boxes keep their size whatever the labels need: the margin
    holds the labels, and the tight bounding box of the saved file crops what
    they leave."""
    panel_width, panel_height = size
    margin = _TWOTASK_PANEL_MARGIN_IN
    width = n_cols * panel_width + (n_cols - 1) * gap + 2 * margin
    height = n_rows * panel_height + (n_rows - 1) * gap + 2 * margin
    fig = plt.figure(figsize=(width, height))
    axs = []
    for row in range(n_rows):
        bottom = margin + (n_rows - 1 - row) * (panel_height + gap)
        for col in range(n_cols):
            left = margin + col * (panel_width + gap)
            ax = fig.add_axes([left / width, bottom / height,
                               panel_width / width, panel_height / height],
                              sharex=axs[col] if row else None,
                              sharey=axs[row * n_cols] if col else None)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelbottom=row == n_rows - 1, labelleft=col == 0)
            axs.append(ax)
    return fig, axs


# twotask_ring_cosine_settings: the MPN training settings compared (any run of
# the setting, legend label, point color), the published RNN beside them (legend
# label, point color), the panels and the periods.
_TWOTASK_RING_SETTINGS = (
    (TWOTASK_ANAME, "MPN, standard", _LESION_POINT_COLOR),
    (TWOTASK_STRONG_PENALTY_ANAME, "MPN, strong activity penalty", _SCATTER_POINT_COLOR),
)
_TWOTASK_RING_RNN = ("RNN of Driscoll et al. 2024", c_vals[0])
_TWOTASK_RING_PANELS = (("fixed_hidden", "Hidden"), ("fixed_WM", "Modulated synapses"))
_TWOTASK_RING_PERIODS = ("longstimulus", "longdelay", "longresponse")


def _twotask_ring_cosine(pro, anti):
    """Mean cosine between the two tasks' fixed points at the same stimulus,
    (stimulus, ...) arrays in the same stimulus order, each ring centred on its
    own mean: 1 the same ring, 0 rings in orthogonal directions, -1 a direction
    held where the other task holds the opposite one. The 'cos_same' of
    two_task_rnn/mpn_fixed_point_comparison.py."""
    pro, anti = (np.asarray(ring, dtype=float).reshape(len(ring), -1) for ring in (pro, anti))
    pro, anti = pro - pro.mean(axis=0), anti - anti.mean(axis=0)
    norms = np.linalg.norm(pro, axis=1) * np.linalg.norm(anti, axis=1)
    return float(np.mean(np.sum(pro * anti, axis=1) / (norms + 1e-12)))


def _twotask_interp_ring_cosines(path, rep_keys):
    """The two tasks' ring cosines of one network, from the fixed points of its
    task-interpolation pass at the two ends: alpha 1, the MemoryPro input,
    against alpha 0, the MemoryAnti input, on the same eight trials. Returns
    ({rep_key: [cosine per period]}, unconverged points per period, points per
    period)."""
    with open(path, "rb") as f:
        d = pickle.load(f)
    alphas = np.asarray(d["alphas"], dtype=float)
    ends = [int(alphas.argmax()), int(alphas.argmin())]
    entries = [d["results"][period] for period in _TWOTASK_RING_PERIODS]
    cosines = {rep_key: [_twotask_ring_cosine(*(entry[rep_key][i] for i in ends))
                         for entry in entries] for rep_key in rep_keys}
    converged = np.array([np.asarray(entry["is_fixed"], dtype=bool)[ends] for entry in entries])
    return cosines, (~converged).sum(axis=(1, 2)), converged[0].size


def _twotask_ring_cosine_series():
    """What twotask_ring_cosine_settings draws: one (label, color, {rep_key:
    (network, period) cosines}, unconverged points per period, points per
    period) for each MPN training setting (_TWOTASK_RING_SETTINGS, every run of
    it) and one for the published RNN, a single network without modulation. An
    RNN whose sweep is missing is left out; None, with a "Skipped" message, when
    a setting has no solved run."""
    rep_keys = [rep_key for rep_key, _ in _TWOTASK_RING_PANELS]
    sources = []
    for aname, label, color in _TWOTASK_RING_SETTINGS:
        paths = [run_dir / f"interp_fixed_points_{run_dir.name}.pkl"
                 for run_dir in _twotask_setting_run_dirs(aname)]
        missing = [path.parent.name for path in paths if not path.exists()]
        if missing:
            print(f"  {label}: no interp_fixed_points pickle in {', '.join(missing)}")
        paths = [path for path in paths if path.exists()]
        if not paths:
            print(f"  Skipped: no run of the setting of {aname} has an interp_fixed_points "
                  "pickle. Run two_task_analysis.py first.")
            return None
        sources.append((label, color, paths, rep_keys))
    rnn_path = TWOTASK_RNN_DIR / f"interp_fixed_points_{TWOTASK_DRISCOLL_ANAME}.pkl"
    if rnn_path.exists():
        sources.append((*_TWOTASK_RING_RNN, [rnn_path], ["fixed_hidden"]))
    else:
        print(f"  {_TWOTASK_RING_RNN[0]} left out: {rnn_path} not found. "
              "Run two_task_rnn/rnn_two_task_interp_fixed_points.py first.")

    series = []
    for label, color, paths, keys in sources:
        cosines, unconverged, n_points = zip(
            *(_twotask_interp_ring_cosines(path, keys) for path in paths))
        series.append((label, color,
                       {key: np.array([values[key] for values in cosines]) for key in keys},
                       np.sum(unconverged, axis=0), sum(n_points)))
    return series


def plot_two_task_ring_cosine_settings():
    """
    twotask_ring_cosine_settings.png: how far the two tasks share their fixed
    points, for the MPN under two training settings (_TWOTASK_RING_SETTINGS,
    every run of each) and for the published RNN of Driscoll et al. 2024. One
    panel per representation (hidden activity, W ⊙ M), one column per period; a
    point is one network's cosine between the MemoryPro and MemoryAnti rings
    (_twotask_ring_cosine), the black dash the median of a setting's networks.
    The RNN is one network, drawn as a diamond without a dash, and has no
    modulation, so it is in the hidden panel only. The two MPN settings differ
    in two coefficients: hidden-activity L2 1e-3 against 0.1, weight L2 1e-3
    against 1e-6.

    The save message gives the number of networks, each median and the points
    that did not meet the fixed-point criterion. Under the second setting many
    Response points do not; the converged dense solve of the same networks
    gives the same Response cosine, 0 (docs/two_task_rnn.md).
    Reads twotasks/{aname}/interp_fixed_points_{aname}.pkl of every run and
    twotasks_rnn/interp_fixed_points_{TWOTASK_DRISCOLL_ANAME}.pkl.
    """
    series = _twotask_ring_cosine_series()
    if series is None:
        return

    _ensure_out_dir()
    periods = [_period_display(name) for name in ("Stimulus", "Delay", "Response")]
    fig, axs = _twotask_panels(_TWOTASK_PANEL_IN, n_cols=len(_TWOTASK_RING_PANELS))
    notes = []
    for ax, (rep_key, title) in zip(axs, _TWOTASK_RING_PANELS):
        ax.axhline(0, color="0.6", linewidth=0.6, zorder=1)
        drawn = [(label, color, cosines[rep_key]) for label, color, cosines, _, _ in series
                 if rep_key in cosines]
        # The series of a period stand side by side, centred on its tick.
        sides = 0.3 * (np.arange(len(drawn)) - (len(drawn) - 1) / 2)
        for side, (label, color, values) in zip(sides, drawn):      # values: (network, period)
            medians = np.median(values, axis=0)
            single = len(values) == 1
            spread = np.zeros(1) if single else np.linspace(-0.07, 0.07, len(values))
            for column, median in enumerate(medians):
                ax.scatter(column + side + spread, values[:, column], color=color,
                           s=20 if single else 14, marker="D" if single else "o",
                           linewidths=0, zorder=3, label=label if column == 0 else None)
                if not single:
                    ax.plot(column + side + np.array([-0.12, 0.12]), [median, median],
                            **{**_TREND_LINE_STYLE, "linewidth": 1.5})
            notes.append(f"{title}, {label}: "
                         + ", ".join(f"{period} {median:+.2f}"
                                     for period, median in zip(periods, medians)))
        ax.set_xticks(range(len(periods)), periods)
        ax.set_xlim(-0.5, len(periods) - 0.5)
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(title, fontsize=9)
    axs[0].set_ylabel("Pro-Anti ring cosine")
    if SHOW_LEGEND:
        # Below the panels, 0.25 in under their x axis: the points leave no room
        # for it inside.
        fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=(0.5, (_TWOTASK_PANEL_MARGIN_IN - 0.25) / fig.get_figheight()),
                   ncol=len(series), fontsize=6, frameon=False, columnspacing=1.0,
                   handletextpad=0.2)
    counts = "; ".join(
        f"{label} n={len(cosines['fixed_hidden'])}, unconverged points "
        + ", ".join(f"{period} {count}/{n_points}" for period, count in zip(periods, unconverged))
        for label, _, cosines, unconverged, n_points in series)
    _save_fig(fig, OUT_DIR / "twotask_ring_cosine_settings.png",
              extra=f"  (medians: {'; '.join(notes)}. {counts})")


def _interp_alphas_or_default(n_default=11):
    """The rule-input alpha sweep the interpolation figures use.

    Read from the interp pickle so an illustration of the color scheme matches the
    run's actual sampling; falls back to `n_default` evenly spaced values in [0, 1]
    (announced, not silent) when that pickle is missing or unreadable, so a pure
    legend figure still renders on a machine that cannot load it."""
    try:
        run_dir = TWOTASKS_DIR / TWOTASK_ANAME
        matches = sorted(run_dir.glob("interp_fixed_points_*.pkl"))
        if matches:
            with open(matches[0], "rb") as f:
                return np.asarray(pickle.load(f)["alphas"], dtype=float)
        print("  interp pickle not found; illustrating alpha with "
              f"{n_default} evenly spaced values.")
    except Exception as exc:                     # unreadable pickle, missing key
        print(f"  interp pickle unreadable ({type(exc).__name__}); illustrating "
              f"alpha with {n_default} evenly spaced values.")
    return np.linspace(0.0, 1.0, n_default)


def _draw_alpha_colorscheme(alphas, end_labels, axis_label, out_path):
    """Draw and save the legend of the alpha ramp (family 5 in SCHEME.md): the
    sweep's `alphas` on the ramp, `end_labels` naming what its two ends stand
    for and `axis_label` the swept quantity. Shared by the two-task legend
    (`plot_two_task_alpha_colorscheme`) and the sibling one
    (`plot_sibling_alpha_colorscheme`), so the two match.

    ONE object carries the whole convention — a continuous ramp from one end's
    rule to the other's, with the sampled alphas strung along it as the very markers
    the sweep figures draw, overhanging the ramp so each bead's own color reads against
    the page. The ramp is the alpha axis, so it needs no separate axis; the rule
    names sit at the ends in their end's color, so they need no arrows; and the
    markers sit on the color they encode, so they need no second row. That is what
    makes it small: every element does two jobs.

    A legend, not a measurement: colors come from `_alpha_ramp_color`, so this
    figure and the figures it documents cannot drift apart.
    """
    _ensure_out_dir()
    alphas = np.asarray(alphas, dtype=float)
    t = _alpha_ramp_norm(alphas)

    # Geometry in INCHES, then converted: the band has to be thinner than the marker
    # so the markers overhang it (below), and that relationship must survive anyone
    # changing the figure height.
    fig_h, margin_lo, margin_hi = 0.62, 0.02, 0.98
    marker_s = 44                                     # pt^2, as in the α figures
    band_in, marker_in = 0.045, marker_s ** 0.5 / 72.0
    fig, ax = plt.subplots(figsize=(2.4, fig_h))
    half = 0.5 * band_in / (fig_h * (margin_hi - margin_lo))

    # The ramp itself, as a thin continuous band: sampled densely and interpolated,
    # so it reads as the continuum alpha actually is, not as the sweep's steps.
    band_lo, band_hi = 0.5 - half, 0.5 + half
    grad = np.array([[_alpha_ramp_color(x) for x in np.linspace(0, 1, 256)]])
    ax.imshow(grad, extent=[0, 1, band_lo, band_hi], origin="lower", aspect="auto",
              interpolation="bilinear", zorder=2)

    # The sweep's alphas, drawn as the fixed-point markers themselves (same circle,
    # and, like them, no outline). They OVERHANG the band by design — a marker whose
    # fill matches the band exactly would otherwise vanish into it, and it is the
    # overhang that lets each bead's own color read against the page.
    assert marker_in > band_in, "markers must overhang the band to be visible"
    ax.scatter(t, np.full(t.size, 0.5), c=[_alpha_ramp_color(x) for x in t],
               marker="o", s=marker_s, edgecolor="none", zorder=3)

    # Rule names at the ends, each in its own end's color — that is the arrow's job
    # done by hue instead. The light end is darkened for text legibility on white.
    for x, lab, ha, ramp_t in ((0.0, end_labels[0], "left", 0.0),
                               (1.0, end_labels[1], "right", 1.0)):
        col = _alpha_ramp_color(ramp_t)
        col = tuple(0.78 * c for c in col[:3]) if ramp_t else col[:3]
        ax.text(x, 0.5 + 2.1 * half, lab, color=col, ha=ha, va="bottom",
                fontsize=9.5)

    # Endpoint values tucked under the band's ends, and the quantity itself centered
    # below — the only text that is not doing a second job.
    # Sits further from the band than the rule names above it: these three read as a
    # conventional axis annotation, and crowding them against the ramp made the band
    # look like it was underlining them.
    below = 0.5 - 3.6 * half
    ax.text(0.0, below, f"{alphas.min():g}", ha="center", va="top", fontsize=9.5,
            color="0.25")
    ax.text(1.0, below, f"{alphas.max():g}", ha="center", va="top", fontsize=9.5,
            color="0.25")
    ax.text(0.5, below, axis_label, ha="center", va="top", fontsize=9.5)

    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()
    # Hide the axes background too: with the frame off it draws nothing, but its
    # bbox still counts toward the save's tight bbox and would pad the strip with
    # blank rows above and below the content.
    ax.patch.set_visible(False)
    fig.subplots_adjust(left=0.03, right=0.97, top=margin_hi, bottom=margin_lo)
    _save_fig(fig, out_path)


def plot_two_task_alpha_colorscheme():
    """
    Illustration: the rule-input alpha color convention used by the two-task
    task-interpolation figures (`twotask_interp_alpha_fixed_points_3d` and its 2D
    view, `twotask_interp_alpha_fixed_points_2d`): a ramp from the anti rule to
    the pro rule with the sampled alphas on it (`_draw_alpha_colorscheme`). The
    only thing read from the run is which alphas were swept.
    """
    # alpha = 0 is the ANTI rule, alpha = 1 the PRO rule (the interpolation runs
    # anti → pro); names come from _TASK_DISPLAY so they match the other figures.
    end_labels = (_TASK_DISPLAY.get("delayanti", "delayanti"),
                  _TASK_DISPLAY.get("delaygo", "delaygo"))
    _draw_alpha_colorscheme(_interp_alphas_or_default(), end_labels,
                            r"Rule interpolation $\alpha$",
                            OUT_DIR / "twotask_alpha_colorscheme.png")


# Ends of the sibling rule-cue sweep as its legend names them: alpha = 0 is
# the cue of the rule whose stimulus is held, alpha = 1 the sibling rule's.
# Not rule names, because one legend serves every family and the DelayDM
# sweep starts from each of its two rules in turn; the panel titles name the
# rules ("<rule> stimulus → <sibling> cue").
_SIBLING_ALPHA_END_LABELS = ("Own rule", "Sibling rule")


def _sibling_cue_interp_alphas_or_default(n_default=11):
    """The alphas of the sibling rule-cue sweeps: read from the first cached
    sweep projection of a SIBLING_L2 run (every family and method sweeps the
    same ones, sibling_fixed_point_analysis.SIBLING_CUE_INTERP_N_ALPHA + 1);
    `n_default` evenly spaced values in [0, 1], announced, when none can be
    read, so the legend still renders."""
    run_dirs = sorted(TWO_IN_MULTIPLES_DIR.glob(multitask_aname("*", SIBLING_L2)))
    for run_dir in run_dirs:
        for path in sorted(run_dir.glob("*_cue_interp_*pc_projections_*.pkl")):
            try:
                with path.open("rb") as stream:
                    return np.asarray(pickle.load(stream)["alphas"], dtype=float)
            except (KeyError, TypeError, OSError, EOFError,
                    pickle.UnpicklingError) as exc:
                print(f"  {path.name} unreadable ({type(exc).__name__}).")
    print("  no rule-cue sweep cache read; illustrating alpha with "
          f"{n_default} evenly spaced values.")
    return np.linspace(0.0, 1.0, n_default)


def plot_sibling_alpha_colorscheme():
    """
    Illustration: the rule-cue alpha color convention of the sibling sweep
    figures of the `two_in_multiple` mode (`sibling_cue_interp`,
    `memory_cue_interp`, `delaypro_cue_interp` and the stacked views), whose
    markers take the alpha ramp (`_draw_cue_interp_sweep`):
      2inm_alpha_colorscheme.png
    The counterpart of `twotask_alpha_colorscheme`, drawn by the same
    renderer (`_draw_alpha_colorscheme`): the ramp from the cue of the rule
    whose stimulus is held (alpha = 0) to the sibling rule's (alpha = 1),
    with the swept alphas on it. The ends are named generically
    (`_SIBLING_ALPHA_END_LABELS`), so the one legend serves every family. The
    lines of those figures carry another color (stimulus direction or DMC
    cluster), which this legend does not cover.
    """
    _draw_alpha_colorscheme(
        _sibling_cue_interp_alphas_or_default(), _SIBLING_ALPHA_END_LABELS,
        r"Rule cue $\alpha$", _two_in_multiple_out("alpha_colorscheme.png"))


def plot_two_task_fixed_point_stability():
    """
    Figure: linear-stability spectrum of the two-task gradient fixed points, one
    per task rule (twotask_fixed_point_stability_{seed}_{rule}.png). The four
    task epochs show their eigenvalue spectra; a shared heatmap below aligns the
    spectral radius across stimulus angle for every task epoch and seed probe.
    Reads twotasks/{aname}/fixed_points_grad_{aname}_{rule}.pkl.
    """
    paths = _twotask_grad_fp_paths()
    if not paths:
        print("  Skipped: no fixed_points_grad_*_{rule}.pkl in "
              f"{TWOTASKS_DIR / TWOTASK_ANAME}. Run two_task_analysis.py first.")
        return
    tag = _twotask_seed_tag()
    for rule, pkl_path in paths:
        d = _load_pkl_or_skip(pkl_path, "Run two_task_analysis.py first.")
        if d is None:
            continue
        _render_twotask_fixed_point_stability(
            d, OUT_DIR / f"twotask_fixed_point_stability_{tag}_{rule}.png",
            rule=rule, n_trained=TWOTASK_N_STIM)


def plot_two_task_fixed_point_classification():
    """Organized two-task stability classification.

    MemoryPro and MemoryAnti are aligned as columns; conditions are horizontal
    rows grouped into task epochs, memory-seeded, trajectory-seeded, and
    naive-seeded probes. Segment labels report nonzero candidate counts. Strict
    fixed points are split by stability; candidates with normalized residual in
    (0.01, 0.05] are shown separately as approximate rather than being folded
    into the unconverged category.
    """
    _ensure_out_dir()
    pkl_path = (TWOTASKS_DIR / TWOTASK_ANAME
                / f"fixed_point_classification_{TWOTASK_ANAME}.pkl")
    d = _load_pkl_or_skip(pkl_path, "Run two_task_analysis.py first.")
    if d is None:
        return
    by_rule = d.get("by_rule", {})
    class_names = d.get("class_names", ["stable", "marginal", "unstable"])
    rules = [r for r in d.get("rules", list(by_rule.keys())) if r in by_rule]
    if not rules:
        print("  Skipped: no rules in classification pickle.")
        return

    # Backward-compatible in-memory upgrade for classification pickles written
    # before the approximate category was added. This lets paper_plot redraw an
    # existing fixed-point run without asking the expensive solver to run again.
    for rule in rules:
        for entry in by_rule[rule]["per_period"].values():
            entry["counts"] = _fixed_point_classification_counts(entry)

    reference_periods = _ordered_stability_periods(by_rule[rules[0]]["per_period"])
    include_approximate = any(
        by_rule[rule]["per_period"].get(period, {}).get("counts", {}).get(
            "approximate", 0) > 0
        for rule in rules for period in reference_periods
    )
    include_unconverged = any(
        by_rule[rule]["per_period"].get(period, {}).get("counts", {}).get(
            "unconverged", 0) > 0
        for rule in rules for period in reference_periods
    )
    plotted_classes = list(class_names)
    if include_approximate:
        plotted_classes.append("approximate")
    if include_unconverged:
        plotted_classes.append("unconverged")

    max_total = max(
        sum(by_rule[rule]["per_period"].get(period, {}).get("counts", {}).get(
            name, 0) for name in plotted_classes)
        for rule in rules for period in reference_periods
    )
    fig_height = max(3.8, 0.34 * len(reference_periods) + 1.35)
    fig, axs = plt.subplots(
        1, len(rules), figsize=(7.4, fig_height), sharex=True, sharey=True,
        squeeze=False)
    y = np.arange(len(reference_periods))

    for col, rule in enumerate(rules):
        ax = axs[0, col]
        per_period = by_rule[rule]["per_period"]
        left = np.zeros(len(reference_periods), dtype=float)
        for class_name in plotted_classes:
            counts = np.asarray([
                per_period.get(period, {}).get("counts", {}).get(class_name, 0)
                for period in reference_periods
            ], dtype=float)
            bars = ax.barh(
                y, counts, left=left, height=0.68,
                color=_FP_CLASS_COLORS.get(class_name, "0.5"),
                edgecolor="white", linewidth=0.5, label=class_name.capitalize())
            for bar, count in zip(bars, counts):
                if count < 3:
                    continue
                x_center = bar.get_x() + 0.5 * bar.get_width()
                text_color = ("#111827" if class_name in
                              {"marginal", "approximate"} else "white")
                ax.text(x_center, bar.get_y() + 0.5 * bar.get_height(),
                        f"{int(count)}", ha="center", va="center",
                        fontsize=6.5, color=text_color)
            left += counts

        ax.set_title(_TASK_DISPLAY.get(rule, rule), fontsize=10.5)
        ax.set_xlim(0, max_total)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4, integer=True))
        ax.set_xlabel("Candidate count", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", color="0.9", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)

        previous_group = _stability_condition_parts(
            reference_periods[0], per_period.get(reference_periods[0], {}))[0]
        for row, period in enumerate(reference_periods[1:], start=1):
            group = _stability_condition_parts(
                period, per_period.get(period, {}))[0]
            if group != previous_group:
                ax.axhline(row - 0.5, color="0.78", lw=0.8)
            previous_group = group

    axs[0, 0].set_yticks(y)
    axs[0, 0].set_yticklabels([
        _stability_condition_label(
            period, by_rule[rules[0]]["per_period"].get(period, {}))
        for period in reference_periods
    ], fontsize=7.5)
    axs[0, 0].invert_yaxis()

    handles = [
        mpl.patches.Patch(color=_FP_CLASS_COLORS[name], label=name.capitalize())
        for name in plotted_classes
    ]
    if SHOW_LEGEND:
        fig.legend(handles=handles, loc="upper center", ncol=len(handles),
                   frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.985))
    fig.subplots_adjust(left=0.25, right=0.98, top=0.88, bottom=0.11, wspace=0.08)
    _save_fig(fig, OUT_DIR
              / f"twotask_fixed_point_classification_{_twotask_seed_tag()}.png")


_TWOTASK_PCA_REP_ORDER = ("hidden", "modulation", "w_modulation")
_TWOTASK_PCA_REP_TITLES = {
    "hidden": "Hidden",
    "modulation": "Modulation",
    "w_modulation": "Eff. modulation",
}


def _twotask_pca_representations(data):
    """Available two-task PCA representations in the paper's fixed order.

    Old analysis pickles containing only hidden plus one modulation variant
    remain renderable; new pickles contain all three representations.
    """
    return [name for name in _TWOTASK_PCA_REP_ORDER if name in data]


def plot_two_task_d_combine(representations=None, stem="twotask_d_combine"):
    """
    Figure: cross-task / cross-period PCA explained-variance heatmaps for the
    two-task network — one panel each for hidden activity, raw modulation M, and
    effective modulation W⊙M.

    `representations` draws only the panels it names, under the file stem
    `stem` (twotask_d_combine_hidden_effmod); a pickle that lacks one of them
    is skipped.

    Reads the self-contained d_combine pickle written by two_task_analysis.py
    (twotasks/{TWOTASK_ANAME}/d_combine_{TWOTASK_ANAME}.pkl), which stores the
    already-permuted 8x8 FVE matrix, its tick labels, and the color range for
    each available representation. New analysis output contains "hidden",
    "modulation", and "w_modulation"; older two-panel pickles remain supported.

    The x/y tick labels ("{task} {period}") are highlighted with their trial
    period's color from the period-bar palette (_ONETASK_PERIOD_COLORS), the same
    colors as the input/output illustration figure's period strip.
    """
    _ensure_out_dir()
    pkl_path = TWOTASKS_DIR / TWOTASK_ANAME / f"d_combine_{TWOTASK_ANAME}.pkl"
    d_combine = _load_pkl_or_skip(pkl_path, "Run two_task_analysis.py first.")
    if d_combine is None:
        return

    names = _twotask_pca_representations(d_combine)
    if representations is not None:
        missing = [n for n in representations if n not in names]
        if missing:
            print(f"  Skipped: the d_combine pickle has no {', '.join(missing)}.")
            return
        names = [n for n in names if n in representations]
    if not names:
        print("  Skipped: no PCA representations in d_combine pickle.")
        return
    # Shared color range across panels so a single colorbar applies to all.
    vmin = min(d_combine[n].get("vmin", 0.0) for n in names)
    vmax = max(d_combine[n].get("vmax", 1.0) for n in names)

    fig, axs = plt.subplots(1, len(names), figsize=(2.8 * len(names), 2.6),
                            gridspec_kw={"wspace": 0.15})
    if len(names) == 1:
        axs = [axs]
    mesh = None
    for col, (ax, name) in enumerate(zip(axs, names)):
        e = d_combine[name]
        # "{task} {period}" labels, period part in the display vocabulary.
        plabels = [_period_display(v) for v in e["labels"]]
        # y-tick labels only on the leftmost panel (all panels share the same
        # row labels); saves horizontal space so panels don't collide.
        ylabels = plabels if col == 0 else False
        # No per-cell value annotations (annot=False) — the color encodes the FVE.
        sns.heatmap(np.asarray(e["fve_k_all"]), ax=ax,
                    xticklabels=plabels, yticklabels=ylabels,
                    annot=False,
                    vmin=vmin, vmax=vmax, square=True,
                    cmap="mako", cbar=False)
        mesh = ax.collections[0]
        ax.set_title(_TWOTASK_PCA_REP_TITLES.get(name, name), fontsize=10)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7)
        if col == 0:
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)
        # Highlight each "{task} {period}" tick label with its trial-period color
        # from the period-bar palette, so the epoch a row/column belongs to reads
        # off the same colors as the input/output illustration's period strip.
        # Applied AFTER set_x/yticklabels, which replaces the label artists.
        _color_period_ticklabels(ax, plabels, axis="x")
        if col == 0:
            _color_period_ticklabels(ax, plabels, axis="y")

    # One shared colorbar for all panels. Ticks only at the ends and the middle:
    # the panels are read for which blocks are bright, not for a cell's exact
    # value (annot=False above), so three labels carry the scale and the default
    # denser set only adds clutter. FVE is bounded to [0, 1] and this pickle's
    # vmin/vmax are exactly that, so all three ticks sit inside the range.
    cb = fig.colorbar(mesh, ax=list(axs), shrink=0.8, ticks=[0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=7)
    out_path = OUT_DIR / f"{stem}_{_twotask_seed_tag()}.png"
    _save_fig(fig, out_path)


def plot_two_task_d_combine_hidden_effmod():
    """
    Figure: twotask_d_combine with two of its three panels, hidden activity
    and effective modulation W⊙M; the raw modulation M is left out.
    """
    plot_two_task_d_combine(representations=("hidden", "w_modulation"),
                            stem="twotask_d_combine_hidden_effmod")


# Pair types of a cross-period variance matrix (d_combine), by what the period
# of the data and the period of the PCs share: (tick label, same task, same
# period). A period in its own PCs (the diagonal) belongs to none of them.
_TWOTASK_PAIR_TYPES = (
    ("Same task,\nother period", True, False),
    ("Other task,\nsame period", False, True),
    ("Other task,\nother period", False, False),
)
# Cell of the cohort heatmap (twotask_d_combine_seeds). It holds the mean and
# the SD over the runs as two lines of text, so it is wider than the 0.2 in
# cell of twotask_d_combine, which carries no text.
_TWOTASK_COHORT_CELL_IN = 0.38
_TWOTASK_COHORT_MEAN_FONTSIZE = 5.5
_TWOTASK_COHORT_SD_FONTSIZE = 4.5


def _cell_text_color(face_rgba):
    """Text color that stays readable on a heatmap cell of color `face_rgba`:
    white on a dark cell, near black on a light one."""
    red, green, blue = face_rgba[:3]
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "white" if luminance < 0.45 else "0.1"


def _twotask_setting_run_dirs(aname):
    """The folder of every two-task run trained with the setting of `aname`,
    ordered by seed. A run of that setting carries the name of `aname` with its
    own seed (twotasks/delaygofamily_seed<N>_reg1e3+hidden200/), so the runs
    are the same whichever seed `aname` names."""
    token = re.search(r"seed\d+", aname)
    if token is None or not TWOTASKS_DIR.is_dir():
        return []
    run_name = re.compile(re.escape(aname[:token.start()]) + r"seed(\d+)"
                          + re.escape(aname[token.end():]))
    runs = sorted((int(match.group(1)), run_dir)
                  for run_dir in TWOTASKS_DIR.iterdir() if run_dir.is_dir()
                  for match in [run_name.fullmatch(run_dir.name)] if match)
    return [run_dir for _, run_dir in runs]


def _twotask_cohort_d_combine():
    """The d_combine cache of every run trained with TWOTASK_ANAME's setting
    (_twotask_setting_run_dirs). Returns ({run name: cache}, [run names
    without a cache]), both ordered by seed.
    """
    caches, missing = {}, []
    for run_dir in _twotask_setting_run_dirs(TWOTASK_ANAME):
        cache_path = run_dir / f"d_combine_{run_dir.name}.pkl"
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                caches[run_dir.name] = pickle.load(f)
        else:
            missing.append(run_dir.name)
    return caches, missing


def _d_combine_pair_type_means(matrix, labels):
    """Mean of a d_combine matrix over the cells of each pair type, in the
    order of _TWOTASK_PAIR_TYPES. `labels` are its "{task} {period}" row
    labels; cell (i, j) is the share of row i's variance held by the top PCs
    of row j."""
    tasks, periods = (np.asarray(part) for part in
                      zip(*(label.split(" ", 1) for label in labels)))
    same_task = tasks[:, None] == tasks[None, :]
    same_period = periods[:, None] == periods[None, :]
    matrix = np.asarray(matrix, dtype=float)
    return [float(matrix[(same_task == share_task) & (same_period == share_period)].mean())
            for _, share_task, share_period in _TWOTASK_PAIR_TYPES]


def _twotask_cohort_cells():
    """The cross-period variance matrices of the runs of TWOTASK_ANAME's
    setting, stacked for the figures across runs.

    Returns (caches, labels, matrices): the run caches of
    _twotask_cohort_d_combine, the "{task} {period}" row labels the runs
    share, and {representation: (run, row, column) array} in the order of
    _TWOTASK_PCA_REP_ORDER; cell (row, column) is the share of the row
    period's variance held by the top PCs of the column period. Returns
    None, after printing why, when fewer than two runs hold a cache with
    every representation or the caches do not list the same periods in the
    same order.
    """
    caches, missing = _twotask_cohort_d_combine()
    if missing:
        print(f"  Note: no d_combine cache for {', '.join(missing)}; "
              "two_task_analysis.py --aname <run> --no-fixed-points writes it.")
    names = [name for name in _TWOTASK_PCA_REP_ORDER
             if all(name in cache for cache in caches.values())]
    if len(caches) < 2 or not names:
        print(f"  Skipped: {len(caches)} run(s) with the setting of {TWOTASK_ANAME} "
              "hold a d_combine cache with every representation; a comparison "
              "across runs needs two.")
        return None
    labels = list(next(iter(caches.values()))[names[0]]["labels"])
    if any(list(cache[name]["labels"]) != labels
           for cache in caches.values() for name in names):
        print("  Skipped: the d_combine caches of the runs do not list the same "
              "periods in the same order, so their cells cannot be averaged.")
        return None
    matrices = {name: np.array([cache[name]["fve_k_all"] for cache in caches.values()],
                               dtype=float)
                for name in names}
    return caches, labels, matrices


def plot_two_task_d_combine_seeds():
    """
    Figure: twotask_d_combine across the trained two-task networks, in the
    layout of twotask_d_combine: one heatmap per representation, each cell
    colored by the mean of that cell of the cross-period variance matrix over
    the runs and labeled with the mean and, under it, the standard deviation
    over the runs (sample SD). The cells are larger than those of
    twotask_d_combine to hold the two lines.

    Reads the d_combine pickle of every run trained with TWOTASK_ANAME's
    setting (_twotask_cohort_d_combine), each on its own test trials, so the
    figure is the same whichever seed TWOTASK_ANAME names. Prints, per
    representation, the range over the runs of each pair type's mean
    (_TWOTASK_PAIR_TYPES) and the cells whose SD is above 0.1.
    """
    _ensure_out_dir()
    cohort = _twotask_cohort_cells()
    if cohort is None:
        return
    caches, labels, matrices = cohort
    anames, names = list(caches), list(matrices)
    # "{task} {period}" labels, period part in the display vocabulary.
    plabels = [_period_display(v) for v in labels]
    # One color range for every panel, so a single colorbar applies to all.
    vmin = min(caches[aname][name].get("vmin", 0.0) for aname in anames for name in names)
    vmax = max(caches[aname][name].get("vmax", 1.0) for aname in anames for name in names)

    # Layout in inches: square panels of fixed cell size in a row, the row
    # labels left of the first panel and the colorbar right of the last.
    side = len(labels) * _TWOTASK_COHORT_CELL_IN
    left, gap, top, bottom = 1.0, 0.2, 0.35, 0.95
    bar_gap, bar_width, bar_right = 0.25, 0.12, 0.75
    width = (left + len(names) * side + (len(names) - 1) * gap
             + bar_gap + bar_width + bar_right)
    height = bottom + side + top
    fig = plt.figure(figsize=(width, height))
    mesh = None
    for col, name in enumerate(names):
        ax = fig.add_axes([(left + col * (side + gap)) / width, bottom / height,
                           side / width, side / height])
        stack = matrices[name]                       # (run, row, column)
        mean, sd = stack.mean(axis=0), stack.std(axis=0, ddof=1)
        sns.heatmap(mean, ax=ax, xticklabels=plabels,
                    yticklabels=plabels if col == 0 else False,
                    annot=False, vmin=vmin, vmax=vmax, square=True,
                    cmap="mako", cbar=False)
        mesh = ax.collections[0]
        # Mean in the upper half of the cell, SD in the lower half (the row
        # axis of a heatmap points down).
        for (row, column), value in np.ndenumerate(mean):
            text = dict(ha="center", va="center",
                        color=_cell_text_color(mesh.cmap(mesh.norm(value))))
            ax.text(column + 0.5, row + 0.36, f"{value:.2f}",
                    fontsize=_TWOTASK_COHORT_MEAN_FONTSIZE, **text)
            ax.text(column + 0.5, row + 0.70, f"±{sd[row, column]:.2f}",
                    fontsize=_TWOTASK_COHORT_SD_FONTSIZE, **text)
        ax.set_title(_TWOTASK_PCA_REP_TITLES.get(name, name), fontsize=10)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7)
        if col == 0:
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)
        # Period colors behind the tick labels, as in twotask_d_combine; applied
        # after set_x/yticklabels, which replaces the label artists.
        _color_period_ticklabels(ax, plabels, axis="x")
        if col == 0:
            _color_period_ticklabels(ax, plabels, axis="y")

        # (run, pair type)
        values = np.array([_d_combine_pair_type_means(matrix, labels) for matrix in stack])
        n_task_above = int(np.sum(values[:, 0] > values[:, 1]))
        print(f"  {_TWOTASK_PCA_REP_TITLES.get(name, name)}: " + "; ".join(
            f"{label.replace(chr(10), ' ').lower()} {column.min():.2f} to {column.max():.2f}"
            for (label, _, _), column in zip(_TWOTASK_PAIR_TYPES, values.T))
            + f"; same task above same period in {n_task_above} of {len(anames)} runs")
        varying = [f"{plabels[row]} in the {plabels[column]} PCs ({sd[row, column]:.2f})"
                   for row, column in np.argwhere(sd > 0.1)]
        print(f"    SD of a cell over the runs: median {np.median(sd):.3f}, "
              f"largest {sd.max():.2f}; {len(varying)} cells above 0.1"
              + (": " + ", ".join(varying) if varying else ""))

    # One shared colorbar, ticks at the ends and the middle as in
    # twotask_d_combine; its label says what the two numbers of a cell are.
    cax = fig.add_axes([(width - bar_right - bar_width) / width,
                        (bottom + 0.1 * side) / height,
                        bar_width / width, 0.8 * side / height])
    cb = fig.colorbar(mesh, cax=cax, ticks=[0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=7)
    cb.set_label(f"Mean ± SD over {len(anames)} runs", fontsize=8)
    seeds = ", ".join(re.search(r"seed(\d+)", aname).group(1) for aname in anames)
    _save_fig(fig, OUT_DIR / "twotask_d_combine_seeds.png",
              extra=f" ({len(anames)} runs: seeds {seeds})")


# Histogram of the cells' signal-to-noise ratios (twotask_d_combine_seeds_snr)
# on a log axis: five bins per decade from 0.25 to 100, and one bar right of
# the axis, after a gap, for the ratios of 100 and above.
_TWOTASK_SNR_BIN_EDGES = 10.0 ** np.linspace(-0.6, 2.0, 14)
_TWOTASK_SNR_OVERFLOW_EDGES = (10.0 ** 2.4, 10.0 ** 2.6)
# Cells whose mean over the runs is below this share of variance are left out
# of the histogram. The share cannot go below 0, so the SD of a cell near 0 is
# of the size of its mean and the ratio is near 1 whether or not the runs
# agree; it says nothing there.
_TWOTASK_SNR_MIN_MEAN = 0.05


def plot_two_task_d_combine_seeds_snr():
    """
    Figure: how well the runs agree on each cell of twotask_d_combine_seeds.
    One histogram per representation of the cells' signal-to-noise ratio:
    the mean of a cell over the runs divided by its standard deviation over
    the runs (sample SD), the two numbers twotask_d_combine_seeds writes in
    the cell. Only the cells with a mean of at least _TWOTASK_SNR_MIN_MEAN
    are counted (their number is written in the panel): the ratio of a cell
    near 0 is near 1 whether or not the runs agree. The ratio axis is
    logarithmic and ends at 100; the cells of 100 and above are counted in
    the bar right of it (">=100"), and a ratio below the first bin edge is
    counted in the first bin. The median over the counted cells is the line
    in the statistics overlay's black.

    Reads the caches of twotask_d_combine_seeds (_twotask_cohort_cells).
    Prints, per representation, the cells left out and their ratios, the
    median and the range of the ratio of the counted cells, the number of
    them below 1 (SD above the mean) and the cells of 100 and above.
    """
    _ensure_out_dir()
    cohort = _twotask_cohort_cells()
    if cohort is None:
        return
    caches, labels, matrices = cohort
    anames, names = list(caches), list(matrices)
    plabels = [_period_display(v) for v in labels]
    edges = _TWOTASK_SNR_BIN_EDGES
    over_left, over_right = _TWOTASK_SNR_OVERFLOW_EDGES
    minor_ticks = [digit * 10.0 ** decade for decade in (-1, 0, 1) for digit in range(2, 10)
                   if digit * 10.0 ** decade >= edges[0]]

    fig, axs = plt.subplots(1, len(names), sharey=True, squeeze=False,
                            figsize=(2.8 * len(names), _ACCURACY_PANEL_HEIGHT_IN))
    for ax, name in zip(axs[0], names):
        stack = matrices[name]                       # (run, row, column)
        mean, sd = stack.mean(axis=0), stack.std(axis=0, ddof=1)
        # A cell on which every run agrees exactly (SD 0) is above every ratio.
        ratio = np.divide(mean, sd, out=np.full_like(mean, np.inf), where=sd > 0)
        counted = mean >= _TWOTASK_SNR_MIN_MEAN
        on_axis = counted & (ratio < edges[-1])
        above_axis = counted & ~on_axis
        n_above = int(np.sum(above_axis))
        ax.hist(np.clip(ratio[on_axis], edges[0], None), bins=edges,
                color=_SCATTER_POINT_COLOR, linewidth=0)
        if n_above:
            ax.bar(over_left, n_above, width=over_right - over_left, align="edge",
                   color=_SCATTER_POINT_COLOR, linewidth=0)
        ax.text(0.03, 0.97, f"{int(counted.sum())} of {counted.size} cells\n"
                            f"with mean ≥ {_TWOTASK_SNR_MIN_MEAN:g}",
                transform=ax.transAxes, ha="left", va="top", fontsize=7)
        median = float(np.median(ratio[counted])) if counted.any() else np.inf
        if median < edges[-1]:
            ax.axvline(median, color=_TREND_LINE_COLOR, linewidth=1.5,
                       label=f"Median {median:.1f}")
            _legend(ax, fontsize=7, frameon=False, loc="upper right", handlelength=1.2)

        ax.set_xscale("log")
        ax.set_xlim(edges[0], 10.0 ** 2.7)
        ax.set_xticks([1, 10, 100, np.sqrt(over_left * over_right)])
        ax.set_xticklabels(["1", "10", "100", "≥100"])
        ax.xaxis.set_minor_locator(mticker.FixedLocator(minor_ticks))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        # The axis line stops at 100, so the bar of the larger ratios reads as
        # set apart from the scale.
        ax.spines["bottom"].set_bounds(edges[0], edges[-1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4, integer=True))
        ax.tick_params(labelsize=_STAT_SCATTER_TICK_FONTSIZE)
        ax.set_title(_TWOTASK_PCA_REP_TITLES.get(name, name), fontsize=10)

        above = [f"{plabels[row]} in the {plabels[column]} PCs"
                 for row, column in np.argwhere(above_axis)]
        below_100, left_out = ratio[on_axis], ratio[~counted]
        print(f"  {_TWOTASK_PCA_REP_TITLES.get(name, name)}: "
              f"{left_out.size} of {ratio.size} cells left out "
              f"(mean below {_TWOTASK_SNR_MIN_MEAN:g}"
              + (f", ratio {left_out.min():.2f} to {left_out.max():.2f}" if left_out.size else "")
              + f"); of the {int(counted.sum())} counted: median {median:.1f}; "
              f"{int(np.sum(ratio[counted] < 1))} below 1; "
              + (f"those below 100 from {below_100.min():.2f} to {below_100.max():.1f}; "
                 if below_100.size else "")
              + f"{n_above} of 100 and above"
              + (": " + ", ".join(above) if above else ""))

    # Room above the tallest bar for the cell count and the median legend.
    axs[0][0].set_ylim(top=1.3 * axs[0][0].get_ylim()[1])
    axs[0][0].set_ylabel("Cells", fontsize=9)
    fig.supxlabel(f"Signal-to-noise ratio of a cell (mean / SD over {len(anames)} runs)",
                  fontsize=9)
    fig.tight_layout()
    seeds = ", ".join(re.search(r"seed(\d+)", aname).group(1) for aname in anames)
    _save_fig(fig, OUT_DIR / "twotask_d_combine_seeds_snr.png",
              extra=f" ({len(anames)} runs: seeds {seeds})")


# Task names saved in the two-task pickles -> display names.
_TWOTASK_PICKLE_TASK_NAMES = {"Go": _TASK_DISPLAY["delaygo"],
                              "Anti": _TASK_DISPLAY["delayanti"]}


def plot_two_task_pc_cumvar():
    """
    Figure: cumulative variance explained vs number of PCs, per task and period,
    for the two-task network — the two-task analog of onetask_pc_cumvar. Rows are
    the available representations (hidden / raw modulation / effective
    modulation), and columns are tasks (MemoryPro / MemoryAnti). Each panel plots one curve
    per trial period, showing how many PCs each period's trajectory needs.

    Reads the self-contained pc_cumvar pickle written by two_task_analysis.py
    (twotasks/{TWOTASK_ANAME}/pc_cumvar_{TWOTASK_ANAME}.pkl). Skips gracefully if
    the pickle predates that field.
    """
    _ensure_out_dir()
    d = _load_twotask_glob_or_skip("pc_cumvar_*.pkl")
    if d is None:
        return

    names = _twotask_pca_representations(d)
    if not names:
        print("  Skipped: no series in pc_cumvar pickle.")
        return

    # Period-bar palette, matching onetask_pc_cumvar. The two-task pickle stores
    # the periods under abbreviated names (context/stim/delay/resp) rather than
    # the one-task labels, but both list the same four trial epochs in the same
    # Context→Stimulus→Memory→Response order, so color BY POSITION into
    # _ONETASK_PERIOD_COLORS (falling back to the categorical cycle for any
    # extra periods) instead of keying on the mismatched names.
    def _period_col(pi):
        return (_ONETASK_PERIOD_COLORS[pi] if pi < len(_ONETASK_PERIOD_COLORS)
                else c_vals[pi % len(c_vals)])

    n_task = len(d[names[0]]["task_names"])
    # 1.4 in wide x 1.33 in tall per panel.
    fig, axs = plt.subplots(len(names), n_task,
                            figsize=(1.4 * n_task, 1.33 * len(names)),
                            squeeze=False)
    for r, name in enumerate(names):
        e = d[name]
        cumvar = np.asarray(e["cumvar"], dtype=float)     # (n_task, n_period, max_pc)
        pnames = e["period_names"]
        tnames = e["task_names"]
        n_pc = cumvar.shape[2]
        xs = np.arange(1, n_pc + 1)
        for ti in range(n_task):
            ax = axs[r][ti]
            for pi, pname in enumerate(pnames):
                ax.plot(xs, cumvar[ti, pi], "-o", color=_period_col(pi),
                        markersize=3, label=pname)
            # Pad limits so the first ticks sit off the origin corner.
            x_pad = 0.04 * (n_pc - 1)
            ax.set_xlim(1 - x_pad, n_pc + x_pad)
            ax.set_ylim(-0.04, 1.04)
            ax.set_xticks([1, n_pc])
            ax.set_yticks([0, 1])
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0:
                ax.set_title(_TWOTASK_PICKLE_TASK_NAMES.get(tnames[ti], tnames[ti]),
                             fontsize=10)
            if r == len(names) - 1:
                ax.set_xlabel("No. of PCs", fontsize=9)
            if ti == 0:
                ax.set_ylabel(
                    f"{_TWOTASK_PCA_REP_TITLES.get(name, name)}\nVar expl.",
                    fontsize=9)
            # No legend here — the period colors match onetask_pc_cumvar's shared
            # palette (colored BY POSITION into _ONETASK_PERIOD_COLORS), so the
            # standalone onetask_pc_cumvar_legend applies to this figure too.

    fig.tight_layout()
    out_path = OUT_DIR / f"twotask_pc_cumvar_{_twotask_seed_tag()}.png"
    _save_fig(fig, out_path)


def _plot_m_pca_panels(data, out_name, legend_frameon=False, show_legend=True):
    """Redraw the m_pca trajectory figure (PCA 1-2 only) from the data dict
    stashed by two_task_analysis.py ("normal" variant). Mirrors the original
    alpha / marker / color conventions."""
    _ensure_out_dir()
    projected = np.asarray(data["projected_data"])          # (batch, T, 3)
    ltc = np.asarray(data["label_task_comb"])
    ts = data["time_stamps"]
    phases = data["phases"]
    transitions = data["transitions"]
    period_markers = data["period_markers"]
    markers_vals = data["markers_vals"]
    linestyles = data["linestyles"]

    batch_num = projected.shape[0]
    stim0, trial_end = ts["stimulus_start"], ts["trial_end"]
    a, bb = 0, 1  # PCA 1-2 only
    n_stim = int(np.max(ltc[:, 0])) + 1 if len(ltc) else ONETASK_N_STIM

    fig, ax = plt.subplots(1, 1, figsize=(5.5, 5))
    legend_handles = [
        plt.Line2D([0], [0], marker=markers_vals[idx], linestyle="None", markersize=10,
                   markerfacecolor="k", markeredgecolor="k",
                   label=_period_display(label))
        for label, idx in period_markers.items()
    ]

    for i in range(batch_num):
        task = ltc[i, 1]
        if task not in (0, 1):
            continue
        color = stim_color(ltc[i, 0], n_stim)
        ls = linestyles[task]
        data_i = projected[i]
        seg = slice(stim0, trial_end)
        ax.plot(data_i[seg, a], data_i[seg, bb], c=color, linestyle=ls, alpha=0.5)
        for _, t0_key, t1_key, mk_idx in phases:
            sl = slice(ts[t0_key], ts[t1_key])
            ax.scatter(data_i[sl, a], data_i[sl, bb], color=color,
                       marker=markers_vals[mk_idx], alpha=0.8)
        for t_key, mk_idx in transitions:
            t = ts[t_key] - 1
            ax.scatter([data_i[t, a]], [data_i[t, bb]], color=color,
                       marker=markers_vals[mk_idx], alpha=1.0, s=60,
                       linewidths=0.6, zorder=10)
    ax.set_xlabel("PCA 1", fontsize=20)
    ax.set_ylabel("PCA 2", fontsize=20)
    ax.tick_params(axis="both", labelsize=15)
    if show_legend:
        _legend(ax, handles=legend_handles, loc="upper right",
                  frameon=legend_frameon, fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    out_path = OUT_DIR / out_name
    _save_fig(fig, out_path)


def plot_two_task_m_pca():
    """
    Figure: PCA trajectories of hidden activity, modulation (raw M), and
    effective modulation (w_modulation = W⊙M) for the two-task network ("normal"
    variant). Reads the self-contained m_pca pickle written by
    two_task_analysis.py and emits one figure per panel type
    (hidden / modulation / w_modulation).
    """
    m_pca = _load_twotask_glob_or_skip("m_pca_normal_*.pkl")
    if m_pca is None:
        return

    for name in ("hidden", "modulation", "w_modulation"):
        if name not in m_pca:
            continue
        _plot_m_pca_panels(m_pca[name],
                           out_name=f"twotask_m_pca_{name}_{_twotask_seed_tag()}.png",
                           legend_frameon=(name == "hidden"),
                           show_legend=(name == "hidden"))


def plot_two_task_cancel():
    """
    Figure: fixon/task cancellation projection traces for the two-task network
    (projection on the first response output, sin θ),
    for selected stimuli (default 2 & 6) × both task columns — 2x2 panels. Each
    panel shows Combine (= Fix On + Task + Bias), Fix On, Task+Bias, and Fixoff
    (if fixate_off). Reads the self-contained cancel pickle written by
    two_task_analysis.py.
    """
    _ensure_out_dir()
    saved = _load_twotask_glob_or_skip("cancel_seed*.pkl")
    if saved is None:
        return
    stimuli = saved["stimuli"]
    markers = saved["markers"]

    # Which stimuli get a row, in this order. Current pickles store every
    # stimulus, so this is the only place the selection lives.
    _PREF_STIM = [6, 2]
    stim_keys = [s for s in _PREF_STIM if s in stimuli]
    missing = [s for s in _PREF_STIM if s not in stimuli]
    if missing:
        # Older pickles saved only a subset of the stimuli. Top the selection up
        # from whatever they do have so the panel grid stays full, and name the
        # substitutes so the figure is never silently off-spec.
        fill = [s for s in sorted(stimuli) if s not in stim_keys][:len(missing)]
        print(f"  Note: stimuli {missing} not in the cancel pickle; showing "
              f"{fill} instead (re-run two_task_analysis.py to save all 8).")
        stim_keys += fill

    # Simulation step in ms (see SCHEME.md); the cancel pickle predates a saved
    # dt, so read it from the run's param json to relabel the x-axis in ms.
    dt = _read_twotask_dt()

    # Trial periods: Context | Stimulus | Memory | Response, bounded by the
    # saved marker times. Drawn as a top color bar (colors only, no shading),
    # in the one-task figures' period palette (_ONETASK_PERIOD_COLORS).
    fix_end = markers["fixation_end"]
    stim_end = markers["stimulus_end"]
    delay_end = markers["delay_end"]
    fix_c, stim_c, mem_c, resp_c = _ONETASK_PERIOD_COLORS
    period_spans = [
        (0, fix_end, fix_c, "Context"),
        (fix_end, stim_end, stim_c, "Stimulus"),
        (stim_end, delay_end, mem_c, "Memory"),
        (delay_end, None, resp_c, "Response"),
    ]

    n_rows = len(stim_keys)
    # Original grid layout: one ROW per stimulus, two COLUMNS for the task cues
    # (col 0 = task1/pro, col 1 = task2/anti). Illustration-style additions per
    # panel: dashed period lines, ms x-axis, y-ticks [-1,0,1]; period strip on the
    # top row only, x labels on the bottom row only.
    cols = [
        ("fixon_proj1", "x_task1_proj", "fixoff_proj1", "MemoryPro"),
        ("fixon_proj2", "x_task2_proj", "fixoff_proj2", "MemoryAnti"),
    ]

    fig, axs = plt.subplots(n_rows, 2, figsize=(2.72 * 2, 1.8 * n_rows),
                            squeeze=False)
    T = None
    for r, si in enumerate(stim_keys):
        e = stimuli[si]
        bias = e["bias_proj"]
        for c, (fixon_k, task_k, fixoff_k, col_name) in enumerate(cols):
            ax = axs[r][c]
            fixon = np.asarray(e[fixon_k])
            task = np.asarray(e[task_k])
            T = len(fixon)
            ax.axhline(0, color="0.6", lw=0.8, zorder=1)
            # Colors matched to onetask_show, the one-task cancellation figure,
            # and hence to onetask_example_trial's input channels: Fixon →
            # _IO_FIXATION (dark gray), Task → _IO_TASK (orange), Combine →
            # _IO_COMBINE (deep blue, a hue used by neither input channel).
            # Fixoff takes the light-gray partner of the fixation color.
            ax.plot(fixon, color=_IO_FIXATION, label="Fixon", zorder=2)
            ax.plot(task + bias, color=_IO_TASK, label="Task", zorder=2)
            if e.get("fixate_off"):
                ax.plot(np.asarray(e[fixoff_k]), color=_IO_FIXATION2,
                        label="Fixoff", zorder=2)
            ax.plot(fixon + task + bias, color=_IO_COMBINE, linewidth=2.5,
                    label="Combine", zorder=3)
            # Dashed vertical lines at each period boundary, matching the
            # example-trial illustration.
            for span in period_spans:
                start = span[0]
                if start and start > 0:
                    ax.axvline(start, color="0.5", lw=0.8, linestyle="--",
                               zorder=1.5)
            ax.set_xlim(0, T - 1)
            ax.set_ylim([-1.5, 1.5])
            ax.set_yticks([-1, 0, 1])       # only -1, 0, 1 ticklabels
            # Extra title pad on the top row so it clears the period bar above it.
            ax.set_title(f"Stimulus {si}; {col_name}", fontsize=9,
                         pad=14 if r == 0 else None)
            ax.spines[["top", "right"]].set_visible(False)
            # X ticks at the same frequency as the input/output illustration: take
            # the auto-chosen spacing and double it (fewer, less crowded ticks),
            # then relabel each tick's step index in ms (index * dt); see SCHEME.md.
            auto_ticks = mticker.AutoLocator().tick_values(0, T - 1)
            if len(auto_ticks) >= 2:
                ax.xaxis.set_major_locator(
                    mticker.MultipleLocator((auto_ticks[1] - auto_ticks[0]) * 2))
            ax.xaxis.set_major_formatter(
                mticker.FuncFormatter(lambda x, _pos: f"{x * dt:.0f}"))
            if r == n_rows - 1:
                ax.set_xlabel("Time (ms)", fontsize=9)
            else:
                ax.tick_params(axis="x", labelbottom=False)
            if r == 0 and c == 0:
                _legend(ax, frameon=True, fontsize=6, loc="best")

    # Period color bar above each top-row panel (colors only, no shading).
    if T is not None:
        for c in range(2):
            _add_period_strip(axs[0][c], period_spans, xmax=T - 1)

    # Shared y-label centered across the panels.
    fig.supylabel("Output sin θ", fontsize=9)

    fig.tight_layout()
    out_path = OUT_DIR / f"twotask_cancel_{_twotask_seed_tag()}.png"
    _save_fig(fig, out_path, extra=f"  (stimuli {stim_keys})")


def plot_two_task_modulation_magnitude():
    """
    Figure: modulation-computation magnitude across trial time for the two-task
    network, one curve per input MEANING. For each input channel c, the plastic
    matrix M's modulation of that channel is the hidden-unit vector M · W_input[:, c];
    its L2 magnitude over hidden units (mean ± std across trials) shows how strongly
    each input drives the plastic weights over the trial. The stimulus channels are
    combined into a SINGLE "Stimulus" trajectory (per-trial mean), so the figure
    shows four curves — Fixation, Stimulus, Task cue 1, Task cue 2 — colored to
    match the example-trial input figure. Reloaded from
    modulation_magnitude_{aname}.pkl written by two_task_analysis.py.
    """
    _ensure_out_dir()
    pkl_path = TWOTASKS_DIR / TWOTASK_ANAME / f"modulation_magnitude_{TWOTASK_ANAME}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run two_task_analysis.py first.")
    if d is None:
        return

    labels = list(d["labels"])
    mean = np.asarray(d["mean"])                    # (n_curve, T)
    std = np.asarray(d["std"])                      # (n_curve, T)
    dt = int(d.get("dt", 40))                       # sim step in ms (see SCHEME.md)

    # Colors matched to the example-trial input figure: Fixation gray, combined
    # Stimulus in the shared stimulus green, the two task cues in orange /
    # light-orange (active vs second cue).
    label_color = {
        "Fixation": _IO_FIXATION,
        "Stimulus": _IO_MOD2[0],
        "Task cue 1": _IO_TASK,
        "Task cue 2": _IO_TASK2,
    }
    series = [(lab, mean[k], std[k], label_color.get(lab, c_vals[k % len(c_vals)]))
              for k, lab in enumerate(labels)]

    # Period boundaries (fixation / stimulus / delay ends), in step-index units.
    fe = d.get("fixation_end")
    se = d.get("stimulus_end")
    de = d.get("delay_end")
    fix_c, stim_c, mem_c, resp_c = _ONETASK_PERIOD_COLORS
    period_spans = []
    if fe is not None and se is not None and de is not None:
        period_spans = [(0, fe, fix_c), (fe, se, stim_c),
                        (se, de, mem_c), (de, None, resp_c)]

    _draw_modulation_magnitude(
        series, period_spans, dt,
        OUT_DIR / f"twotask_modulation_magnitude_{_twotask_seed_tag()}.png")


def plot_two_task_outputsubspace_cancel():
    """
    Figure: output-subspace cancellation scatter for the two-task network.
    Two panels, one above the other on a shared x axis, each scattering
    per-stimulus values across three x-categories (Projection to Sine Output /
    Orthogonal Complement / Random Vector):
      top    — "Pro + Anti Projection", the same stimulus in the two tasks:
               the size of the projection of the summed memory states, small
               where the two states cancel.
      bottom — "Magnitude of Projection": that of the MemoryPro state alone.
    Log y-axis. Reads the self-contained pickle written by two_task_analysis.py
    (output_subspace_projections). A pickle from before 2026-12-21 holds the
    summed sizes instead of the size of the sum in the last two categories and
    is skipped.
    """
    d = _load_twotask_glob_or_skip("outputsubspace_cancel_*.pkl")
    if d is None:
        return
    if not d.get("combined_is_size_of_sum", False):
        print(f"  Skipped: the outputsubspace_cancel pickle of {TWOTASK_ANAME} holds the sum "
              "of the two tasks' sizes, not the size of their sum. Rerun two_task_analysis.py.")
        return
    _ensure_out_dir()

    projs_all = np.asarray(d["projs_all"], dtype=float)   # (n_cat, n_stim, 3)
    cat_labels = d["category_labels"]
    n_cat, n_stim, _ = projs_all.shape

    fig, axs = _twotask_panels(_TWOTASK_HALF_PANEL_IN, n_rows=2)
    # Spread the per-stimulus points around each integer x so they don't fully
    # overlap, and draw them semi-transparent so density is visible.
    jitter = np.linspace(-0.13, 0.13, n_stim) if n_stim > 1 else np.zeros(1)
    for i in range(n_cat):
        for k in range(n_stim):
            axs[0].scatter(i + jitter[k], projs_all[i, k, 0], color=c_vals[i],
                           alpha=0.45, s=16, edgecolors="none", zorder=2)
            axs[1].scatter(i + jitter[k], projs_all[i, k, 1], color=c_vals[i],
                           alpha=0.45, s=16, edgecolors="none", zorder=2)
    # Overlay geometric mean +/- 1 std computed in log space (matching the log
    # y-axis), so the error bars summarize the scatter of the 8 stimuli.
    for ax, val_idx in ((axs[0], 0), (axs[1], 1)):
        for i in range(n_cat):
            vals = projs_all[i, :, val_idx]
            vals = vals[vals > 0]
            if vals.size == 0:
                continue
            log_v = np.log10(vals)
            m, s = log_v.mean(), log_v.std()
            center = 10.0 ** m
            lo = center - 10.0 ** (m - s)
            hi = 10.0 ** (m + s) - center
            ax.errorbar(i, center, yerr=[[lo], [hi]], fmt="_",
                        color=c_vals[i], ecolor=c_vals[i], elinewidth=1.2,
                        capsize=3, markersize=11, markeredgewidth=1.6, zorder=5)
    for ax in axs:
        ax.set_yscale("log")
    # Long category names wrap onto several lines to fit under the small panel
    # without overlapping their neighbors.
    axs[-1].set_xticks(list(range(n_cat)), _wrap(cat_labels, width=12))
    for ax, key in zip(axs, ("combined_ylabel", "magnitude_ylabel")):
        ax.set_ylabel(_wrap(d[key], width=18), fontsize=7)
    fig.align_ylabels(axs)

    out_path = OUT_DIR / f"twotask_outputsubspace_cancel_{_twotask_seed_tag()}.png"
    _save_fig(fig, out_path)


def _sin_cos_channel_names(names):
    """Input-channel names with each stimulus pair named in the order its
    channels have, (sin, cos). Pickles written before 2026-12-21 name the pair
    (Cos, Sin); newer ones pass through unchanged."""
    renamed, seen = [], set()
    for name in names:
        stem, _, part = str(name).rpartition(" ")
        if part in ("Sin", "Cos"):
            name = f"{stem} {'Cos' if stem in seen else 'Sin'}"
            seen.add(stem)
        renamed.append(name)
    return renamed


def plot_two_task_w_gram_matrix():
    """
    Figure: input-embedding Gram matrix (W_initial_linear^T @ W_initial_linear)
    for the two-task network, FINAL training stage only. The 7x7 matrix shows,
    per pair of input channels (Fixon, Stim1 Sin/Cos, Stim2 Sin/Cos, Task1,
    Task2), the inner product of their learned embedding vectors: diagonal =
    per-channel gain (norm^2), off-diagonal = overlap between channel embeddings
    in hidden space. Reads the self-contained pickle written by
    two_task_analysis.py. Matches the analysis heatmap style (coolwarm, center 0).
    """
    _ensure_out_dir()
    d = _load_twotask_glob_or_skip("w_gram_matrix_*.pkl")
    if d is None:
        return

    keys = _sin_cos_channel_names(d["keys"])
    gram = np.asarray(d["gram_final"], dtype=float)   # (7, 7) final stage

    fig, ax = plt.subplots(1, 1, figsize=(4.2, 3.9))
    sns.heatmap(gram, ax=ax, center=0, cmap="coolwarm", square=True,
                xticklabels=keys, yticklabels=keys, annot=True, fmt=".2f",
                annot_kws={"fontsize": 7}, cbar_kws={"shrink": 0.8})
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)

    fig.tight_layout()
    out_path = OUT_DIR / f"twotask_w_gram_matrix_{_twotask_seed_tag()}.png"
    _save_fig(fig, out_path)


def plot_two_task_w_hurt():
    """
    Figure: twotask_w_hurt.png, the magnitude-pruning accuracy curve averaged
    over the two-task networks: test accuracy vs. the fraction of plastic-layer
    weights (W) zeroed out by smallest magnitude. Thick line with markers: mean
    over every run trained with TWOTASK_ANAME's setting
    (_twotask_setting_run_dirs), each on its own test trials; thin pale lines:
    the runs. The runs are drawn instead of a mean ± SD band, which would pass
    100% where most of them are still intact. A slow accuracy drop until high
    sparsity indicates the task computation is carried by a small subset of
    large-magnitude weights (W is prunable).

    Reads the w_hurt pickle two_task_analysis.py wrote for each run; runs
    without one are named and left out. The save message gives the number of
    runs and the mean and sample SD at each sparsity.
    """
    curves, missing = {}, []
    for run_dir in _twotask_setting_run_dirs(TWOTASK_ANAME):
        paths = sorted(run_dir.glob("w_hurt_*.pkl"))
        if not paths:
            missing.append(run_dir.name)
            continue
        with open(paths[0], "rb") as f:
            curves[run_dir.name] = pickle.load(f)
    if missing:
        print(f"  No w_hurt pickle in {', '.join(missing)}")
    if not curves:
        print(f"  Skipped: no run of the setting of {TWOTASK_ANAME} has a w_hurt pickle. "
              "Run two_task_analysis.py first.")
        return
    levels = [np.asarray(d["sparsity_pct"], dtype=float) for d in curves.values()]
    sparsity = levels[0]
    if any(not np.array_equal(level, sparsity) for level in levels):
        print("  Skipped: the runs were not pruned at the same sparsity levels.")
        return

    _ensure_out_dir()
    acc = np.array([d["accuracy"] for d in curves.values()], dtype=float) * 100.0  # (run, level)
    mean = acc.mean(axis=0)
    x = np.arange(len(sparsity))

    fig, (ax,) = _twotask_panels(_TWOTASK_HALF_PANEL_IN)
    ax.plot(x, acc.T, "-", color=c_vals[0], linewidth=0.7, alpha=0.3, zorder=2)
    ax.plot(x, mean, "-o", color=c_vals[0], markersize=4, zorder=3)
    ax.set_xticks(x, [f"{s:g}" for s in sparsity])
    ax.set_xlabel("Sparsity of W (%)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_yticks([0, 50, 100])

    sd = acc.std(axis=0, ddof=1) if len(acc) > 1 else np.zeros_like(mean)
    values = ", ".join(f"{s:g}%: {m:.1f} ± {d:.1f}" for s, m, d in zip(sparsity, mean, sd))
    _save_fig(fig, OUT_DIR / "twotask_w_hurt.png",
              extra=f"  (n={len(acc)} networks; accuracy mean ± SD at sparsity {values})")


def plot_two_task_attractor_first():
    """
    Figures: the first subplot ("Hidden" panel) of each of the two attractor
    figures, saved separately (style matches twotask_m_pca_hidden):
      twotask_attractor_first_overlearning_{seed} — cosine sim vs iteration
      twotask_attractor_first_posttraining_{seed}  — cosine sim vs trial epoch
    Reloaded from the attractor_first pickle written by two_task_analysis.py.
    """
    _ensure_out_dir()
    aname = TWOTASK_ATTRACTOR_ANAME
    pkl_path = TWOTASKS_DIR / aname / f"attractor_first_{aname}.pkl"
    d = _load_pkl_or_skip(pkl_path, "Run two_task_analysis.py first.")
    if d is None:
        return
    ol = d.get("over_learning_hidden")
    st = d.get("stage_posttraining_hidden")
    if ol is None or st is None:
        print("  Skipped: attractor_first pickle missing expected entries.")
        return

    m = re.search(r"seed\d+", aname)
    seed_tag = m.group(0) if m else aname

    # ── Figure 1: over-learning (cosine similarity vs iteration) ──────────────
    fig, ax = plt.subplots(1, 1, figsize=(5.5, 5 * 0.75))  # height reduced by 1/4
    x = np.asarray(ol["counter_lst"])
    for i, name in enumerate(ol["break_names"]):
        mean = np.asarray(ol["mean"][i])
        std = np.asarray(ol["std"][i])
        ax.plot(x, mean, "-o", color=c_vals[i], label=name)
        ax.fill_between(x, mean - std, mean + std, alpha=0.3, color=c_vals[i])
    ax.set_xscale("log")
    ax.set_xlabel(ol.get("xlabel", "Iteration"), fontsize=20)
    ax.set_ylabel(ol.get("ylabel", "Cosine Similarity"), fontsize=20)
    ax.set_ylim([0, 1.05])
    ax.tick_params(axis="both", labelsize=15)
    _legend(ax, frameon=True, fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path = OUT_DIR / f"twotask_attractor_first_overlearning_{seed_tag}.png"
    _save_fig(fig, out_path)

    # ── Figure 2: post-training stage (cosine similarity vs trial epoch) ──────
    fig, ax = plt.subplots(1, 1, figsize=(5.5, 5 * 0.75))  # height reduced by 1/4
    keys = st["keys"]
    xs = np.arange(len(keys))
    for i, name in enumerate(st["break_names"]):
        mean = np.asarray(st["mean"][i])
        std = np.asarray(st["std"][i])
        ax.plot(xs, mean, "-o", color=c_vals[i], label=name)
        ax.fill_between(xs, mean - std, mean + std, alpha=0.3, color=c_vals[i])
    ax.set_xticks(xs)
    ax.set_xticklabels(keys, rotation=30, ha="right", fontsize=15)
    ax.tick_params(axis="y", labelsize=15)
    ax.set_ylabel(st.get("ylabel", "Cosine Similarity"), fontsize=20)
    ax.set_ylim([-1.1, 1.1])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])  # every 0.5
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path = OUT_DIR / f"twotask_attractor_first_posttraining_{seed_tag}.png"
    _save_fig(fig, out_path)


# ─── Two-task example outputs ─────────────────────────────────────────────────
# The one two-task figure that runs a network instead of reading an analysis
# cache: it needs only the saved network of the run.
TWOTASK_EXAMPLE_N_TRIALS = 5


def _import_network_code():
    """The trial, model and state-recording modules of core/. They import each
    other by bare name (`import helper`), so core/ itself has to be on the
    path, as the experiment scripts' _bootstrap shim arranges."""
    import sys
    core_dir = str(Path(__file__).resolve().parent.parent / "core")
    if core_dir not in sys.path:
        sys.path.insert(0, core_dir)
    import evaluation_trials
    import mpn
    import stage_snapshots
    return evaluation_trials, mpn, stage_snapshots


def _twotask_example_picks(label_task_comb, n_stim, n_trials):
    """Rows of `n_trials` example trials of a two-task test set whose trials
    are labeled [stimulus direction, rule]: the rules in turn, each trial at
    another direction, the directions spread over the ring. A direction that
    was not drawn for its rule is left out."""
    labels = np.asarray(label_task_comb, dtype=int)
    rules = np.unique(labels[:, 1])
    picks = []
    for k in range(n_trials):
        rows = np.flatnonzero((labels[:, 0] == (k * n_stim) // n_trials)
                              & (labels[:, 1] == rules[k % len(rules)]))
        if rows.size:
            picks.append(int(rows[0]))
    return picks


def _twotask_trial_periods(trial_input, shift_index):
    """(start step, end step, color) of the four periods of one two-task
    trial, read from its input (time, channels): the stimulus lasts while its
    four channels carry it, and the response starts where the fixation input
    drops. `shift_index` is 1 for a run without the fixation-off channel
    (its stimulus block starts one channel earlier), else 0. Empty if the
    trial has no stimulus or no response."""
    stimulus_on = np.flatnonzero(
        np.abs(trial_input[:, 2 - shift_index:6 - shift_index]).sum(axis=1) > 0.5)
    fixation_off = np.flatnonzero(trial_input[:, 0] < 0.5)
    if stimulus_on.size == 0 or fixation_off.size == 0:
        return []
    stimulus_start, stimulus_end = int(stimulus_on[0]), int(stimulus_on[-1]) + 1
    response_start = int(fixation_off[0])
    context_c, stimulus_c, memory_c, response_c = _ONETASK_PERIOD_COLORS
    return [(0, stimulus_start, context_c),
            (stimulus_start, stimulus_end, stimulus_c),
            (stimulus_end, response_start, memory_c),
            (response_start, None, response_c)]


def _twotask_stimulus_angle(trial_input, shift_index):
    """Stimulus direction (degrees in [0, 360)) of one two-task trial, from
    the (sin, cos) pair of the modality that carries the stimulus."""
    block = trial_input[:, 2 - shift_index:6 - shift_index]
    pairs = block[int(np.argmax(np.abs(block).sum(axis=1)))].reshape(2, 2)
    sin, cos = pairs[int(np.argmax(np.abs(pairs).sum(axis=1)))]
    return float(np.round(np.degrees(np.arctan2(sin, cos))) % 360)


def _twotask_example_outputs(aname, n_trials=TWOTASK_EXAMPLE_N_TRIALS):
    """Target and network output on example trials of two-task run `aname`.

    The saved network runs on trials of the test set the run's analysis uses
    (`evaluation_trials.two_task_test_sets`: the set a migrated run carries,
    otherwise the one drawn from the run's task seed), so the trials are the
    same at every call. Returns None, after a "Skipped" line, for a run it
    cannot evaluate, else
        {"dt": ms per step,
         "trials": [{"rule", "stimulus_angle", "periods", "target", "output"}]}
    with target and output as (time, 3) arrays: fixation, response sin and
    response cos.
    """
    import torch
    evaluation_trials, mpn, stage_snapshots = _import_network_code()

    run_dir = TWOTASKS_DIR / aname
    stages_file = stage_snapshots.stages_path(run_dir, aname)
    if not stages_file.exists():
        print(f"  Skipped {aname}: {stages_file.name} not found.")
        return None
    checkpoint = torch.load(run_dir / f"savednet_{aname}.pt", map_location="cpu",
                            weights_only=False)
    net_params, task_params = checkpoint["net_params"], checkpoint["task_params"]
    if net_params["net_type"] != "dmpn":
        print(f"  Skipped {aname}: its network type is {net_params['net_type']}, "
              "not the two-task MPN (dmpn).")
        return None
    net = mpn.DeepMultiPlasticNet(net_params, verbose=False)
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()

    test_set = evaluation_trials.two_task_test_sets(
        task_params, checkpoint["train_params"],
        stage_snapshots.load_stages(stages_file))["normal"]
    labels = np.asarray(test_set["label_task_comb"], dtype=int)
    picks = _twotask_example_picks(labels, int(task_params["n_eachring"]), n_trials)
    if not picks:
        print(f"  Skipped {aname}: no trial to draw in its test set.")
        return None
    inputs = np.asarray(test_set["input"])[picks]
    targets = np.asarray(test_set["output"])[picks]
    outputs, _ = stage_snapshots.record_states(net, inputs, keys=())

    shift_index = 0 if task_params["fixate_off"] else 1
    rules = task_params["rules"]
    return {
        "dt": int(task_params.get("dt", 40)),
        "trials": [{
            "rule": _TASK_DISPLAY.get(rules[labels[pick, 1]], rules[labels[pick, 1]]),
            "stimulus_angle": _twotask_stimulus_angle(inputs[k], shift_index),
            "periods": _twotask_trial_periods(inputs[k], shift_index),
            "target": targets[k],
            "output": outputs[k],
        } for k, pick in enumerate(picks)],
    }


def _draw_twotask_example_output(example, out_path):
    """One column per example trial: the fixation output above the response
    (sin, cos) output, each target as a faded band under the network's trace.
    Titles name the rule and the stimulus direction; the strip above a column
    and the dashed lines mark the trial periods."""
    trials, dt = example["trials"], example["dt"]
    # (y label, output channels, legend corner). The corners are where no trace
    # runs: under the fixation trace, and above the response traces before the
    # response starts.
    panels = (("Fixation", (0,), "lower left"), ("Response", (1, 2), "upper left"))
    colors = (_IO_FIXATION, *_IO_RESPONSE)
    labels = ("Fixation", r"$\sin\theta$", r"$\cos\theta$")
    # One y range for every panel, widened if a network overshoots the targets.
    limit = max(1.2, 1.05 * max(float(np.abs(trial[key]).max())
                                for trial in trials for key in ("target", "output")))

    fig, axs = plt.subplots(len(panels), len(trials),
                            figsize=(1.7 * len(trials) + 0.5, 3.0),
                            sharex="col", sharey=True, squeeze=False)
    for col, trial in enumerate(trials):
        t_ms = np.arange(trial["target"].shape[0]) * dt
        # Period boundaries in ms, like the time axis (see SCHEME.md).
        spans = [(start * dt, None if end is None else end * dt, color)
                 for start, end, color in trial["periods"]]
        for row, (ylabel, channels, _) in enumerate(panels):
            ax = axs[row, col]
            ax.axhline(0, color="0.6", lw=0.6, linestyle="--", zorder=1)
            for start, _, _ in spans[1:]:
                ax.axvline(start, color="0.5", lw=0.8, linestyle="--", zorder=1.5)
            for channel in channels:
                ax.plot(t_ms, trial["target"][:, channel], color=_lighten(colors[channel]),
                        linewidth=4, alpha=0.7, zorder=2, label="_nolegend_")
                ax.plot(t_ms, trial["output"][:, channel], color=colors[channel],
                        zorder=3, label=labels[channel])
            ax.set_xlim(0, t_ms[-1])
            ax.set_ylim(-limit, limit)
            ax.set_yticks([-1, 1])
            ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=9)
        axs[-1, col].set_xlabel("Time (ms)", fontsize=9)
        axs[0, col].set_title(f"{trial['rule']}\nstimulus {trial['stimulus_angle']:.0f}°",
                              fontsize=8, pad=9)
        if spans:
            _add_period_strip(axs[0, col], spans, xmax=t_ms[-1])
    for row, (_, _, legend_corner) in enumerate(panels):
        _legend(axs[row, -1], fontsize=6, frameon=True, loc=legend_corner, ncol=2)
    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_two_task_example_output():
    """
    Figure: target and network output on example trials of the two-task
    network (TWOTASK_ANAME). TWOTASK_EXAMPLE_N_TRIALS trials side by side:
    the two rules in turn, each trial at another stimulus direction, the
    target as a faded band under the network's output (fixation above, the
    response sin and cos below).

    This figure reads no analysis cache: it runs the saved network on trials
    of the run's own test set (`_twotask_example_outputs`), so it needs torch
    and the run's savednet_*.pt and stages_*.pt.
    """
    _ensure_out_dir()
    run_dir = TWOTASKS_DIR / TWOTASK_ANAME
    if not (run_dir / f"savednet_{TWOTASK_ANAME}.pt").exists():
        print(f"  Skipped: no saved network in {run_dir}. Run two_task.py first.")
        return
    example = _twotask_example_outputs(TWOTASK_ANAME)
    if example is None:
        return
    _draw_twotask_example_output(
        example, OUT_DIR / f"twotask_example_output_{_twotask_seed_tag()}.png")


# ─── Two-task training loss ───────────────────────────────────────────────────
# (legend label, key of the history, color, line style, line width) of the
# curves. The first four belong to one validation batch per monitored point:
# the total and the three terms it is the sum of. The last is the total of the
# training batch of that update: the same quantity on another batch, so the
# total's hue, lighter and dashed.
_TWOTASK_LOSS_CURVES = (
    ("Total", "valid_loss", c_vals[1], "-", 1.8),
    ("Task output", "output_term", c_vals[2], "-", 1.2),
    ("Activity penalty", "activity_term", c_vals[6], "-", 1.2),
    ("Weight penalty", "weight_term", c_vals[9], "-", 1.2),
    ("Total, training batch", "train_loss", _lighten(c_vals[1]), "--", 1.0),
)


def _draw_twotask_training_loss(history, out_path):
    """The loss of a two-task run against the training batches done, on a log
    axis: one curve per entry of `_TWOTASK_LOSS_CURVES` the history holds."""
    batches = np.asarray(history["iteration"], dtype=float)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for label, key, color, style, width in _TWOTASK_LOSS_CURVES:
        if key not in history:
            continue
        values = np.asarray(history[key], dtype=float)
        # A term that is not positive has no place on a log axis.
        ax.plot(batches, np.where(values > 0, values, np.nan), color=color,
                linestyle=style, linewidth=width, label=label)
    ax.set_yscale("log")
    ax.set_xlim(0, batches[-1])
    ax.set_xlabel("Training batch", fontsize=9)
    ax.set_ylabel("Loss", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    _legend(ax, fontsize=6, frameon=False)
    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_two_task_training_loss():
    """
    Figure: the loss of the two-task network (TWOTASK_ANAME) along its
    training, with the terms it is the sum of: the task (output) term, the
    activity penalty and the weight penalty of the validation batch at every
    monitored point, and the total of the training batch.

    Reads twotasks/{aname}/training_history_{aname}.json, which
    two_task_rnn/mpn_two_task_variant.py writes (mpn_training_history.py of
    that folder converts the training log of an earlier run). A run without
    the file is skipped: two_task.py saves no history of its loss.
    """
    path = TWOTASKS_DIR / TWOTASK_ANAME / f"training_history_{TWOTASK_ANAME}.json"
    if not path.exists():
        print(f"  Skipped: no {path.name} in {path.parent}. Only the runs of "
              "two_task_rnn/mpn_two_task_variant.py have a training history.")
        return
    _ensure_out_dir()
    _draw_twotask_training_loss(
        json.loads(path.read_text()),
        OUT_DIR / f"twotask_training_loss_{_twotask_seed_tag()}.png")


# ─── Figures grouped by mode ──────────────────────────────────────────────────
# Each mode maps a figure name → its plotting function. Figures only depend on
# the data produced by their corresponding experiment, so a mode can be run in
# isolation without touching the others' inputs.
#
#   one_task         analyses of the dedicated one-task training run
#   multiple_tasks   multi-task clustering and network structure
#   lesion           multi-task lesion effects and cluster comparisons
#   state_space      context-state and trajectory geometry of the multi-task net
#   acc_plot         accuracy comparisons across training configurations
#   two_in_multiple  sibling fixed-point geometry probes of the multi-task net
#   pretraining      pretraining → post-training transfer analyses
#   two_task         the two-task network: cross-task / cross-period PCA
FIGURES_BY_MODE = {
    "one_task": {
        "onetask_example_trial": plot_onetask_example_trial,
        "onetask_modulation_magnitude": plot_onetask_modulation_magnitude,
        "onetask_stimulus_colorwheel": plot_onetask_stimulus_colorwheel,
        "onetask_show": plot_onetask_show,
        "onetask_modulation_snapshot": plot_onetask_modulation_snapshot,
        "onetask_modulation_snapshot_single": plot_onetask_modulation_snapshot_single,
        "onetask_pca_fulltrial": plot_onetask_pca_fulltrial,
        "onetask_cancel": plot_onetask_cancel,
        "onetask_d_combine": plot_onetask_d_combine,
        "onetask_pc_cumvar": plot_onetask_pc_cumvar,
        "onetask_long_fixed_points": plot_onetask_long_fixed_points,
        "onetask_grad_fixed_points": plot_onetask_grad_fixed_points,
        "onetask_grad_fixed_points_3d": plot_onetask_grad_fixed_points_3d,
        "onetask_rnn_fixed_points_3d": plot_onetask_rnn_fixed_points_3d,
        "onetask_interp_fixed_points": plot_onetask_interp_fixed_points,
        "onetask_fixed_point_stability": plot_onetask_fixed_point_stability,
        "onetask_fixed_point_classification": plot_onetask_fixed_point_classification,
    },
    "multiple_tasks": {
        "input": plot_clustered_input,
        "hidden": plot_clustered_hidden,
        "modulation": plot_clustered_modulation,
        "modulation_abs_weighted": plot_clustered_modulation_abs_weighted,
        "heatmap_colorbar": plot_multitask_heatmap_colorbar,
        "overmembership_norm": plot_overmembership_norm,
        "overmembership_unnorm": plot_overmembership_unnorm,
        "overmembership_weighted": plot_overmembership_weighted,
        "overmembership_var_weighted": plot_overmembership_var_weighted,
        "overmembership_abs_weighted": plot_overmembership_abs_weighted,
        "overmembership_examples": plot_overmembership_examples,
        "input_weight_correlation": plot_input_weight_correlation,
        "row_cluster_organization": plot_row_cluster_organization,
        "row_cluster_period_pairs": plot_row_cluster_period_pairs,
        "row_cluster_joint_pairs": plot_row_cluster_joint_pairs,
        "row_cluster_joint_pairs_pro_anti": plot_row_cluster_joint_pairs_pro_anti,
        "row_cluster_same_task_seeds": plot_row_cluster_same_task_seeds,
        "row_cluster_same_period_seeds": plot_row_cluster_same_period_seeds,
        "row_cluster_same_period_synapses": plot_row_cluster_same_period_synapses,
        "row_cluster_same_period_synapses_matched_tasks": plot_row_cluster_same_period_synapses_matched_tasks,
        "row_cluster_same_period_matched_tasks_seeds": plot_row_cluster_same_period_matched_tasks_seeds,
        "row_cluster_same_task_matched_tasks_seeds": plot_row_cluster_same_task_matched_tasks_seeds,
        "row_cluster_organization_matched_tasks": plot_row_cluster_organization_matched_tasks,
        "row_cluster_counts_seeds": plot_row_cluster_counts_seeds,
        "variance_partition_matched_tasks": plot_variance_partition_matched_tasks,
        "variance_partition_all": plot_variance_partition_all,
        "row_cluster_cut_robustness": plot_row_cluster_cut_robustness,
        "row_cluster_cut_robustness_matched_tasks": plot_row_cluster_cut_robustness_matched_tasks,
    },
    "lesion": {
        "lesion_heatmap": plot_lesion_heatmap,
        "lesion_cluster_sizes": plot_lesion_cluster_sizes,
        "cluster_corr_vs_lesion": plot_cluster_corr_vs_lesion,
        "cluster_corr_vs_lesion_weighted": plot_cluster_corr_vs_lesion_weighted,
        "cluster_corr_vs_lesion_seeds": plot_cluster_corr_vs_lesion_seeds,
        "om_vs_lesion": plot_om_vs_lesion,
        "om_vs_lesion_seeds": plot_om_vs_lesion_seeds,
        "plasticity_share": plot_plasticity_share,
        # Every sibling run's cells pooled per task, as densities.
        "plasticity_share_cohort_violin": plot_plasticity_share_cohort_violin,
        "causal_vs_activity_tasks": plot_causal_vs_activity,
        "causal_vs_activity_seeds": plot_causal_vs_activity_seeds,
        "task_specificity": plot_task_specificity,
        "task_specificity_seeds": plot_task_specificity_seeds,
        # The same counts by a fixed effect threshold, and whether either
        # count follows cluster size.
        "task_specificity_threshold_seeds": plot_task_specificity_threshold_seeds,
        "task_specificity_size": plot_task_specificity_size,
        "task_specificity_pool_seeds": plot_task_specificity_pool_seeds,
        "task_sharing_cohort": plot_task_sharing_cohort,
        # Links the state-space task geometry to the lesion dependence
        # (multiple_task/state_space_vs_lesion.py).
        "state_space_vs_lesion": plot_state_space_vs_lesion,
        "state_space_vs_lesion_seeds": plot_state_space_vs_lesion_seeds,
        "state_space_vs_lesion_families": plot_state_space_vs_lesion_families,
        "state_space_vs_lesion_families_seeds": plot_state_space_vs_lesion_families_seeds,
        "state_space_vs_lesion_family_seeds": plot_state_space_vs_lesion_family_seeds,
    },
    "state_space": {
        "state_space_combined": plot_state_space_combined,
        # The example run's hidden-state PCA above its effective-modulation
        # PCA, at the panel size of the stacked rule-cue sweeps.
        "state_space_pca_stacked": plot_state_space_pca_stacked,
        "state_space_dist_angle": plot_state_space_dist_angle,
        "state_space_r_values": plot_state_space_r_values,
        "state_space_r_timecourse": plot_state_space_r_timecourse,
        "state_space_r_vs_context": plot_state_space_r_vs_context,
        "state_space_transplant_r_values": plot_state_space_transplant_r_values,
        # Category structure of the context-end task centroids, from
        # state_space_structure.py.
        "state_space_rdm": plot_state_space_rdm,
        "state_space_rdm_stats": plot_state_space_rdm_stats,
        "state_space_rdm_stats_vs_l2": plot_state_space_rdm_stats_vs_l2,
        "state_space_rdm_example": plot_state_space_rdm_example,
        "state_space_category_vs_untrained": plot_state_space_category_vs_untrained,
        "state_space_category_vs_untrained_l2e4": plot_state_space_category_vs_untrained_l2e4,
        "state_space_category_separation_schematic":
            plot_state_space_category_separation_schematic,
    },
    "acc_plot": {
        "l2_accuracy": plot_l2_vs_accuracy,
        "l2_task_accuracy": plot_l2_task_accuracy,
        "modulation_bound_accuracy": plot_modulation_bound_accuracy,
        "retention_accuracy": plot_retention_accuracy,
        "retention_task_accuracy": plot_retention_task_accuracy,
        "l2e4_activation_accuracy": plot_l2e4_activation_accuracy,
        "l2e4_activation_embedding_offset":
            plot_l2e4_activation_embedding_offset,
        "l2e4_activation_modulation_dimension":
            plot_l2e4_activation_modulation_dimension,
        "l2e4_activation_modulation_common_accuracy":
            plot_l2e4_activation_modulation_common_accuracy,
        "projection_dim_accuracy": plot_projection_dim_accuracy,
        "hidden_dim_accuracy": plot_hidden_dim_accuracy,
        "projection_dim_task_accuracy": plot_projection_dim_task_accuracy,
        "hidden_dim_task_accuracy": plot_hidden_dim_task_accuracy,
    },
    "two_in_multiple": {
        # DelayDM and DMCGo sibling-task delay geometry inside the multi-task
        # network, from sibling_fixed_point_analysis.py: the gradient fixed-point
        # translation figures when solved, and the long-delay endpoint figures
        # (plain, and with the rule-cue sweep overlaid when cached).
        "delaydm_fixed_point_geometry":
            plot_multitask_delaydm_fixed_point_geometry,
        # The rule cue interpolated between the sibling rules, traced in the
        # same joint delay basis for both sibling methods.
        "sibling_cue_interp": plot_multitask_sibling_cue_interp,
        # Legend of the alpha ramp the sweep figures' markers take (the
        # counterpart of twotask_alpha_colorscheme).
        "sibling_alpha_colorscheme": plot_sibling_alpha_colorscheme,
        # Every cached run of the cohort in the full state space, one
        # statistic per figure (multiple_task/sibling_cohort.py).
        "sibling_cohort_translation": plot_sibling_cohort_translation,
        "sibling_cohort_alignment": plot_sibling_cohort_alignment,
        "sibling_cohort_cue_transfer": plot_sibling_cohort_cue_transfer,
        "sibling_cohort_category_axis": plot_sibling_cohort_category_axis,
        "sibling_cohort_category_memory": plot_sibling_cohort_category_memory,
        # MemoryPro / MemoryAnti settled in the stimulus period: the most
        # legible run's endpoints and rule-cue sweep, and the cohort statistic
        # behind them.
        "memory_stimulus_endpoints": plot_multitask_memory_stimulus_endpoints,
        "memory_cue_interp": plot_multitask_memory_cue_interp,
        "memory_cue_interp_stacked": plot_multitask_memory_cue_interp_stacked,
        "sibling_cohort_ring_cosine": plot_sibling_cohort_ring_cosine,
        # DelayPro / DelayAnti settled in the response period: the same four
        # figures for the second pro / anti family.
        "delaypro_response_endpoints": plot_multitask_delaypro_response_endpoints,
        "delaypro_cue_interp": plot_multitask_delaypro_cue_interp,
        "delaypro_cue_interp_stacked": plot_multitask_delaypro_cue_interp_stacked,
        "sibling_cohort_ring_cosine_delaypro": plot_sibling_cohort_ring_cosine_delaypro,
    },
    "pretraining": {
        "backbone_probe": plot_backbone_probe,
        "principal_angles": plot_pretraining_principal_angles,
        "transfer_speed": plot_transfer_speed,
        "learning_trajectory": plot_learning_trajectory,
        "learning_trajectory_linear": plot_learning_trajectory_linear,
        "rule_vectors": plot_rule_vectors,
        "aggregate_cve_stimulus": plot_aggregate_cve_stimulus,
        "aggregate_cve_response": plot_aggregate_cve_response,
    },
    "two_task": {
        "twotask_example_output": plot_two_task_example_output,
        "twotask_training_loss": plot_two_task_training_loss,
        "twotask_d_combine": plot_two_task_d_combine,
        "twotask_d_combine_hidden_effmod": plot_two_task_d_combine_hidden_effmod,
        "twotask_d_combine_seeds": plot_two_task_d_combine_seeds,
        "twotask_d_combine_seeds_snr": plot_two_task_d_combine_seeds_snr,
        "twotask_pc_cumvar": plot_two_task_pc_cumvar,
        "twotask_m_pca": plot_two_task_m_pca,
        "twotask_cancel": plot_two_task_cancel,
        "twotask_modulation_magnitude": plot_two_task_modulation_magnitude,
        "twotask_outputsubspace_cancel": plot_two_task_outputsubspace_cancel,
        "twotask_grad_fixed_points": plot_two_task_grad_fixed_points,
        "twotask_grad_fixed_points_3d": plot_two_task_grad_fixed_points_3d,
        "twotask_driscoll_fixed_points": plot_two_task_driscoll_fixed_points,
        "twotask_driscoll_fixed_points_3d": plot_two_task_driscoll_fixed_points_3d,
        "twotask_driscoll_interp_alpha_fixed_points_2d":
            plot_two_task_driscoll_interp_alpha_fixed_points_2d,
        "twotask_driscoll_interp_alpha_fixed_points_3d":
            plot_two_task_driscoll_interp_alpha_fixed_points_3d,
        "twotask_interp_fixed_points": plot_two_task_interp_fixed_points,
        "twotask_alpha_colorscheme": plot_two_task_alpha_colorscheme,
        "twotask_interp_alpha_fixed_points_2d": plot_two_task_interp_alpha_fixed_points_2d,
        "twotask_interp_alpha_fixed_points_3d": plot_two_task_interp_alpha_fixed_points_3d,
        "twotask_interp_alpha_fixed_points_2d_strong_activity_penalty":
            plot_two_task_interp_alpha_fixed_points_2d_strong_activity_penalty,
        "twotask_ring_cosine_settings": plot_two_task_ring_cosine_settings,
        "twotask_fixed_point_stability": plot_two_task_fixed_point_stability,
        "twotask_fixed_point_classification": plot_two_task_fixed_point_classification,
        "twotask_w_gram_matrix": plot_two_task_w_gram_matrix,
        "twotask_w_hurt": plot_two_task_w_hurt,
        "twotask_attractor_first": plot_two_task_attractor_first,
    },
}

# Flattened view: every figure across all modes, preserving mode order.
ALL_FIGURES = {
    name: fn
    for mode_figs in FIGURES_BY_MODE.values()
    for name, fn in mode_figs.items()
}

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate paper figures for one or more analysis modes."
    )
    # Modes are validated by hand, below, instead of with argparse's `choices=`.
    # With nargs="*" and no positional given, argparse on Python <= 3.11 checks the
    # EMPTY DEFAULT against `choices` and exits with "invalid choice: []" — which
    # made every `--only FIGURE` call fail on those interpreters, even though the
    # figure name was fine. (Python 3.12 fixed it, which is why it went unnoticed.)
    valid_modes = ("all", *FIGURES_BY_MODE.keys())
    parser.add_argument(
        "mode",
        nargs="*",
        metavar="MODE",
        help="Which group(s) of figures to generate: "
             f"{', '.join(valid_modes)}. Accepts multiple modes "
             "(e.g. 'one_task two_task'). 'all' runs every mode (default when "
             "none given).",
    )
    parser.add_argument(
        "--only",
        metavar="FIGURE",
        help="Generate a single figure by name (overrides mode).",
    )
    parser.add_argument(
        "--no-legend",
        action="store_true",
        help="Suppress legends on every figure (overrides the SHOW_LEGEND "
             "default).",
    )
    parser.add_argument(
        "--multitask-l2",
        choices=MULTITASK_L2_CHOICES,
        default=None,
        help="L2 cohort read by the multiple_tasks and lesion figures "
             f"(default: MULTITASK_L2 = {MULTITASK_L2}). Single-run figures use "
             "the cohort's designated seed when cached, else the best-covered "
             "cached seed; aggregate figures summarize every cached seed.",
    )
    parser.add_argument(
        "--control-pool",
        choices=CONTROL_POOLS,
        default=None,
        help="Random-control pool of the lesion caches the lesion figures read "
             f"(default: LESION_CONTROL_POOL = {LESION_CONTROL_POOL}): all is "
             "lesion.py's every-unit controls (multiple_tasks_norm/, the "
             "historical results), responsive the activity-matched controls of "
             "lesion_controls.py (multiple_tasks_norm_responsive/). A pool other "
             "than all writes to paper_plot_<pool>/ instead of paper_plot/.",
    )
    parser.add_argument(
        "--pretraining-bound",
        type=_parse_pretraining_bound,
        choices=("mb1", "mb2"),
        default="mb1",
        metavar="{mod1,mod2}",
        help="Pretraining modulation bound: mod1/mb1 selects M in [-1,1] "
             "(default); mod2/mb2 selects M in [-2,2].",
    )
    parser.add_argument(
        "--pretraining-lambda",
        choices=tuple(_PRETRAINING_LAMBDA_TAGS),
        default=PRETRAINING_LAMBDA,
        help="Pretraining M retention per 40 ms step: 0.99 selects the runs "
             "trained with m_time_scale 4000 ms (default; untagged file names), "
             "0.9 the lam0.9 runs trained with 400 ms. Combines with "
             "--pretraining-bound.",
    )
    parser.add_argument(
        "--pretraining-groups",
        choices=tuple(_PRETRAINING_GROUPS),
        default="all",
        help="Pretraining conditions: motifs shows Relevant/Irrelevant motifs "
             "only; all also includes DelayAnti and DelayPro (default). "
             "Applies to pretraining mode and individual --only figures.",
    )
    parser.add_argument(
        "--sibling-one-trial-per-stimulus",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="In the rule-cue sweep figures (sibling_cue_interp and the "
             "_cue_interp endpoint overlays) draw one trial per stimulus "
             "direction instead of every sweep trial, at a magnitude matched "
             "across the directions and, for DelayDM, weighed against how far "
             "the trial jumps to another attractor along alpha (switch scores "
             "above 0.1 only; default: on, "
             "SIBLING_ONE_TRIAL_PER_STIMULUS). A selection for legibility, to "
             "be stated in the caption. The --no- form draws every trial. "
             "Output names are unchanged.",
    )
    parser.add_argument(
        "--sibling-dmc-keep-every-alpha",
        action="store_true",
        help="In the DMC rule-cue sweep figures choose the top-row PC that "
             "keeps the response clusters apart in the same order at every "
             "alpha, instead of at the two ends of the sweep only. Changes "
             "the DMC sweep figures' plane and run; output names are "
             "unchanged.",
    )
    args = parser.parse_args()

    bad_modes = [m for m in args.mode if m not in valid_modes]
    if bad_modes:
        parser.error(f"invalid mode(s): {', '.join(bad_modes)}. "
                     f"Choose from: {', '.join(valid_modes)}")

    # Apply before resolving/running figures because all pretraining loaders
    # build exact artifact patterns from this selected addon.
    _set_pretraining_bound(args.pretraining_bound)
    _set_pretraining_lambda(args.pretraining_lambda)
    _set_pretraining_groups(args.pretraining_groups)
    # Re-resolve the multi-task run names only when the cohort or the lesion
    # control pool is overridden; the import-time selection already reflects
    # MULTITASK_L2 and LESION_CONTROL_POOL.
    if args.control_pool is not None and args.control_pool != LESION_CONTROL_POOL:
        _set_lesion_control_pool(args.control_pool)
        _set_multitask_l2(args.multitask_l2 or MULTITASK_L2)
    elif args.multitask_l2 is not None and args.multitask_l2 != MULTITASK_L2:
        _set_multitask_l2(args.multitask_l2)

    # Apply the legend toggle globally; every figure routes through _legend(),
    # which reads this module-level flag.
    global SHOW_LEGEND, SIBLING_ONE_TRIAL_PER_STIMULUS, SIBLING_DMC_KEEP_AT_EVERY_ALPHA
    if args.no_legend:
        SHOW_LEGEND = False
    if args.sibling_one_trial_per_stimulus is not None:
        SIBLING_ONE_TRIAL_PER_STIMULUS = args.sibling_one_trial_per_stimulus
    if args.sibling_dmc_keep_every_alpha:
        SIBLING_DMC_KEEP_AT_EVERY_ALPHA = True

    # Resolve the set of figures to generate.
    if args.only is not None:
        if args.only not in ALL_FIGURES:
            parser.error(
                f"unknown figure '{args.only}'. "
                f"Available: {', '.join(ALL_FIGURES)}"
            )
        figures = {args.only: ALL_FIGURES[args.only]}
        modes_run = "only"
    else:
        modes = args.mode or ["all"]
        if "all" in modes:
            figures = ALL_FIGURES
            modes_run = "all"
        else:
            # Union of the selected modes, de-duplicated, preserving order.
            figures = {}
            for m in modes:
                figures.update(FIGURES_BY_MODE[m])
            modes_run = "+".join(modes)

    # Each mode reads a different experiment; print the relevant name(s) so the
    # source run is unambiguous. Pretraining aggregates across seeds, so it has
    # no single identifier.
    mode_experiment = {
        "one_task": ONETASK_ANAME,
        "multiple_tasks": f"{ANAME} (L2={MULTITASK_L2} cohort; aggregates over its cached seeds)",
        "lesion": f"{LESION_ANAME} (L2={MULTITASK_L2} cohort; *_seeds figures over its cached seeds)",
        "state_space": (
            f"(auto-selects best high-dimensional task-center separation within L2={STATE_SPACE_EXAMPLE_L2:.0e}; "
            f"the PCA figures put the untrained control left of it and the "
            f"L2={STATE_SPACE_STRONG_L2:.0e} cohort's selection right; "
            "R-values (matched-stimulus and modulation-transplant) and the category test "
            "split across L2 1e-5/1e-4/1e-3/1e-2 cohorts, "
            "the category test with the untrained networks beside them; "
            "distance-angle p is the saved task-label permutation p)"
        ),
        "acc_plot": "(aggregated across seeds)",
        # The automatic sibling selection scans every cached run, so it is
        # left to the figures that need it rather than run for this summary.
        "two_in_multiple": "; ".join(
            f"{family}: "
            + (_pinned_sibling_aname(family)
               or f"best-separating cached {multitask_feature(SIBLING_L2)} run per "
                  "figure (ranked when its figures run)")
            for family in _MULTITASK_SIBLING_FAMILIES
        ),
        "two_task": (f"{TWOTASK_ANAME} (twotask_d_combine_seeds, its _snr figure and "
                     "twotask_w_hurt: every cached run of its setting; "
                     "strong-activity-penalty figure: "
                     f"{TWOTASK_STRONG_PENALTY_ANAME}; twotask_ring_cosine_settings: "
                     f"every run of both settings and {TWOTASK_DRISCOLL_ANAME})"),
        "pretraining": (
            f"(aggregated across seeds; groups={PRETRAINING_GROUPS}; {PRETRAINING_BOUND}, "
            f"lambda={PRETRAINING_LAMBDA} (m_time_scale "
            f"{_PRETRAINING_LAMBDA_TIME_SCALES_MS[PRETRAINING_LAMBDA]} ms); "
            f"feature={PRETRAINING_ADDON_NAME}; "
            f"M in [{_PRETRAINING_BOUND_LIMITS[PRETRAINING_BOUND][0]}, "
            f"{_PRETRAINING_BOUND_LIMITS[PRETRAINING_BOUND][1]}])"
        ),
    }
    if modes_run in ("all", "only"):
        printed_modes = list(FIGURES_BY_MODE.keys())
    else:
        printed_modes = modes
    print("Experiment(s):")
    if {"multiple_tasks", "lesion"} & set(printed_modes):
        print(f"  multi-task cohort: {multitask_feature()} (shared by multiple_tasks and lesion)")
    if "lesion" in printed_modes:
        print(f"  lesion controls: {LESION_CONTROL_POOL} pool ({LESION_NORM_ROOT}/)")
    for m in printed_modes:
        print(f"  {m}: {mode_experiment.get(m, '?')}")
    print(f"Output: {OUT_DIR}/")
    print(f"Mode: {modes_run} ({len(figures)} figure(s))")
    print(f"Legends: {'on' if SHOW_LEGEND else 'off'}")
    print()

    # Clear old figures on "all" and on mode runs, so stale outputs from
    # renamed/removed figures never linger. A --only run must NOT wipe the
    # directory: it regenerates just its own file (savefig overwrites in
    # place), and wiping there used to silently delete every other figure —
    # including ones whose inputs are expensive to reload.
    _ensure_out_dir()
    if modes_run != "only":
        for f in OUT_DIR.iterdir():
            if f.is_file():
                f.unlink()

    import traceback

    failures = []
    for name, fn in figures.items():
        print(f"── Generating: {name} ──")
        try:
            fn()
        except Exception as exc:
            print(f"  ERROR generating '{name}': {exc}")
            traceback.print_exc()
            failures.append(name)

    if failures:
        print(f"\nCompleted with {len(failures)} failed figure(s): {failures}")
    else:
        print("\nAll figures generated successfully.")


if __name__ == "__main__":
    main()
