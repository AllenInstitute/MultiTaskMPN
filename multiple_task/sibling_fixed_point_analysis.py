"""Standalone fixed-point geometry analysis for sibling task families.

Four pairs of sibling tasks inside a trained ``everything`` multi-task
network are supported, each read in one trial period (``SIBLING_FAMILY_PERIOD``):

  delaydm1   DelayDM1 / DelayDM2          the memory delay (``delay1``)
  dmcgo      DMCGo / DMCNoGo              the memory delay (``delay1``)
  delaygo    MemoryPro / MemoryAnti       the stimulus period (``stim1``)
             (delaygo / delayanti)
  fdgo       DelayPro / DelayAnti         the response period (``go1``)
             (fdgo / fdanti)

This module loads the run, generates aligned sibling trials, and fits shared
PCA bases on the period's trajectories. ``--method`` then selects either
gradient fixed-point solving (delay families only) or settled endpoints:
trials whose period is lengthened and which then keep running on the
period's constant input until they meet the fixed-point criterion. Gradient
analysis uses IncrementalPCA, while the settled-endpoint analysis uses one
conventional PCA fit with randomized SVD at a fixed seed; their
method-specific bases are stored separately. All outputs are isolated under
``two_in_multiples/{aname}/``, and a family's settled-endpoint files carry the
name of its period (``long_delay_endpoint``, ``long_stimulus_endpoint``,
``long_response_endpoint``; `settled_endpoint_tag`).

Run one or more families without rerunning clustering or lesion analysis::

    python multiple_task/sibling_fixed_point_analysis.py \
    --seed 749 --feature L21e4 --families delaydm1 --method gradient

    python multiple_task/sibling_fixed_point_analysis.py \
    --seed 749 --feature L21e4 --families delaygo --method settled_endpoint

``--method settled_endpoint`` (``long_delay_endpoint`` is accepted as its
earlier name) runs the generated long-period trials, keeps each one running
on the period's input until it meets the gradient solver's fixed-point
criterion, and saves that endpoint with its sampled path.

Both methods finish with a rule-cue interpolation sweep between the two
sibling rules (``SIBLING_CUE_INTERP_N_ALPHA`` + 1 alphas; the multi-task
analog of the two-task pro<->anti sweep), projected onto the method's joint
basis.
"""
import copy
import gc
import json
import pickle
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import IncrementalPCA, PCA
import torch
from torch.serialization import add_safe_globals

import _bootstrap  # noqa: F401  -- prepends repo-root/core to sys.path
import helper
import mpn
import mpn_tasks
from compute_device import add_allow_cpu_argument, fixed_point_device
from fixed_point import find_modulation_fixed_points
from grad_fixed_points import (
    DEFAULT_REL_TOL_UNDAMPED,
    _decay_factor,
    build_dense_stimulus_template,
    derive_fixed_point_views,
    solve_period_modulation_fixed_points,
)

__all__ = [
    "SIBLING_FAMILIES",
    "SIBLING_FAMILY_PERIOD",
    "SIBLING_METHOD_CHOICES",
    "SIBLING_ANALYSIS_DIR",
    "PERIOD_PCA_SCOPES",
    "SIBLING_METHODS",
    "SIBLING_CUE_INTERP_BASE_RULES",
    "SIBLING_CUE_INTERP_N_ALPHA",
    "SIBLING_FIXED_POINT_N_SEEDS",
    "SIBLING_FIXED_POINT_STEPS",
    "SIBLING_NORMAL_GPU_BATCH_SIZE",
    "SIBLING_NORMAL_TRIALS_PER_RULE",
    "SIBLING_LONG_PERIOD_TRAJECTORY_SAMPLES",
    "build_aname",
    "cue_channel_indices",
    "cue_interp_alphas",
    "cue_interp_artifact_paths",
    "cue_interpolated_inputs",
    "extract_cue_interp_settled_endpoints",
    "extract_settled_endpoints",
    "is_sibling_artifact",
    "normalize_method",
    "settled_endpoint_tag",
    "run_sibling_analysis",
    "save_cue_interp_pc_projections",
    "save_settled_endpoint_pc_projections",
    "save_sibling_fixed_point_pc_projections",
    "solve_cue_interp_fixed_points",
    "stream_normal_period_analysis",
]

SIBLING_FAMILIES = {
    "dmcgo": ("dmcgo", "dmcnogo"),
    "delaydm1": ("delaydm1", "delaydm2"),
    "delaygo": ("delaygo", "delayanti"),
    "fdgo": ("fdgo", "fdanti"),
}
# The trial period each family's states are read in and settled on. DelayDM and
# DMC are asked what their memory delay holds. MemoryPro and MemoryAnti
# (delaygo / delayanti) see one stimulus and differ only in the response it
# calls for, so they are read while that stimulus is on: is one direction held
# at the same place under the two rules, or at the place of the opposite
# direction, the one MemoryAnti will answer with? DelayPro and DelayAnti
# (fdgo / fdanti) are the same pair of rules without the memory delay: their
# stimulus stays on until the trial ends, and they are asked the same question
# in the response period (``go1``: fixation off, stimulus and rule cue on),
# while the network is answering.
SIBLING_FAMILY_PERIOD = {"dmcgo": "delay1", "delaydm1": "delay1", "delaygo": "stim1",
                         "fdgo": "go1"}
# Per period: its name in artifact file names and messages, and the task
# generator's switch that lengthens it (mpn_tasks: "normal" / "long").
_PERIOD_SPECS = {
    "delay1": {"name": "delay", "long_key": "long_delay"},
    "stim1": {"name": "stimulus", "long_key": "long_stimulus"},
    "go1": {"name": "response", "long_key": "long_response"},
}

# Keep sibling-task analysis independent from the general multi-task clustering
# database. paper_plot.py uses the same root when loading two_in_multiple data.
SIBLING_ANALYSIS_DIR = Path("two_in_multiples")
SIBLING_METHODS = ("gradient", "settled_endpoint")
# The settled-endpoint method was named after the delay it first ran on; that
# name is still accepted, and it remains the token of the delay families'
# artifacts (`settled_endpoint_tag`), so their saved caches stay valid.
SIBLING_METHOD_ALIASES = {"long_delay_endpoint": "settled_endpoint"}
SIBLING_METHOD_CHOICES = SIBLING_METHODS + tuple(SIBLING_METHOD_ALIASES)


def normalize_method(method):
    """The current name of a sibling method (an alias resolved), or ValueError."""
    method = SIBLING_METHOD_ALIASES.get(method, method)
    if method not in SIBLING_METHODS:
        raise ValueError(f"unknown sibling method {method!r}; choose from "
                         f"{SIBLING_METHODS}")
    return method


def _period_name(addtask):
    """'delay', 'stimulus' or 'response': the name of a family's period in
    file names."""
    return _PERIOD_SPECS[SIBLING_FAMILY_PERIOD[addtask]]["name"]


def settled_endpoint_tag(addtask):
    """Token of a family's settled-endpoint artifacts, in their file names and
    their ``method`` field: ``long_delay_endpoint``,
    ``long_stimulus_endpoint`` or ``long_response_endpoint``, after the period
    its trials settle on."""
    return f"long_{_period_name(addtask)}_endpoint"


# Match the task generator's native eight stimulus directions. This sibling
# analysis deliberately does not solve additional between-direction inputs.
SIBLING_FP_N_STIM = 8

# Both DelayDM rules probe whether different in-distribution stimulus magnitudes
# at the same angle relax to the same or different delay fixed points.
DELAYDM_FP_STIM_MAGNITUDES = (0.6, 0.8, 1.0, 1.2, 1.4)

PERIOD_PCA_SCOPES = ("joint", "first_task_only")
# Deterministic task-template seeds tried independently for each sibling rule.
# core/grad_fixed_points.py saves only the seed with the lowest median rel_step.
SIBLING_FIXED_POINT_N_SEEDS = 1
# Maximum Adam steps for each candidate seed. The optimizer can stop earlier
# when its fixed-point speed loss reaches the configured tolerance.
SIBLING_FIXED_POINT_STEPS = 200000
# Normal-delay trajectories used to fit the shared PCA bases. Trials stay on
# CPU and only this many are transferred to the GPU at once.
SIBLING_NORMAL_TRIALS_PER_RULE = 100
SIBLING_NORMAL_GPU_BATCH_SIZE = 200
# Long-period trials for the settled endpoints and their rule-cue sweep.
# DelayDM is direction-balanced and gives each of the eight directions one
# trial at every level of its family's SIBLING_STIM_MAGNITUDES (the
# gradient solve's DELAYDM_FP_STIM_MAGNITUDES), 8 x 5 = 40 per rule, in place
# of the generator's random amplitude/coherence draws
# (`_apply_stimulus_magnitudes`). The DMC generator draws its
# directions at random at magnitude 1, so DMC keeps
# SIBLING_LONG_PERIOD_TRIALS_PER_RULE unbalanced trials. MemoryPro/MemoryAnti
# and DelayPro/DelayAnti also run that many, but with their randomly drawn
# continuous directions replaced by the eight native ones in turn at magnitude
# 1 (`_apply_balanced_stimulus_directions`), so every direction has its
# opposite among the trials. Aligned RNG state makes every local trial a
# matched cross-task condition.
SIBLING_STIM_MAGNITUDES = {"delaydm1": DELAYDM_FP_STIM_MAGNITUDES}
SIBLING_LONG_PERIOD_TRIALS_PER_RULE = 32
# Input ring of the first stimulus in every stage of a family whose rules
# leave the modality free (DMC, MemoryPro/MemoryAnti and DelayPro/DelayAnti;
# with modality_diff the DMC second stimulus is on the other ring). Each stage
# generates its own trials from the same generator state (normal trials for
# the PCA bases, long trials for the endpoints, the rule-cue sweep, the
# gradient template). The MemoryPro/MemoryAnti generator draws its ring once
# per batch AFTER one random number per trial, so its 100-trial PCA stage and
# its 32-trial endpoint stage drew the ring independently: in 14 of the 25
# L2 = 1e-4 caches of 2026-11-14 the bases were fitted on one ring and the
# endpoints settled on the other, and the six PCs held 4 to 21% of the W * M
# endpoints' direction variance instead of 55 to 75%. (The endpoint and
# sweep stages have the same batch size and always agreed, and so did the
# two rules, so the full-space statistics were not touched.) The DMC
# generator draws its rings first, so its stages always agreed, on a ring
# that differed from run to run. The pin makes every stage of every run use
# one ring; it is written into the task parameters (`stimulus_modality`),
# which reach every stage. DelayDM's rules fix their own ring and ignore it.
# The DelayPro/DelayAnti generator draws its ring like MemoryPro/MemoryAnti's
# (once per batch, after one random number per trial), so it needs the pin for
# the same reason.
SIBLING_STIMULUS_MODALITY = 1
SIBLING_FREE_MODALITY_FAMILIES = ("dmcgo", "delaygo", "fdgo")


def family_stimulus_modality(addtask):
    """The pinned first-stimulus ring of a family (SIBLING_STIMULUS_MODALITY),
    or None for a family whose rules fix the modality themselves."""
    return SIBLING_STIMULUS_MODALITY if addtask in SIBLING_FREE_MODALITY_FAMILIES else None
# Families whose long-period trials are given the eight native directions in
# turn instead of the generator's random continuous ones.
SIBLING_BALANCED_DIRECTION_FAMILIES = ("delaygo", "fdgo")
SIBLING_LONG_PERIOD_TRAJECTORY_SAMPLES = 51
# The trials' own long period (the delay: DelayDM 5 s, DMC 10 s; the stimulus:
# MemoryPro/Anti 10 s; the response: DelayPro/Anti 5 s) is too short for the
# modulation to settle: tau_M is 4 s at lambda = 0.99, and on seed 921 no
# endpoint met the fixed-point criterion at the end of the trial (normalized
# residual 0.24 for DelayDM, 0.04 for DMC). After the trial's delay the network
# therefore keeps running on the delay's constant input until every trial's
# leak-normalized one-step residual ||F(M) - M|| / (||M|| (1 - lambda)) is at
# most DEFAULT_REL_TOL_UNDAMPED, the gradient solver's criterion, or until this
# cap; trials still above it are saved with is_fixed False.
SIBLING_MAX_SETTLE_MS = 100000
# The settled-endpoint analysis uses conventional sklearn PCA with randomized SVD at one
# fixed seed. Ten seeds used to be fitted and the best-scoring one kept, but
# on every saved basis (28 files, both representations) all ten gave the same
# components (same signs, elements within 5e-5) and the same best PC pair, so
# the sweep only re-fitted one basis ten times.
SIBLING_SETTLED_PCA_SEED = 0

# Rule-cue interpolation between the two sibling rules (the multi-task analog
# of the two-task pro<->anti sweep). The stimulus is held at one BASE rule's
# trials while that rule's cue channel fades out and the sibling's fades in,
# x_alpha = x_base + alpha * (e_sibling - e_base), over N_ALPHA + 1 evenly
# spaced alphas in [0, 1]. alpha = 0 is the base rule's own trial; alpha = 1
# shows the base rule's stimulus under the sibling's cue. For DelayDM that is
# an input the network never saw in training, since each rule presents its
# stimulus on its own modality. DMCGo and DMCNoGo share one stimulus
# structure, so for DMC alpha = 1 is an ordinary, trained DMCNoGo input for the
# same stimulus (its long-delay endpoint lands on DMCNoGo's own endpoint). Both
# sibling methods run the sweep: the settled long-delay endpoints and the
# gradient fixed-point solve. The grid is fixed here (no CLI option), matching the
# two-task sweep's 0.0, 0.1, ..., 1.0.
SIBLING_CUE_INTERP_N_ALPHA = 10
# Base rules whose trials supply the stimulus. The two DelayDM rules present
# their stimulus on different modalities, so each direction of the sweep asks
# a different question and both are run. DMCGo and DMCNoGo share one stimulus
# structure (aligned RNG gives identical inputs apart from the cue), so the
# sweep from DMCGo already covers the reverse direction mirrored in alpha.
SIBLING_CUE_INTERP_BASE_RULES = {
    "delaydm1": ("delaydm1", "delaydm2"),
    "dmcgo": ("dmcgo",),
    # MemoryPro and MemoryAnti also share one stimulus structure, and so do
    # DelayPro and DelayAnti.
    "delaygo": ("delaygo",),
    "fdgo": ("fdgo",),
}
# L-BFGS polishing after the Adam phase of each cue-interpolation solve; the
# Adam budget is SIBLING_FIXED_POINT_STEPS, as for the per-rule solves.
SIBLING_CUE_INTERP_LBFGS_STEPS = 2000

# Match the multi-task plotting palette in the input/output sanity figure.
_TRACE_COLORS = [
    "#e53e3e", "#3182ce", "#38a169", "#d69e2e", "#d53f8c",
    "#4c51bf", "#dd6b20", "#0ea5e9", "#22c55e", "#a855f7",
    "#f43f5e", "#0f766e", "#b83280", "#ca8a04", "#2b6cb0",
] * 10


def build_aname(seed, feature):
    """Return the established identifier for an ``everything`` network run."""
    return f"everything_seed{int(seed)}_{feature}+hidden300+batch128+angle"


def _validate_families(families):
    families = tuple(families)
    if not families:
        raise ValueError("select at least one sibling family")
    unknown = set(families) - set(SIBLING_FAMILIES)
    if unknown:
        raise ValueError(f"unknown sibling families: {sorted(unknown)}")
    return families


def is_sibling_artifact(path, families=None):
    """Whether a filename belongs to one of the sibling-analysis families."""
    selected = (tuple(SIBLING_FAMILIES) if families is None
                else _validate_families(families))
    tokens = {
        rule
        for family in selected
        for rule in SIBLING_FAMILIES[family]
    }
    return any(token in Path(path).name for token in tokens)


def _artifact_method(path):
    """Classify a sibling artifact as method-specific or shared preprocessing."""
    path = Path(path)
    name = path.name
    if any(f"long_{spec['name']}_endpoint" in name for spec in _PERIOD_SPECS.values()):
        return "settled_endpoint"
    if "_delay_trajectory_pca" in name:
        # Before PCA filenames became method-specific, randomized long-delay
        # candidates used the gradient filename. Inspect that legacy artifact
        # so method-scoped cleanup can still assign it to the correct owner.
        try:
            with path.open("rb") as stream:
                artifact = pickle.load(stream)
        except (OSError, EOFError, pickle.PickleError, TypeError, ValueError):
            return "gradient"
        if artifact.get("pca_strategy") == "randomized_candidates":
            return "settled_endpoint"
        return "gradient"
    if (name.startswith("fixed_points_grad_")
            or "_cue_interp_fixed_points" in name
            or "_delay_pc_projections" in name
            or "_delay_pc_gallery" in name):
        return "gradient"
    return None


def _clean_stale_sibling_artifacts(save_dir, families, method=None):
    """Remove selected-family outputs owned by one method plus shared files.

    ``method=None`` retains the legacy behavior of removing every artifact for
    the selected families. A method-specific run preserves results produced by
    the other fixed-point method.
    """
    save_dir = Path(save_dir)
    families = _validate_families(families)
    if method is not None:
        method = normalize_method(method)
    stale = sorted(
        path for path in save_dir.iterdir()
        if (path.is_file()
            and is_sibling_artifact(path, families)
            and (method is None or _artifact_method(path) in (None, method)))
    )
    for path in stale:
        path.unlink()

    if stale:
        print(f"  [cleanup] removed {len(stale)} stale sibling-analysis "
              f"artifact(s) from {save_dir}:")
        for path in stale:
            print(f"    - {path.name}")
    else:
        print(f"  [cleanup] no stale sibling-analysis artifacts in {save_dir}")
    return stale


def _run_sibling_family(*, aname, save_name, save_dir, family, method,
                        model, device,
                        task_params, train_params, net_params,
                        converted_task_params, W_fp):
    """Analyze one pair of sibling tasks using a loaded multi-task network.

    The base analysis (shared PCA bases plus the method's per-rule fixed
    points or long-delay endpoints) runs first; the rule-cue interpolation
    sweep (SIBLING_CUE_INTERP_N_ALPHA + 1 alphas) then projects onto the joint
    basis it produced.
    """
    rules = list(SIBLING_FAMILIES[family])
    method = normalize_method(method)
    if method == "gradient" and SIBLING_FAMILY_PERIOD[family] != "delay1":
        raise ValueError(
            f"{family}: the gradient method solves delay fixed points only; "
            f"use --method settled_endpoint for the {_period_name(family)} period")
    cfg_fp = {
        "task_params": task_params,
        "train_params": train_params,
        "net_params": net_params,
    }
    _run_sibling_family_base(
        aname=aname, save_name=save_name, save_dir=save_dir,
        family=family, rules=rules, method=method, model=model,
        device=device, cfg_fp=cfg_fp,
        converted_task_params=converted_task_params, W_fp=W_fp)
    _run_cue_interp(
        aname=aname, save_dir=save_dir, family=family, rules=rules,
        method=method, model=model, device=device, cfg_fp=cfg_fp,
        converted_task_params=converted_task_params, W_fp=W_fp)


def _run_cue_interp(*, aname, save_dir, family, rules, method, model, device,
                    cfg_fp, converted_task_params, W_fp):
    """Run the rule-cue interpolation sweep with the selected method.

    Grid and solver budgets are passed explicitly (as for the per-rule
    solves) so the module-level settings are read at call time."""
    n_alpha = SIBLING_CUE_INTERP_N_ALPHA
    method = normalize_method(method)
    print(f"  [cue-interp/{family}] method={method}, "
          f"{n_alpha + 1} alphas, base rules "
          f"{list(SIBLING_CUE_INTERP_BASE_RULES[family])}", flush=True)
    if method == "settled_endpoint":
        sweep_path = extract_cue_interp_settled_endpoints(
            aname, save_dir, family, rules, model, device,
            converted_task_params, W_fp, layer_index=1, n_alpha=n_alpha)
    else:
        sweep_path = solve_cue_interp_fixed_points(
            aname, save_dir, family, rules, model, device, cfg_fp, W_fp,
            layer_index=1, n_alpha=n_alpha,
            steps=SIBLING_FIXED_POINT_STEPS,
            lbfgs_steps=SIBLING_CUE_INTERP_LBFGS_STEPS)
    save_cue_interp_pc_projections(
        aname, save_dir, family, rules, sweep_path, method)


def _run_sibling_family_base(*, aname, save_name, save_dir, family, rules,
                             method, model, device, cfg_fp,
                             converted_task_params, W_fp):
    """Shared PCA bases plus the method's per-rule fixed points or endpoints."""
    method = normalize_method(method)
    task_params_family = copy.deepcopy(converted_task_params)
    task_params_family["rules"] = rules
    task_params_family["hp"]["batch_size_train"] = SIBLING_NORMAL_TRIALS_PER_RULE
    period = SIBLING_FAMILY_PERIOD[family]
    period_name = _period_name(family)
    task_params_family[_PERIOD_SPECS[period]["long_key"]] = "normal"

    # Resetting the shared RNG for each rule aligns their epoch boundaries. A
    # single period window can then be used safely for both tasks' PCA samples.
    norm_data, norm_extra = mpn_tasks.generate_trials_wrap(
        task_params_family, SIBLING_NORMAL_TRIALS_PER_RULE,
        rules=rules, mode_input="random",
        device="cpu", verbose=True, align_periods=True)
    norm_input, norm_output, norm_mask = norm_data
    norm_task = helper.find_task(
        task_params_family, norm_input.detach().cpu().numpy(), 0)
    norm_task = [int(t - min(norm_task)) for t in norm_task]

    norm_task_arr = np.asarray(norm_task)
    _, norm_trials, _ = norm_extra
    acc_all, per_task_acc, norm_out_preview = stream_normal_period_analysis(
        aname, save_dir, family, rules, model, device,
        norm_input, norm_output, norm_mask, norm_trials, norm_task_arr, W_fp,
        layer_index=1, gpu_batch_size=SIBLING_NORMAL_GPU_BATCH_SIZE,
        n_components=6,
        pca_strategy=("randomized"
                      if method == "settled_endpoint" else "incremental"),
        period=period)
    print(f"  [acc] {family} (normal {period_name}, both tasks): {acc_all:.3f}")
    for task_i, task_name in enumerate(rules):
        n_task = int(np.sum(norm_task_arr == task_i))
        print(f"  [acc] {task_name} (normal {period_name}): "
              f"{per_task_acc[task_name]:.3f}  (n={n_task})")

    acc_str = ", ".join(
        f"{name} acc={per_task_acc[name]:.3f}"
        for name in rules if name in per_task_acc)
    fig, axs = plt.subplots(5, 2, figsize=(10, 10))
    for trial_idx in range(5):
        for inp in range(norm_input.shape[2]):
            axs[trial_idx, 0].plot(
                norm_input[trial_idx, :, inp].detach().cpu().numpy(),
                color=_TRACE_COLORS[inp], alpha=0.5)
        for outp in range(norm_out_preview.shape[2]):
            axs[trial_idx, 1].plot(
                norm_out_preview[trial_idx, :, outp].numpy(),
                color=_TRACE_COLORS[outp], alpha=0.5)
        for outp in range(norm_output.shape[2]):
            axs[trial_idx, 1].plot(
                norm_output[trial_idx, :, outp].detach().cpu().numpy(),
                color=_TRACE_COLORS[outp], alpha=0.5, linestyle="--")
    fig.suptitle(f"{family} (normal {period_name})  |  {acc_str}", fontsize=12)
    fig.tight_layout()
    io_path = Path(save_dir) / f"{family}_{save_name}.png"
    fig.savefig(io_path, dpi=300)
    plt.close(fig)
    print(f"  Saved sibling IO figure: {io_path}")

    del norm_extra, norm_trials, norm_out_preview
    del norm_data, norm_input, norm_output, norm_mask

    if method == "settled_endpoint":
        endpoint_path = extract_settled_endpoints(
            aname, save_dir, family, rules, model, device,
            converted_task_params, W_fp, layer_index=1)
        for basis_scope in PERIOD_PCA_SCOPES:
            save_settled_endpoint_pc_projections(
                aname, save_dir, family, rules, endpoint_path,
                basis_scope=basis_scope)
        return

    solved_rules = []
    failed_rules = []
    for rule in rules:
        try:
            solve_period_modulation_fixed_points(
                aname, Path(save_dir), model, cfg_fp, device,
                rule=rule, out_suffix=f"_{rule}", layer_index=1, W=W_fp,
                periods=("longdelay",), n_interp=SIBLING_FP_N_STIM,
                stim_magnitudes=(DELAYDM_FP_STIM_MAGNITUDES
                                 if rule in ("delaydm1", "delaydm2") else None),
                n_seeds=SIBLING_FIXED_POINT_N_SEEDS,
                steps=SIBLING_FIXED_POINT_STEPS,
                save_all_trajectories=False,
                analyze_stability=False,
                cross_seed_probes=False,
                naive_seed_probes=False,
                traj_seed_probes=False)
            solved_rules.append(rule)
        except Exception as exc:
            failed_rules.append(rule)
            print(f"  [grad-fp/{rule}] failed: {exc}")
            import traceback
            traceback.print_exc()

    if len(solved_rules) == len(rules):
        for basis_scope in PERIOD_PCA_SCOPES:
            save_sibling_fixed_point_pc_projections(
                aname, save_dir, family, solved_rules,
                basis_scope=basis_scope)
    else:
        raise RuntimeError(
            f"{family}: fixed-point solve failed for {failed_rules}; "
            "PC projection was not generated")


def run_sibling_analysis(seed, feature, families, method, allow_cpu=False):
    """Run selected sibling analyses without clustering or lesion experiments.

    Both methods find fixed points, so the analysis runs on the GPU. Without
    one it stops before an earlier result is removed, unless `allow_cpu`.
    """
    families = _validate_families(families)
    method = normalize_method(method)
    device = fixed_point_device(allow_cpu=allow_cpu)
    aname = build_aname(seed, feature)
    result_path = Path("multiple_tasks") / f"param_{aname}_result.npz"
    param_path = Path("multiple_tasks") / f"param_{aname}_param.json"
    checkpoint_path = Path("multiple_tasks") / f"savednet_{aname}.pt"

    with np.load(result_path, allow_pickle=True) as data:
        hyp_dict = data["hyp_dict"].item()
    with param_path.open() as stream:
        raw_cfg = json.load(stream)
    task_params = raw_cfg["task_params"]
    train_params = raw_cfg["train_params"]
    net_params = raw_cfg["net_params"]
    # One input ring for every stage of the free-modality families (see
    # SIBLING_STIMULUS_MODALITY); the key travels with the task parameters.
    task_params["stimulus_modality"] = SIBLING_STIMULUS_MODALITY

    save_name = f"{hyp_dict['ruleset']}_seed{seed}_{hyp_dict['addon_name']}"
    save_dir = SIBLING_ANALYSIS_DIR / save_name
    save_dir.mkdir(parents=True, exist_ok=True)
    _clean_stale_sibling_artifacts(save_dir, families, method=method)

    add_safe_globals([np.core.multiarray._reconstruct])
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["state_dict"]
    model = mpn.DeepMultiPlasticNet(
        checkpoint["net_params"], verbose=False, forzihan=True)
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    print("missing:", missing)
    print("unexpected:", unexpected)
    del checkpoint

    model.eval()
    model.to(device)
    print(f"Running on: {device}")
    converted_task_params, _, _ = mpn_tasks.convert_and_init_multitask_params(
        (task_params, train_params, net_params))
    W_fp = state_dict["mp_layer1.W"].detach().cpu().numpy()

    failures = []
    for family in families:
        rules = SIBLING_FAMILIES[family]
        print(f"\n{'=' * 70}\n[sibling] family {family} "
              f"({' + '.join(rules)}) | method={method}\n{'=' * 70}", flush=True)
        try:
            _run_sibling_family(
                aname=aname, save_dir=save_dir, family=family, method=method,
                save_name=save_name,
                model=model, device=device, task_params=task_params,
                train_params=train_params, net_params=net_params,
                converted_task_params=converted_task_params, W_fp=W_fp)
        except Exception as exc:
            failures.append((family, exc))
            print(f"  [{family}] family failed: {exc}")
            import traceback
            traceback.print_exc()

    del model, state_dict
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if failures:
        details = "; ".join(f"{family}: {exc}" for family, exc in failures)
        raise RuntimeError(f"sibling analysis failed ({details})")
    return save_dir


def _period_pca_scope_spec(rules, basis_scope, period="delay1"):
    """Metadata shared by PCA fitting and fixed-point projection; `period`
    only names the fitted trajectories in ``source``."""
    if basis_scope == "joint":
        return {
            "fit_rule_indices": tuple(range(len(rules))),
            "source": f"concatenated normal-trial {period} trajectories from both tasks",
            "artifact_suffix": "",
            "title": "joint",
        }
    if basis_scope == "first_task_only":
        reference_rule = rules[0]
        return {
            "fit_rule_indices": (0,),
            "source": (f"normal-trial {period} trajectories from "
                       f"{reference_rule} only"),
            "artifact_suffix": f"_{reference_rule}_only",
            "title": f"{reference_rule}-only",
        }
    raise ValueError(f"unknown basis_scope {basis_scope!r}; choose from "
                     f"{PERIOD_PCA_SCOPES}")


def _period_pca_path(save_dir, aname, addtask, rules, basis_scope, method):
    """Return the method-specific PCA artifact path for one family/scope."""
    scope = _period_pca_scope_spec(rules, basis_scope)
    # The gradient basis keeps its historical name; the settled-endpoint one
    # carries the family's tag (long_delay_endpoint, long_stimulus_endpoint).
    method_suffix = ("" if normalize_method(method) == "gradient"
                     else f"_{settled_endpoint_tag(addtask)}")
    return (Path(save_dir)
            / f"{addtask}{method_suffix}_{_period_name(addtask)}_trajectory_pca"
              f"{scope['artifact_suffix']}_{aname}.pkl")


def _tracked_numpy(value):
    """Convert one tracked-state entry to a single NumPy array."""
    if isinstance(value, (list, tuple)):
        return np.concatenate([_tracked_numpy(v) for v in value], axis=-1)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _tracked_tensor(value):
    """One tracked-state entry as a single tensor, kept on its device."""
    if isinstance(value, (list, tuple)):
        return torch.cat([_tracked_tensor(v) for v in value], dim=-1)
    if torch.is_tensor(value):
        return value
    return torch.as_tensor(np.asarray(value))


def _pca_record(pca, n_samples, method):
    """Portable PCA parameters consumed by paper_plot.py (no sklearn pickle)."""
    return {
        "mean": np.asarray(pca.mean_, dtype=np.float32),
        "components": np.asarray(pca.components_, dtype=np.float32),
        "explained_variance": np.asarray(pca.explained_variance_, dtype=np.float32),
        "explained_variance_ratio": np.asarray(
            pca.explained_variance_ratio_, dtype=np.float32),
        "n_samples": int(n_samples),
        "method": str(method),
    }


def _aligned_period_window(rules, trials, period="delay1"):
    """Return the common scalar window of epoch `period` (``delay1``,
    ``stim1``, ``go1``) for aligned sibling trials."""
    if len(trials) != len(rules):
        raise ValueError(f"got {len(trials)} trial objects for {len(rules)} rules")
    windows = []
    for rule, trial in zip(rules, trials):
        if period not in trial.epochs:
            raise KeyError(f"{rule}: trial has no {period} epoch")
        start, stop = trial.epochs[period]
        if np.ndim(start) or np.ndim(stop):
            raise ValueError(f"{rule}: {period} must be a scalar aligned window, "
                             f"got {(start, stop)}")
        windows.append((int(start), int(stop)))
    if len(set(windows)) != 1:
        raise ValueError(f"sibling {period} windows are not aligned: "
                         f"{dict(zip(rules, windows))}")
    start, stop = windows[0]
    if stop <= start:
        raise ValueError(f"empty {period} window {windows[0]}")
    return start, stop


def _run_period_tracking_chunk(model, inputs, period_start, period_stop,
                              layer_index):
    """Run one GPU batch while retaining states only inside the period."""
    if not (0 <= period_start < period_stop <= inputs.shape[1]):
        raise ValueError(f"invalid period window {(period_start, period_stop)} "
                         f"for sequence length {inputs.shape[1]}")
    model.reset_state(B=inputs.shape[0])
    outputs, hidden_delay, modulation_delay = [], [], []
    with torch.no_grad():
        for seq_idx in range(inputs.shape[1]):
            track = period_start <= seq_idx < period_stop
            output, _, db = model.network_step(
                inputs[:, seq_idx, :],
                run_mode="track_states" if track else "minimal",
                seq_idx=seq_idx)
            outputs.append(output.detach().cpu())
            if track:
                hidden_delay.append(
                    np.asarray(_tracked_numpy(db[f"hidden{layer_index}"]),
                               dtype=np.float32))
                modulation_delay.append(
                    np.asarray(_tracked_numpy(db[f"M{layer_index}"]),
                               dtype=np.float32))
    return (
        torch.stack(outputs, dim=1),
        np.stack(hidden_delay, axis=1),
        np.stack(modulation_delay, axis=1),
    )


def _partial_fit_effective_modulation(pca, modulation, W,
                                      chunk_samples=128):
    """Incrementally fit W⊙M without materializing all flattened samples."""
    samples = modulation.reshape(-1, *modulation.shape[-2:])
    n_samples = int(samples.shape[0])
    n_components = int(pca.n_components)
    if n_samples < n_components:
        raise ValueError(f"PCA update has {n_samples} samples but needs at least "
                         f"{n_components}")
    chunk_samples = max(int(chunk_samples), n_components)
    start = 0
    n_chunks = 0
    while start < n_samples:
        remaining = n_samples - start
        stop = (n_samples if remaining <= chunk_samples + n_components - 1
                else start + chunk_samples)
        wm = (samples[start:stop] * W[None, :, :]).reshape(stop - start, -1)
        pca.partial_fit(wm)
        start = stop
        n_chunks += 1
    return n_chunks


def _write_effective_modulation(destination, start, modulation, W,
                                chunk_samples=128):
    """Write flattened W⊙M samples to a bounded-memory matrix or memmap."""
    samples = modulation.reshape(-1, *modulation.shape[-2:])
    chunk_samples = max(1, int(chunk_samples))
    for chunk_start in range(0, samples.shape[0], chunk_samples):
        chunk_stop = min(chunk_start + chunk_samples, samples.shape[0])
        destination[start + chunk_start:start + chunk_stop] = (
            samples[chunk_start:chunk_stop] * W[None, :, :]
        ).reshape(chunk_stop - chunk_start, -1)
    return int(samples.shape[0])


def _fit_randomized_pca(samples, n_components):
    """Fit one reproducible conventional PCA using randomized SVD."""
    pca = PCA(
        n_components=int(n_components), svd_solver="randomized",
        random_state=SIBLING_SETTLED_PCA_SEED, copy=True)
    pca.fit(samples)
    record = _pca_record(
        pca, samples.shape[0],
        f"PCA(svd_solver=randomized, random_state={SIBLING_SETTLED_PCA_SEED})")
    del pca
    gc.collect()
    return record


def stream_normal_period_analysis(
        aname, save_dir, addtask, rules, model, device,
        norm_input, norm_output, norm_mask, norm_trials, norm_task, W,
        layer_index=1, gpu_batch_size=SIBLING_NORMAL_GPU_BATCH_SIZE,
        pca_chunk_samples=128, n_components=6,
        pca_strategy="incremental", period="delay1"):
    """Evaluate normal trials and fit the requested PCA bases on `period`.

    Inputs, labels, and masks remain on CPU. Each configured trial batch is
    moved to the GPU, and only the hidden/M states of epoch `period`
    (``delay1``, ``stim1``, ``go1``) are copied back.
    ``incremental`` immediately updates bounded-memory IncrementalPCA models.
    ``randomized`` writes W⊙M to temporary memory-mapped matrices and fits one
    conventional PCA with randomized SVD; this avoids keeping the
    multi-gigabyte effective-modulation matrix in RAM.
    """
    period_start, period_stop = _aligned_period_window(rules, norm_trials, period)
    period_name = _period_name(addtask)
    task_idx = np.asarray(norm_task, dtype=int)
    n_trials = int(norm_input.shape[0])
    if task_idx.shape != (n_trials,):
        raise ValueError(f"{addtask}: {task_idx.size} task labels for "
                         f"{n_trials} trajectories")
    trial_counts = {rule: int(np.sum(task_idx == i))
                    for i, rule in enumerate(rules)}
    if any(count == 0 for count in trial_counts.values()):
        raise ValueError(f"{addtask}: missing normal trials: {trial_counts}")

    W = np.asarray(W, dtype=np.float32)
    n_components = int(n_components)
    if pca_strategy not in ("incremental", "randomized"):
        raise ValueError(f"unknown PCA strategy {pca_strategy!r}")

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    timepoints_per_trial = int(period_stop - period_start)
    fitters = {}
    sample_stores = {}
    temporary_store = None
    if pca_strategy == "incremental":
        for basis_scope in PERIOD_PCA_SCOPES:
            fitters[basis_scope] = {
                "hidden": IncrementalPCA(n_components=n_components),
                "fixed_WM": IncrementalPCA(n_components=n_components),
                "hidden_samples": 0,
                "wm_samples": 0,
                "wm_chunks": 0,
            }
    else:
        temporary_store = tempfile.TemporaryDirectory(
            prefix=f".{addtask}_pca_", dir=save_dir)
        temporary_root = Path(temporary_store.name)
        for basis_scope in PERIOD_PCA_SCOPES:
            scope = _period_pca_scope_spec(rules, basis_scope)
            n_scope_trials = sum(
                trial_counts[rules[index]]
                for index in scope["fit_rule_indices"])
            n_scope_samples = n_scope_trials * timepoints_per_trial
            wm_path = temporary_root / f"{basis_scope}_effective_modulation.dat"
            sample_stores[basis_scope] = {
                "hidden_chunks": [],
                "fixed_WM": np.memmap(
                    wm_path, mode="w+", dtype=np.float32,
                    shape=(n_scope_samples, W.size)),
                "offset": 0,
                "n_samples": n_scope_samples,
            }

    gpu_batch_size = max(1, int(gpu_batch_size))
    n_gpu_batches = (n_trials + gpu_batch_size - 1) // gpu_batch_size
    progress_every = max(1, n_gpu_batches // 20)
    acc_weighted = 0.0
    acc_count = 0
    task_acc_weighted = {i: 0.0 for i in range(len(rules))}
    task_acc_count = {i: 0 for i in range(len(rules))}
    preview_output = None

    for batch_number, start in enumerate(
            range(0, n_trials, gpu_batch_size), start=1):
        stop = min(start + gpu_batch_size, n_trials)
        input_cpu = norm_input[start:stop]
        output_cpu = norm_output[start:stop]
        mask_cpu = norm_mask[start:stop]
        input_device = input_cpu.to(device)
        predicted_cpu, hidden_delay, modulation_delay = _run_period_tracking_chunk(
            model, input_device, period_start, period_stop, layer_index)

        if preview_output is None:
            preview_output = predicted_cpu[:5].clone()

        predicted_device = predicted_cpu.to(device)
        output_device = output_cpu.to(device)
        mask_device = mask_cpu.to(device)
        acc, _ = model.compute_acc(
            predicted_device, output_device, mask_device, input_device,
            isvalid=True, mode=model.acc_measure)
        batch_n = stop - start
        acc_weighted += float(acc) * batch_n
        acc_count += batch_n

        batch_tasks = task_idx[start:stop]
        for task_i in range(len(rules)):
            selected = np.flatnonzero(batch_tasks == task_i)
            if selected.size == 0:
                continue
            selected_device = torch.as_tensor(selected, device=device)
            acc_i, _ = model.compute_acc(
                predicted_device.index_select(0, selected_device),
                output_device.index_select(0, selected_device),
                mask_device.index_select(0, selected_device),
                input_device.index_select(0, selected_device),
                isvalid=True, mode=model.acc_measure)
            task_acc_weighted[task_i] += float(acc_i) * selected.size
            task_acc_count[task_i] += int(selected.size)

        if tuple(modulation_delay.shape[-2:]) != tuple(W.shape):
            raise ValueError(f"{addtask}: streamed M/W shapes disagree: "
                             f"{modulation_delay.shape[-2:]} vs {W.shape}")
        for basis_scope in PERIOD_PCA_SCOPES:
            scope = _period_pca_scope_spec(rules, basis_scope)
            selected = np.isin(batch_tasks, scope["fit_rule_indices"])
            if not np.any(selected):
                continue
            if np.all(selected):
                hidden_selected = hidden_delay
                modulation_selected = modulation_delay
            else:
                hidden_selected = hidden_delay[selected]
                modulation_selected = modulation_delay[selected]
            hidden_samples = hidden_selected.reshape(
                -1, hidden_selected.shape[-1])
            if pca_strategy == "incremental":
                fitter = fitters[basis_scope]
                fitter["hidden"].partial_fit(hidden_samples)
                fitter["hidden_samples"] += int(hidden_samples.shape[0])
                fitter["wm_samples"] += int(
                    np.prod(modulation_selected.shape[:2]))
                fitter["wm_chunks"] += _partial_fit_effective_modulation(
                    fitter["fixed_WM"], modulation_selected, W,
                    chunk_samples=pca_chunk_samples)
            else:
                store = sample_stores[basis_scope]
                store["hidden_chunks"].append(
                    np.asarray(hidden_samples, dtype=np.float32).copy())
                written = _write_effective_modulation(
                    store["fixed_WM"], store["offset"],
                    modulation_selected, W, chunk_samples=pca_chunk_samples)
                store["offset"] += written

        del input_device, predicted_device, output_device, mask_device
        del predicted_cpu, hidden_delay, modulation_delay
        if (batch_number == 1 or batch_number == n_gpu_batches
                or batch_number % progress_every == 0):
            print(f"  [{addtask}/stream] GPU batch {batch_number}/"
                  f"{n_gpu_batches}; trials {start}:{stop}")

    for basis_scope in PERIOD_PCA_SCOPES:
        scope = _period_pca_scope_spec(rules, basis_scope, period)
        fit_rules = [rules[i] for i in scope["fit_rule_indices"]]
        fit_trial_counts = {rule: trial_counts[rule] for rule in fit_rules}
        if pca_strategy == "incremental":
            fitter = fitters[basis_scope]
            representations = {
                "fixed_hidden": _pca_record(
                    fitter["hidden"], fitter["hidden_samples"],
                    f"IncrementalPCA(gpu_batch_size={gpu_batch_size})"),
                "fixed_WM": _pca_record(
                    fitter["fixed_WM"], fitter["wm_samples"],
                    f"IncrementalPCA(chunk_samples={pca_chunk_samples}, "
                    f"gpu_batch_size={gpu_batch_size})"),
            }
            wm_samples = fitter["wm_samples"]
            fit_summary = f"PCA chunks={fitter['wm_chunks']}"
        else:
            store = sample_stores[basis_scope]
            if store["offset"] != store["n_samples"]:
                raise RuntimeError(
                    f"{addtask}/{basis_scope}: wrote {store['offset']} PCA "
                    f"samples, expected {store['n_samples']}")
            store["fixed_WM"].flush()
            hidden_samples = np.concatenate(store["hidden_chunks"], axis=0)
            representations = {
                "fixed_hidden": _fit_randomized_pca(hidden_samples, n_components),
                "fixed_WM": _fit_randomized_pca(store["fixed_WM"], n_components),
            }
            wm_samples = store["n_samples"]
            fit_summary = (
                f"randomized PCA random_state={SIBLING_SETTLED_PCA_SEED}")
        artifact = {
            "version": 4 if pca_strategy == "incremental" else 7,
            "aname": aname,
            "family": addtask,
            "rules": list(rules),
            "basis_scope": basis_scope,
            "fit_rules": fit_rules,
            "period": period,
            "period_window": (int(period_start), int(period_stop)),
            # Ring of the trials the basis was fitted on; the endpoints and
            # the sweep carry the same field and must agree with it.
            "stimulus_modality": family_stimulus_modality(addtask),
            "source": scope["source"],
            "trial_counts": trial_counts,
            "fit_trial_counts": fit_trial_counts,
            "timepoints_per_trial": timepoints_per_trial,
            "n_components": n_components,
            "gpu_batch_size": gpu_batch_size,
            "pca_strategy": pca_strategy,
            "representations": representations,
        }
        method = ("gradient" if pca_strategy == "incremental"
                  else "settled_endpoint")
        out_path = _period_pca_path(
            save_dir, aname, addtask, rules, basis_scope, method)
        with out_path.open("wb") as stream:
            pickle.dump(artifact, stream)
        print(f"  [{addtask}/{period_name}-pca/{basis_scope}] trials="
              f"{fit_trial_counts}, samples={wm_samples}, "
              f"GPU batch={gpu_batch_size}, {fit_summary}")
        print(f"  Saved {basis_scope} {period_name}-trajectory PCA basis: {out_path}")

    if temporary_store is not None:
        for store in sample_stores.values():
            store["fixed_WM"]._mmap.close()
        temporary_store.cleanup()

    per_task_acc = {
        rules[i]: task_acc_weighted[i] / task_acc_count[i]
        for i in range(len(rules))
    }
    return acc_weighted / acc_count, per_task_acc, preview_output


def _modulation_leak(model, layer_index):
    """1 - lambda of the plastic layer, the scale of its one-step residual."""
    return _decay_factor(model.mp_layers[layer_index - 1])[1]


def _rel_step_undamped(previous_M, M, leak):
    """Per-trial ||F(M) - M|| / ||M|| / (1 - lambda) from two consecutive steps
    under one input: the leak-normalized residual the gradient solver judges
    its fixed points by (`grad_fixed_points.convergence_from_rel_step`)."""
    n = M.shape[0]
    step = (M - previous_M).reshape(n, -1).norm(dim=1)
    size = previous_M.reshape(n, -1).norm(dim=1).clamp_min(1e-12)
    return (step / size).detach().cpu().numpy().astype(float) / float(leak)


def _settle_on_constant_input(model, constant_input, seq_idx, db, previous_M,
                              layer_index, leak, rel_tol_undamped,
                              max_settle_steps, on_step=None):
    """Keep stepping on the period's constant input until every trial is a
    fixed point.

    ``db`` holds the tracked states of the trial's last period step (sequence
    index ``seq_idx``) and ``previous_M`` the modulation one step earlier, so
    a batch that already meets the criterion settles in zero steps. Trials
    that converge early keep stepping with the rest, which leaves a fixed
    point in place. ``on_step(db)`` sees every settling step. Returns the
    last step's db, the per-trial normalized residual there, and the number
    of settling steps.
    """
    M = _tracked_tensor(db[f"M{layer_index}"]).clone()
    residual = _rel_step_undamped(previous_M, M, leak)
    n_steps = 0
    while np.any(residual > rel_tol_undamped) and n_steps < int(max_settle_steps):
        n_steps += 1
        _, _, db = model.network_step(
            constant_input, run_mode="track_states", seq_idx=seq_idx + n_steps)
        # Cloned so a model that updates its modulation in place cannot make
        # two consecutive states alias and fake a zero residual.
        previous_M, M = M, _tracked_tensor(db[f"M{layer_index}"]).clone()
        residual = _rel_step_undamped(previous_M, M, leak)
        if on_step is not None:
            on_step(db)
    return db, residual, n_steps


def _run_to_settled_endpoint(model, inputs, period_stop, layer_index, *, leak,
                             max_settle_steps,
                             rel_tol_undamped=DEFAULT_REL_TOL_UNDAMPED):
    """Run through the period, settle on its last input, and keep the end state.

    Only the last two period frames and the settling frames are tracked, and
    only the current and previous modulation are held, so memory does not
    grow with the period or the settling time. Returns (M, hidden, per-trial
    normalized residual, settling steps); see `_settle_on_constant_input`.
    """
    period_stop = int(period_stop)
    if not (2 <= period_stop <= inputs.shape[1]):
        raise ValueError(f"period stop {period_stop} outside sequence length "
                         f"{inputs.shape[1]}")
    model.reset_state(B=inputs.shape[0])
    db = previous_M = None
    with torch.no_grad():
        for seq_idx in range(period_stop):
            track = seq_idx >= period_stop - 2
            _, _, step_db = model.network_step(
                inputs[:, seq_idx, :],
                run_mode="track_states" if track else "minimal",
                seq_idx=seq_idx)
            if track:
                if db is not None:
                    previous_M = _tracked_tensor(db[f"M{layer_index}"]).clone()
                db = step_db
        db, residual, n_settle = _settle_on_constant_input(
            model, inputs[:, period_stop - 1, :], period_stop - 1, db, previous_M,
            layer_index, leak, rel_tol_undamped, max_settle_steps)
    modulation = _tracked_numpy(db[f"M{layer_index}"]).astype(
        np.float32, copy=True)
    hidden = _tracked_numpy(db[f"hidden{layer_index}"]).astype(
        np.float32, copy=True)
    return modulation, hidden, residual, n_settle


def _run_long_period_projected_trajectory(
        model, inputs, period_start, period_stop, layer_index, W, basis, *,
        leak, max_settle_steps, rel_tol_undamped=DEFAULT_REL_TOL_UNDAMPED,
        max_samples=SIBLING_LONG_PERIOD_TRAJECTORY_SAMPLES):
    """Run a long period, settle it, and keep six-PC trajectories plus the end.

    Every frame from period onset to the settled end is projected immediately
    on the compute device and only its six coordinates are copied to CPU, so
    memory does not scale as ``frames × batch × hidden × embedding``. The
    trajectory keeps ``max_samples`` frames evenly spaced over the whole span,
    so it ends on the settled endpoint. Returns (M, hidden, trajectories,
    sample indices, per-trial normalized residual, settling steps); sample
    indices past ``period_stop - 1`` are settling steps.
    """
    if not (0 <= period_start < period_stop - 1 < inputs.shape[1]):
        raise ValueError(f"invalid period window {(period_start, period_stop)} "
                         f"for sequence length {inputs.shape[1]}")

    projectors = {}
    for key in ("fixed_hidden", "fixed_WM"):
        record = basis.get("representations", {}).get(key)
        if record is None:
            raise KeyError(f"trajectory PCA basis has no {key!r}")
        mean = np.asarray(record["mean"], dtype=np.float32)
        components = np.asarray(record["components"], dtype=np.float32)[:6]
        if components.shape != (6, mean.size):
            raise ValueError(f"{key}: expected six PCA components, got "
                             f"{components.shape} for mean {mean.shape}")
        projectors[key] = (
            torch.as_tensor(mean, device=inputs.device),
            torch.as_tensor(components, device=inputs.device),
        )

    W_device = torch.as_tensor(
        np.asarray(W, dtype=np.float32), device=inputs.device)
    frames = {"fixed_hidden": [], "fixed_WM": []}

    def project(db):
        hidden_state = _tracked_tensor(db[f"hidden{layer_index}"]).to(inputs.device)
        modulation_state = _tracked_tensor(db[f"M{layer_index}"]).to(inputs.device)
        hidden_mean, hidden_components = projectors["fixed_hidden"]
        hidden_projection = (
            hidden_state.reshape(hidden_state.shape[0], -1) - hidden_mean
        ) @ hidden_components.T
        wm_mean, wm_components = projectors["fixed_WM"]
        effective = (modulation_state * W_device[None, :, :]).reshape(
            modulation_state.shape[0], -1)
        wm_projection = (effective - wm_mean) @ wm_components.T
        for key, projection in (("fixed_hidden", hidden_projection),
                                ("fixed_WM", wm_projection)):
            frames[key].append(projection.detach().cpu().numpy().astype(
                np.float32, copy=False))

    model.reset_state(B=inputs.shape[0])
    db = previous_M = None
    with torch.no_grad():
        for seq_idx in range(int(period_stop)):
            track = seq_idx >= period_start
            _, _, step_db = model.network_step(
                inputs[:, seq_idx, :],
                run_mode="track_states" if track else "minimal",
                seq_idx=seq_idx)
            if not track:
                continue
            project(step_db)
            if db is not None:
                previous_M = _tracked_tensor(db[f"M{layer_index}"]).clone()
            db = step_db
        db, residual, n_settle = _settle_on_constant_input(
            model, inputs[:, int(period_stop) - 1, :], int(period_stop) - 1, db,
            previous_M, layer_index, leak, rel_tol_undamped, max_settle_steps,
            on_step=project)

    n_frames = len(frames["fixed_hidden"])
    n_samples = min(max(2, int(max_samples)), n_frames)
    relative_indices = np.unique(np.rint(
        np.linspace(0, n_frames - 1, n_samples)).astype(int))
    projected = {key: np.stack(values, axis=1)[:, relative_indices]
                 for key, values in frames.items()}
    endpoint_M = _tracked_numpy(db[f"M{layer_index}"]).astype(
        np.float32, copy=True)
    endpoint_hidden = _tracked_numpy(db[f"hidden{layer_index}"]).astype(
        np.float32, copy=True)
    return (endpoint_M, endpoint_hidden, projected,
            period_start + relative_indices, residual, n_settle)


def _long_period_trials_per_rule(addtask):
    """Long-period trials per sibling rule: one per direction and magnitude
    level for a family with SIBLING_STIM_MAGNITUDES, else
    SIBLING_LONG_PERIOD_TRIALS_PER_RULE."""
    levels = SIBLING_STIM_MAGNITUDES.get(addtask)
    if levels is None:
        return SIBLING_LONG_PERIOD_TRIALS_PER_RULE
    return SIBLING_FP_N_STIM * len(levels)


def _stimulus_ring_channels(rule_inputs, fix_window, stim_window, rule):
    """(sin, cos) input channels of one rule's stimulus ring.

    They are the two channels that carry input during ``stim1`` and none
    during ``fix1`` across all of `rule_inputs` (trials, time, channels); with
    eight directions neither is silent in every trial, so both channels are
    read from the data rather than one channel plus the layout, as
    `grad_fixed_points.detect_stimulus_channels` must for its single trial."""
    (fix_on, fix_off), (stim_on, stim_off) = fix_window, stim_window
    during_stimulus = np.abs(rule_inputs[:, stim_on:stim_off]).max(axis=(0, 1))
    during_fixation = np.abs(rule_inputs[:, fix_on:fix_off]).max(axis=(0, 1))
    ring = np.flatnonzero((during_stimulus > 1e-6) & (during_fixation <= 1e-6))
    if ring.size != 2 or ring[1] != ring[0] + 1:
        raise ValueError(f"{rule}: expected one two-channel stimulus ring in "
                         f"stim1, found channels {ring.tolist()}")
    return int(ring[0]), int(ring[1])


def _apply_stimulus_magnitudes(inputs, trials, rules, task_idx,
                                          stim_idx, levels):
    """Give every direction of each rule one long-delay trial per magnitude.

    The DelayDM generator writes ``stim1`` as strength * (sin θ, cos θ) on the
    rule's stimulus ring (`mpn_tasks.Trial.add`), the strength drawn at random.
    Here a direction's trials, in trial order, take `levels` instead: during
    ``stim1`` the ring's two channels (`_stimulus_ring_channels`) are
    overwritten with level * (sin θ, cos θ), the input the generator writes
    for a stimulus of that strength. Each trial's generated ``stim1`` is first
    checked against its strength * (sin θ, cos θ), so a wrong ring raises
    instead of being overwritten. Later epochs (``stim2``, the response) are
    left as generated; a settled ``delay1`` endpoint never reaches them.
    ``inputs`` (trials, time, channels) is changed in place; returns each
    trial's magnitude.
    """
    levels = np.asarray(levels, dtype=float)
    stim_idx = np.asarray(stim_idx, dtype=int)
    task_idx = np.asarray(task_idx, dtype=int)
    magnitude = np.empty(stim_idx.size, dtype=float)
    for task, (rule, trial) in enumerate(zip(rules, trials)):
        members = np.flatnonzero(task_idx == task)
        fix_on, fix_off = trial.epochs["fix1"]
        stim_on, stim_off = trial.epochs["stim1"]
        if any(np.ndim(edge) for edge in (fix_on, fix_off, stim_on, stim_off)):
            raise ValueError(f"{rule}: magnitude levels need aligned scalar "
                             "fix1 and stim1 windows")
        fix_on = 0 if fix_on is None else int(fix_on)
        stim_on, stim_off = int(stim_on), int(stim_off)
        rows = torch.as_tensor(members)
        ring = _stimulus_ring_channels(
            inputs[rows].detach().cpu().numpy(), (fix_on, int(fix_off)),
            (stim_on, stim_off), rule)

        stim = stim_idx[members]
        angles = 2 * np.pi * stim / SIBLING_FP_N_STIM
        direction = np.stack([np.sin(angles), np.cos(angles)], axis=1)
        strengths = np.asarray(trial.meta["stim1_strs"], dtype=float).reshape(-1)
        generated = inputs[rows, stim_on:stim_off][:, :, list(ring)]
        if not np.allclose(generated.detach().cpu().numpy(),
                           (strengths[:, None] * direction)[:, None, :],
                           atol=1e-5):
            raise ValueError(f"{rule}: stim1 channels {ring} do not hold the "
                             "generated strength * (sin, cos)")

        for d in np.unique(stim):
            same_direction = members[stim == d]
            if same_direction.size != levels.size:
                raise ValueError(f"{rule}: direction {d} has "
                                 f"{same_direction.size} long-delay trials for "
                                 f"{levels.size} magnitude levels")
            magnitude[same_direction] = levels
        values = torch.as_tensor(magnitude[members][:, None] * direction,
                                 dtype=inputs.dtype)
        for column, channel in enumerate(ring):
            inputs[rows, stim_on:stim_off, channel] = (
                values[:, column:column + 1].expand(-1, stim_off - stim_on))
    return magnitude


def _apply_balanced_stimulus_directions(inputs, trials, rules, task_idx,
                                        n_stim=SIBLING_FP_N_STIM, period="stim1"):
    """Give each rule's long-period trials the native directions in turn.

    The MemoryPro/MemoryAnti and DelayPro/DelayAnti generators draw one
    continuous direction per trial at random. Here trial i of a rule takes
    direction i mod `n_stim`: from the start of ``stim1`` to the end of epoch
    `period` (the family's period: ``stim1`` itself for MemoryPro/MemoryAnti;
    ``go1`` for DelayPro/DelayAnti, whose stimulus stays on through the
    response) the two channels of the stimulus ring
    (`_stimulus_ring_channels`) are overwritten with (sin θ, cos θ),
    θ = 2π k / n_stim, the unit-strength input the generator writes for that
    direction (`mpn_tasks.Trial.add`). Each trial's generated stimulus is
    first checked to be one constant unit vector on that ring over the whole
    of that window, whose angle is nearest the direction its metadata names,
    so a wrong ring or channel order, or a `period` in which the stimulus is
    off, raises instead of being overwritten. Both rules get the same
    directions in the same trial order, so a local trial index is a matched
    cross-task condition, and every direction has its opposite
    (k + n_stim / 2) among the trials. Later epochs are left as generated; an
    endpoint settled in `period` never reaches them. ``inputs`` (trials, time,
    channels) is changed in place; returns each trial's direction index.
    """
    task_idx = np.asarray(task_idx, dtype=int)
    stim_idx = np.empty(task_idx.size, dtype=int)
    for task, (rule, trial) in enumerate(zip(rules, trials)):
        members = np.flatnonzero(task_idx == task)
        if members.size == 0 or members.size % n_stim:
            raise ValueError(f"{rule}: {members.size} long-period trials cannot "
                             f"hold the {n_stim} directions equally often")
        if period not in trial.epochs:
            raise KeyError(f"{rule}: trial has no {period} epoch")
        fix_on, fix_off = trial.epochs["fix1"]
        stim_on, stim_off = trial.epochs["stim1"]
        # The stimulus is rewritten up to the end of the family's period.
        hold_off = trial.epochs[period][1]
        if any(np.ndim(edge) for edge in (fix_on, fix_off, stim_on, stim_off, hold_off)):
            raise ValueError(f"{rule}: balanced directions need aligned scalar "
                             f"fix1, stim1 and {period} windows")
        fix_on = 0 if fix_on is None else int(fix_on)
        stim_on, stim_off, hold_off = int(stim_on), int(stim_off), int(hold_off)
        rows = torch.as_tensor(members)
        ring = _stimulus_ring_channels(
            inputs[rows].detach().cpu().numpy(), (fix_on, int(fix_off)),
            (stim_on, stim_off), rule)

        generated = inputs[rows, stim_on:hold_off][:, :, list(ring)].detach().cpu().numpy()
        if not (np.allclose(generated, generated[:, :1], atol=1e-5)
                and np.allclose(np.linalg.norm(generated[:, 0], axis=1), 1.0, atol=1e-5)):
            raise ValueError(f"{rule}: stimulus channels {ring} do not hold one "
                             "constant unit-strength (sin, cos) per trial from "
                             f"stim1 to the end of {period}")
        angle = np.arctan2(generated[:, 0, 0], generated[:, 0, 1]) % (2 * np.pi)
        nearest = np.rint(angle / (2 * np.pi / n_stim)).astype(int) % n_stim
        named = np.asarray(trial.meta["stim1"], dtype=int).reshape(-1)
        if not np.array_equal(nearest, named):
            raise ValueError(f"{rule}: stimulus channels {ring} are not the "
                             "(sin, cos) of the generated directions")

        stim_idx[members] = np.arange(members.size) % n_stim
        angles = 2 * np.pi * stim_idx[members] / n_stim
        values = torch.as_tensor(np.stack([np.sin(angles), np.cos(angles)], axis=1),
                                 dtype=inputs.dtype)
        for column, channel in enumerate(ring):
            inputs[rows, stim_on:hold_off, channel] = (
                values[:, column:column + 1].expand(-1, hold_off - stim_on))
    return stim_idx


def _checked_direction_counts(addtask, rules, task_idx, stim_idx, n_trials_per_rule):
    """Per-rule counts of the trials' directions, required to be equal."""
    expected = int(n_trials_per_rule) // SIBLING_FP_N_STIM
    counts_by_rule = {}
    for task_i, rule in enumerate(rules):
        counts = np.bincount(stim_idx[task_idx == task_i], minlength=SIBLING_FP_N_STIM)
        if counts.size != SIBLING_FP_N_STIM or not np.all(counts == expected):
            raise ValueError(
                f"{rule}: unbalanced long-period directions {counts.tolist()}")
        counts_by_rule[rule] = counts.tolist()
    return counts_by_rule


def _period_fields(addtask, period_start, period_stop, dt):
    """The window of a family's long period as artifact fields: ``period``,
    ``period_window``, ``period_steps`` and ``period_ms`` for every family,
    with its pinned ``stimulus_modality`` (family_stimulus_modality), and for
    the delay families also the ``delay_*`` names their caches and readers
    have always used."""
    period = SIBLING_FAMILY_PERIOD[addtask]
    steps = int(period_stop - period_start)
    fields = {
        "period": period,
        # Ring of the first stimulus in every stage; None: fixed by the rules.
        "stimulus_modality": family_stimulus_modality(addtask),
        "long_period_setting": "long",
        "period_window": (int(period_start), int(period_stop)),
        "period_steps": steps,
        "period_ms": int(steps * dt),
    }
    if period == "delay1":
        fields.update({
            "long_delay_setting": "long",
            "delay_epoch": "delay1",
            "delay_window": fields["period_window"],
            "delay_steps": steps,
            "delay_ms": fields["period_ms"],
        })
    return fields


def _endpoint_period_fields(endpoints):
    """(window, steps, ms, settle ms, endpoint ms) of a settled-endpoint
    artifact's period. Delay-family artifacts written before the period_*
    fields existed carry only their delay_* names, and the earliest ones end
    with the trial's delay (no settling)."""
    def field(name, default=None):
        for key in (f"period_{name}", f"delay_{name}"):
            if key in endpoints:
                return endpoints[key]
        if default is None:
            raise KeyError(f"endpoint artifact has no period_{name}")
        return default

    period_ms = int(field("ms"))
    endpoint_ms = endpoints.get("endpoint_period_ms",
                                endpoints.get("endpoint_delay_ms", period_ms))
    return (tuple(field("window")), int(field("steps")), period_ms,
            int(endpoints.get("settle_ms", 0)), int(endpoint_ms))


def _readout_reference_fields(model, period_input, layer_index):
    """What the endpoints of a family settled in the response period are read
    against, as endpoint-artifact fields (`sibling_cohort.readout_statistics`
    turns them into statistics).

    In the response period the stimulus is still on and the hidden state is an
    instantaneous function of the input, so a direction lies at about the same
    place under the pro and the anti rule before any plasticity; the two
    references say how much of the settled geometry is that input drive, and
    where the opposite answers are written:

    - ``unmodulated_hidden`` (trials, hidden): the hidden response to
      `period_input`, the constant input the endpoints settled on, through the
      unmodulated weights. The state is reset first, so it is the response of
      a trial's first step, with the modulation at its start value (zero).
    - ``readout_weight`` (outputs, hidden) and ``readout_bias``, the network's
      readout, with ``readout_response_outputs``, the outputs that carry the
      answer: every output after the first, the fixation output
      (`mpn_tasks.Trial.add` writes the response to ``y[..., 1:]``). The row
      space of their weights is the part of the hidden state the answer is
      read from.
    """
    weight = _tracked_numpy(model.W_output).astype(np.float32, copy=True)
    bias = _tracked_numpy(model.b_output).astype(np.float32, copy=True)
    model.reset_state(B=period_input.shape[0])
    with torch.no_grad():
        _, _, db = model.network_step(period_input, run_mode="track_states", seq_idx=0)
    hidden = _tracked_numpy(db[f"hidden{layer_index}"]).astype(np.float32, copy=True)
    return {
        "unmodulated_hidden": hidden.reshape(hidden.shape[0], -1),
        "readout_weight": weight,
        "readout_bias": bias,
        "readout_response_outputs": list(range(1, weight.shape[0])),
    }


def extract_settled_endpoints(
        aname, save_dir, addtask, rules, model, device,
        converted_task_params, W, layer_index=1, n_trials_per_rule=None):
    """Settle generated long-period trials to their fixed points.

    This is deliberately a second method, not a replacement for the gradient
    solve: instead of optimizing for M* = F(M*), each trial runs through its
    family's lengthened period (SIBLING_FAMILY_PERIOD: ``delay1``, ``stim1``
    for MemoryPro/MemoryAnti, ``go1`` for DelayPro/DelayAnti) and then keeps
    stepping on that period's constant input until
    the leak-normalized residual meets the gradient solver's criterion
    (SIBLING_MAX_SETTLE_MS caps it; see that constant). Sibling
    rules are generated with aligned RNG state and equal local trial order, so
    ``condition_idx`` matches the same natural trial across the two rules.
    Full-dimensional state is retained only at the settled endpoint; up to 51
    frames from period onset to that endpoint are retained as compact six-PC
    trajectories. A family with SIBLING_STIM_MAGNITUDES (DelayDM)
    runs one trial per direction and level (`_long_period_trials_per_rule`,
    `_apply_stimulus_magnitudes`); ``n_trials_per_rule`` None
    takes that count. A family of SIBLING_BALANCED_DIRECTION_FAMILIES
    (MemoryPro/MemoryAnti, DelayPro/DelayAnti) has its trials' directions
    replaced by the native ones in turn (`_apply_balanced_stimulus_directions`).
    The family settled in the response period also saves the network's
    readout and the unmodulated response to the same input
    (`_readout_reference_fields`).
    """
    rules = list(rules)
    if n_trials_per_rule is None:
        n_trials_per_rule = _long_period_trials_per_rule(addtask)
    magnitude_levels = SIBLING_STIM_MAGNITUDES.get(addtask)
    period = SIBLING_FAMILY_PERIOD[addtask]
    tag = settled_endpoint_tag(addtask)
    tp = copy.deepcopy(converted_task_params)
    tp["rules"] = rules
    tp[_PERIOD_SPECS[period]["long_key"]] = "long"
    tp["hp"]["batch_size_train"] = int(n_trials_per_rule)
    data, extra = mpn_tasks.generate_trials_wrap(
        tp, int(n_trials_per_rule), rules=rules, mode_input="random",
        device="cpu", verbose=True, align_periods=True,
        balanced_stimulus_directions=(addtask == "delaydm1"))
    long_input = data[0]
    _, trials, _ = extra
    period_start, period_stop = _aligned_period_window(rules, trials, period)

    task_idx = np.asarray(
        helper.find_task(tp, long_input.detach().cpu().numpy(), 0), dtype=int)
    task_idx -= task_idx.min()
    expected = np.repeat(
        np.arange(len(rules), dtype=int), int(n_trials_per_rule))
    if not np.array_equal(task_idx, expected):
        raise ValueError(f"{addtask}: unexpected aligned sibling task order")

    stim_idx = np.concatenate([
        np.asarray(trial.meta["stim1"], dtype=int).reshape(-1)
        for trial in trials
    ])
    stimulus_magnitude = np.concatenate([
        np.asarray(
            trial.meta.get("stim1_strs", np.ones(int(n_trials_per_rule))),
            dtype=float).reshape(-1)
        for trial in trials
    ])
    condition_idx = np.tile(
        np.arange(int(n_trials_per_rule), dtype=int), len(rules))
    if not (stim_idx.size == stimulus_magnitude.size == task_idx.size):
        raise ValueError(
            f"{addtask}: endpoint metadata length does not match trial count")
    balanced = addtask == "delaydm1" or addtask in SIBLING_BALANCED_DIRECTION_FAMILIES
    if addtask in SIBLING_BALANCED_DIRECTION_FAMILIES:
        stim_idx = _apply_balanced_stimulus_directions(
            long_input, trials, rules, task_idx, period=period)
        stimulus_magnitude = np.ones(stim_idx.size, dtype=float)
    direction_counts = (_checked_direction_counts(
        addtask, rules, task_idx, stim_idx, n_trials_per_rule) if balanced else None)
    if magnitude_levels is not None:
        stimulus_magnitude = _apply_stimulus_magnitudes(
            long_input, trials, rules, task_idx, stim_idx, magnitude_levels)

    group_labels = None
    if addtask == "dmcgo":
        group_labels = _dmc_category_labels(task_idx, stim_idx)

    W = np.asarray(W, dtype=np.float32)
    long_input_device = long_input.to(device)
    basis_path = _period_pca_path(
        save_dir, aname, addtask, rules, "joint", "settled_endpoint")
    with basis_path.open("rb") as stream:
        trajectory_basis = pickle.load(stream)
    dt = tp["dt"]
    max_settle_steps = int(round(SIBLING_MAX_SETTLE_MS / dt))
    # One forward pass gives both the endpoint and its projected trajectory, so
    # the two always come from the same realization of any recurrent noise.
    (M, hidden, projected_trajectories, trajectory_sample_indices,
     rel_step_undamped, n_settle) = _run_long_period_projected_trajectory(
        model, long_input_device, period_start, period_stop, layer_index,
        W, trajectory_basis, leak=_modulation_leak(model, layer_index),
        max_settle_steps=max_settle_steps)
    if tuple(M.shape[-2:]) != tuple(W.shape):
        raise ValueError(f"{addtask}: endpoint M/W shapes disagree: "
                         f"{M.shape[-2:]} vs {W.shape}")
    effective_M = (M * W[None, :, :]).astype(np.float32, copy=False)
    is_fixed = rel_step_undamped <= DEFAULT_REL_TOL_UNDAMPED
    period_steps = int(period_stop - period_start)
    trajectory_steps = np.asarray(trajectory_sample_indices - period_start, dtype=int)

    artifact = {
        # Version 4: DelayDM trials at fixed magnitude levels, one per direction.
        # The period_* fields (and the MemoryPro/MemoryAnti stimulus family
        # and the DelayPro/DelayAnti response family, with its readout
        # reference fields below) were added without changing the delay
        # families' fields.
        "version": 4,
        "method": tag,
        "aname": aname,
        "family": addtask,
        "task_names": rules,
        **_period_fields(addtask, period_start, period_stop, dt),
        "period_endpoint_index": int(period_stop - 1 + n_settle),
        # Settling after the trial's own period, on the period's constant input.
        "settle_steps": int(n_settle),
        "settle_ms": int(n_settle * dt),
        "max_settle_ms": int(max_settle_steps * dt),
        "endpoint_period_ms": int((period_steps + n_settle) * dt),
        "trajectory_period_steps": trajectory_steps,
        "rel_step_undamped": rel_step_undamped,
        "is_fixed": is_fixed,
        "rel_tol_undamped": float(DEFAULT_REL_TOL_UNDAMPED),
        "trajectory_basis_scope": "joint",
        "trajectory_pca_source": str(basis_path),
        "trajectory_sample_indices": np.asarray(
            trajectory_sample_indices, dtype=int),
        "trajectory_time_ms": np.asarray(trajectory_steps * dt, dtype=int),
        "task_idx": task_idx,
        "condition_idx": condition_idx,
        "stim_idx": stim_idx,
        "stimulus_magnitude": stimulus_magnitude,
        # None: the generator's own magnitudes (random for DelayDM, 1 for DMC,
        # MemoryPro/MemoryAnti and DelayPro/DelayAnti).
        "stimulus_magnitude_levels": (None if magnitude_levels is None
                                      else [float(v) for v in magnitude_levels]),
        "balanced_stimulus_directions": balanced,
        "representations": {
            "fixed_M": M,
            "fixed_WM": effective_M,
            "fixed_hidden": hidden,
        },
        "projected_trajectories": projected_trajectories,
    }
    if SIBLING_FAMILY_PERIOD[addtask] == "delay1":
        artifact.update({
            "delay_endpoint_index": artifact["period_endpoint_index"],
            "endpoint_delay_ms": artifact["endpoint_period_ms"],
            "trajectory_delay_steps": trajectory_steps,
        })
    if direction_counts is not None:
        artifact["direction_counts"] = direction_counts
    if addtask == "dmcgo":
        artifact["group_labels"] = group_labels
    if period == "go1":
        # The answer is being given: keep what the endpoints are read against.
        artifact.update(_readout_reference_fields(
            model, long_input_device[:, period_stop - 1, :], layer_index))

    out_path = Path(save_dir) / f"{addtask}_{tag}s_{aname}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(artifact, f)
    period_name = _period_name(addtask)
    print(f"  [{addtask}/{tag}] saved {task_idx.size} endpoints "
          f"and {trajectory_sample_indices.size}-step projected trajectories: "
          f"{artifact['period_ms']} ms {period_name} + {artifact['settle_ms']} ms "
          f"settling, {int(is_fixed.sum())}/{is_fixed.size} fixed (max "
          f"normalized residual {rel_step_undamped.max():.2e}): {out_path}")
    if not is_fixed.all():
        print(f"  WARNING [{addtask}/{tag}] "
              f"{int((~is_fixed).sum())} endpoints still above the fixed-point "
              f"criterion after the {artifact['max_settle_ms']} ms settling cap.")
    del long_input_device, long_input, data
    return out_path


_FIXED_POINT_REPS = (("hidden", "fixed_hidden"),
                     ("e_modulation", "fixed_WM"))


def save_settled_endpoint_pc_projections(
        aname, save_dir, addtask, rules, endpoint_path,
        basis_scope="joint"):
    """Project settled endpoints through a saved trajectory-PCA basis.

    Endpoint coordinates are produced for every requested basis. Compact period
    trajectories are attached only when their online projection basis matches
    ``basis_scope``; currently they are sampled in the joint sibling basis.
    """
    save_dir = Path(save_dir)
    scope = _period_pca_scope_spec(rules, basis_scope)
    artifact_suffix = scope["artifact_suffix"]
    tag = settled_endpoint_tag(addtask)
    is_delay = SIBLING_FAMILY_PERIOD[addtask] == "delay1"
    basis_path = _period_pca_path(
        save_dir, aname, addtask, rules, basis_scope,
        "settled_endpoint")
    with open(basis_path, "rb") as f:
        basis = pickle.load(f)
    with open(endpoint_path, "rb") as f:
        endpoints = pickle.load(f)
    if endpoints.get("method") != tag:
        raise ValueError(f"{endpoint_path}: not a {tag} artifact")
    (period_window, period_steps, period_ms, settle_ms,
     endpoint_period_ms) = _endpoint_period_fields(endpoints)
    if list(endpoints.get("task_names", [])) != list(rules):
        raise ValueError(f"{endpoint_path}: expected rules {rules}, got "
                         f"{endpoints.get('task_names')}")

    out = {
        "version": 3,
        "method": tag,
        "aname": aname,
        "family": addtask,
        "task_names": list(rules),
        "basis_scope": basis_scope,
        "pca_source": str(basis_path),
        "endpoint_source": str(endpoint_path),
        "period": SIBLING_FAMILY_PERIOD[addtask],
        "period_window": period_window,
        "period_steps": period_steps,
        "period_ms": period_ms,
        "settle_ms": settle_ms,
        "endpoint_period_ms": endpoint_period_ms,
        "n_components": 6,
        "representations": {},
    }
    if is_delay:
        # The names the delay families' projections have always carried.
        out.update({
            "delay_window": out["period_window"],
            "delay_steps": out["period_steps"],
            "delay_ms": out["period_ms"],
            "endpoint_delay_ms": out["endpoint_period_ms"],
        })
    for plot_name, endpoint_key in _FIXED_POINT_REPS:
        record = basis["representations"][endpoint_key]
        mean = np.asarray(record["mean"], dtype=float)
        components = np.asarray(record["components"], dtype=float)[:6]
        values = np.asarray(
            endpoints["representations"][endpoint_key], dtype=float)
        values = values.reshape(values.shape[0], -1)
        if values.shape[1] != mean.size or components.shape != (6, mean.size):
            raise ValueError(f"{addtask}/{plot_name}: endpoint/PCA dimensions "
                             f"disagree ({values.shape[1]}, {components.shape}, "
                             f"mean={mean.size})")
        rep_out = {
            "proj": np.asarray((values - mean) @ components.T, dtype=np.float32),
            "task_idx": np.asarray(endpoints["task_idx"], dtype=int),
            "condition_idx": np.asarray(endpoints["condition_idx"], dtype=int),
            "stim_idx": np.asarray(endpoints["stim_idx"], dtype=int),
            "stimulus_magnitude": np.asarray(
                endpoints["stimulus_magnitude"], dtype=float),
            "task_names": list(rules),
            "explained_variance_ratio": np.asarray(
                record.get("explained_variance_ratio", []), dtype=float)[:6],
        }
        for optional in ("is_fixed", "rel_step_undamped"):
            if optional in endpoints:
                rep_out[optional] = np.asarray(endpoints[optional])
        if (basis_scope == endpoints.get("trajectory_basis_scope")
                and endpoint_key in endpoints.get("projected_trajectories", {})):
            trajectory = np.asarray(
                endpoints["projected_trajectories"][endpoint_key],
                dtype=np.float32)
            if (trajectory.ndim != 3
                    or trajectory.shape[0] != values.shape[0]
                    or trajectory.shape[2] != 6):
                raise ValueError(f"{addtask}/{plot_name}: invalid projected "
                                 f"trajectory shape {trajectory.shape}")
            rep_out["trajectory_proj"] = trajectory
            rep_out["trajectory_sample_indices"] = np.asarray(
                endpoints["trajectory_sample_indices"], dtype=int)
            rep_out["trajectory_period_steps"] = np.asarray(
                endpoints.get("trajectory_period_steps",
                              endpoints.get("trajectory_delay_steps")), dtype=int)
            if is_delay:
                rep_out["trajectory_delay_steps"] = rep_out["trajectory_period_steps"]
            rep_out["trajectory_time_ms"] = np.asarray(
                endpoints["trajectory_time_ms"], dtype=int)
        if addtask == "dmcgo" and "group_labels" in endpoints:
            rep_out["group_labels"] = np.asarray(endpoints["group_labels"])
        gallery_suffix = f"_{tag}{artifact_suffix}"
        rep_out["gallery_path"] = str(_save_pc_pair_gallery(
            save_dir, aname, addtask, gallery_suffix, basis_scope,
            plot_name, rep_out))
        out["representations"][plot_name] = rep_out

    out_path = (save_dir
                / f"{addtask}_{tag}_pc_projections"
                  f"{artifact_suffix}_{aname}.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(out, f)
    print(f"  Saved {basis_scope} {addtask} {tag} projections: "
          f"{out_path}")
    return out_path


def _load_fixed_point_rules(aname, save_dir, rules):
    """Load sibling-rule fixed-point pickles in one shared, validated order."""
    per_rule = []
    for rule in rules:
        path = Path(save_dir) / f"fixed_points_grad_{aname}_{rule}.pkl"
        if not path.exists():
            raise FileNotFoundError(path)
        with open(path, "rb") as f:
            per_rule.append((rule, pickle.load(f)))
    return per_rule


def _stimulus_color(stim, n_stim):
    """Match paper_plot.py's red-to-purple circular-stimulus color ramp."""
    frac = (int(stim) % n_stim) / max(n_stim - 1, 1)
    return mpl.colors.hsv_to_rgb((0.83 * frac, 0.85, 0.9))


def _adaptive_limits(xy, padding=0.10):
    """Independent x/y limits from the joint extent of all displayed points."""
    xy = np.asarray(xy, dtype=float)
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


def _save_pc_pair_gallery(save_dir, aname, addtask, artifact_suffix,
                          basis_scope, plot_name, entry):
    """Draw all 15 pairwise views of a six-PC fixed-point projection.

    The gallery itself computes no score, highlights no panel, and writes no
    selected-plane metadata. ``paper_plot.py`` uses an explicit plane for the
    gradient method and, for settled endpoints, the pair that best
    separates the fixed points (``core.sibling_geometry``: stimulus directions
    for DelayDM, response categories for DMC) or, for the pro / anti families
    (MemoryPro/MemoryAnti, DelayPro/DelayAnti), the pair along which the
    endpoints spread most.
    """
    proj = np.asarray(entry["proj"], dtype=float)
    if proj.ndim != 2 or proj.shape[1] != 6:
        raise ValueError(f"{addtask}/{basis_scope}/{plot_name}: gallery expects "
                         f"six PCs, got {proj.shape}")
    task_idx = np.asarray(entry["task_idx"], dtype=int)
    stim_idx = np.asarray(entry["stim_idx"], dtype=int)
    # Gradient fixed points and settled long-delay endpoints carry a
    # convergence mask (hollow = still above the residual criterion). Endpoint
    # caches written before settling have none and draw every point filled.
    is_fixed = np.asarray(
        entry.get("is_fixed", np.ones(proj.shape[0], dtype=bool)), dtype=bool)
    task_names = list(entry["task_names"])
    n_stim = int(stim_idx.max()) + 1
    evr = np.asarray(entry.get("explained_variance_ratio", []), dtype=float)
    pairs = [(x, y) for x in range(6) for y in range(x + 1, 6)]
    markers = ("s", "^")

    fig, axs = plt.subplots(3, 5, figsize=(13.5, 8.2), squeeze=False)
    for ax, (pc_x, pc_y) in zip(axs.flat, pairs):
        for task, rule in enumerate(task_names):
            sel_task = task_idx == task
            for stim in np.unique(stim_idx[sel_task]):
                sel = sel_task & (stim_idx == stim)
                color = _stimulus_color(stim, n_stim)
                good = sel & is_fixed
                bad = sel & ~is_fixed
                if np.any(good):
                    ax.scatter(proj[good, pc_x], proj[good, pc_y],
                               color=color, edgecolor="none", linewidth=0,
                               marker=markers[task % len(markers)], s=25,
                               zorder=2)
                if np.any(bad):
                    ax.scatter(proj[bad, pc_x], proj[bad, pc_y],
                               color="none", edgecolor=color, linewidth=0.9,
                               marker=markers[task % len(markers)], s=25,
                               zorder=2)

        xlim, ylim = _adaptive_limits(proj[:, [pc_x, pc_y]])
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        x_var = f" ({100 * evr[pc_x]:.1f}%)" if evr.size > pc_x else ""
        y_var = f" ({100 * evr[pc_y]:.1f}%)" if evr.size > pc_y else ""
        ax.set_xlabel(f"PC{pc_x + 1}{x_var}", fontsize=7)
        ax.set_ylabel(f"PC{pc_y + 1}{y_var}", fontsize=7)
        ax.tick_params(labelsize=6, length=2)
        ax.spines[["top", "right"]].set_visible(False)

    handles = [plt.Line2D([], [], marker=markers[t % len(markers)],
                          color="0.3", linestyle="", markersize=5, label=rule)
               for t, rule in enumerate(task_names)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965),
               ncol=len(handles), frameon=True, fontsize=8)
    fig.suptitle(f"{addtask} | {basis_scope} {_period_name(addtask)} PCA | {plot_name} | "
                 "all 15 PC pairs (selection deferred to paper_plot)", fontsize=12,
                 y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = (Path(save_dir)
            / f"{addtask}_{_period_name(addtask)}_pc_gallery{artifact_suffix}"
              f"_{plot_name}_{aname}.png")
    fig.savefig(path, dpi=250)
    plt.close(fig)
    print(f"  Saved 15-pair PC gallery: {path}")
    return path


def save_sibling_fixed_point_pc_projections(
        aname, save_dir, addtask, rules, probe="longdelay", basis_scope="joint"):
    """Save one sibling family's fixed points in a six-PC trajectory basis.

    This upstream step deliberately makes no two-dimensional plane choice and
    computes no alignment score. The stored six-dimensional coordinates contain
    every possible PC-pair projection; paper_plot.py selects a pair explicitly.
    DMC category labels are included as metadata without scoring their separation.
    """
    if addtask not in ("delaydm1", "dmcgo"):
        raise ValueError("six-PC projection is defined for delayDM and DMC")
    if len(rules) != 2:
        raise ValueError(f"expected two sibling rules, got {rules}")

    save_dir = Path(save_dir)
    scope = _period_pca_scope_spec(rules, basis_scope)
    artifact_suffix = scope["artifact_suffix"]
    basis_path = _period_pca_path(
        save_dir, aname, addtask, rules, basis_scope, "gradient")
    with open(basis_path, "rb") as f:
        basis_artifact = pickle.load(f)
    if basis_artifact.get("basis_scope") != basis_scope:
        raise ValueError(f"{basis_path}: expected basis_scope={basis_scope!r}, "
                         f"got {basis_artifact.get('basis_scope')!r}")
    if list(basis_artifact.get("rules", [])) != list(rules):
        raise ValueError(f"{basis_path}: expected rules {rules}, got "
                         f"{basis_artifact.get('rules')}")

    per_rule = _load_fixed_point_rules(aname, save_dir, rules)

    out = {
        "version": 2,
        "aname": aname,
        "family": addtask,
        "task_names": list(rules),
        "probe": probe,
        "basis_scope": basis_scope,
        "pca_source": str(basis_path),
        "pca_fit_source": basis_artifact["source"],
        "n_components": 6,
        "available_pc_pairs": [(x + 1, y + 1)
                               for x in range(6) for y in range(x + 1, 6)],
        "representations": {},
    }
    for plot_name, fp_key in _FIXED_POINT_REPS:
        record = basis_artifact.get("representations", {}).get(fp_key)
        if record is None:
            raise KeyError(f"{basis_path}: missing PCA representation {fp_key!r}")
        mean = np.asarray(record["mean"], dtype=float)
        components = np.asarray(record["components"], dtype=float)
        if components.ndim != 2 or components.shape[0] < 6:
            raise ValueError(f"{basis_path}: {fp_key} needs >=6 trajectory PCs, "
                             f"got {components.shape}")
        components = components[:6]

        projected, task_labels, stim_labels = [], [], []
        magnitude_labels, fixed_labels = [], []
        for task, (rule, data) in enumerate(per_rule):
            entry = data.get("results", {}).get(probe)
            if entry is None or entry.get(fp_key) is None:
                raise KeyError(f"{rule}: missing {probe!r}/{fp_key!r}")
            values = np.asarray(entry[fp_key], dtype=float)
            values = values.reshape(values.shape[0], -1)
            if values.shape[1] != mean.size:
                raise ValueError(f"{rule}/{fp_key}: {values.shape[1]} features, "
                                 f"trajectory PCA expects {mean.size}")
            projected.append((values - mean) @ components.T)
            stim = np.asarray(entry["stim"], dtype=int)
            magnitude = np.asarray(
                entry.get("stimulus_magnitude", np.ones(stim.size)), dtype=float)
            if magnitude.shape != stim.shape:
                raise ValueError(f"{rule}: stimulus_magnitude shape "
                                 f"{magnitude.shape} != stim shape {stim.shape}")
            task_labels.extend([task] * stim.size)
            stim_labels.extend(stim.tolist())
            magnitude_labels.extend(magnitude.tolist())
            fixed_labels.extend(np.asarray(
                entry.get("is_fixed", np.ones(stim.size, bool)), dtype=bool).tolist())

        proj = np.vstack(projected)
        task_idx = np.asarray(task_labels, dtype=int)
        stim_idx = np.asarray(stim_labels, dtype=int)
        stimulus_magnitude = np.asarray(magnitude_labels, dtype=float)
        is_fixed = np.asarray(fixed_labels, dtype=bool)
        rep_out = {
            "proj": np.asarray(proj, dtype=np.float32),
            "task_idx": task_idx,
            "stim_idx": stim_idx,
            "stimulus_magnitude": stimulus_magnitude,
            "is_fixed": is_fixed,
            "task_names": list(rules),
            "explained_variance_ratio": np.asarray(
                record.get("explained_variance_ratio", []), dtype=float)[:6],
        }
        if addtask == "dmcgo":
            rep_out["group_labels"] = _dmc_category_labels(task_idx, stim_idx)
        gallery_path = _save_pc_pair_gallery(
            save_dir, aname, addtask, artifact_suffix, basis_scope,
            plot_name, rep_out)
        rep_out["gallery_path"] = str(gallery_path)
        out["representations"][plot_name] = rep_out
        print(f"  [{addtask}/pc-projection/{basis_scope}] {plot_name}: saved "
              f"{proj.shape[0]} points in all six Delay PCs")

    out_path = (save_dir
                / f"{addtask}_delay_pc_projections{artifact_suffix}_{aname}.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(out, f)
    print(f"  Saved {basis_scope} {addtask} fixed-point PC projections: "
          f"{out_path}")
    return out_path


def _dmc_category_labels(task_idx, stim_idx):
    """DMC category label per fixed point or endpoint, pooled across the two rules.

    The split cuts across task and stimulus identity:
        Group A: task0 stim {0..n/2-1} + task1 stim {n/2..n-1}
        Group B: task0 stim {n/2..n-1} + task1 stim {0..n/2-1}
    Thus group A iff (task == 0) == (stim < n_stim/2). A plane that separates
    these groups would encode the remembered category as "what to respond
    to" rather than stimulus identity or task cue; whether the state itself
    does is the cohort question of sibling_cohort.py (category_axis_cosine),
    and on the L21e4 runs the two rules' category axes are orthogonal, so a
    plane picked for this split shows the labeling, not a shared code.

    n_stim is the generator's SIBLING_FP_N_STIM directions, not the largest
    index drawn: DMC trials draw their directions at random, so a sample can
    miss the top direction, and splitting at half its maximum would put
    direction 3 (0.80 pi, category 1) on the wrong side of the boundary.
    """
    n_stim = max(SIBLING_FP_N_STIM, int(np.max(stim_idx)) + 1)
    half = n_stim // 2
    return np.asarray([int((t == 0) == (a < half))
                       for t, a in zip(task_idx, stim_idx)], dtype=int)


# ═════════════════════════════════════════════════════════════════════════════
# Rule-cue interpolation between the two sibling rules
# ═════════════════════════════════════════════════════════════════════════════
# The multi-task counterpart of the two-task pro<->anti sweep. There the whole
# input of matched pro/anti trials was mixed, which amounts to mixing the cue
# because the stimulus was identical. The DelayDM siblings present their
# stimulus on different modalities, so mixing whole trials would also mix the
# stimulus; here only the two one-hot cue channels move, and the stimulus is
# held at the base rule's own trial.

def cue_interp_alphas(n_alpha):
    """``n_alpha + 1`` evenly spaced interpolation levels from 0 to 1."""
    n_alpha = int(n_alpha)
    if n_alpha < 1:
        raise ValueError("cue interpolation needs at least one interval")
    return np.linspace(0.0, 1.0, n_alpha + 1)


def cue_channel_indices(converted_task_params, rules):
    """Input channel of each rule's one-hot cue in the full multi-task layout.

    The trial generator writes rule ``r`` at ``hp['rule_start'] +
    hp['rules'].index(r)``, where ``hp['rules']`` is the network's complete
    rule list even when a caller restricts the generated rules. The sweep edits
    raw channels, so randomized inputs or stripped rule channels are refused.
    """
    hp = converted_task_params["hp"]
    if converted_task_params.get("randomize_inputs"):
        raise ValueError("cue interpolation needs raw (non-randomized) input "
                         "channels")
    if not hp.get("task_info", True):
        raise ValueError("cue interpolation needs the rule-cue channels "
                         "(task_info)")
    all_rules = list(hp["rules"])
    return tuple(int(hp["rule_start"]) + all_rules.index(rule)
                 for rule in rules)


def cue_interpolated_inputs(inputs, base_channel, target_channel, alpha,
                            strength=1.0):
    """``x + alpha * strength * (e_target - e_base)`` at every time step.

    Works on NumPy arrays and torch tensors alike and never modifies
    ``inputs``. At alpha = 0 the base rule's cue is intact; at alpha = 1 it has
    been handed entirely to the target rule, while every other channel,
    including the stimulus, is unchanged.
    """
    base_channel, target_channel = int(base_channel), int(target_channel)
    if base_channel == target_channel:
        raise ValueError("base and target cue channels must differ")
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    shift = float(alpha) * float(strength)
    shifted = inputs.clone() if torch.is_tensor(inputs) else np.array(
        inputs, copy=True)
    shifted[..., base_channel] = shifted[..., base_channel] - shift
    shifted[..., target_channel] = shifted[..., target_channel] + shift
    return shifted


def _check_cue_channels(inputs, base_channel, target_channel, base_rule,
                        target_rule, atol=1e-6):
    """Confirm the base cue is on (1) and the target cue off (0) throughout."""
    x = (inputs.detach().cpu().numpy() if torch.is_tensor(inputs)
         else np.asarray(inputs))
    base = x[..., base_channel]
    target = x[..., target_channel]
    if not np.allclose(base, 1.0, atol=atol):
        raise ValueError(
            f"{base_rule}: cue channel {base_channel} is not held at 1 in its "
            f"own trials (range {base.min():.3g}..{base.max():.3g})")
    if not np.allclose(target, 0.0, atol=atol):
        raise ValueError(
            f"{target_rule}: cue channel {target_channel} is not silent in "
            f"{base_rule} trials (range {target.min():.3g}..{target.max():.3g})")


def cue_interp_artifact_paths(save_dir, aname, addtask, method):
    """(sweep pickle, PC-projection pickle) for one family and method.

    The names carry the owning method's token so method-scoped cleanup keeps
    attributing them: the family's `settled_endpoint_tag`
    (``long_delay_endpoint``, ``long_stimulus_endpoint``,
    ``long_response_endpoint``) for the settled
    endpoints, and the gradient pair ``_cue_interp_fixed_points`` /
    ``_cue_interp_delay_pc_projections``.
    """
    save_dir = Path(save_dir)
    if normalize_method(method) == "settled_endpoint":
        tag = settled_endpoint_tag(addtask)
        return (
            save_dir / f"{addtask}_cue_interp_{tag}s_{aname}.pkl",
            save_dir / f"{addtask}_cue_interp_{tag}_pc_projections_{aname}.pkl",
        )
    return (
        save_dir / f"{addtask}_cue_interp_fixed_points_{aname}.pkl",
        save_dir / f"{addtask}_cue_interp_delay_pc_projections_{aname}.pkl",
    )


def _cue_interp_base_rules(addtask, rules, base_rules=None):
    """Validated base rules of one family (configured unless overridden)."""
    if base_rules is None:
        base_rules = SIBLING_CUE_INTERP_BASE_RULES[addtask]
    base_rules = tuple(base_rules)
    if not base_rules:
        raise ValueError(f"{addtask}: no base rules for the cue sweep")
    unknown = [rule for rule in base_rules if rule not in rules]
    if unknown:
        raise ValueError(f"{addtask}: base rules {unknown} are not in {rules}")
    if len(rules) != 2:
        raise ValueError(f"expected two sibling rules, got {rules}")
    return base_rules


def extract_cue_interp_settled_endpoints(
        aname, save_dir, addtask, rules, model, device,
        converted_task_params, W, layer_index=1,
        n_alpha=SIBLING_CUE_INTERP_N_ALPHA, n_trials_per_rule=None,
        base_rules=None):
    """Sweep the rule cue on long-period trials and keep each settled endpoint.

    Fresh long-period trials are generated for both rules with aligned RNG
    state, exactly as for the base endpoints (direction-balanced at the
    family's SIBLING_STIM_MAGNITUDES levels for DelayDM, random
    directions for DMC, the native directions in turn for
    MemoryPro/MemoryAnti and DelayPro/DelayAnti; ``n_trials_per_rule`` None takes
    `_long_period_trials_per_rule`), so alpha = 0 reruns the base endpoints'
    trials. For each base rule its own trials are rerun at
    every alpha with the cue shifted toward the sibling
    (`cue_interpolated_inputs`) and settled on that alpha's period input as the
    base endpoints are (SIBLING_MAX_SETTLE_MS); the full-dimensional
    W⊙M and hidden state there are kept per alpha, with each point's
    normalized residual and convergence flag. The network injects no noise,
    so consecutive alphas differ only in the cue.
    """
    rules = list(rules)
    base_rules = _cue_interp_base_rules(addtask, rules, base_rules)
    alphas = cue_interp_alphas(n_alpha)
    if n_trials_per_rule is None:
        n_trials_per_rule = _long_period_trials_per_rule(addtask)
    magnitude_levels = SIBLING_STIM_MAGNITUDES.get(addtask)
    period = SIBLING_FAMILY_PERIOD[addtask]
    tag = settled_endpoint_tag(addtask)
    tp = copy.deepcopy(converted_task_params)
    tp["rules"] = rules
    tp[_PERIOD_SPECS[period]["long_key"]] = "long"
    tp["hp"]["batch_size_train"] = int(n_trials_per_rule)
    data, extra = mpn_tasks.generate_trials_wrap(
        tp, int(n_trials_per_rule), rules=rules, mode_input="random",
        device="cpu", verbose=False, align_periods=True,
        balanced_stimulus_directions=(addtask == "delaydm1"))
    long_input = data[0]
    _, trials, _ = extra
    period_start, period_stop = _aligned_period_window(rules, trials, period)
    channels = cue_channel_indices(tp, rules)

    # The cue channels themselves say which rule each trial belongs to; the
    # generator emits the rules in order, n_trials_per_rule each.
    cue_values = long_input[:, 0, list(channels)].detach().cpu().numpy()
    task_idx = np.argmax(cue_values, axis=1)
    expected = np.repeat(np.arange(len(rules), dtype=int), int(n_trials_per_rule))
    if not np.array_equal(task_idx, expected):
        raise ValueError(f"{addtask}: unexpected aligned sibling task order")
    stim_idx = np.concatenate([
        np.asarray(trial.meta["stim1"], dtype=int).reshape(-1)
        for trial in trials
    ])
    stimulus_magnitude = np.concatenate([
        np.asarray(
            trial.meta.get("stim1_strs", np.ones(int(n_trials_per_rule))),
            dtype=float).reshape(-1)
        for trial in trials
    ])
    if not (stim_idx.size == stimulus_magnitude.size == task_idx.size):
        raise ValueError(
            f"{addtask}: cue-sweep metadata length does not match trial count")
    if addtask in SIBLING_BALANCED_DIRECTION_FAMILIES:
        stim_idx = _apply_balanced_stimulus_directions(
            long_input, trials, rules, task_idx, period=period)
        stimulus_magnitude = np.ones(stim_idx.size, dtype=float)
    if magnitude_levels is not None:
        stimulus_magnitude = _apply_stimulus_magnitudes(
            long_input, trials, rules, task_idx, stim_idx, magnitude_levels)

    W = np.asarray(W, dtype=np.float32)
    dt = tp["dt"]
    leak = _modulation_leak(model, layer_index)
    max_settle_steps = int(round(SIBLING_MAX_SETTLE_MS / dt))
    sweeps = {}
    for base_rule in base_rules:
        base = rules.index(base_rule)
        target_rule = rules[1 - base]
        selected = np.flatnonzero(task_idx == base)
        x_base = long_input[selected].to(device)
        _check_cue_channels(x_base, channels[base], channels[1 - base],
                            base_rule, target_rule)
        wm_by_alpha, hidden_by_alpha = [], []
        residual_by_alpha, settle_by_alpha = [], []
        for alpha in alphas:
            x_alpha = cue_interpolated_inputs(
                x_base, channels[base], channels[1 - base], alpha)
            M, hidden, residual, n_settle = _run_to_settled_endpoint(
                model, x_alpha, period_stop, layer_index, leak=leak,
                max_settle_steps=max_settle_steps)
            if tuple(M.shape[-2:]) != tuple(W.shape):
                raise ValueError(f"{addtask}: endpoint M/W shapes disagree: "
                                 f"{M.shape[-2:]} vs {W.shape}")
            wm_by_alpha.append(
                (M * W[None, :, :]).astype(np.float32, copy=False))
            hidden_by_alpha.append(np.asarray(hidden, dtype=np.float32))
            residual_by_alpha.append(residual)
            settle_by_alpha.append(n_settle)
            del x_alpha
        rel_step_undamped = np.stack(residual_by_alpha)       # (n_alpha, n_trials)
        is_fixed = rel_step_undamped <= DEFAULT_REL_TOL_UNDAMPED
        sweeps[base_rule] = {
            "target_rule": target_rule,
            "base_cue_channel": int(channels[base]),
            "target_cue_channel": int(channels[1 - base]),
            "trial_index": selected,
            "condition_idx": np.arange(selected.size, dtype=int),
            "stim_idx": stim_idx[selected],
            "stimulus_magnitude": stimulus_magnitude[selected],
            "representations": {
                # (n_alpha, n_trials, hidden, embed) and (n_alpha, n_trials, hidden)
                "fixed_WM": np.stack(wm_by_alpha),
                "fixed_hidden": np.stack(hidden_by_alpha),
            },
            "settle_ms": np.asarray(settle_by_alpha, dtype=int) * int(dt),
            "rel_step_undamped": rel_step_undamped,
            "is_fixed": is_fixed,
            "rel_tol_undamped": float(DEFAULT_REL_TOL_UNDAMPED),
        }
        print(f"  [{addtask}/cue-interp/{base_rule}] {alphas.size} alphas x "
              f"{selected.size} long-period trials, cue -> {target_rule}; "
              f"settled {min(settle_by_alpha) * dt}-{max(settle_by_alpha) * dt} "
              f"ms, {int(is_fixed.sum())}/{is_fixed.size} fixed")
        if not is_fixed.all():
            print(f"  WARNING [{addtask}/cue-interp/{base_rule}] "
                  f"{int((~is_fixed).sum())} endpoints still above the "
                  f"fixed-point criterion after the settling cap.")
        del x_base

    artifact = {
        # Version 3: DelayDM trials at fixed magnitude levels, one per direction.
        "version": 3,
        "kind": "cue_interp",
        "method": tag,
        "aname": aname,
        "family": addtask,
        "task_names": rules,
        "alphas": alphas,
        "base_rules": list(base_rules),
        "cue_channels": {rule: int(ch) for rule, ch in zip(rules, channels)},
        "cue_formula": "x_alpha = x_base + alpha * (e_target - e_base)",
        **_period_fields(addtask, period_start, period_stop, dt),
        # Each alpha settles for its own time (sweeps[...]["settle_ms"]).
        "max_settle_ms": int(max_settle_steps * dt),
        "rel_tol_undamped": float(DEFAULT_REL_TOL_UNDAMPED),
        "balanced_stimulus_directions": (
            addtask == "delaydm1" or addtask in SIBLING_BALANCED_DIRECTION_FAMILIES),
        "stimulus_magnitude_levels": (None if magnitude_levels is None
                                      else [float(v) for v in magnitude_levels]),
        "sweeps": sweeps,
    }
    out_path, _ = cue_interp_artifact_paths(
        save_dir, aname, addtask, "settled_endpoint")
    with open(out_path, "wb") as f:
        pickle.dump(artifact, f)
    print(f"  [{addtask}/cue-interp] saved {tag} sweep "
          f"({artifact['period_ms']} ms {_period_name(addtask)}, then settled): "
          f"{out_path}")
    del long_input, data
    return out_path


def solve_cue_interp_fixed_points(
        aname, save_dir, addtask, rules, model, device, cfg, W,
        layer_index=1, n_alpha=SIBLING_CUE_INTERP_N_ALPHA, base_rules=None,
        task_seed=0, steps=SIBLING_FIXED_POINT_STEPS, learning_rate=1e-3,
        loss_tol=1e-8, lbfgs_steps=SIBLING_CUE_INTERP_LBFGS_STEPS,
        rel_tol_undamped=DEFAULT_REL_TOL_UNDAMPED):
    """Solve delay fixed points M* = F(M*; x_alpha) along the rule-cue sweep.

    Each base rule reuses the dense-angle template of the per-rule gradient
    solve (`build_dense_stimulus_template`: same task seed, eight directions,
    the DelayDM magnitudes), one normal trial of the base rule replicated per
    stimulus condition. At every alpha the cue is shifted toward the sibling,
    the network is run to the end of ``delay1`` to seed the optimizer, and the
    fixed point is solved under that alpha's mid-delay input. Convergence uses
    the leak-normalized residual, as in the per-rule solve.
    """
    rules = list(rules)
    base_rules = _cue_interp_base_rules(addtask, rules, base_rules)
    alphas = cue_interp_alphas(n_alpha)
    W = np.asarray(W, dtype=np.float32)
    steps = int(steps)
    sweeps = {}
    cue_channels = None
    for base_rule in base_rules:
        base = rules.index(base_rule)
        target_rule = rules[1 - base]
        magnitudes = (DELAYDM_FP_STIM_MAGNITUDES
                      if base_rule in ("delaydm1", "delaydm2") else (1.0,))
        template = build_dense_stimulus_template(
            cfg, base_rule, task_seed, SIBLING_FP_N_STIM, magnitudes,
            device=device, periods=("longdelay",))
        batch = template["batch"]
        T = batch.shape[1]
        ps, pe = template["period_win"]["longdelay"]
        if not (0 <= ps < pe <= T):
            raise ValueError(f"{base_rule}: invalid delay1 window {(ps, pe)} "
                             f"for sequence length {T}")
        channels = cue_channel_indices(template["task_params"], rules)
        cue_channels = {rule: int(ch) for rule, ch in zip(rules, channels)}
        _check_cue_channels(batch, channels[base], channels[1 - base],
                            base_rule, target_rule)
        t_seed = min(pe - 1, T - 1)
        t_input = min((ps + pe) // 2, T - 1)
        n_points = int(batch.shape[0])
        print(f"  [{addtask}/cue-interp/{base_rule}] solving {n_points} fixed "
              f"points at {alphas.size} alphas (delay1 {ps}:{pe}, seed step "
              f"{t_seed}, input step {t_input}, cue -> {target_rule})")

        collected = {key: [] for key in (
            "fixed_WM", "fixed_hidden", "fixed_out_cos", "rel_step",
            "rel_step_undamped", "is_fixed")}
        rel_tol = None
        for alpha in alphas:
            x_alpha = cue_interpolated_inputs(
                batch, channels[base], channels[1 - base], alpha)
            x = torch.as_tensor(x_alpha, dtype=torch.float, device=device)
            _, _, db = model.iterate_sequence_batch(
                x, run_mode="track_states", save_to_cpu=True,
                detach_saved=True)
            init_M = np.asarray(db[f"M{layer_index}"])[:, t_seed, :, :]
            del db, x
            const_input = x_alpha[:, t_input, :]
            fixed_M, _, final_speeds = find_modulation_fixed_points(
                model, init_M, const_input, steps=steps,
                learningRate=learning_rate,
                printPeriod=max(steps // 20, 1), loss_tol=loss_tol,
                lbfgs_steps=int(lbfgs_steps), device=device)
            views = derive_fixed_point_views(
                model, fixed_M, const_input, final_speeds, W, device,
                rel_tol_undamped=rel_tol_undamped)
            rel_tol = float(views["rel_tol"])
            for key, values in collected.items():
                values.append(np.asarray(views[key]))
            print(f"  [{addtask}/cue-interp/{base_rule}] alpha={alpha:.2f}: "
                  f"{int(views['is_fixed'].sum())}/{n_points} converged "
                  f"(median normalized rel_step "
                  f"{np.median(views['rel_step_undamped']):.2e})")

        sweeps[base_rule] = {
            "target_rule": target_rule,
            "base_cue_channel": int(channels[base]),
            "target_cue_channel": int(channels[1 - base]),
            "stim_idx": np.asarray(template["stim"], dtype=int),
            "stimulus_angle": np.asarray(template["stimulus_angle"], dtype=float),
            "stimulus_magnitude": np.asarray(
                template["stimulus_magnitude"], dtype=float),
            "stim_channels": tuple(int(c) for c in template["stim_channels"]),
            "task_seed": int(task_seed),
            "period": (int(ps), int(pe)),
            "t_seed": int(t_seed),
            "t_input": int(t_input),
            "representations": {
                # (n_alpha, n_points, hidden, embed) and (n_alpha, n_points, hidden)
                "fixed_WM": np.stack(collected["fixed_WM"]).astype(np.float32),
                "fixed_hidden": np.stack(
                    collected["fixed_hidden"]).astype(np.float32),
            },
            "fixed_out_cos": np.stack(
                collected["fixed_out_cos"]).astype(np.float32),
            "rel_step": np.stack(collected["rel_step"]).astype(float),
            "rel_step_undamped": np.stack(
                collected["rel_step_undamped"]).astype(float),
            "is_fixed": np.stack(collected["is_fixed"]).astype(bool),
            "rel_tol": rel_tol,
            "rel_tol_undamped": float(rel_tol_undamped),
        }

    artifact = {
        "version": 1,
        "kind": "cue_interp",
        "method": "gradient",
        "aname": aname,
        "family": addtask,
        "task_names": rules,
        "alphas": alphas,
        "base_rules": list(base_rules),
        "cue_channels": cue_channels,
        "cue_formula": "x_alpha = x_base + alpha * (e_target - e_base)",
        "period": "longdelay",
        "n_interp": int(SIBLING_FP_N_STIM),
        "steps": steps,
        "learning_rate": float(learning_rate),
        "loss_tol": float(loss_tol),
        "lbfgs_steps": int(lbfgs_steps),
        "rel_tol_undamped": float(rel_tol_undamped),
        "sweeps": sweeps,
    }
    out_path, _ = cue_interp_artifact_paths(save_dir, aname, addtask, "gradient")
    with open(out_path, "wb") as f:
        pickle.dump(artifact, f)
    print(f"  [{addtask}/cue-interp] saved gradient fixed-point sweep: {out_path}")
    return out_path


def save_cue_interp_pc_projections(aname, save_dir, addtask, rules, sweep_path,
                                   method, basis_scope="joint"):
    """Project a rule-cue sweep through the method's saved period-PCA basis.

    Each base rule's ``(n_alpha, n_points, features)`` endpoints or fixed
    points become ``(n_alpha, n_points, 6)`` coordinates in the same joint
    basis the method's base figure uses, so the sweep can be drawn in any
    plane of that basis alongside the base figure. Convergence masks are
    carried along when the sweep has them (gradient fixed points, settled
    long-delay endpoints), and DMC sweeps
    record each base trial's memory cluster (``group_labels``). Nothing is
    refitted.
    """
    save_dir = Path(save_dir)
    rules = list(rules)
    # The artifacts name their method by the family's tag (settled endpoints)
    # or "gradient".
    method = (settled_endpoint_tag(addtask)
              if normalize_method(method) == "settled_endpoint" else "gradient")
    basis_path = _period_pca_path(
        save_dir, aname, addtask, rules, basis_scope,
        "gradient" if method == "gradient" else "settled_endpoint")
    with open(basis_path, "rb") as f:
        basis = pickle.load(f)
    with open(sweep_path, "rb") as f:
        sweep = pickle.load(f)
    if sweep.get("kind") != "cue_interp" or sweep.get("method") != method:
        raise ValueError(f"{sweep_path}: not a {method} rule-cue sweep")
    if list(sweep.get("task_names", [])) != rules:
        raise ValueError(f"{sweep_path}: expected rules {rules}, got "
                         f"{sweep.get('task_names')}")
    alphas = np.asarray(sweep["alphas"], dtype=float)

    out = {
        "version": 1,
        "kind": "cue_interp",
        "method": method,
        "aname": aname,
        "family": addtask,
        "task_names": rules,
        "basis_scope": basis_scope,
        "pca_source": str(basis_path),
        "sweep_source": str(sweep_path),
        "alphas": alphas,
        "base_rules": list(sweep["base_rules"]),
        "cue_channels": sweep.get("cue_channels"),
        "n_components": 6,
        "representations": {},
    }
    for plot_name, key in _FIXED_POINT_REPS:
        record = basis.get("representations", {}).get(key)
        if record is None:
            raise KeyError(f"{basis_path}: missing PCA representation {key!r}")
        mean = np.asarray(record["mean"], dtype=float)
        components = np.asarray(record["components"], dtype=float)
        if components.ndim != 2 or components.shape[0] < 6:
            raise ValueError(f"{basis_path}: {key} needs >=6 trajectory PCs, "
                             f"got {components.shape}")
        components = components[:6]
        rep_out = {
            "explained_variance_ratio": np.asarray(
                record.get("explained_variance_ratio", []), dtype=float)[:6],
            "sweeps": {},
        }
        for base_rule, entry in sweep["sweeps"].items():
            values = np.asarray(entry["representations"][key], dtype=float)
            if values.ndim < 3 or values.shape[0] != alphas.size:
                raise ValueError(
                    f"{addtask}/{base_rule}/{key}: expected (n_alpha, n_points, "
                    f"...) with {alphas.size} alphas, got {values.shape}")
            n_alpha, n_points = values.shape[:2]
            flat = values.reshape(n_alpha * n_points, -1)
            if flat.shape[1] != mean.size:
                raise ValueError(f"{addtask}/{base_rule}/{key}: {flat.shape[1]} "
                                 f"features, trajectory PCA expects {mean.size}")
            proj = ((flat - mean) @ components.T).reshape(n_alpha, n_points, 6)
            sweep_out = {
                "target_rule": entry["target_rule"],
                "proj": np.asarray(proj, dtype=np.float32),
                "stim_idx": np.asarray(entry["stim_idx"], dtype=int),
                "stimulus_magnitude": np.asarray(
                    entry["stimulus_magnitude"], dtype=float),
            }
            for optional in ("is_fixed", "rel_step_undamped", "rel_tol_undamped"):
                if optional in entry:
                    sweep_out[optional] = entry[optional]
            if addtask == "dmcgo":
                # The base trial's memory cluster (alpha = 0), as the plain
                # endpoint figure defines it; the sweep swaps it at alpha = 1.
                stim_idx = sweep_out["stim_idx"]
                sweep_out["group_labels"] = _dmc_category_labels(
                    np.full(stim_idx.size, rules.index(base_rule), dtype=int),
                    stim_idx)
            rep_out["sweeps"][base_rule] = sweep_out
            print(f"  [{addtask}/cue-interp/pc-projection] {plot_name}/"
                  f"{base_rule}: {n_alpha} alphas x {n_points} points in six "
                  f"{basis_scope} {_period_name(addtask)} PCs")
        out["representations"][plot_name] = rep_out

    _, out_path = cue_interp_artifact_paths(
        save_dir, aname, addtask,
        "gradient" if method == "gradient" else "settled_endpoint")
    with open(out_path, "wb") as f:
        pickle.dump(out, f)
    print(f"  Saved {basis_scope} {addtask} rule-cue sweep projections: {out_path}")
    return out_path


def build_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description=("Analyze the fixed-point geometry of a sibling-task pair "
                     "(DelayDM, DMC, MemoryPro/MemoryAnti, DelayPro/DelayAnti) "
                     "without running clustering or lesion experiments."))
    parser.add_argument("--seed", type=int, required=True,
                        help="Seed of the trained everything network (for example 749).")
    parser.add_argument("--feature", required=True,
                        help="Run feature token (for example L21e4).")
    parser.add_argument(
        "--families", nargs="+", required=True,
        choices=tuple(SIBLING_FAMILIES),
        help=("Sibling families to analyze. 'delaydm1' runs DelayDM1 and "
              "DelayDM2 and 'dmcgo' DMCGo and DMCNoGo, both in the memory "
              "delay; 'delaygo' runs MemoryPro and MemoryAnti in the stimulus "
              "period; 'fdgo' runs DelayPro and DelayAnti in the response "
              "period."))
    parser.add_argument(
        "--method", required=True, choices=SIBLING_METHOD_CHOICES,
        help=("Fixed-point method to run. 'gradient' runs the optimizer-based "
              "solver (delay families only); 'settled_endpoint' lengthens the "
              "family's period and keeps the trials on its input until they "
              "settle to a fixed point ('long_delay_endpoint' is its earlier "
              "name). Only the selected method is run."))
    add_allow_cpu_argument(parser)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    run_sibling_analysis(args.seed, args.feature, args.families, args.method,
                         allow_cpu=args.allow_cpu)


if __name__ == "__main__":
    main()
