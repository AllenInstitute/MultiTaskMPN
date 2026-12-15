"""Feasibility check, part 2 (study script of docs/two_task_rnn.md): hidden-state
fixed points of the two-task RNN, one solve per rule, and the two-task 3D figure.

The solver is one_task_rnn_analysis.solve_hidden_fixed_points, which builds its
trial template from the first rule of the run. Until it takes a `rule`
argument, the task generator is wrapped here so the template is drawn for the
rule being solved (the way grad_fixed_points.build_dense_stimulus_template
does for the MPN). The figure is drawn by paper_plot's own two-task renderer.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "one_task")
import one_task_rnn_analysis as rnn_analysis  # noqa: E402
import mpn_tasks  # noqa: E402
from fixed_point_pca import export_fixed_point_pca  # noqa: E402

RUN_DIR = Path("twotasks_rnn")
ANAME = sys.argv[1] if len(sys.argv) > 1 else "delaygofamily_seed7_rnnreg1e3+hidden200"
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
N_INTERP, REL_TOL = 64, 0.05

FIG_TAG = sys.argv[3] if len(sys.argv) > 3 else ""  # keeps one variant's figures apart

with open(RUN_DIR / f"param_{ANAME}_param.json") as f:
    cfg = json.load(f)
# The templates are drawn without input noise (the noisy variants train with sigma_x > 0).
cfg["task_params"]["sigma_x"] = 0.0
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
ckpt = torch.load(RUN_DIR / f"savednet_{ANAME}.pt", map_location="cpu", weights_only=False)
net = rnn_analysis._rebuild_rnn(ckpt["net_params"])
net.load_state_dict(ckpt["state_dict"])
net.to(device)
net.eval()
print(f"Loaded {type(net).__name__} on {device}; alpha {float(net.alpha):.2f}")

generate_trials = mpn_tasks.generate_trials_wrap
paths = []
for rule in cfg["task_params"]["rules"]:
    out_pkl = RUN_DIR / f"fixed_points_hidden_{ANAME}_{rule}.pkl"
    paths.append((rule, out_pkl))
    if out_pkl.exists():
        print(f"== {rule}: already solved")
        continue
    print(f"\n== solving rule {rule}", flush=True)

    def one_rule(task_params, n_batch, rules=None, _rule=rule, **kwargs):
        return generate_trials(task_params, n_batch, rules=[_rule], **kwargs)

    mpn_tasks.generate_trials_wrap = one_rule
    try:
        results, angles, selected_seed = rnn_analysis.solve_hidden_fixed_points(
            net, cfg, device, n_interp=N_INTERP, rel_tol=REL_TOL, n_seeds=N_SEEDS)
    finally:
        mpn_tasks.generate_trials_wrap = generate_trials
    with open(out_pkl, "wb") as f:
        pickle.dump({"aname": ANAME, "n_interp": N_INTERP, "rel_tol": REL_TOL,
                     "n_seeds": N_SEEDS, "selected_seed": int(selected_seed),
                     "rule": rule, "angles": np.asarray(angles, dtype=float),
                     "results": results}, f)
    print(f"Saved {out_pkl}", flush=True)
    export_fixed_point_pca(out_pkl)

for rule, path in paths:
    with open(path, "rb") as f:
        results = pickle.load(f)["results"]
    for name, entry in results.items():
        out = np.asarray(entry["hidden_out"], dtype=float)
        print(f"{rule:10s} {name:26s} fixed {int(np.sum(entry['is_fixed'])):3d}/"
              f"{len(entry['is_fixed'])}  spread {entry['across_angle_spread']:.3f}  "
              f"|output| max {np.abs(out).max():.2f}")

sys.path[:0] = [".", "figures"]  # paper_plot imports core.* from the repository root
import paper_plot  # noqa: E402

rule_data = paper_plot._load_two_task_grad_fp_rules(paths)
period, infix, pc_label = paper_plot._TWOTASK_FP_BASIS
reference = dict(rule_data)[paper_plot._TWOTASK_FP_BASIS_RULE]
basis = paper_plot._load_period_grad_fp_basis(reference, "fixed_hidden", period=period)
seed_tag = ANAME.split("_")[1]
for stem, render in (
        ("twotask_rnn_fixed_points_3d", paper_plot._render_two_task_grad_fp_3d_combined),
        ("twotask_rnn_fixed_points", paper_plot._render_two_task_grad_fp_2d_combined)):
    render(rule_data, "fixed_hidden",
           RUN_DIR / f"{stem}{FIG_TAG}_{seed_tag}_{infix}_hidden.png", basis, pc_label=pc_label)
