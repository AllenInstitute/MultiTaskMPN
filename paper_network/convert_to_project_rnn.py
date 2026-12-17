"""The paper's Fig. 2 network as a two-task RNN of this project.

Writes the published MemoryPro / MemoryAnti network of Driscoll et al. 2024 in
the layout the two-task RNN scripts read (twotasks_rnn/savednet_{name}.pt and
param_{name}_param.json), so two_task_rnn/rnn_two_task_fixed_points.py and
rnn_two_task_interp_fixed_points.py solve its hidden fixed points with the
solver and the settings of the RNNs trained here, and paper_plot.py draws them
(the twotask_driscoll_* figures).

The two networks have the same update, h <- 0.8 h + 0.2 softplus(W_in x +
W_rec h + b) from a zero state, and the same order of inputs (fixation, the
(sin, cos) of the two stimulus modalities, rule inputs) and outputs (fixation,
sin, cos). Only the rule inputs differ: the paper's network has 15, of which
the two of MemoryPro and MemoryAnti are kept.

Before anything is saved, the converted network is run on the paper's test
trials and compared with the NumPy copy of paper_network.py; the script stops
if the hidden states or the performance differ.

usage, from the repository root (the downloaded files are data, so run Python
isolated):
    python -I paper_network/convert_to_project_rnn.py MODEL_DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# `python -I` leaves the script folder off the path; two_task/ holds the settings
# of the two-task scripts and puts core/ on the path.
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "two_task")]
from paper_network import PaperNetwork, performance, rule_channel, test_trials  # noqa: E402
import two_task as mpn_script  # noqa: E402  -- the source of the settings
import helper  # noqa: E402
import mpn_tasks  # noqa: E402
import networks as nets  # noqa: E402

OUT_DIR = Path("twotasks_rnn")                 # networks of the two-task RNN study (gitignored)
TAG = "driscoll"                               # the run is named ..._rnndriscoll+hidden{units}
MAX_RELATIVE_DIFFERENCE = 1e-4                 # float32 copy against the float64 NumPy network


def project_settings(paper):
    """Settings of rnn_two_task_variant.py with the paper network's size, step and activation."""
    hyp_dict = mpn_script._hyp_dict(False)
    hyp_dict["chosen_network"] = "vanilla"
    hyp_dict["addon_name"] = f"rnn{TAG}+hidden{paper.n_rnn}"
    task_params, train_params, net_params = mpn_script.current_basic_params(hyp_dict)
    task_params["dt"] = int(paper.dt)
    net_params["n_neurons"] = [1, paper.n_rnn, 1]
    net_params["alpha"] = 1 - paper.alpha      # this project's alpha is the retention per step
    net_params["activation"] = paper.hp["activation"]
    net_params["output_bias"] = True
    return hyp_dict, task_params, train_params, net_params


def kept_inputs(paper, rules):
    """Input channels of the paper's network that the two-task layout has, in its order."""
    n_before_rules = int(paper.hp["rule_start"])
    if n_before_rules != 1 + int(paper.hp["num_ring"]) * int(paper.hp["n_eachring"]):
        raise ValueError("unexpected input layout before the rule inputs")
    return list(range(n_before_rules)) + [rule_channel(rule, paper.hp) for rule in rules]


def load_weights(net, paper, kept):
    """Copy the paper's weights into the project's RNN (its matrices are (to, from))."""
    weights = {"W_input": paper.w_in[kept].T, "W_rec": paper.w_rec.T, "b_hidden": paper.bias,
               "W_output": paper.w_out.T, "b_output": paper.b_out}
    state = net.state_dict()
    for name, value in weights.items():
        if tuple(state[name].shape) != value.shape:
            raise ValueError(f"{name}: {tuple(state[name].shape)} against {value.shape}")
        state[name] = torch.tensor(value, dtype=torch.float)
    net.load_state_dict(state)


def check_copy(net, paper, kept, rules):
    """Run both networks on the paper's test trials; stop if they differ."""
    dropped = [channel for channel in range(paper.n_input) if channel not in kept]
    for rule in rules:
        x, response_locs, _ = test_trials(rule, paper.hp)
        if np.any(x[:, :, dropped]):
            raise ValueError(f"{rule}: a dropped input channel is used")
        reference = paper.run(x)
        with torch.no_grad():
            output, _, tracked = net.iterate_sequence_batch(
                torch.as_tensor(x[:, :, kept], dtype=torch.float), run_mode="track_states",
                save_to_cpu=True, detach_saved=True)
        states = np.asarray(tracked["hidden"], dtype=float)
        difference = float(np.abs(states - reference).max() / np.abs(reference).max())
        perf = performance(np.asarray(output, dtype=float)[:, -1], response_locs)
        reference_perf = performance(paper.readout(reference[:, -1]), response_locs)
        print(f"{rule:10s} largest state difference / largest state {difference:.1e}, "
              f"performance {perf:.3f} (NumPy copy {reference_perf:.3f}), "
              f"mean h^2 {float(np.mean(reference ** 2)):.4f}")
        if difference > MAX_RELATIVE_DIFFERENCE or perf != reference_perf:
            sys.exit(f"{rule}: the converted network does not reproduce the NumPy copy")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model_dir", type=Path, help="folder with hp.json and model_params.npz")
    args = parser.parse_args()

    paper = PaperNetwork(args.model_dir)
    seed = int(paper.hp["seed"])
    hyp_dict, task_params, train_params, net_params = project_settings(paper)
    rules = task_params["rules"]
    if sorted(rules) != sorted(paper.hp["rules"]):
        raise ValueError(f"the paper's network was trained on {paper.hp['rules']}")
    kept = kept_inputs(paper, rules)
    aname = mpn_script.run_name(seed, hyp_dict)
    source = {"source": "Driscoll, Shenoy and Sussillo 2024, Fig. 2: published weights",
              "paper_network": args.model_dir.name, "kept_inputs": kept,
              "dt": paper.dt, "tau": float(paper.hp["tau"])}
    settings = json.dumps({"task_params": task_params, "train_params": train_params,
                           "net_params": net_params, "variant": source}, indent=4,
                          default=helper.as_jsonable)

    task_params, train_params, net_params = mpn_tasks.convert_and_init_multitask_params(
        (task_params, train_params, net_params))
    # convert_and_init_multitask_params sets tau = 200 ms and alpha = 1 - dt / 200; restore the paper's.
    net_params["tau"], net_params["alpha"] = float(paper.hp["tau"]), 1 - paper.alpha
    task_params["hp"]["tau"], task_params["hp"]["alpha"] = float(paper.hp["tau"]), 1 - paper.alpha
    net_params["prefs"] = mpn_tasks.get_prefs(task_params["hp"])
    task_params["dataset_name"] = "multitask"

    net = nets.VanillaRNN(net_params, verbose=False)
    load_weights(net, paper, kept)
    net.eval()
    print(f"aname: {aname}")
    print(f"{type(net).__name__}: {net.n_input} inputs (paper channels {kept}), {net.n_hidden} units, "
          f"{net.act}, retention {float(net.alpha):.2f}, time step {task_params['dt']} ms")
    check_copy(net, paper, kept, rules)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"param_{aname}_param.json").write_text(settings)
    torch.save({"state_dict": net.state_dict(), "net_params": net_params,
                "task_params": task_params, "train_params": train_params,
                "hyp_dict": hyp_dict, "seed": seed, "variant": source},
               OUT_DIR / f"savednet_{aname}.pt")
    print(f"Saved {OUT_DIR / f'savednet_{aname}.pt'} and its settings file")


if __name__ == "__main__":
    main()
