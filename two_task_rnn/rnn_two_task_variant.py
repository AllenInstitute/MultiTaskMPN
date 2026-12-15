"""Two-task RNN variants for the comparison with Driscoll et al. 2024 (study
script of docs/two_task_rnn.md).

The baseline is rnn_two_task_feasibility.py's network: two_task.py's task and
training settings with a vanilla RNN, retention 0.8, tanh, Xavier
initialization, L2 1e-3 on weights and activity, no noise, the learning rate
halved every 1000 datasets. Each option below moves one setting toward the
paper's (softplus, W_rec = 0.8 I, L2 1e-6, input noise 0.316, private noise
0.158 inside the nonlinearity). Run from the repository root; writes only into
twotasks_rnn/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "two_task")
import two_task as mpn_script  # noqa: E402  -- the source of the settings
import helper  # noqa: E402
import mpn_tasks  # noqa: E402
import net_helpers  # noqa: E402
import networks as nets  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--tag", required=True, help="name of the variant, used in the run name")
parser.add_argument("--activation", default="tanh")
parser.add_argument("--rec-init", default="xavier", help="xavier or diag")
parser.add_argument("--diag-scale", type=float, default=0.8)
parser.add_argument("--reg", type=float, default=1e-3,
                    help="L2 coefficient of the weights (coef * sum(W^2) / 2)")
parser.add_argument("--act-reg", type=float, default=None,
                    help="L2 coefficient of the activity (coef * mean(h^2)); default: --reg")
parser.add_argument("--act-reg-start", type=float, default=None,
                    help="activity coefficient before the ramp; default: --act-reg (no ramp)")
parser.add_argument("--ramp", type=int, nargs=2, default=(0, 0), metavar=("BEGIN", "END"),
                    help="datasets over which the activity coefficient rises geometrically "
                         "from --act-reg-start to --act-reg")
parser.add_argument("--init-from", default=None,
                    help="run name in twotasks_rnn/ whose trained weights start this run")
parser.add_argument("--snapshot-every", type=int, default=0,
                    help="save the network every this many datasets (0: only at the end)")
parser.add_argument("--lr-step", type=int, default=1000,
                    help="datasets between two halvings of the learning rate")
parser.add_argument("--input-noise", type=float, default=0.0,
                    help="standard deviation of the noise added to every input channel")
parser.add_argument("--rec-noise", type=float, default=0.0,
                    help="standard deviation of the private noise inside the nonlinearity")
parser.add_argument("--n-datasets", type=int, default=6000)
parser.add_argument("--dt", type=int, default=40, help="time step of the task (ms)")
parser.add_argument("--tau", type=float, default=200.0,
                    help="unit time constant (ms); the retention per step is 1 - dt / tau. "
                         "Driscoll et al. use dt 20 and tau 100: the same retention 0.8 as the "
                         "default here, with twice as many steps in every period")
args = parser.parse_args()

out_dir = Path("twotasks_rnn")
out_dir.mkdir(parents=True, exist_ok=True)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

hyp_dict = mpn_script._hyp_dict(False)
hyp_dict["chosen_network"] = "vanilla"
hyp_dict["addon_name"] = f"rnn{args.tag}+hidden200"
task_params, train_params, net_params = mpn_script.current_basic_params(hyp_dict)
task_params["dt"] = args.dt
retention = 1 - args.dt / args.tau
net_params["alpha"] = retention
net_params["activation"] = args.activation
if args.rec_init == "diag":
    net_params["W_rec_init"] = "diag"
    net_params["W_rec_diag_scale"] = args.diag_scale
# net.compute_loss uses reg_lambda for the activity term; the weight term is
# NoisyRNN.compute_reg_term below, so the two coefficients can differ (the paper's
# code penalizes sum(h^2) / 2 * 1e-6 over time, batch and units, about
# 1.1 * mean(h^2) for its trial lengths, batch 64 and 256 units, and the
# weights by 1e-6 * sum(W^2) / 2).
activity_coef = args.reg if args.act_reg is None else args.act_reg
train_params["reg_lambda"] = activity_coef


def activity_coefficient(dataset_index):
    """Activity L2 coefficient at one dataset: a geometric ramp between its two ends.

    Under a decaying learning rate a network trained from scratch under the full
    coefficient silences itself before it learns the task (five runs, see the
    training recipe of docs/two_task_rnn.md), so the penalty can be raised once
    the task is learned; the objective at the end is the same.
    """
    start_coef = activity_coef if args.act_reg_start is None else args.act_reg_start
    begin, end = args.ramp
    if end <= begin or dataset_index >= end:
        return activity_coef
    if dataset_index <= begin:
        return start_coef
    fraction = (dataset_index - begin) / (end - begin)
    return float(start_coef * (activity_coef / start_coef) ** fraction)


train_params["n_datasets"] = args.n_datasets
# net.fit steps the scheduler every 50 datasets.
train_params["scheduler"].update(type="StepLR", step_size=max(1, args.lr_step // 50), gamma=0.5)
# The task scales sigma_x by sqrt(2 / alpha), with alpha read from net_params.
task_params["sigma_x"] = args.input_noise / np.sqrt(2 / net_params["alpha"])
aname = mpn_script.run_name(args.seed, hyp_dict)
print(f"aname: {aname}")
print(f"settings: {vars(args)}")
print(f"weight L2 coefficient {args.reg:g}, activity L2 coefficient {activity_coef:g}")

with (out_dir / f"param_{aname}_param.json").open("w") as f:
    json.dump({"task_params": task_params, "train_params": train_params,
               "net_params": net_params, "variant": vars(args)}, f, indent=4,
              default=helper.as_jsonable)

task_params, train_params, net_params = mpn_tasks.convert_and_init_multitask_params(
    (task_params, train_params, net_params))
# convert_and_init_multitask_params sets tau = 200 ms and alpha = 1 - dt / 200; restore this run's.
net_params["tau"], net_params["alpha"] = args.tau, retention
task_params["hp"]["tau"], task_params["hp"]["alpha"] = args.tau, retention
print(f"time step {args.dt} ms, unit time constant {args.tau:g} ms, retention per step {retention:g}")
net_params["prefs"] = mpn_tasks.get_prefs(task_params["hp"])
task_params["dataset_name"] = "multitask"
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Rules: {task_params['rules']}; using {device}")

_add_x_noise = mpn_tasks.Trial.add_x_noise
_reported = []


def add_x_noise(self):
    if not _reported:
        _reported.append(True)
        print(f"input noise standard deviation in the trials: {self._sigma_x:.4f}", flush=True)
    return _add_x_noise(self)


mpn_tasks.Trial.add_x_noise = add_x_noise


_coef_reported = set()
_snapshots = set()


def save_network(network, name):
    """Save a network in the layout the analysis scripts read."""
    torch.save({"state_dict": network.state_dict(), "net_params": net_params,
                "task_params": task_params, "train_params": train_params,
                "hyp_dict": hyp_dict, "seed": args.seed, "variant": vars(args)},
               out_dir / f"savednet_{name}.pt")
    print(f"Saved {out_dir / f'savednet_{name}.pt'}", flush=True)


class NoisyRNN(nets.VanillaRNN):
    """VanillaRNN with private Gaussian noise inside the nonlinearity while training."""

    noise_std = args.rec_noise
    weight_coef = args.reg

    def __init__(self, net_params, verbose=False):
        super().__init__(net_params, verbose=verbose)
        if args.init_from:
            saved = torch.load(out_dir / f"savednet_{args.init_from}.pt", map_location="cpu",
                               weights_only=False)
            self.load_state_dict(saved["state_dict"])
            print(f"weights loaded from {args.init_from}: "
                  f"|W_rec| = {float(self.W_rec.norm()):.2f}", flush=True)

    def compute_loss(self, output, labels, output_mask, hidden):
        iteration = 0 if self.hist is None else int(self.hist["iter"])
        self.reg_lambda = activity_coefficient(iteration)
        if self.training and iteration % 500 == 0 and iteration not in _coef_reported:
            _coef_reported.add(iteration)
            print(f"dataset {iteration}: activity coefficient {self.reg_lambda:.4g}, "
                  f"mean h^2 {float(hidden.detach().pow(2).mean()):.4g}", flush=True)
        if (self.training and args.snapshot_every and iteration
                and iteration % args.snapshot_every == 0 and iteration not in _snapshots):
            _snapshots.add(iteration)
            save_network(self, f"{aname}@d{iteration}")
        return super().compute_loss(output, labels, output_mask, hidden)

    def compute_reg_term(self):
        weights = [p for name, p in self.named_parameters()
                   if name not in self.reg_omit and "W" in name]
        return self.weight_coef * sum(p.pow(2.0).sum() for p in weights) / 2

    def forward(self, inputs, run_mode="minimal", verbose=False):
        if self.training and self.noise_std > 0 and torch.is_tensor(inputs):
            noise = self.noise_std * torch.randn(inputs.shape[0], self.n_hidden,
                                                 device=inputs.device)
            inputs = (inputs, noise)
        return super().forward(inputs, run_mode=run_mode, verbose=verbose)


start = time.time()
net, _, (counter_lst, _, _, _, _, _, _, _, loss_lst, acc_lst), _ = net_helpers.train_network(
    (task_params, train_params, net_params), device=device, verbose=True, train=True,
    hyp_dict=hyp_dict, netFunction=NoisyRNN, test_input=[], print_frequency=100)
print(f"Running Time: {time.time() - start:.0f} s")
print(f"activation {net.act}, alpha {float(net.alpha):.2f}, W_rec init {net.W_rec_init}")
print("monitored acc:", np.round(np.asarray(acc_lst, dtype=float), 3).tolist())
print("monitored loss:", np.round(np.asarray(loss_lst, dtype=float), 5).tolist())

save_network(net, aname)
