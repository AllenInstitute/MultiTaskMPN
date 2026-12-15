"""Two-task MPN trained with separate weight and activity penalties (study
script of docs/two_task_rnn.md).

Everything is two_task.py's setting (task, network, optimizer, scheduler,
6000 batches) except the two L2 coefficients, which two_task.py ties to one
`reg_lambda` (1e-3 * sum(W^2) / 2 on the weights and 1e-3 * mean(h^2) on the
hidden activity). Here the weight coefficient is --reg and the activity
coefficient is --act-reg, both constant from the first batch.

Run from the repository root; writes only into twotasks_rnn/ (the network,
its stage snapshots, its settings and, in training_history_{run}.json, the
loss and its terms at every monitored point; see mpn_training_history.py):

    python -u two_task_rnn/mpn_two_task_variant.py --seed 7 --tag w1e6a01 --reg 1e-6 --act-reg 0.1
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
import mpn  # noqa: E402
import mpn_tasks  # noqa: E402
import mpn_training_history  # noqa: E402
import net_helpers  # noqa: E402
import stage_snapshots  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--tag", required=True, help="name of the variant, used in the run name")
parser.add_argument("--reg", type=float, default=1e-3,
                    help="L2 coefficient of the weights (coef * sum(W^2) / 2)")
parser.add_argument("--act-reg", type=float, default=1e-3,
                    help="L2 coefficient of the hidden activity (coef * mean(h^2))")
parser.add_argument("--n-datasets", type=int, default=None,
                    help="number of training batches; default: two_task.py's")
parser.add_argument("--eval-trials", type=int, default=200,
                    help="trials per rule of the evaluation after training")
args = parser.parse_args()

out_dir = Path("twotasks_rnn")
out_dir.mkdir(parents=True, exist_ok=True)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

hyp_dict = mpn_script._hyp_dict(False)
hyp_dict["addon_name"] = f"mpn{args.tag}+hidden{mpn_script.N_HIDDEN}"
task_params, train_params, net_params = mpn_script.current_basic_params(hyp_dict)
# BaseNetwork.compute_loss multiplies mean(h^2) by reg_lambda; the weight term
# is SplitPenaltyMPN.compute_reg_term below, so the two coefficients can differ.
train_params["reg_lambda"] = args.act_reg
if args.n_datasets is not None:
    train_params["n_datasets"] = args.n_datasets

aname = mpn_script.run_name(args.seed, hyp_dict)
net_path = out_dir / f"savednet_{aname}.pt"
if net_path.exists():
    sys.exit(f"{net_path} exists; choose another --tag or --seed")
print(f"aname: {aname}")
print(f"settings: {vars(args)}")
print(f"weight L2 coefficient {args.reg:g}, activity L2 coefficient {args.act_reg:g}")

with (out_dir / f"param_{aname}_param.json").open("w") as f:
    json.dump({"task_params": task_params, "train_params": train_params,
               "net_params": net_params, "variant": vars(args)}, f, indent=4,
              default=helper.as_jsonable)

task_params, train_params, net_params = mpn_tasks.convert_and_init_multitask_params(
    (task_params, train_params, net_params))
net_params["prefs"] = mpn_tasks.get_prefs(task_params["hp"])
task_params["dataset_name"] = "multitask"
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Rules: {task_params['rules']}; using {device}")

REPORT_EVERY = 100  # training batches between two reports of the penalty terms
_reported = set()
# The loss terms of every report after the first, saved after the training.
_history = {"iteration": [], **{key: [] for key in mpn_training_history.TERM_KEYS}}


class SplitPenaltyMPN(mpn.DeepMultiPlasticNet):
    """DeepMultiPlasticNet whose weight penalty has its own coefficient."""

    weight_coef = args.reg

    def compute_reg_term(self):
        weights = [p for name, p in self.named_parameters()
                   if name not in self.reg_omit and "W" in name]
        return self.weight_coef * sum(p.pow(2.0).sum() for p in weights) / 2

    def compute_loss(self, output, labels, output_mask, hidden):
        """The loss, reported once per REPORT_EVERY training batches. The first
        call at such a count is the monitor's, on the validation batch (at
        batch 0 it is the first training batch, which the history leaves out)."""
        iteration = 0 if self.hist is None else int(self.hist["iter"])
        report = (self.training and iteration % REPORT_EVERY == 0
                  and iteration not in _reported)
        loss, loss_components, error_term = super().compute_loss(
            output, labels, output_mask, hidden)
        if report:
            _reported.add(iteration)
            activity = float(hidden.detach().pow(2).mean())
            weight_term = float(self.compute_reg_term())
            modulation = self.mp_layers[0].M.detach()
            at_bound = float((modulation.abs() >= 1.0 - 1e-5).float().mean())
            print(f"batch {iteration}: mean h^2 {activity:.4g}, "
                  f"activity term {self.reg_lambda * activity:.4g}, "
                  f"weight term {weight_term:.4g}, "
                  f"end-of-trial |M| mean {float(modulation.abs().mean()):.4g}, "
                  f"at the bound {at_bound:.3f}", flush=True)
            if iteration > 0:
                _history["iteration"].append(iteration)
                _history["valid_loss"].append(float(loss))
                _history["output_term"].append(float(loss_components[0]))
                _history["activity_term"].append(float(self.reg_lambda * activity))
                _history["weight_term"].append(weight_term)
        return loss, loss_components, error_term


start = time.time()
stage_state_dicts = []
net, _, (counter_lst, _, _, _, _, _, _, _, loss_lst, acc_lst), _ = net_helpers.train_network(
    (task_params, train_params, net_params), device=device, verbose=True, train=True,
    hyp_dict=hyp_dict, netFunction=SplitPenaltyMPN, test_input=[], print_frequency=100,
    state_dict_lst=stage_state_dicts)
print(f"Running Time: {time.time() - start:.0f} s")
print("monitored acc:", np.round(np.asarray(acc_lst, dtype=float), 3).tolist())
print("monitored loss:", np.round(np.asarray(loss_lst, dtype=float), 5).tolist())

# The layout of two_task.py's checkpoint and stage file, so the two-task
# analysis can rebuild this network.
torch.save({"state_dict": net.state_dict(), "net_params": net_params,
            "task_params": task_params, "train_params": train_params,
            "hyp_dict": hyp_dict, "seed": args.seed, "variant": vars(args)}, net_path)
print(f"Saved {net_path}")
stages_file = stage_snapshots.stages_path(out_dir, aname)
stage_snapshots.save_stages(stages_file, counter_lst, stage_state_dicts,
                            loss_lst=np.asarray(loss_lst), acc_lst=np.asarray(acc_lst))
print(f"Saved {len(stage_state_dicts)} stage snapshots: {stages_file}")
# The training batch's total loss at the same points, where the monitor kept it.
monitored_train_loss = dict(zip(net.hist["iters_monitor"], net.hist["train_loss"]))
if all(iteration in monitored_train_loss for iteration in _history["iteration"]):
    _history["train_loss"] = [float(monitored_train_loss[iteration])
                              for iteration in _history["iteration"]]
print(f"Saved {mpn_training_history.save_history(out_dir, aname, _history)}")

# Accuracy on fresh trials of each rule (period lengths drawn per trial, as in
# training; two_task.py's trials carry no noise).
net.eval()
with torch.no_grad():
    (inputs, labels, masks), _ = mpn_tasks.generate_trials_wrap(
        task_params, args.eval_trials, rules=task_params["rules"], device=device,
        mode_input=hyp_dict["mode_for_all"])
    output, hidden, _ = net.iterate_sequence_batch(inputs)
    accuracy, per_rule = net.compute_acc(
        output, labels, masks, inputs, isvalid=True, mode=net.acc_measure,
        rule_start=task_params["hp"]["rule_start"])
print(f"evaluation on {args.eval_trials} fresh trials per rule: accuracy {float(accuracy):.4f}, "
      f"mean h^2 {float(hidden.pow(2).mean()):.4g}")
for rule_index, value in sorted(per_rule.items()):
    print(f"   {task_params['rules'][rule_index]}: {value:.4f}")
