"""Feasibility check: can a vanilla RNN learn the two-task pair? (Study script of
docs/two_task_rnn.md.)

Trains networks.VanillaRNN on delaygofamily with the task and training
settings of two_task.py (taken from that script, so they are the MPN's), the
network type switched to "vanilla" and the retention alpha set to 0.8
(tau = dt / (1 - alpha) = 200 ms). Run from the repository root; writes only
into twotasks_rnn/.
"""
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

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
out_dir = Path("twotasks_rnn")
out_dir.mkdir(parents=True, exist_ok=True)

np.random.seed(seed)
torch.manual_seed(seed)

hyp_dict = mpn_script._hyp_dict(False)
hyp_dict["chosen_network"] = "vanilla"
hyp_dict["addon_name"] = "rnnreg1e3+hidden200"
task_params, train_params, net_params = mpn_script.current_basic_params(hyp_dict)
net_params["alpha"] = 0.8
if len(sys.argv) > 2 and int(sys.argv[2]) != train_params["n_datasets"]:
    # longer training than two_task.py's, tagged in the name
    train_params["n_datasets"] = int(sys.argv[2])
    hyp_dict["addon_name"] += f"+n{train_params['n_datasets']}"
if len(sys.argv) > 3 and sys.argv[3] == "steplr":
    # two_task.py's ReduceLROnPlateau watches the validation loss with its L2
    # terms and never fires in practice. net.fit steps the scheduler every 50
    # datasets (print_frequency / 2), so step_size 20 halves the learning rate
    # every 1000 datasets.
    train_params["scheduler"].update(type="StepLR", step_size=20, gamma=0.5)
    hyp_dict["addon_name"] += "+steplr"
aname = mpn_script.run_name(seed, hyp_dict)
print(f"aname: {aname}")

with (out_dir / f"param_{aname}_param.json").open("w") as f:
    json.dump({"task_params": task_params, "train_params": train_params,
               "net_params": net_params}, f, indent=4, default=helper.as_jsonable)

task_params, train_params, net_params = mpn_tasks.convert_and_init_multitask_params(
    (task_params, train_params, net_params))
net_params["prefs"] = mpn_tasks.get_prefs(task_params["hp"])
task_params["dataset_name"] = "multitask"
print(f"Rules: {task_params['rules']}; input {task_params['n_input']}, "
      f"output {task_params['n_output']}")
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Using {device}")

start = time.time()
net, _, (counter_lst, _, _, _, _, _, _, _, loss_lst, acc_lst), _ = net_helpers.train_network(
    (task_params, train_params, net_params), device=device, verbose=True, train=True,
    hyp_dict=hyp_dict, netFunction=nets.VanillaRNN, test_input=[], print_frequency=100)
print(f"Running Time: {time.time() - start:.0f} s")
print(f"alpha {float(net.alpha):.2f}, leaky {net.leaky}")
print("monitored acc:", np.round(np.asarray(acc_lst, dtype=float), 3).tolist())
print("monitored loss:", np.round(np.asarray(loss_lst, dtype=float), 5).tolist())

torch.save({"state_dict": net.state_dict(), "net_params": net_params,
            "task_params": task_params, "train_params": train_params,
            "hyp_dict": hyp_dict, "seed": seed}, out_dir / f"savednet_{aname}.pt")
print(f"Saved {out_dir / f'savednet_{aname}.pt'}")
