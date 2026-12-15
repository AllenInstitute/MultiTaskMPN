"""Training history of the two-task MPN runs of mpn_two_task_variant.py (study
script of docs/two_task_rnn.md): the loss and its terms at every monitored
point of the training, as one JSON file beside the network.

    training_history_{run}.json
        run             name of the run
        iteration       training batches done at each monitored point
        valid_loss      total loss of the validation batch there
        output_term     its task (output) term
        activity_term   its activity penalty, coefficient * mean(h^2)
        weight_term     its weight penalty, coefficient * sum(W^2) / 2
        train_loss      total loss of the training batch of that update
                        (another batch, so it has no terms of its own)

The trainer writes the file itself (`save_history`). The log of a run trained
before it did holds the same numbers, and this script converts it:

    python two_task_rnn/mpn_training_history.py LOG DIR [DIR ...]

writes DIR/training_history_{run}.json for the run LOG names. The output term
is then the total minus the two penalties, at the four digits the log prints.
"""
import json
import re
import sys
from pathlib import Path

# The terms of one validation batch, in the order they are listed above.
TERM_KEYS = ("valid_loss", "output_term", "activity_term", "weight_term")

_NUMBER = r"([0-9.eE+-]+)"
_RUN_LINE = re.compile(r"^aname: (\S+)", re.MULTILINE)
# "batch 100: mean h^2 0.04085, activity term 0.004085, weight term 0.0001166, ..."
_TERMS_LINE = re.compile(
    rf"^batch (\d+): mean h\^2 {_NUMBER}, activity term {_NUMBER}, weight term {_NUMBER},",
    re.MULTILINE)
# "Iter: 100, LR: 1.000e-03 - train_loss:3.036e-02, ..., valid_loss:6.139e-02, ..."
_LOSS_LINE = re.compile(
    rf"^Iter: (\d+), LR: \S+ - train_loss:{_NUMBER},.*?valid_loss:{_NUMBER},",
    re.MULTILINE)


def history_path(folder, run):
    return Path(folder) / f"training_history_{run}.json"


def parse_training_log(text):
    """(run name, history) from the text of a training log of
    mpn_two_task_variant.py.

    The trainer prints the penalty terms inside the loss computation of the
    validation batch, and the monitor prints that batch's total loss on the
    next line, so the two lines of one iteration describe one batch. Batch 0
    has no loss line (its terms are those of the first training batch) and is
    left out.
    """
    run = _RUN_LINE.search(text)
    if run is None:
        raise ValueError("the log names no run (no 'aname:' line)")
    terms = {int(m.group(1)): (float(m.group(3)), float(m.group(4)))
             for m in _TERMS_LINE.finditer(text)}
    losses = {int(m.group(1)): (float(m.group(2)), float(m.group(3)))
              for m in _LOSS_LINE.finditer(text)}
    iterations = sorted(set(terms) & set(losses))
    if not iterations:
        raise ValueError("the log holds no iteration with both a loss line and a terms line")
    history = {"iteration": iterations, "train_loss": [], **{key: [] for key in TERM_KEYS}}
    for iteration in iterations:
        activity, weight = terms[iteration]
        train_loss, valid_loss = losses[iteration]
        history["train_loss"].append(train_loss)
        history["valid_loss"].append(valid_loss)
        history["output_term"].append(valid_loss - activity - weight)
        history["activity_term"].append(activity)
        history["weight_term"].append(weight)
    return run.group(1), history


def save_history(folder, run, history):
    """Write the history of `run` into `folder`; returns the file's path."""
    path = history_path(folder, run)
    with path.open("w") as f:
        json.dump({"run": run, **history}, f, indent=1)
    return path


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    run_name, run_history = parse_training_log(Path(sys.argv[1]).read_text())
    for target in sys.argv[2:]:
        saved = save_history(target, run_name, run_history)
        print(f"Saved {saved}: {len(run_history['iteration'])} points, batches "
              f"{run_history['iteration'][0]} to {run_history['iteration'][-1]}")
