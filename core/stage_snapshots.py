"""Network snapshots of a training run and the states they produce.

A training script keeps the network itself at each monitored training stage
(`net_helpers.train_network(..., state_dict_lst=...)`) instead of the hidden
activity and modulation it produces on a test set: those are a deterministic
function of the weights and the inputs, so an analysis recomputes them with
`record_states`. The snapshots of one run live in `stages_{aname}.pt` next to
its final checkpoint `savednet_{aname}.pt`.
"""
import numpy as np
import torch

STAGES_FORMAT = 1
# Trials per forward pass of `record_states`, the mini-batch the training
# monitor used when it recorded the same states.
RECORD_MINIBATCH = 8


def stages_path(run_dir, aname):
    """Path of the stage snapshots of run `aname` kept in `run_dir`."""
    return run_dir / f"stages_{aname}.pt"


def save_stages(path, counters, state_dicts, **extra):
    """Write the stage snapshots of one run.

    counters: dataset index at which each snapshot was taken (before the
        update of that dataset), as `train_network` returns them.
    state_dicts: one CPU state_dict per counter.
    extra: further small entries (for example the test sets of a run migrated
        from recorded states, or its training curves).
    """
    counters = [int(c) for c in counters]
    if len(counters) != len(state_dicts):
        raise ValueError(
            f"{len(counters)} counters for {len(state_dicts)} snapshots")
    torch.save({"format": STAGES_FORMAT, "counters": counters,
                "state_dicts": list(state_dicts), **extra}, path)


def load_stages(path):
    """Read the dict written by `save_stages` (tensors on the CPU)."""
    stages = torch.load(path, map_location="cpu", weights_only=False)
    if stages.get("format") != STAGES_FORMAT:
        raise ValueError(f"{path}: unknown stage-snapshot format {stages.get('format')!r}")
    return stages


def record_states(net, inputs, keys=None, minibatch=RECORD_MINIBATCH):
    """Run `net` on `inputs` (trials, time, channels) and return
    (outputs, states) as NumPy arrays: the network output and, per tracked
    key (for example "hidden1", "M1", "b1", "input1"), the recorded state of
    every trial.

    keys: the tracked states to keep; None keeps all of them and an empty
        tuple tracks none (outputs only), so a long test set never holds its
        modulation trajectory.

    The trials run in mini-batches under no_grad and the network's own
    plastic state is reset afterwards, as in the training monitor.
    """
    device = next(net.parameters()).device
    inputs = torch.as_tensor(inputs, dtype=torch.float)
    track = keys is None or len(keys) > 0
    outputs, states = [], {}
    with torch.no_grad():
        for start in range(0, inputs.shape[0], minibatch):
            batch = inputs[start:start + minibatch].to(device)
            batch_out, _, batch_db = net.iterate_sequence_batch(
                batch, run_mode="track_states" if track else "minimal")
            outputs.append(batch_out.detach().cpu().numpy())
            for key, value in (batch_db or {}).items():
                if (keys is None or key in keys) and torch.is_tensor(value):
                    states.setdefault(key, []).append(value.detach().cpu().numpy())
            del batch_out, batch_db
        if hasattr(net, "reset_state"):
            net.reset_state(B=1)
    return (np.concatenate(outputs, axis=0),
            {key: np.concatenate(parts, axis=0) for key, parts in states.items()})
