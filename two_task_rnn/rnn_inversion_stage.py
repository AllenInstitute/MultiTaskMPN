"""At which stage does the two-task RNN turn the stimulus into the response?
Study script of docs/two_task_rnn.md.

Driscoll et al. (2024, Fig. 2) report that the rule acts in the Stimulus
period (the same stimulus drives the state to opposite sides of a ring that
both tasks then share through Memory and Response). The variance-weighted
geometry of this RNN says the opposite (same side), but a variance-weighted
measure cannot tell which part of the state the response is computed from.
Three causal checks:

A. Rule swap by period: the rule cue of each period (Context, Stimulus,
   Memory, Response) is set independently; which period's cue decides
   whether the response is the stimulus (pro) or its opposite (anti)?
B. Shared / task-specific parts of the memory ring: the two tasks' ring maps
   are split into their mean S (same stimulus, same place) and half
   difference D (flips with the task). Synthetic end-of-Memory states with
   independent angles on S and D show which part the response follows.
C. The second family of Stimulus-period fixed points (found from naive
   seeds): where it sits on the ring and whether it is stable.
"""
import pickle
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent                 # two_task_rnn/: the sibling scripts
sys.path.insert(0, str(HERE))
sys.path.insert(0, "one_task")
from d_combine_seeds import tta  # noqa: E402
from rnn_trials import test_trials_for  # noqa: E402
import one_task_rnn_analysis as rnn_analysis  # noqa: E402

RNN_DIR = Path("twotasks_rnn")                         # networks, pickles and figures (gitignored)
ANAME = sys.argv[1] if len(sys.argv) > 1 else "delaygofamily_seed7_rnnreg1e3+hidden200+steplr"
np.set_printoptions(precision=2, suppress=True, linewidth=200)

ckpt = torch.load(RNN_DIR / f"savednet_{ANAME}.pt", map_location="cpu", weights_only=False)
net = rnn_analysis._rebuild_rnn(ckpt["net_params"])
net.load_state_dict(ckpt["state_dict"])
net.eval()
W_in, W_rec, W_out = (getattr(net, n).detach().numpy().astype(float)
                      for n in ("W_input", "W_rec", "W_output"))
b_hid = net.b_hidden.detach().numpy().astype(float)
b_out = net.b_output.detach().numpy().astype(float)
alpha, act = float(net.alpha), net.act_fn_np
N = W_rec.shape[0]
print(f"{ANAME}: activation {net.act}, alpha {alpha}, weight norms W_in {np.linalg.norm(W_in):.2f} "
      f"W_rec {np.linalg.norm(W_rec):.2f} W_out {np.linalg.norm(W_out):.2f}; "
      f"column norms of W_in (fixation, 4 stimulus, 2 rule): {np.linalg.norm(W_in, axis=0)}")


def run(x, h0=None):
    """Hidden states and outputs of the RNN on inputs x (trials, time, channels)."""
    h = np.zeros((x.shape[0], N)) if h0 is None else np.array(h0, dtype=float)
    states = np.empty((x.shape[0], x.shape[1], N))
    for t in range(x.shape[1]):
        h = alpha * h + (1 - alpha) * act(h @ W_rec.T + x[:, t] @ W_in.T + b_hid)
        states[:, t] = h
    return states, states @ W_out.T + b_out


x, trial_dt = test_trials_for(ANAME)
print(f"test trials at {trial_dt:g} ms per step, {x.shape[1]} steps")
net_out, db = tta.stage_snapshots.record_states(net, x)
states, out = run(x)
print(f"own simulation against the network: hidden {np.abs(states - np.asarray(db['hidden'])).max():.1e}, "
      f"output {np.abs(out - np.asarray(net_out)).max():.1e}")

stim_on = np.abs(x[0, :, 1:5]).sum(axis=1) > 0.5
t_stim, t_mem = int(np.argmax(stim_on)), int(len(stim_on) - np.argmax(stim_on[::-1]))
t_go = int(np.argmax(x[0, :, 0] < 0.5))
T = x.shape[1]
periods = {"Context": slice(0, t_stim), "Stimulus": slice(t_stim, t_mem),
           "Memory": slice(t_mem, t_go), "Response": slice(t_go, T)}
print(f"periods (steps): " + ", ".join(f"{k} {v.start}-{v.stop - 1}" for k, v in periods.items()))
pair = x[:, t_stim + 1, 1:5]
pair = np.where((np.linalg.norm(pair[:, 2:], axis=1) > np.linalg.norm(pair[:, :2], axis=1))[:, None],
                pair[:, 2:], pair[:, :2])
theta = np.arctan2(pair[:, 0], pair[:, 1])            # stimulus channels are (sin, cos)
unit = np.stack([np.cos(theta), np.sin(theta)], axis=1)
RULE = {"P": (1.0, 0.0), "A": (0.0, 1.0)}             # channels 5, 6 = delaygo, delayanti


def with_rules(letters):
    """Copy of the test inputs with the rule cue of each period set by `letters`."""
    x2 = x.copy()
    for letter, window in zip(letters, periods.values()):
        x2[:, window, 5], x2[:, window, 6] = RULE[letter]
    return x2


def response(out_t):
    """Decoded response angle minus the stimulus angle (degrees) and its amplitude."""
    angle = np.arctan2(out_t[:, 1], out_t[:, 2])       # output channels 1, 2 = (sin, cos)
    gap = np.degrees(np.angle(np.exp(1j * (angle - theta))))
    return gap, np.linalg.norm(out_t[:, 1:3], axis=1)


# ------------------------------------------------------------------ A
print("\nA. Rule cue set per period (Context, Stimulus, Memory, Response); 120 stimuli each.")
print("   response = pro if within 36 deg of the stimulus, anti if within 36 deg of its opposite")
print(f"   {'cues':6s}{'pro':>6s}{'anti':>6s}{'other':>7s}{'amplitude':>11s}{'fixation out':>14s}")
for letters in product("PA", repeat=4):
    _, o = run(with_rules(letters))
    gap, amp = response(o[:, -1])
    pro = np.abs(gap) < 36
    anti = np.abs(np.abs(gap) - 180) < 36
    print(f"   {''.join(letters):6s}{pro.mean():6.2f}{anti.mean():6.2f}{1 - pro.mean() - anti.mean():7.2f}"
          f"{amp.mean():11.2f}{o[:, -1, 0].mean():14.2f}")

# ------------------------------------------------------------------ B
print("\nB. Shared (S) and task-specific (D) parts of the ring, from linear fits state = c + A u(theta)")
design = np.hstack([unit, np.ones((len(theta), 1))])
_probe_angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
PROBE = np.stack([np.cos(_probe_angles), np.sin(_probe_angles)], axis=1)
pure = {r: run(with_rules(r * 4))[0] for r in "PA"}
fits = {}
for label, t in (("end of Stimulus", t_mem - 1), ("mid Memory", (t_mem + t_go) // 2),
                 ("end of Memory", t_go - 1), ("end of Response", T - 1)):
    maps, centers, r2 = {}, {}, {}
    for r in "PA":
        coef, *_ = np.linalg.lstsq(design, pure[r][:, t], rcond=None)
        maps[r], centers[r] = coef[:2].T, coef[2]      # (N, 2), (N,)
        resid = pure[r][:, t] - design @ coef
        r2[r] = 1 - (resid ** 2).sum() / ((pure[r][:, t] - pure[r][:, t].mean(0)) ** 2).sum()
    S, D = (maps["P"] + maps["A"]) / 2, (maps["P"] - maps["A"]) / 2
    fits[label] = (S, D, centers)
    ring_p, ring_a = PROBE @ maps["P"].T, PROBE @ maps["A"].T
    cos_same = np.mean(np.sum(ring_p * ring_a, axis=1)
                       / (np.linalg.norm(ring_p, axis=1) * np.linalg.norm(ring_a, axis=1)))
    read_S, read_D = W_out[1:3] @ S, W_out[1:3] @ D    # rows (sin, cos) x columns (cos, sin)
    print(f"   {label:16s} same-stimulus cosine {cos_same:+.2f}  fit R2 {r2['P']:.3f}/{r2['A']:.3f}  "
          f"|S| {np.linalg.norm(S):.3f}  |D| "
          f"{np.linalg.norm(D):.3f}  D share of ring variance {np.linalg.norm(D)**2 / (np.linalg.norm(S)**2 + np.linalg.norm(D)**2):.3f}"
          f"  centre distance {np.linalg.norm(centers['P'] - centers['A']):.3f}"
          f"  direct readout of S {np.linalg.norm(read_S):.2f}, of D {np.linalg.norm(read_D):.2f}")

S, D, centers = fits["end of Memory"]
grid = np.linspace(0, 2 * np.pi, 16, endpoint=False)
a1, a2 = (g.ravel() for g in np.meshgrid(grid, grid, indexing="ij"))
u1 = np.stack([np.cos(a1), np.sin(a1)], axis=1)
u2 = np.stack([np.cos(a2), np.sin(a2)], axis=1)
n_resp = T - t_go
print("   response from synthetic end-of-Memory states c_r + S u(angle1) + s_r D u(angle2):")
print("   (output (cos, sin) regressed on u(angle1) and u(angle2); 2 x 2 gains, identity = follows it)")
for r, sign in (("P", 1.0), ("A", -1.0)):
    for run_rule in "PA":
        h0 = centers[r] + u1 @ S.T + sign * (u2 @ D.T)
        x_resp = np.zeros((len(a1), n_resp, x.shape[2]))
        x_resp[:, :, 5], x_resp[:, :, 6] = RULE[run_rule]
        _, o = run(x_resp, h0=h0)
        target = o[:, -1, [2, 1]]                      # (cos, sin)
        coef, *_ = np.linalg.lstsq(np.hstack([u1, u2, np.ones((len(a1), 1))]), target, rcond=None)
        fit = np.hstack([u1, u2, np.ones((len(a1), 1))]) @ coef
        r2 = 1 - ((target - fit) ** 2).sum() / ((target - target.mean(0)) ** 2).sum()
        print(f"     state of task {r}, Response cue {run_rule}: gain on the S angle "
              f"{np.round(coef[:2].T, 2).tolist()}  on the D angle {np.round(coef[2:4].T, 2).tolist()}  R2 {r2:.2f}")

print("   ring of one task moved to the other task's centre, response under that task's cue:")
t = t_go - 1
for src, dst in (("P", "A"), ("A", "P")):
    h0 = centers[dst] + (pure[src][:, t] - centers[src])
    x_resp = np.zeros((len(theta), n_resp, x.shape[2]))
    x_resp[:, :, 5], x_resp[:, :, 6] = RULE[dst]
    gap, amp = response(run(x_resp, h0=h0)[1][:, -1])
    print(f"     ring of {src} at the centre of {dst}, cue {dst}: pro {np.mean(np.abs(gap) < 36):.2f}  "
          f"anti {np.mean(np.abs(np.abs(gap) - 180) < 36):.2f}  amplitude {amp.mean():.2f}")

# ------------------------------------------------------------------ C
print("\nC. Stimulus-period fixed points: the family the trials reach and the one found from naive seeds")
for rule in ("delaygo", "delayanti"):
    if not (RNN_DIR / f"fixed_points_hidden_{ANAME}_{rule}.pkl").exists():
        print(f"   {rule}: fixed points not solved for this network")
        continue
    with open(RNN_DIR / f"fixed_points_hidden_{ANAME}_{rule}.pkl", "rb") as f:
        d = pickle.load(f)
    angles = np.asarray(d["angles"], dtype=float)
    main = d["results"]["longstimulus"]
    ring = np.asarray(main["fixed_hidden"], dtype=float)[np.argsort(np.asarray(main["stim"], dtype=int))]
    u = np.stack([np.cos(angles), np.sin(angles), np.ones_like(angles)], axis=1)
    coef, *_ = np.linalg.lstsq(u, ring, rcond=None)
    plane, centre = coef[:2].T, coef[2]                # (N, 2)
    print(f"   {rule}: reached family stable {int(np.sum(main['stab_is_stable']))}/64, spectral radius "
          f"{np.min(main['spectral_radius']):.3f}-{np.max(main['spectral_radius']):.3f}, "
          f"unstable directions {np.bincount(np.asarray(main['n_unstable'], dtype=int)).tolist()}")
    for probe in ("longstimulus_naiveseed", "longstimulus_trajseed"):
        e = d["results"][probe]
        points = np.asarray(e["fixed_hidden"], dtype=float)
        stim = np.asarray(e["stim"], dtype=int)
        coords, *_ = np.linalg.lstsq(plane, (points - centre).T, rcond=None)   # (2, n)
        where = np.arctan2(coords[1], coords[0])
        gap = np.degrees(np.angle(np.exp(1j * (where - angles[stim]))))
        radius = np.linalg.norm(coords, axis=0)
        far = np.linalg.norm(points - ring[stim], axis=1) > 0.25 * np.linalg.norm(ring - centre, axis=1).mean()
        print(f"     {probe:24s} off the reached point: {int(far.sum())}/64; of those, ring angle minus "
              f"stimulus angle: median |gap| {np.median(np.abs(gap[far])) if far.any() else float('nan'):.0f} deg "
              f"(range {np.min(np.abs(gap[far])) if far.any() else float('nan'):.0f}-"
              f"{np.max(np.abs(gap[far])) if far.any() else float('nan'):.0f}), radius relative to the ring "
              f"{np.median(radius[far]) if far.any() else float('nan'):.2f}, stable "
              f"{int(np.sum(np.asarray(e['stab_is_stable'])[far]))}/{int(far.sum())}, unstable directions "
              f"{np.bincount(np.asarray(e['n_unstable'], dtype=int)[far]).tolist() if far.any() else []}, "
              f"spectral radius {np.median(np.asarray(e['spectral_radius'])[far]) if far.any() else float('nan'):.3f}")
