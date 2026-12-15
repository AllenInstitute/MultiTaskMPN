"""Which fixed points does the two-task RNN have under the Response input?
Study script of docs/two_task_rnn.md.

Driscoll et al. (2024, Fig. 2h, i) draw a ring of stable fixed points around
an unstable one in the Response period. Here a damped Newton search for
F(h) = h is started from many states (the trial states at several times of a
held Response input, the same rings shrunk toward their mean, and the
end-of-Memory states) and the distinct fixed points it reaches are listed
with their stability. Newton steps also reach unstable fixed points, which a
simulation never does.

usage: python two_task_rnn/rnn_response_fixed_point_search.py RUN_NAME [RUN_NAME ...]
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent                 # two_task_rnn/: the sibling scripts
sys.path.insert(0, str(HERE))
sys.path.insert(0, "one_task")
from rnn_trials import test_trials_for  # noqa: E402
import one_task_rnn_analysis as rnn_analysis  # noqa: E402

RNN_DIR = Path("twotasks_rnn")                         # networks, pickles and figures (gitignored)
RULE = {"P": (1.0, 0.0), "A": (0.0, 1.0)}          # channels 5, 6 = delaygo, delayanti
RULE_NAME = {"P": "delaygo", "A": "delayanti"}
HOLD_MARKS_MS = (1000, 2000, 4000, 8000, 20000)    # times of held Response input used as starts
SHRINK = (0.0, 0.1, 0.25, 0.5, 0.75)               # ring states moved toward the ring's mean
CONVERGED = 1e-9                                   # |F(h) - h| of an exact fixed point
SAME_POINT = 1e-3                                  # distance (in ring sizes) below which two are one


def ring_size(points):
    """Root mean squared distance of the points from their mean."""
    return float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean()))


for aname in sys.argv[1:]:
    x, dt = test_trials_for(aname)
    t_go, T = int(np.argmax(x[0, :, 0] < 0.5)), x.shape[1]
    ckpt = torch.load(RNN_DIR / f"savednet_{aname}.pt", map_location="cpu", weights_only=False)
    net = rnn_analysis._rebuild_rnn(ckpt["net_params"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    W_in, W_rec, W_out = (getattr(net, n).detach().numpy().astype(float)
                          for n in ("W_input", "W_rec", "W_output"))
    b_hid = net.b_hidden.detach().numpy().astype(float)
    b_out = net.b_output.detach().numpy().astype(float)
    alpha, act = float(net.alpha), net.act_fn_np
    n_units = W_rec.shape[0]
    print(f"\n===== {aname} ({net.act}), {dt:g} ms per step")

    def step(h, u):
        return alpha * h + (1 - alpha) * act(h @ W_rec.T + u @ W_in.T + b_hid)

    def jacobian(h, u):
        pre = h @ W_rec.T + u @ W_in.T + b_hid
        slope = 1.0 / (1.0 + np.exp(-pre)) if net.act == "softplus" else 1.0 - np.tanh(pre) ** 2
        return alpha * np.eye(n_units) + (1 - alpha) * slope[:, None] * W_rec

    def readout(h):
        return (h @ W_out.T + b_out)[..., 1:3]

    def find_fixed_point(h0, u, n_iter=500):
        """Damped Newton (Levenberg-Marquardt) search for F(h) = h from h0."""
        h, damping = h0.copy(), 1e-3
        g = step(h, u) - h
        for _ in range(n_iter):
            if np.linalg.norm(g) < 1e-13 or damping > 1e8:
                break
            a = jacobian(h, u) - np.eye(n_units)
            h_new = h + np.linalg.solve(a.T @ a + damping * np.eye(n_units), -a.T @ g)
            g_new = step(h_new, u) - h_new
            if np.isfinite(g_new).all() and np.linalg.norm(g_new) < np.linalg.norm(g):
                h, g, damping = h_new, g_new, max(damping / 3, 1e-12)
            else:
                damping *= 4
        return h, float(np.linalg.norm(g))

    for r in "PA":
        xr = x.copy()
        xr[:, :, 5], xr[:, :, 6] = RULE[r]
        u_go = xr[0, t_go]
        hold_steps = int(max(HOLD_MARKS_MS) / dt)
        x_long = np.concatenate([xr[:, :t_go], np.repeat(xr[:, t_go:t_go + 1], hold_steps + 1, axis=1)], axis=1)
        h = np.zeros((x.shape[0], n_units))
        states = np.empty((x_long.shape[0], x_long.shape[1], n_units))
        for t in range(x_long.shape[1]):
            h = step(h, x_long[:, t])
            states[:, t] = h
        ring = states[:, T - 1]                              # end of the test trial's Response
        size, centre = ring_size(ring), ring.mean(axis=0)

        starts = {"end of Response (test trial)": ring, "end of Memory": states[::4, t_go - 1]}
        for ms in HOLD_MARKS_MS:
            starts[f"after {ms / 1000:g} s of Response"] = states[::4, t_go - 1 + int(ms / dt)]
        for s in SHRINK:
            starts[f"ring shrunk to {s:g} of its size"] = centre + s * (ring[::4] - centre)

        found = []                                           # [fixed point, {family: count}]
        stalled = {}                                         # family -> residuals of the failed searches
        for family, points in starts.items():
            for h0 in points:
                h_star, residual = find_fixed_point(h0, u_go)
                if residual >= CONVERGED:
                    stalled.setdefault(family, []).append(residual)
                    continue
                for entry in found:
                    if np.linalg.norm(entry[0] - h_star) < SAME_POINT * size:
                        entry[1][family] = entry[1].get(family, 0) + 1
                        break
                else:
                    found.append([h_star, {family: 1}])

        n_starts = sum(len(p) for p in starts.values())
        print(f"  {RULE_NAME[r]}: Response input, {n_starts} searches from {len(starts)} families of starting "
              f"states; trial ring at the end of Response has size {size:.3f}")
        print(f"    distinct fixed points found: {len(found)}")
        for h_star, counts in sorted(found, key=lambda e: -sum(e[1].values())):
            eig = np.sort(np.abs(np.linalg.eigvals(jacobian(h_star, u_go))))[::-1]
            out = readout(h_star)
            print(f"    - reached by {sum(counts.values())} searches ({len(counts)} of {len(starts)} families): "
                  f"{np.linalg.norm(h_star - centre) / size:.2f} ring sizes from the ring's mean, read-out amplitude "
                  f"{np.linalg.norm(out):.3f} at {np.degrees(np.arctan2(out[1], out[0])) % 360:.0f} deg, "
                  f"largest |eigenvalue| {np.round(eig[:3], 4).tolist()}, {int((eig > 1.0).sum())} above 1 -> "
                  f"{'UNSTABLE' if eig[0] > 1.0 else 'stable'}")
        for family, residuals in stalled.items():
            print(f"    searches that did not converge, {family}: {len(residuals)} "
                  f"(|F(h) - h| {min(residuals):.1e} to {max(residuals):.1e})")
        if not stalled:
            print("    every search converged")
