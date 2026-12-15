"""Are the Memory and Response rings of the two-task RNN rings of fixed points?
Study script of docs/two_task_rnn.md.

Driscoll et al. (2024, Fig. 2f-i) draw a ring of fixed points in the Memory
and in the Response period, with a separate fixed point at its centre. They
call a state a fixed point when q = 0.5 * |F(h) - h|^2 is small ("approximate
fixed points, where the update is small on the timescale of our task"; q
between 1e-3 and 1e-15, chosen case by case).

Here the input of one period is held for 20 s beyond the start of the period:
1. q, output amplitude and ring size of the trial states at fixed times;
2. for each tolerance on q, the first time every trial is below it and the
   ring that is left then (what a tolerance-based search would call fixed
   points);
3. the states after 20 s: ring size and the largest |eigenvalue| of the
   Jacobian (or, when the activity grows without bound, when it does);
4. the fixed point at the centre of the ring and its stability, found with a
   damped Newton search from the end-of-Context state (Memory, same input)
   or from the mean state (Response).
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
HOLD_MS = 20000
RULE = {"P": (1.0, 0.0), "A": (0.0, 1.0)}          # channels 5, 6 = delaygo, delayanti
RULE_NAME = {"P": "delaygo", "A": "delayanti"}
TOLERANCES = (1e-3, 1e-4, 1e-5, 1e-6, 1e-8)



def ring_size(points):
    """Root mean squared distance of the points from their mean."""
    return float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean()))


for aname in sys.argv[1:]:
    x, dt = test_trials_for(aname)
    stim_on = np.abs(x[0, :, 1:5]).sum(axis=1) > 0.5
    t_stim = int(np.argmax(stim_on))
    t_mem = int(len(stim_on) - np.argmax(stim_on[::-1]))
    t_go, T = int(np.argmax(x[0, :, 0] < 0.5)), x.shape[1]
    hold_steps = int(HOLD_MS / dt)
    # period -> (first step, steps in the test trial, longest duration in training (ms))
    PERIODS = {"Memory": (t_mem, t_go - t_mem, 1600), "Response": (t_go, T - t_go, 700)}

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

    def amplitude(h):
        return float(np.linalg.norm((h @ W_out.T + b_out)[..., 1:3], axis=-1).mean())

    def find_fixed_point(h0, u, n_iter=500):
        """Damped Newton (Levenberg-Marquardt) search for F(h) = h near h0."""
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

    for period, (start, n_test, longest_ms) in PERIODS.items():
        for r in "PA":
            xr = x.copy()
            xr[:, :, 5], xr[:, :, 6] = RULE[r]
            u_hold = xr[0, start]
            assert np.allclose(xr[:, start:start + n_test], u_hold), "period input is not constant"
            x_long = np.concatenate([xr[:, :start], np.repeat(xr[:, start:start + 1], hold_steps + 2, axis=1)],
                                    axis=1)
            h = np.zeros((x.shape[0], n_units))
            states = np.empty((x_long.shape[0], x_long.shape[1], n_units))
            with np.errstate(all="ignore"):                # unbounded activity overflows; handled below
                for t in range(x_long.shape[1]):
                    h = step(h, x_long[:, t])
                    states[:, t] = h
            # A trial has left the ring when its state norm exceeds 5 times the largest
            # norm any trial had inside the test trial (softplus activity is unbounded).
            norms = np.linalg.norm(states, axis=2)
            escaped = ~np.isfinite(norms) | (norms > 5 * norms[:, :T].max())
            escaped = np.maximum.accumulate(escaped, axis=1)
            n_escaped = escaped.sum(axis=0)
            first_escape = int(np.argmax(n_escaped > 0)) if n_escaped[-1] else None
            last_ok = (first_escape - 1) if first_escape is not None else states.shape[1] - 2
            states = np.where(np.isfinite(states), states, 0.0)
            # q of the state at step t under the held input: F(h_t) = h_{t+1} for t >= start - 1.
            q = 0.5 * ((states[:, 1:] - states[:, :-1]) ** 2).sum(axis=2)
            size = np.array([ring_size(states[:, t]) for t in range(states.shape[1])])
            test_end = start - 1 + n_test
            print(f"  {period} input held, {RULE_NAME[r]}; time from the start of {period}")
            print(f"    {'time (ms)':>10s}{'median q':>12s}{'max q':>12s}{'amplitude':>11s}{'ring size':>11s}")
            marks = sorted({0, int(n_test * dt), longest_ms, 2000, 4000, 8000, 16000, HOLD_MS})
            for ms in marks:
                t = start - 1 + int(round(ms / dt))
                note = {0: "start", int(n_test * dt): "end of the period in the test trial",
                        longest_ms: "longest period in training"}.get(ms, "")
                if t > last_ok:
                    print(f"    {ms:10d}   activity of {int(n_escaped[t])} of {x.shape[0]} trials "
                          f"has grown without bound   {note}")
                    continue
                print(f"    {ms:10d}{np.median(q[:, t]):12.1e}{q[:, t].max():12.1e}"
                      f"{amplitude(states[:, t]):11.3f}{size[t]:11.3f}   {note}")
            if first_escape is not None:
                print(f"    UNBOUNDED: the first trial leaves the ring {int((first_escape - start + 1) * dt)} ms "
                      f"after the start of {period}; {int(n_escaped[-1])} of {x.shape[0]} trials within 20 s")
            print("    tolerance on q -> first time every trial is below it, and the ring left then "
                  "(relative to the end of the period in the test trial):")
            for tol in TOLERANCES:
                below = np.where(q[:, start - 1:last_ok + 1].max(axis=0) < tol)[0]
                if not below.size:
                    print(f"      q < {tol:.0e}: not reached")
                    continue
                t = start - 1 + int(below[0])
                print(f"      q < {tol:.0e}: after {int(below[0] * dt):6d} ms, ring size {size[t]:.3f} "
                      f"({size[t] / size[test_end]:.2f})")

            if first_escape is None:
                last = states[:, start - 1 + hold_steps]
                tops = [np.abs(np.linalg.eigvals(jacobian(hh, u_hold))).max() for hh in last[::15]]
                print(f"    states after 20 s: ring size {ring_size(last):.3f} "
                      f"({ring_size(last) / size[test_end]:.2f} of the test-trial end), "
                      f"largest |eigenvalue| {min(tops):.4f} to {max(tops):.4f}")

            # Fixed point at the centre of the ring.
            origin = (states[:, t_stim - 1].mean(axis=0) if period == "Memory"
                      else states[:, test_end].mean(axis=0))
            centre, residual = find_fixed_point(origin, u_hold)
            eig = np.abs(np.linalg.eigvals(jacobian(centre, u_hold)))
            eig = np.sort(eig)[::-1]
            print(f"    fixed point at the centre{'' if residual < 1e-8 else ' (NOT CONVERGED)'}: "
                  f"|F(h) - h| {residual:.1e}, "
                  f"{np.linalg.norm(centre - origin) / size[test_end]:.2f} ring sizes from the start of the search, "
                  f"read-out amplitude {amplitude(centre):.3f}, largest |eigenvalue| {np.round(eig[:4], 4).tolist()}, "
                  f"{int((eig > 1.0).sum())} above 1 -> {'UNSTABLE' if eig[0] > 1.0 else 'stable'}")
