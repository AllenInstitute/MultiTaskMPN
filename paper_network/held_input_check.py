"""Is the Response ring of a published two-task network a ring of fixed points?

Fig. 2f-i of Driscoll et al. 2024 draw a ring of fixed points in the Memory and
in the Response period of the MemoryPro / MemoryAnti network, with a separate
point at its centre.
The fixed points come from an optimisation that stops when
q = 0.5 * |F(h) - h|^2 is below a tolerance (1e-6 for the stored files), so a
state that still moves slowly is also returned. This check asks what those
states are when the input of the period simply stays on:

A. the NumPy copy of the network (paper_network.py) against the published
   performance and against the stored fixed points (q and Jacobians);
B. where the same stimulus lies in the two tasks (cosine between the rings);
C. the input of the Memory or Response period held for 20 s and longer: ring
   size, q and output amplitude over time, the ring that is left when every
   trial is below a tolerance on q, and the fixed point at the centre;
D. every fixed point a damped Newton search reaches under the Response input
   from several hundred starting states, with its stability (Newton steps also
   reach unstable fixed points, which a simulation never does);
E. the stored fixed points of the paper: their q, position, read-out and
   eigenvalues, where a Newton search and a simulation take each of them.

usage (the downloaded files are data, so run Python isolated):
    python -I paper_network/held_input_check.py MODEL_DIR
"""
import argparse
import sys
from pathlib import Path

import numpy as np

# `python -I` leaves the script folder off the path; it holds only the files of this check.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_network import ALL_RULES, PaperNetwork, performance, test_trials  # noqa: E402

RULES = ('delaygo', 'delayanti')
RULE_LABEL = {'delaygo': 'MemoryPro (delaygo)', 'delayanti': 'MemoryAnti (delayanti)'}
# period -> (epoch key of its first step, epoch key of the step after it, longest duration in training (ms))
PERIODS = {'Memory': ('delay1', 'go1', 1600), 'Response': ('go1', 'end', 700)}
HOLD_MS = 20000
LONG_HOLD_MARKS_MS = (20000, 100000, 1000000)
TOLERANCES = (1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10)
HOLD_START_MARKS_MS = (1000, 2000, 4000, 8000, 20000)   # held Response states used as search starts
SHRINK = (0.0, 0.1, 0.25, 0.5, 0.75)                    # ring states moved toward the ring's mean
CONVERGED = 1e-9                                        # |F(h) - h| of an exact fixed point
SAME_POINT = 1e-3                                       # distance (in ring sizes) below which two are one
STORED_FIXED_POINTS = 'interp_tasks_small_init_mov/delayanti_delaygo/tol_q_e_6.0'
PAPER_STABILITY_THRESHOLDS = (1.0, 1.05, 2.0)           # max eigenvalue above which the figures draw 'unstable'


def ring_size(points):
    """Root mean squared distance of the points from their mean."""
    return float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean()))


def ring_plane(ring):
    """Centre of a ring of states, the plane of its top two principal components and its radius there."""
    centre = ring.mean(axis=0)
    plane = np.linalg.svd(ring - centre, full_matrices=False)[2][:2]
    radius = float(np.sqrt((((ring - centre) @ plane.T) ** 2).sum(axis=1).mean()))
    return centre, plane, radius


def plane_radius(points, ring):
    """Distance of each point from the ring's centre inside the ring's plane, in ring radii."""
    centre, plane, radius = ring_plane(ring)
    return np.linalg.norm((np.atleast_2d(points) - centre) @ plane.T, axis=1) / radius


def time_constant(eigenvalue, dt):
    """Time constant (s) of the mode with this eigenvalue modulus: of its decay below 1, of its growth above."""
    return abs(dt / np.log(eigenvalue)) / 1000


def gain_summary(net, ring, x):
    """In which regime of the softplus the units work at the ring states under the input x."""
    pre = x @ net.w_in + ring @ net.w_rec + net.bias
    slope = 1.0 / (1.0 + np.exp(-pre))
    variance = ring.var(axis=0)
    share = np.sort(variance)[::-1].cumsum() / variance.sum()
    depth = slope.max(axis=0) - slope.min(axis=0)       # change of each unit's slope around the ring
    return (f'slope mean {slope.mean():.3f}, below 0.1 in {np.mean(slope < 0.1):.2f} and above 0.9 in '
            f'{np.mean(slope > 0.9):.2f} of the unit-state pairs; change of a unit\'s slope around the ring: '
            f'median {np.median(depth):.3f}, 90% {np.quantile(depth, 0.9):.3f}, weighted by ring variance '
            f'{(variance * depth).sum() / variance.sum():.3f}; units holding 90% of the ring variance '
            f'{int(np.argmax(share >= 0.9)) + 1} of {ring.shape[1]}')


def q_of(net, h, x):
    """q = 0.5 * |F(h) - h|^2 of each state under the input x."""
    return 0.5 * ((net.step(h, x) - h) ** 2).sum(axis=-1)


def amplitude(net, h):
    """Length of the (sin, cos) read-out of each state."""
    return np.linalg.norm(net.readout(h)[..., 1:3], axis=-1)


def eigenvalue_moduli(net, h, x):
    """Moduli of the Jacobian's eigenvalues at one state, largest first."""
    return np.sort(np.abs(np.linalg.eigvals(net.jacobian(h, x))))[::-1]


def find_fixed_point(net, h0, x, n_iter=500):
    """Damped Newton (Levenberg-Marquardt) search for F(h) = h from h0; returns (h, |F(h) - h|)."""
    eye = np.eye(net.n_rnn)
    h, damping = np.array(h0, dtype=float), 1e-3
    g = net.step(h, x) - h
    for _ in range(n_iter):
        if np.linalg.norm(g) < 1e-13 or damping > 1e8:
            break
        a = net.jacobian(h, x) - eye
        h_new = h + np.linalg.solve(a.T @ a + damping * eye, -a.T @ g)
        g_new = net.step(h_new, x) - h_new
        if np.isfinite(g_new).all() and np.linalg.norm(g_new) < np.linalg.norm(g):
            h, g, damping = h_new, g_new, max(damping / 3, 1e-12)
        else:
            damping *= 4
    return h, float(np.linalg.norm(g))


def hold(net, h0, x_hold, n_steps):
    """States (trial, n_steps + 1, unit) from h0 with the input x_hold held; index 0 is h0."""
    states = np.empty((h0.shape[0], n_steps + 1, net.n_rnn))
    states[:, 0] = h0
    with np.errstate(all='ignore'):                        # unbounded activity overflows; handled by the caller
        for k in range(n_steps):
            states[:, k + 1] = net.step(states[:, k], x_hold)
    return states


def merge_points(points, tolerance):
    """Greedy list of [point, count] of the points farther than `tolerance` from each other."""
    merged = []
    for point in points:
        for entry in merged:
            if np.linalg.norm(entry[0] - point) < tolerance:
                entry[1] += 1
                break
        else:
            merged.append([point, 1])
    return merged


def describe_fixed_points(net, merged, x_hold, ring, limit=12):
    """Print the distinct fixed points (most often reached first) and a summary by stability.

    `ring` holds the trial states the positions are measured against: the distance from
    their mean in ring sizes, and the radius inside the ring's plane in ring radii (0 is
    the centre of the ring as a figure of that plane shows it, 1 is on the ring).
    """
    size, centre = ring_size(ring), ring.mean(axis=0)
    rows = []
    for h_star, count in sorted(merged, key=lambda entry: -entry[1]):
        eig = eigenvalue_moduli(net, h_star, x_hold)
        out = net.readout(h_star)[1:3]                     # (sin, cos)
        rows.append((count, np.linalg.norm(h_star - centre) / size, float(plane_radius(h_star, ring)[0]),
                     np.linalg.norm(out), np.degrees(np.arctan2(out[0], out[1])) % 360, eig[:3],
                     int((eig > 1.0).sum())))
    for count, distance, radius, amp, angle, eig, n_unstable in rows[:limit]:
        print(f'    - reached by {count} searches: {distance:.2f} ring sizes from the ring\'s mean, radius '
              f'{radius:.2f} inside the ring\'s plane, read-out amplitude {amp:.3f} at {angle:.0f} deg, '
              f'largest |eigenvalue| {np.round(eig, 5).tolist()} (time constant '
              f'{time_constant(eig[0], net.dt):.1f} s), {n_unstable} above 1 -> '
              f'{"UNSTABLE" if n_unstable else "stable"}')
    if len(rows) > limit:
        print(f'    ... {len(rows) - limit} more')
    for n_unstable in sorted({row[6] for row in rows}):
        group = [row for row in rows if row[6] == n_unstable]
        top = [row[5][0] for row in group]
        print(f'    {len(group)} fixed points with {n_unstable} eigenvalues above 1: radius '
              f'{min(r[2] for r in group):.2f} to {max(r[2] for r in group):.2f} inside the ring\'s plane, '
              f'amplitude {min(r[3] for r in group):.3f} to {max(r[3] for r in group):.3f}, '
              f'largest |eigenvalue| {min(top):.6f} to {max(top):.6f}')


# ---------------------------------------------------------------------------------------------- A
def check_copy(net, trials, states):
    """Performance of the NumPy copy on the noise-free test trials."""
    print('\nA. NumPy copy of the network on the noise-free test trials (40 directions x 2 modalities)')
    for rule in RULES:
        x, response_locs, epochs = trials[rule]
        out = net.readout(states[rule][:, -1])
        decoded = np.mod(np.arctan2(out[:, 1], out[:, 2]), 2 * np.pi)
        error = np.degrees(np.abs(np.angle(np.exp(1j * (decoded - response_locs)))))
        before_go = net.readout(states[rule][:, epochs['go1'] - 1])
        print(f'   {RULE_LABEL[rule]:24s} performance {performance(out, response_locs):.3f}, response error '
              f'median {np.median(error):.2f} deg, max {error.max():.2f} deg, amplitude {amplitude(net, states[rule][:, -1]).mean():.3f}; '
              f'fixation output {before_go[:, 0].mean():.3f} before the go cue, {out[:, 0].mean():.3f} at the end')
    print(f'   weight norms: input {np.linalg.norm(net.w_in):.2f}, recurrent {np.linalg.norm(net.w_rec):.2f}, '
          f'read-out {np.linalg.norm(net.w_out):.2f}')
    for rule in RULES:
        x, _, epochs = trials[rule]
        for label, t in (('end of Memory', epochs['go1'] - 1), ('end of Response', epochs['end'] - 1)):
            ring = states[rule][:, t]
            print(f'   {RULE_LABEL[rule]}, {label}: mean(h^2) {np.mean(ring ** 2):.5f} (whole trial '
                  f'{np.mean(states[rule] ** 2):.5f}), {gain_summary(net, ring, x[0, t])}')


# ---------------------------------------------------------------------------------------------- B
def same_stimulus_cosine(net, trials, states):
    """Cosine between the rings of the two tasks at the same stimulus, per modality."""
    print('\nB. Same stimulus in the two tasks: cosine between the fitted rings, state = c + A u(stimulus)')
    x, _, epochs = trials['delaygo']
    probe_angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    probe = np.stack([np.cos(probe_angles), np.sin(probe_angles)], axis=1)
    times = (('end of Stimulus', epochs['delay1'] - 1), ('mid Memory', (epochs['delay1'] + epochs['go1']) // 2),
             ('end of Memory', epochs['go1'] - 1), ('end of Response', epochs['end'] - 1))
    for modality in (0, 1):
        chosen = np.arange(modality, x.shape[0], 2)        # trials alternate between the two modalities
        first = 1 + 2 * modality
        theta = np.arctan2(x[chosen, epochs['stim1'], first], x[chosen, epochs['stim1'], first + 1])
        design = np.stack([np.cos(theta), np.sin(theta), np.ones_like(theta)], axis=1)
        cells = []
        for label, t in times:
            rings, r2 = {}, {}
            for rule in RULES:
                points = states[rule][chosen, t]
                coef, *_ = np.linalg.lstsq(design, points, rcond=None)
                residual = points - design @ coef
                r2[rule] = 1 - (residual ** 2).sum() / ((points - points.mean(axis=0)) ** 2).sum()
                rings[rule] = probe @ coef[:2]
            a, b = rings['delaygo'], rings['delayanti']
            cosine = np.mean((a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))
            cells.append(f'{label} {cosine:+.2f} (R2 {r2["delaygo"]:.3f}/{r2["delayanti"]:.3f})')
        print(f'   modality {modality + 1}: ' + '; '.join(cells))


# ---------------------------------------------------------------------------------------------- C
def held_input_report(net, rule, period, trial, states, long_marks_ms):
    """Hold the input of one period and print what happens to the ring of trial states."""
    x, _, epochs = trial
    dt = net.dt
    first_key, next_key, longest_ms = PERIODS[period]
    start, n_test = epochs[first_key], epochs[next_key] - epochs[first_key]
    x_hold = x[0, start]
    assert np.allclose(x[:, start:start + n_test], x_hold), 'the input of the period is not constant'
    hold_steps = int(HOLD_MS / dt)
    held = hold(net, states[:, start - 1], x_hold, hold_steps + 1)       # index k = k steps of the period

    # A trial has left the ring when its state norm exceeds 5 times the largest norm any
    # trial had inside the test trial (softplus activity is unbounded).
    norms = np.linalg.norm(held, axis=2)
    limit = 5 * np.linalg.norm(states, axis=2).max()
    escaped = np.maximum.accumulate(~np.isfinite(norms) | (norms > limit), axis=1)
    n_escaped = escaped.sum(axis=0)
    first_escape = int(np.argmax(n_escaped > 0)) if n_escaped[-1] else None
    last_ok = (first_escape - 1) if first_escape is not None else hold_steps
    held = np.where(np.isfinite(held), held, 0.0)
    q = 0.5 * ((held[:, 1:] - held[:, :-1]) ** 2).sum(axis=2)            # q of the state after k steps
    size = np.array([ring_size(held[:, k]) for k in range(held.shape[1])])
    reference = size[n_test]                                             # end of the period in the test trial

    print(f'\n  {period} input held, {RULE_LABEL[rule]}; time from the start of {period}')
    print(f'    {"time (ms)":>10s}{"median q":>12s}{"max q":>12s}{"amplitude":>11s}{"ring size":>11s}{"relative":>10s}')
    notes = {0: 'start', int(n_test * dt): 'end of the period in the test trial',
             longest_ms: 'longest period in training'}
    for ms in sorted({0, int(n_test * dt), longest_ms, 2000, 4000, 8000, 16000, HOLD_MS}):
        k = int(round(ms / dt))
        if k > last_ok:
            print(f'    {ms:10d}   activity of {int(n_escaped[k])} of {x.shape[0]} trials has grown without bound'
                  f'   {notes.get(ms, "")}')
            continue
        print(f'    {ms:10d}{np.median(q[:, k]):12.1e}{q[:, k].max():12.1e}{amplitude(net, held[:, k]).mean():11.3f}'
              f'{size[k]:11.4f}{size[k] / reference:10.3f}   {notes.get(ms, "")}')
    if first_escape is not None:
        print(f'    UNBOUNDED: the first trial leaves the ring {int(first_escape * dt)} ms after the start of '
              f'{period}; {int(n_escaped[-1])} of {x.shape[0]} trials within {HOLD_MS // 1000} s')

    print('    tolerance on q -> first time every trial is below it, and the ring left then '
          '(relative to the end of the period in the test trial):')
    for tolerance in TOLERANCES:
        below = np.where(q[:, :last_ok + 1].max(axis=0) < tolerance)[0]
        if not below.size:
            print(f'      q < {tolerance:.0e}: not reached within {HOLD_MS // 1000} s')
            continue
        k = int(below[0])
        print(f'      q < {tolerance:.0e}: after {int(k * dt):6d} ms, ring size {size[k]:.4f} ({size[k] / reference:.3f})')

    if first_escape is None:
        last = held[:, hold_steps]
        tops = np.array([eigenvalue_moduli(net, h, x_hold)[0] for h in last[::10]])
        slowest = -dt / np.log(tops[tops < 1]) / 1000 if (tops < 1).any() else np.array([np.inf])
        print(f'    states after {HOLD_MS // 1000} s: ring size {ring_size(last):.4f} ({ring_size(last) / reference:.3f} '
              f'of the test-trial end), largest |eigenvalue| {tops.min():.6f} to {tops.max():.6f} '
              f'(slowest time constant {slowest.min():.1f} to {slowest.max():.1f} s where below 1)')

    # Longer holds: only the states at the marks are kept.
    h = states[:, start - 1].copy()
    k, kept = 0, {}
    with np.errstate(all='ignore'):
        for ms in sorted(long_marks_ms):
            for _ in range(int(round(ms / dt)) - k):
                h = net.step(h, x_hold)
            k = int(round(ms / dt))
            kept[ms] = h.copy()
    print('    longer holds:')
    for ms, h_mark in kept.items():
        gone = ~np.isfinite(h_mark).all(axis=1) | (np.linalg.norm(np.nan_to_num(h_mark), axis=1) > limit)
        if gone.any():
            print(f'      {ms / 1000:8.0f} s: activity of {int(gone.sum())} of {x.shape[0]} trials has grown without bound')
            continue
        n_distinct = len(merge_points(h_mark, SAME_POINT * reference))
        print(f'      {ms / 1000:8.0f} s: ring size {ring_size(h_mark):.4f} ({ring_size(h_mark) / reference:.3f}), '
              f'max q {q_of(net, h_mark, x_hold).max():.1e}, amplitude {amplitude(net, h_mark).mean():.3f}, '
              f'{n_distinct} distinct states among {x.shape[0]} trials')

    # Fixed point at the centre of the ring: from the end-of-Context state for Memory (same
    # input as Context), from the mean of the ring for Response.
    origin = (states[:, epochs['stim1'] - 1].mean(axis=0) if period == 'Memory'
              else held[:, n_test].mean(axis=0))
    centre, residual = find_fixed_point(net, origin, x_hold)
    eig = eigenvalue_moduli(net, centre, x_hold)
    print(f'    fixed point at the centre{"" if residual < CONVERGED else " (NOT CONVERGED)"}: |F(h) - h| {residual:.1e}, '
          f'{np.linalg.norm(centre - origin) / reference:.2f} ring sizes from the start of the search, '
          f'{np.linalg.norm(centre - held[:, n_test].mean(axis=0)) / reference:.2f} from the ring\'s mean, radius '
          f'{float(plane_radius(centre, held[:, n_test])[0]):.2f} inside the ring\'s plane, read-out '
          f'amplitude {float(amplitude(net, centre)):.3f}, largest |eigenvalue| {np.round(eig[:4], 5).tolist()}, '
          f'{int((eig > 1.0).sum())} above 1 -> {"UNSTABLE" if eig[0] > 1.0 else "stable"}')
    return held


# ---------------------------------------------------------------------------------------------- D
def response_fixed_point_search(net, rule, trial, held):
    """Fixed points a Newton search reaches under the Response input, from many starting states."""
    x, _, epochs = trial
    dt = net.dt
    start, n_test = epochs['go1'], epochs['end'] - epochs['go1']
    x_hold = x[0, start]
    ring = held[:, n_test]                                  # end of the test trial's Response
    size, centre = ring_size(ring), ring.mean(axis=0)

    starts = {'end of Response (test trial)': ring, 'end of Memory': held[::2, 0]}
    for ms in HOLD_START_MARKS_MS:
        starts[f'after {ms / 1000:g} s of Response'] = held[::2, int(ms / dt)]
    for shrink in SHRINK:
        starts[f'ring shrunk to {shrink:g} of its size'] = centre + shrink * (ring[::2] - centre)

    converged, stalled = [], {}
    for family, points in starts.items():
        for h0 in points:
            h_star, residual = find_fixed_point(net, h0, x_hold)
            if residual < CONVERGED:
                converged.append(h_star)
            else:
                stalled.setdefault(family, []).append(residual)
    merged = merge_points(converged, SAME_POINT * size)
    n_starts = sum(len(points) for points in starts.values())
    print(f'\n  {RULE_LABEL[rule]}: Response input, {n_starts} searches from {len(starts)} families of starting '
          f'states; the trial ring at the end of Response has size {size:.4f}')
    print(f'    converged searches {len(converged)}, distinct fixed points {len(merged)}')
    describe_fixed_points(net, merged, x_hold, ring)
    for family, residuals in stalled.items():
        print(f'    searches that did not converge, {family}: {len(residuals)} '
              f'(|F(h) - h| {min(residuals):.1e} to {max(residuals):.1e})')
    if not stalled:
        print('    every search converged')


# ---------------------------------------------------------------------------------------------- E
def quantiles(values, fmt='.2e'):
    """'min / 10% / median / 90% / max' of the values."""
    return ' / '.join(format(v, fmt) for v in np.quantile(values, [0, 0.1, 0.5, 0.9, 1]))


def stored_points_report(net, path, trials, states):
    """What the fixed points stored with the paper are under the input they were found for."""
    with np.load(path, allow_pickle=False) as data:
        xstar, qstar = data['xstar'].astype(float), data['qstar'].astype(float)
        inputs, jacobians = data['inputs'].astype(float), data['J_xstar']
        epoch_steps = data['epoch_inds']
    x_hold = inputs[0]
    rule_values = x_hold[net.hp['rule_start']:]
    rule = ALL_RULES[int(np.argmax(rule_values))]
    period = 'Response' if x_hold[0] < 0.5 else 'Memory'
    x, _, epochs = trials[rule]
    last_step = epochs[PERIODS[period][1]] - 1
    ring = states[rule][:, last_step]                       # trial states at the end of the period
    size, centre = ring_size(ring), ring.mean(axis=0)
    print(f'\n  {path.name}: {len(xstar)} stored points, {period} (steps {epoch_steps.min()}-{epoch_steps.max()})')
    print(f'    input: fixation {x_hold[0]:g}, stimulus {np.round(x_hold[1:5], 3).tolist()}, rule inputs '
          + ', '.join(f'{ALL_RULES[i]} {v:g}' for i, v in enumerate(rule_values) if v)
          + f'; the same for every point: {bool(np.allclose(inputs, x_hold))}')

    q_own = q_of(net, xstar, x_hold)
    checked = qstar > 1e-9                                  # below this the float32 of the stored run dominates
    print(f'    stored q: min / 10% / median / 90% / max = {quantiles(qstar)}; '
          f'below 1e-6: {int((qstar < 1e-6).sum())}, 1e-8: {int((qstar < 1e-8).sum())}, '
          f'1e-10: {int((qstar < 1e-10).sum())}, 1e-12: {int((qstar < 1e-12).sum())}')
    print(f'    q recomputed with the NumPy copy: {quantiles(q_own)}; |log10 of the ratio to the stored q| '
          f'median {np.median(np.abs(np.log10(q_own[checked] / qstar[checked]))):.4f}, '
          f'max {np.abs(np.log10(q_own[checked] / qstar[checked])).max():.4f} ({int(checked.sum())} points above 1e-9)')
    sample = np.linspace(0, len(xstar) - 1, min(len(xstar), 20)).astype(int)
    own = np.stack([net.jacobian(xstar[i], x_hold) for i in sample])
    print(f'    stored Jacobians against the NumPy copy ({len(sample)} points): max difference '
          f'{np.abs(own - jacobians[sample]).max():.1e} as stored, '
          f'{np.abs(own - jacobians[sample].transpose(0, 2, 1)).max():.1e} transposed')

    distance = np.linalg.norm(xstar - centre, axis=1) / size
    radius = plane_radius(xstar, ring)
    inside, on_ring = radius < 0.5, radius >= 0.5
    print(f'    trial ring at the end of {period} ({RULE_LABEL[rule]}): size {size:.4f}; stored points lie '
          f'{quantiles(distance, ".2f")} ring sizes from its mean, at radius {quantiles(radius, ".2f")} inside '
          f'the ring\'s plane: {int(inside.sum())} inside the ring (radius below 0.5), {int(on_ring.sum())} on it')
    print(f'    read-out amplitude: on the ring {quantiles(amplitude(net, xstar[on_ring]), ".3f")}'
          + (f'; inside {quantiles(amplitude(net, xstar[inside]), ".3f")}' if inside.any() else ''))

    eigenvalues = np.linalg.eigvals(jacobians.astype(float))
    top_real, top_modulus = eigenvalues.real.max(axis=1), np.abs(eigenvalues).max(axis=1)
    print(f'    largest eigenvalue of the stored Jacobians (real part; modulus {quantiles(top_modulus, ".5f")}): '
          f'on the ring {quantiles(top_real[on_ring], ".5f")}'
          + (f'; inside {quantiles(top_real[inside], ".5f")}' if inside.any() else ''))
    print('    drawn as unstable by the paper\'s rule (largest real part above the threshold), on the ring: '
          + ', '.join(f'{int((top_real[on_ring] > th).sum())} of {int(on_ring.sum())} at {th:g}'
                      for th in PAPER_STABILITY_THRESHOLDS)
          + '; inside: ' + ', '.join(f'{int((top_real[inside] > th).sum())} of {int(inside.sum())} at {th:g}'
                                     for th in PAPER_STABILITY_THRESHOLDS))

    # Newton search from every stored point: does an exact fixed point lie next to it?
    polished, moved, residuals = [], [], []
    for h0 in xstar:
        h_star, residual = find_fixed_point(net, h0, x_hold)
        residuals.append(residual)
        if residual < CONVERGED:
            polished.append(h_star)
            moved.append(np.linalg.norm(h_star - h0) / size)
    residuals = np.array(residuals)
    print(f'    Newton search from each stored point: {len(polished)} of {len(xstar)} reach an exact fixed point'
          + (f', moving {quantiles(np.array(moved), ".3f")} ring sizes' if moved else '')
          + (f'; the others stop at |F(h) - h| {residuals[residuals >= CONVERGED].min():.1e} to '
             f'{residuals[residuals >= CONVERGED].max():.1e}' if (residuals >= CONVERGED).any() else ''))
    if polished:
        merged = merge_points(polished, SAME_POINT * size)
        print(f'    distinct exact fixed points reached: {len(merged)}')
        describe_fixed_points(net, merged, x_hold, ring)

    # Simulation from every stored point with its input held.
    marks_ms = (2000, 8000, 20000, 100000, 1000000)
    h, k = xstar.copy(), 0
    print('    simulation from the stored points with their input held (displacement in ring sizes):')
    for ms in marks_ms:
        for _ in range(int(round(ms / net.dt)) - k):
            h = net.step(h, x_hold)
        k = int(round(ms / net.dt))
        shift = np.linalg.norm(h - xstar, axis=1) / size
        print(f'      {ms / 1000:6.0f} s: displacement {quantiles(shift, ".3f")}; size of the set '
              f'{ring_size(h):.4f} ({ring_size(h) / ring_size(xstar):.3f} of the stored set), '
              f'max q {q_of(net, h, x_hold).max():.1e}, {len(merge_points(h, SAME_POINT * size))} distinct states')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model_dir', type=Path, help='folder of the network (hp.json, model_params.npz)')
    parser.add_argument('--long-hold-ms', type=float, nargs='+', default=list(LONG_HOLD_MARKS_MS),
                        help='times of the longer holds (ms)')
    parser.add_argument('--skip-search', action='store_true', help='skip the Newton searches of D and E')
    args = parser.parse_args()

    net = PaperNetwork(args.model_dir)
    print(f'{args.model_dir.name}')
    print(f'{net.n_rnn} units, {net.hp["activation"]}, time step {net.dt:g} ms, time constant {net.hp["tau"]:g} ms, '
          f'update fraction per step {net.alpha:g}')
    trials = {rule: test_trials(rule, net.hp) for rule in RULES}
    states = {rule: net.run(trials[rule][0]) for rule in RULES}
    epochs = trials['delaygo'][2]
    print('test trial (steps): Context 0-{}, Stimulus {}-{}, Memory {}-{}, Response {}-{}'.format(
        epochs['stim1'] - 1, epochs['stim1'], epochs['delay1'] - 1, epochs['delay1'], epochs['go1'] - 1,
        epochs['go1'], epochs['end'] - 1))

    check_copy(net, trials, states)
    same_stimulus_cosine(net, trials, states)

    print(f'\nC. Input of one period held for {HOLD_MS // 1000} s and longer')
    held = {}
    for period in PERIODS:
        for rule in RULES:
            held[period, rule] = held_input_report(net, rule, period, trials[rule], states[rule], args.long_hold_ms)
            sys.stdout.flush()
    if args.skip_search:
        return

    print('\nD. Fixed points under the Response input (damped Newton search from many states)')
    for rule in RULES:
        response_fixed_point_search(net, rule, trials[rule], held['Response', rule])
        sys.stdout.flush()

    stored = sorted((args.model_dir / STORED_FIXED_POINTS).glob('*.npz'))
    print(f'\nE. Fixed points stored with the paper ({STORED_FIXED_POINTS}): {len(stored)} files found')
    for path in stored:
        stored_points_report(net, path, trials, states)
        sys.stdout.flush()


if __name__ == '__main__':
    main()
