"""The trained networks of Driscoll et al. 2024 in plain NumPy.

Written for the held-input check (held_input_check.py) of
docs/two_task_rnn.md. It re-implements, without TensorFlow, the few pieces of
the paper's code (`stepnet/` of github.com/lauradriscoll/flexible_multitask)
that the check needs, so a published network can be run from its
`model_params.npz` and `hp.json` alone:

- the leaky RNN step of `LeakyRNNCell.call` (stepnet/network.py), which is
  also `rnn_vanilla` in stepnet/tools_lnd.py, with the noise switched off as
  in every analysis of the paper;
- the linear readout of `Model._build_fused`;
- the test trials of `delaygo_` (stepnet/task.py, mode 'test') with the rule
  input of `generate_trials`;
- the performance measure of `get_perf` (stepnet/network.py).

Arrays here are (trial, time, unit); the paper's code uses (time, trial, unit).
"""
import json
from pathlib import Path

import numpy as np

# Order of the rule inputs: rules_dict['all'] of stepnet/task.py.
ALL_RULES = ['fdgo', 'reactgo', 'delaygo', 'fdanti', 'reactanti', 'delayanti',
             'delaydm1', 'delaydm2', 'contextdelaydm1', 'contextdelaydm2', 'multidelaydm',
             'dmsgo', 'dmsnogo', 'dmcgo', 'dmcnogo']
ANTI_RULES = ('delayanti',)

# Test-mode timing of delaygo_ in ms: fixation, stimulus, memory and response periods.
TEST_STIM_ON_MS, TEST_STIM_OFF_MS, TEST_FIX_OFF_MS, TEST_END_MS = 500, 1000, 2000, 2500
N_TEST_LOCATIONS, N_TEST_MODALITIES = 40, 2


class PaperNetwork:
    """One trained LeakyRNN: weights, hyperparameters and the noise-free update."""

    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        with open(model_dir / 'hp.json') as f:
            self.hp = json.load(f)
        if self.hp['rnn_type'] != 'LeakyRNN' or self.hp.get('use_separate_input'):
            raise ValueError('only the fused LeakyRNN is implemented')
        if self.hp['activation'] != 'softplus':
            raise ValueError('only softplus is implemented')

        # model_params.npz holds the four trainable variables in creation order
        # (get_model_params in stepnet/tools_lnd.py): 'w_in' is the whole RNN kernel
        # [inputs; recurrent] x units, 'b_in' the RNN bias.
        params = np.load(model_dir / 'model_params.npz')
        kernel = params['w_in'].astype(float)
        self.n_input, self.n_rnn = int(self.hp['n_input']), int(self.hp['n_rnn'])
        if kernel.shape != (self.n_input + self.n_rnn, self.n_rnn):
            raise ValueError(f'unexpected kernel shape {kernel.shape}')
        self.w_in = kernel[:self.n_input]                  # (input, unit)
        self.w_rec = kernel[self.n_input:]                 # (presynaptic unit, unit)
        self.bias = params['b_in'].astype(float)
        self.w_out = params['w_out'].astype(float)         # (unit, output)
        self.b_out = params['b_out'].astype(float)
        self.dt = float(self.hp['dt'])
        self.alpha = self.dt / float(self.hp['tau'])       # update fraction per step

    def step(self, h, x):
        """One noise-free update; h is (..., unit), x is (..., input)."""
        pre = x @ self.w_in + h @ self.w_rec + self.bias
        return (1 - self.alpha) * h + self.alpha * np.logaddexp(0.0, pre)

    def jacobian(self, h, x):
        """d step / d h at one state: entry (i, j) is d h_new[i] / d h[j]."""
        pre = x @ self.w_in + h @ self.w_rec + self.bias
        slope = 1.0 / (1.0 + np.exp(-pre))                 # derivative of softplus
        return (1 - self.alpha) * np.eye(self.n_rnn) + self.alpha * slope[:, None] * self.w_rec.T

    def readout(self, h):
        """Network output (fixation, sin, cos) of the states h."""
        return h @ self.w_out + self.b_out

    def run(self, x):
        """States (trial, time, unit) of the inputs x (trial, time, input), from a zero state."""
        h = np.zeros((x.shape[0], self.n_rnn))
        states = np.empty((x.shape[0], x.shape[1], self.n_rnn))
        for t in range(x.shape[1]):
            h = self.step(h, x[:, t])
            states[:, t] = h
        return states


def rule_channel(rule, hp):
    """Input channel of a rule (get_rule_index in stepnet/task.py)."""
    return int(hp['rule_start']) + ALL_RULES.index(rule)


def test_trials(rule, hp):
    """Noise-free test trials of MemoryPro ('delaygo') or MemoryAnti ('delayanti').

    Returns the inputs (trial, time, input), the response direction of each trial
    (radians) and the first step of the stimulus, memory and response periods with
    the trial length, as a dict.
    """
    dt = float(hp['dt'])
    stim_on, stim_off, fix_off, n_steps = (int(ms / dt) for ms in
                                           (TEST_STIM_ON_MS, TEST_STIM_OFF_MS, TEST_FIX_OFF_MS, TEST_END_MS))
    n_trials = N_TEST_LOCATIONS * N_TEST_MODALITIES
    location_index, modality_index = np.unravel_index(np.arange(n_trials),
                                                      (N_TEST_LOCATIONS, N_TEST_MODALITIES))
    stim_locs = 2 * np.pi * location_index / N_TEST_LOCATIONS
    n_ring = int(hp['n_eachring'])                         # 2: the (sin, cos) of the direction

    x = np.zeros((n_trials, n_steps, int(hp['n_input'])))
    x[:, :fix_off, 0] = 1.0                                # fixation input
    for i in range(n_trials):
        first = 1 + modality_index[i] * n_ring
        x[i, stim_on:stim_off, first:first + n_ring] = (np.sin(stim_locs[i]), np.cos(stim_locs[i]))
    x[:, :, rule_channel(rule, hp)] = 1.0                  # rule input, on for the whole trial

    response_locs = (stim_locs + np.pi) % (2 * np.pi) if rule in ANTI_RULES else stim_locs
    epochs = {'stim1': stim_on, 'delay1': stim_off, 'go1': fix_off, 'end': n_steps}
    return x, response_locs, epochs


def performance(output_last, response_locs):
    """Fraction of correct trials from the outputs at the last step (get_perf)."""
    decoded = np.mod(np.arctan2(output_last[:, 1], output_last[:, 2]), 2 * np.pi)
    distance = np.abs(response_locs - decoded)
    distance = np.minimum(distance, 2 * np.pi - distance)
    return float(np.mean((distance < 0.1 * np.pi) & (output_last[:, 0] <= 0.5)))
