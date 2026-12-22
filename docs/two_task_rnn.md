# Two-task RNN: which training setting gives which solution

A record of the study of 2026-12-13 and 2026-12-14 that trained vanilla RNNs
on the two-task set of `two_task/` (MemoryPro `delaygo` and MemoryAnti
`delayanti`) and compared them with Fig. 2 of Driscoll, Shenoy and Sussillo,
"Flexible multitask computation in recurrent networks utilizes shared
dynamical motifs", Nature Neuroscience 2024
(doi 10.1038/s41593-024-01668-6), called "the paper" below.

**Status.** The study was run with working scripts, which are tracked in
`two_task_rnn/` and `paper_network/` since 2026-12-14 as they were written,
with only their paths changed (see [Files](#files)); their networks, logs and
figures are in the gitignored `twotasks_rnn/`. They are not a pipeline like
`two_task/`: the experiment folders still have no two-task RNN script
(`one_task/one_task_rnn.py` trains the single-task RNN only). The numbers
below were read back from the run logs on 2026-12-14. The paper's own Fig. 2
network was examined on the same day from its published weights (see
[The paper's own network](#the-papers-own-network)).

## Summary

The same two tasks have two different solutions, and the training objective
decides which one a network learns. Neither is a bug.

- **Our setting** (tanh, random initialization, activity and weight L2 both
  1e-3, no noise). The same stimulus is stored at the same place in both
  tasks. The task is kept as an offset of the whole ring, set early in the
  trial, and the inversion of MemoryAnti is applied when the response starts.
- **The paper's setting** (softplus, diagonal initialization, strong activity
  penalty, weak weight penalty, noise). The same stimulus is stored at
  opposite places in the two tasks, which is the picture of the paper's
  Fig. 2d. Only the rule cue of the Stimulus period decides the response, and
  both tasks then share one ring organized by response direction.

The measure in the table is the cosine between the two tasks' maps of the same
stimulus at the end of the Memory period: +1 means the same place, −1 means
opposite places (the paper's picture). Each row removes one component from the
paper's setting.

| Component removed from the paper's setting | Cosine at the end of Memory | Verdict |
|---|---|---|
| none (full setting) | −0.93 (seed 7), −0.95 (seed 8) | reference |
| strong activity penalty (1e-6 instead of 1.0) | +0.66 | needed |
| softplus (tanh instead) | +0.01 | needed |
| weak weight L2 (1e-3 instead of 1e-6) | +0.07 | needed |
| diagonal initialization (random instead) | −0.74 | helps; needed when there is no noise (below) |
| input and private noise | −0.94 | not needed |

Relative to our setting, four changes give the paper's solution: softplus, an
activity penalty of 0.1 or more (in our units, see
[below](#the-activity-penalty-is-not-the-same-number-in-the-two-codes)), a
weight L2 of 1e-6 and diagonal initialization. Noise is not needed. Tested
directly on two seeds each, with the penalty constant from the first batch as
in the paper (see
[The needed components in our setting](#the-needed-components-in-our-setting)):

| Changes to our setting (no noise) | Cosine at the end of Memory | Response follows the Stimulus cue |
|---|---|---|
| softplus, activity penalty 0.1, weight L2 1e-6 | −0.24, −0.45 | 0.50, 0.56 |
| the same with diagonal initialization | −0.83, −0.80 | 0.91, 0.95 |
| full paper setting, for reference | −0.93, −0.95 | 1.00, 1.00 |

One part of the paper's Fig. 2 is reproduced by none of these networks: the
ring attractor of the Response period (Fig. 2h, i). The paper-like networks
read the response from a ring that decays into a single stable fixed point
within seconds (see
[Not reproduced: the ring attractor of the Response period](#not-reproduced-the-ring-attractor-of-the-response-period)).
Training at the paper's time step of 20 ms does not change this: the decay
becomes about twice as slow, and the Response input still has one fixed
point (see [The paper's time step](#the-papers-time-step)).

The paper's own network, run from its published weights, does have that
ring: with the Response input left on, its output keeps an amplitude of 1.02
and its ring 98 to 100% of its size for 20 s, and the states then drift
along the ring to one or two stable fixed points on it (see
[The paper's own network](#the-papers-own-network)). The difference lies in
the networks, not in how fixed points are counted. Up to the Response period
that network has the solution of our paper-like networks (cosine −0.99 at
the end of Memory). It works with ten to fifteen times less activity and
four to five times larger recurrent weights than ours, after a training
about 30 to 40 times longer; which of the differences gives the Response
ring was not tested.

How the penalty is applied decides whether the network learns at all: a
constant penalty from the first batch needs a constant learning rate, and a
decaying learning rate needs the penalty to be raised gradually; at the
20 ms step the constant penalty fails even at a constant learning rate (see
[Training recipe](#training-recipe)).

Every leave-one-out row is one network (seed 7); only the full setting has two
seeds.

## The question

The paper's Fig. 2 describes a 256-unit network trained on MemoryPro and
MemoryAnti:

- Fig. 2d: in the plane of the top principal components of the MemoryAnti
  Memory states, the Stimulus-period trajectories of the same stimulus end on
  opposite sides in the two tasks.
- Fig. 2a: the Stimulus periods of the two tasks share little variance, while
  the Memory and Response periods of both tasks share a subspace.
- Text: during the Stimulus period the rule input moves the state toward "a
  different stable fixed point for each task. From that point onward, the
  state interacted with a shared ring attractor across both tasks (MemoryPro
  and MemoryAnti) and task periods (memory and response) according to the
  response direction".

The first two-task RNN trained here, in our setting, showed the opposite: in
the fixed-point figure `twotask_rnn_fixed_points_3d_seed7_stimpc_hidden_n`
the same stimulus goes to the same position in both tasks. The study asked
whether this was an error and, when it turned out not to be, which training
choices produce the paper's solution.

## Settings

All networks here are `VanillaRNN` (`core/networks.py`) with 200 hidden units
on the two-task set of `two_task/two_task.py`: 7 inputs (fixation, two
stimulus modalities as (sin, cos) pairs, two rule cues that stay on for the
whole trial) and 3 outputs (fixation, sin, cos). The update is

```
h[t] = 0.8 * h[t-1] + 0.2 * act(W_rec h[t-1] + W_input x[t] + b_hidden + noise)
output[t] = W_output h[t] + b_output
```

with Δt = 40 ms, so the hidden time constant is 200 ms. The networks of
[The paper's time step](#the-papers-time-step) use the same update with
Δt = 20 ms (time constant 100 ms).

| | Our setting | The paper (Methods and public code) | "Paper setting" as run here |
|---|---|---|---|
| Activation | tanh | softplus | softplus |
| `W_rec` initialization | Xavier (random) | 0.8 × identity | 0.8 × identity |
| Activity penalty | 1e-3 × mean(h²) | 1e-6 × sum(h²)/2 | 1.0 × mean(h²), raised from 1e-3 |
| Weight penalty | 1e-3 × sum(W²)/2 | 1e-6 × sum(W²)/2 | 1e-6 × sum(W²)/2 |
| Input noise (standard deviation) | 0 | 0.316 | 0.316 |
| Private noise inside the nonlinearity | 0 | 0.158 | 0.158 |
| Hidden units | 200 | 256 | 200 |
| Δt and time constant | 40 ms, 200 ms | 20 ms, 100 ms | 40 ms, 200 ms |
| Update fraction per step | 0.2 | 0.2 | 0.2 |
| Batch size | 128 | 64 | 128 |
| Optimizer, learning rate | Adam, 1e-3 | Adam, 1e-3 (Methods); 3.16e-4 in the released Fig. 2 network | Adam, 1e-3 |
| Learning-rate schedule | halved every 1000 batches | constant | halved every 3000 batches |
| Training length | 6000 batches (7.7 × 10⁵ trials) | until the loss stops falling, about 5 × 10⁷ trials (5.3 × 10⁷ for the Fig. 2 network) | 12000 batches (1.5 × 10⁶ trials) |
| Weight on the squared response error | 5 (fixation output × 0.5) | 25 (fixation output × 4) | 5 (fixation output × 0.5) |
| Stimulus directions | 8 (the drawn angle is replaced by the nearest of 8 directions) | any angle | 8 |
| Fixation target before the response | 1.0 | 0.8 | 1.0 |
| Period lengths and stimulus modality | drawn for each trial | one draw for the whole batch | drawn for each trial |
| Rule of a batch | one rule, drawn with a probability that follows the validation error of each rule | one rule, both equally likely | as in our setting |
| Gradient clipping | norm 10 | none | norm 10 |

Notes on the table:

- The period lengths of MemoryPro and MemoryAnti are the same in milliseconds
  in both codes (Context 300 to 700, Stimulus 200 to 1600, Memory 200 to 1600,
  Response 300 to 700). Because the paper's time constant is half of ours, its
  periods are twice as long in units of the time constant (tested in
  [The paper's time step](#the-papers-time-step)).
- The two-task ruleset of the paper's code is `mem_motifs_small =
  ['delaygo', 'delayanti']`, the same pair as our `delaygofamily`.
- The paper's public training script (`stepnet/general_model_train.py` in
  `github.com/lauradriscoll/flexible_multitask`) carries the defaults of
  another configuration (128 units, all tasks, diagonal coefficient 1). The
  values in the table follow the paper's Methods and the Fig. 2 legend (256
  units, coefficient g = 0.8 for softplus networks), which the script does
  not contradict for the penalties and the noise (`l2w = l2h = -6`,
  `sigma_rec = 1/20`, `sigma_x = 2/20`; both noise values are multiplied by
  √(2/α) = √10 in `network.py` and `task.py`).
- The Methods give the training length as about 5 × 10⁷ "training steps";
  the code counts trials (`step * batch_size_train <= max_steps`, with
  `max_steps = 1e8` in the script). The code has no stopping rule that can
  be met: a run would end when the lowest task accuracy exceeds
  `target_perf = 1.0`. The log of the Fig. 2 network ends after 47.9 hours
  (84 evaluations, one every 6.4 × 10⁵ trials), with a lowest task accuracy
  of 0.999.
- The last five rows of the table come from the task and network code
  (`stepnet/task.py`, `stepnet/network.py`): the stimulus is
  `(sin θ, cos θ)` of the drawn angle itself, while `add_x_loc` in
  `core/mpn_tasks.py` first replaces the angle by the nearest of
  `n_eachring = 8` directions; the paper's batches come from the mode
  `random` (one timing and one modality per batch), ours from
  `random_batch`; the paper's `clip_grad` is switched off (`do_clip = 0`).
- The public training script is not the exact script of the Fig. 2 run: it
  does not parse (a comma is missing in its `hp` dictionary). The `hp.json`
  of the Fig. 2 network has no `w_rec_coeff` entry; without it the public
  `network.py` starts a softplus network from 0.6 × identity, while the
  Methods give 0.8 and a comment in the cell says that all coefficients
  were changed to 0.8 on 13/05/22. The coefficient that network started
  from is therefore not recorded with it; the runs here use 0.8.
- The released Fig. 2 network (`hp.json` and `log.json`, see
  [The paper's own network](#the-papers-own-network)) confirms the paper
  column: 256 softplus units, diagonal initialization, both L2 coefficients
  1e-6, `sigma_rec = 0.05` and `sigma_x = 0.1` (0.158 and 0.316 after the
  √10 factor), Δt = 20 ms, time constant 100 ms, batches of 64. Only its
  learning rate differs from the Methods
  ("10⁻⁴ (tanh networks) to 10⁻³ (all other networks)"): 3.16e-4, the
  `lr7.0` of its folder name being −2 log₁₀ of it.
- The default learning-rate scheduler of `two_task.py` (`ReduceLROnPlateau`)
  practically never fires in these runs, so the RNN runs here use `StepLR`
  instead, stepped every 50 batches by `net.fit`. The MPN two-task runs keep
  the default, and so does one RNN (`reg1e3` without `+steplr`), which is
  therefore trained with every setting of `two_task.py` unchanged.

### The activity penalty is not the same number in the two codes

The paper reports "10⁻⁶ for both weight and activity regularization". The two
terms are built differently in its code (`stepnet/network.py`):

```python
self.cost_reg += tf.nn.l2_loss(self.h) * hp['l2_h']          # activity
self.cost_reg += hp['l2_weight'] * tf.add_n(
    [tf.nn.l2_loss(v) for v in self.weight_list])            # weights
```

`tf.nn.l2_loss` is sum(x²)/2 with no averaging, and `self.h` holds every time
step, trial and unit. The activity term is therefore

```
1e-6 × (T × B × N / 2) × mean(h²)  ≈  1e-6 × (140 × 64 × 256 / 2) × mean(h²)  ≈  1.1 × mean(h²)
```

for the mean trial length of 2800 ms (140 steps of 20 ms), batches of 64 and
256 units. Our code (`compute_loss` in `core/net_helpers.py`) uses
`reg_lambda × mean(h²)` with `reg_lambda = 1e-3`. The same nominal activity
coefficient of the paper is thus about 1000 times stronger than ours on
mean(h²), while its weight coefficient is 1000 times weaker than ours.

The task-error terms differ too, which shifts the matched value somewhat. The
paper's code multiplies the error by the mask before squaring
(`tf.square((y_shaped - y_hat) * self.c_mask)` with a mask of 5 in the
Response period and the fixation output doubled), so the squared response
error carries a weight of 25. The paper's Methods write the loss with the
mask outside the square, which would be a weight of 5. Ours stores the square
root of the mask (`add_c_mask` in `core/mpn_tasks.py`), so the weight is 5,
and the fixation output is halved. Relative to the response error the paper's
activity penalty therefore corresponds to a coefficient between about 0.2
(where the response error dominates) and 1.1 (before the response) in our
units. Both tested values, 0.1 and 1.0, bracket this range and give the same
result.

The cost mask was never varied here: every run used our mask, so the paper's
mask is not needed for its solution.

The paper's Methods state that 10⁻⁶ was "the highest level of regularization
that still resulted in greater than 80% performance on all tasks", that is,
the penalty was chosen to be as strong as the tasks allow.

## Measures

All measures use the 120 noise-free test trials of the MPN run
`delaygofamily_seed593_reg1e3+hidden200` (one timing: Context 0 to 640 ms,
Stimulus 640 to 2160 ms, Memory 2160 to 3200 ms, Response 3200 to 3520 ms),
with the rule cue overwritten as each test requires. These trials have 40 ms
steps; for a network trained at 20 ms every step is repeated, so each period
keeps its length in ms (`rnn_trials.py`).

1. **Same-stimulus cosine.** For each task the states at one time are fitted
   as `state = c + A u(θ)`, with `u(θ) = (cos θ, sin θ)` of the stimulus
   direction. The cosine between `A_pro u(θ)` and `A_anti u(θ)`, averaged over
   64 directions, is +1 when the same stimulus sits at the same place of the
   ring in both tasks and −1 when it sits at opposite places. Reported at the
   end of Stimulus, the middle of Memory, the end of Memory and the end of
   Response. The fits explain 0.81 to 0.99 of the variance.
2. **Rule cue swapped by period.** The rule cue of each of the four periods is
   set independently to MemoryPro or MemoryAnti (16 combinations). A response
   counts as pro within 36° of the stimulus and as anti within 36° of its
   opposite. The summary used below is, for each period, the fraction of
   responses that follow that period's cue, averaged over the 16 combinations:
   1.00 means this cue alone decides the response, 0.50 means it has no
   influence.
3. **Shared and task-specific parts of the ring.** With `S = (A_pro +
   A_anti)/2` (same stimulus, same place) and `D = (A_pro − A_anti)/2` (flips
   with the task), synthetic end-of-Memory states `c_task + S u(θ1) ± D u(θ2)`
   are run through the Response period. Regressing the output on `u(θ1)` and
   `u(θ2)` gives the gain of the response on each part.
4. **Ring transplant.** The end-of-Memory ring of one task is moved to the
   other task's centre `c` and run through the Response period under the
   other task's cue. If the response stays that of the source task, the
   response is read from the ring; if it switches, it is read from the centre.
5. **The paper's view.** The plane of the top two principal components of the
   MemoryAnti Memory states, with the Stimulus-period trajectories of eight
   directions per task and the end-of-Memory states of 64 directions, colored
   by stimulus direction (the layout of the paper's Fig. 2d).

The cosine is a variance-weighted measure and cannot tell which part of the
state the response is computed from. In the weak-penalty network (`ld` below)
the cosine is +0.63 although the response follows the task-specific part `D`
(gain 1.2 to 1.4), which holds only 19 % of the ring variance. Measures 2
to 4 are the causal tests; quote them together with the cosine.

## Results

Cosines are listed as end of Stimulus / middle of Memory / end of Memory / end
of Response. "Follows cue" lists measure 2 for the Context / Stimulus / Memory
/ Response cue. Validation accuracy is the last three values of the training
log; for the noisy runs it is measured on noisy trials. On the noise-free test
trials every network of this table answers all 120 trials within 36° of the
target in both tasks.

| Tag | Seed | Setting | Cosine | Follows cue | mean(h²) | Validation accuracy |
|---|---|---|---|---|---|---|
| `reg1e3` (`+steplr`) | 7 | our setting | +0.95 / +0.95 / +0.94 / +0.94 | 0.86 / 0.57 / 0.57 / 0.50 | not logged | 1.00 |
| `reg1e3` | 7 | our setting with the scheduler of `two_task.py` (the learning rate stays at 1e-3) | +0.94 / +0.93 / +0.92 / +0.93 | 0.80 / 0.68 / 0.68 / 0.53 | not logged | 1.00 |
| `base` | 8 | our setting | +0.83 / +0.77 / +0.72 / +0.70 | 0.66 / 0.68 / 0.61 / 0.46 | not logged | 1.00 |
| `reg1e6` | 7 | our setting, both L2 1e-6 | +0.88 / +0.84 / +0.81 / +0.80 | 0.83 / 0.62 / 0.56 / 0.49 | not logged | 1.00 |
| `ld` | 7 | softplus, diagonal, input noise 0.1, private noise, both L2 1e-6, 6000 batches | +0.63 / +0.62 / +0.63 / +0.64 | 0.45 / 0.64 / 0.52 / 0.41 | not logged | 0.99 |
| `ld3noact` | 7 | paper setting without the activity penalty (1e-6) | +0.48 / +0.56 / +0.66 / +0.71 | 0.56 / 0.80 / 0.56 / 0.50 | 6.4 | 0.97 to 0.99 |
| `ld3cold` | 7 | **paper setting** | −0.10 / −0.81 / −0.93 / −0.97 | 0.50 / 1.00 / 0.50 / 0.50 | 0.045 | 0.85 to 0.86 |
| `ld3cold` | 8 | **paper setting** | −0.13 / −0.85 / −0.95 / −0.98 | 0.50 / 1.00 / 0.50 / 0.50 | 0.042 | 0.91 to 0.92 |
| `ld3cold01` | 7 | paper setting, activity penalty 0.1 | −0.23 / −0.84 / −0.96 / −0.98 | 0.50 / 1.00 / 0.50 / 0.50 | 0.109 | 0.93 to 0.96 |
| `ld3warm` | 7 | paper setting, started from the weights of `ld`, ramp over batches 500 to 6000 of 10000 | −0.42 / −0.96 / −0.98 / −0.98 | 0.50 / 1.00 / 0.50 / 0.50 | 0.028 | 0.90 to 0.92 |
| `loonoise` | 7 | paper setting without noise | +0.21 / −0.77 / −0.94 / −0.98 | 0.50 / 1.00 / 0.50 / 0.50 | 0.045 | 1.00 |
| `lootanh` | 7 | paper setting with tanh | +0.67 / +0.27 / +0.01 / −0.13 | 0.36 / 0.54 / 0.76 / 0.43 | 0.029 | 0.88 to 0.91 |
| `looxavier` | 7 | paper setting with Xavier initialization | +0.21 / −0.44 / −0.74 / −0.87 | 0.43 / 0.79 / 0.57 / 0.44 | 0.038 | 0.94 to 0.95 |
| `loow1e3` | 7 | paper setting with weight L2 1e-3 | +0.61 / +0.27 / +0.07 / −0.32 | 0.39 / 0.64 / 0.58 / 0.39 | 0.078 | 0.80 to 0.87 |
| `tanh3` | 7 | our setting with activity penalty 1.0 and weight L2 1e-6 | +0.88 / +0.69 / +0.57 / +0.42 | 0.29 / 0.63 / 0.62 / 0.40 | 0.015 | 1.00 |
| `tanh3w` | 7 | our setting with activity penalty 1.0 | +0.96 / +0.94 / +0.87 / +0.64 | 0.46 / 0.50 / 0.94 / 0.50 | 0.026 | 1.00 |
| `tanh3noise` | 7 | tanh, Xavier, noise, activity penalty 1.0, weight L2 1e-6 | +0.60 / +0.17 / −0.34 / −0.60 | 0.30 / 0.72 / 0.58 / 0.41 | 0.036 | 0.86 to 0.90 |
| `sp01fixlr` | 7 | our setting with softplus, activity penalty 0.1 from the first batch, weight L2 1e-6; constant learning rate, 10000 batches | +0.42 / −0.04 / −0.24 / −0.58 | 0.39 / 0.50 / 0.78 / 0.44 | 0.049 | 1.00 (0.61 at batch 9800) |
| `sp01fixlr` | 8 | same | +0.29 / −0.28 / −0.45 / −0.74 | 0.37 / 0.56 / 0.69 / 0.38 | 0.031 | 1.00 |
| `sp01fixlrdiag` | 7 | the same with diagonal initialization | +0.10 / −0.67 / −0.83 / −0.93 | 0.45 / 0.91 / 0.50 / 0.46 | 0.048 | 1.00 |
| `sp01fixlrdiag` | 8 | the same with diagonal initialization | +0.10 / −0.64 / −0.80 / −0.91 | 0.50 / 0.95 / 0.51 / 0.49 | 0.054 | 1.00 |
| `rampdiagdt20` | 7 | softplus, diagonal, weight L2 1e-6, no noise, **Δt = 20 ms**; activity penalty raised to 0.1 after the task was learned, constant learning rate | −0.00 / −0.96 / −0.97 / −0.98 | 0.50 / 1.00 / 0.50 / 0.50 | 0.041 | 1.00 |
| `rampdiagdt20` | 8 | same | −0.01 / −0.92 / −0.95 / −0.97 | 0.48 / 0.96 / 0.50 / 0.49 | 0.049 | 1.00 |
| `rampdiagdt40` | 7 | the same at Δt = 40 ms (control) | +0.08 / −0.86 / −0.97 / −0.99 | 0.50 / 1.00 / 0.50 / 0.50 | 0.043 | 1.00 |

Unless the row says otherwise, the runs with the strong activity penalty use
the ramp of the [training recipe](#training-recipe) over 12000 batches
(`sp01fixlr` and `sp01fixlrdiag` use a constant penalty and a constant
learning rate; `rampdiagdt20` and `rampdiagdt40` use the two-stage schedule
of [The paper's time step](#the-papers-time-step)), and
the first five rows use 6000 batches, with the learning rate halved every 1000
except in the second row.
The cosines of the first row come from the earlier check
`rnn_pro_anti_coding_check.py`, which uses the same fit.

### Our setting: stimulus-coded ring, inversion at the response

Seed 7 (`delaygofamily_seed7_rnnreg1e3+hidden200+steplr`, validation accuracy
1.000):

- The same stimulus sits at the same place of the ring in both tasks from the
  end of Stimulus to the end of Response (cosine +0.94 to +0.95; the
  task-specific part `D` holds 3 % of the ring variance).
- The task is stored as an offset of the whole ring: at the end of Memory the
  two tasks' centres are 10.6 apart, 1.9 times the ring radius.
- The Context cue weighs most (0.86) and the Response cue has no influence
  (0.50): the rule is latched early in the trial.
- The response follows the shared part `S` with a gain of +0.8 when the state
  sits at the MemoryPro centre and −0.8 at the MemoryAnti centre, whatever
  cue is shown during the Response period. Transplanting the MemoryPro ring to
  the MemoryAnti centre gives anti responses in 1.00 of the trials, and the
  reverse gives pro responses in 1.00. The inversion is therefore applied
  during the Response period, selected by the latched task offset.

The network with every setting of `two_task.py` unchanged, its scheduler
included (`delaygofamily_seed7_rnnreg1e3+hidden200`, validation accuracy
1.000, analysed on 2026-12-14), has the same solution: cosine +0.92 to +0.94,
`D` holds 4 % of the ring variance, the centres are 7.0 apart (1.5 times the
ring radius), the response follows `S` with a gain of +0.78 to +0.86 at the
MemoryPro centre and −0.64 to −0.85 at the MemoryAnti centre under either
Response cue, and a transplanted ring takes the response of the centre it is
moved to in 1.00 of the trials in both directions. The Context cue weighs
most (0.80) and the Response cue has almost no influence (0.53).

Seed 8 (`base`) and the weaker L2 of `reg1e6` give the same kind of solution
with lower cosines (+0.72 and +0.81 at the end of Memory). In `reg1e6` a
transplanted ring also switches its response in 1.00 of the trials; in seed 8
it does so in 0.25 and 0.38 of the trials and the other responses are neither
pro nor anti. Its gains are ±0.6 to ±0.8 on `S` and 0.3 to 0.5 on `D` (0.2 to
0.3 in the three seed-7 networks), with cross terms of 0.1 to 0.2 between the
two output components (at most 0.06 in the seed-7 networks), so seed 8 is a
less clean version of the solution. The strength of the L2 penalty alone,
within the tanh setting, does not change the solution.

### Paper setting: response-coded ring, decided in the Stimulus period

Four networks (`ld3cold` seeds 7 and 8, `ld3cold01`, `ld3warm`) agree:

- The cosine falls from about −0.1 to −0.4 at the end of Stimulus to −0.93 to
  −0.98 at the end of Memory; the task-specific part `D` then holds 0.97 to
  0.99 of the ring variance.
- Only the Stimulus-period cue decides the response, in all 16 cue
  combinations (1.00 against 0.50 for the three other periods).
- The response has a gain of ±1.0 to ±1.2 on `D` and of at most 0.03 on `S`,
  under either Response cue.
- A transplanted ring keeps its own response (pro 1.00 and anti 1.00): the
  response is read from the ring, not from the task offset.
- In the paper's view the MemoryPro panels are the MemoryAnti panels rotated
  by 180°, as in the paper's Fig. 2d.
- Activity is small: mean(h²) is 0.03 to 0.11, against 6.4 without the
  penalty.

This matches the paper's description: the rule acts during the Stimulus
period, and both tasks then use one ring organized by response direction.

Fixed points of `delaygofamily_seed7_rnnld3cold+hidden200`, solved with the
battery of the single-task RNN analysis: all 11 probes of both rules converge
at 64 of 64 points. In the plane of the MemoryAnti Stimulus principal
components the MemoryAnti stimulus fixed points form a full ring while the
MemoryPro ones collapse near the centre, so the two tasks use different
stimulus subspaces (the paper's Fig. 2a).

### Not reproduced: the ring attractor of the Response period

The paper draws a ring of fixed points in the Response period, shared by the
two tasks and tilted into the output dimension, around a fixed point drawn as
unstable (Fig. 2h, i), and writes that "the state interacted with a shared
ring attractor across both tasks (MemoryPro and MemoryAnti) and task periods
(memory and response)". None of the eight paper-like networks trained here
has that. Under the Response input each has exactly one fixed point, which is
stable, and the ring the response is read from is a transient that decays
into it. The paper's own network does have it (see
[The paper's own network](#the-papers-own-network)).

**What the 3D fixed-point figure shows.** Its Response panels show a vertical
line for these networks. That is not a ring seen edge-on: the z coordinate is
the ideal target cos θ assigned to each point, not the network's output, and
the 64 Response fixed points sit at almost one place in the x-y plane
(`rnn_response_ring_check.py`):

| Network | Ring of trial states, end of Response | Ring of solved Response fixed points | Ring variance inside the figure's x-y plane |
|---|---|---|---|
| `sp01fixlrdiag`, seed 8 | 1.45 / 1.50 | 0.08 / 0.07 | 0.15 / 0.43 |
| `sp01fixlrdiag`, seed 7 | 1.52 / 1.56 | 0.09 / 0.07 | 0.16 / 0.39 |
| `ld3cold`, seed 7 | 1.22 / 1.26 | 0.13 / 0.12 | 0.27 / 0.39 |
| `rampdiagdt40`, seed 7 | 1.56 / 1.56 | 0.11 / 0.12 | 0.23 / 0.26 |
| `rampdiagdt20`, seed 7 (20 ms) | 1.54 / 1.51 | 0.50 / 0.42 | 0.33 / 0.33 |
| `rampdiagdt20`, seed 8 (20 ms) | 1.60 / 1.61 | 0.34 / 0.23 | 0.28 / 0.32 |
| our setting, seed 7 | 5.57 / 5.40 | 4.94 / 4.66 | 0.89 / 0.94 |

Values are MemoryPro / MemoryAnti throughout this section; ring size is the
root mean squared distance of the states from their mean. The small ring the
solver reports is its stopping tolerance on the slow decay (it is larger at
20 ms, where the decay is slower). The trial ring also lies mostly outside
the plane of the MemoryAnti Stimulus principal components, so these axes
would not show it either.

**Held inputs.** The input of the Memory and of the Response period was held
for 20 s from the start of the period (`rnn_held_period_check.py`). Ring
sizes are relative to the end of that period in the test trial:

| Network | Memory ring after 20 s | Response ring after 20 s | Fixed points under the Response input | Slowest time constant of that point | Response ring left when every trial has q < 1e-3 | q < 1e-4 |
|---|---|---|---|---|---|---|
| `sp01fixlrdiag`, seed 8 | 0.92 / 0.80 | 0.00 / 0.00 | one, stable | 1.7 / 1.3 s | 0.69 / 0.69 | 0.28 / 0.24 |
| `sp01fixlrdiag`, seed 7 | 0.75 / 0.36 | 0.00 / 0.00 | one, stable | 2.0 / 1.4 s | 0.60 / 0.55 | 0.29 / 0.25 |
| `ld3cold`, seed 7 | 0.68 / 0.68 | 0.00 / 0.00 | one, stable | 3.2 / 2.8 s | 0.89 / 0.80 | 0.46 / 0.41 |
| `ld3cold`, seed 8 | 0.73 / 0.95 | 0.00 / 0.00 | one, stable | 2.5 / 2.7 s | 0.93 / 0.94 | 0.46 / 0.51 |
| `loonoise`, seed 7 | activity unbounded | 0.00 / 0.00 | one, stable | 1.4 / 1.2 s | 0.89 / 0.82 | 0.34 / 0.29 |
| `rampdiagdt40`, seed 7 | 0.82 / 0.86 | 0.00 / 0.00 | one, stable | 1.9 / 2.0 s | 0.57 / 0.58 | 0.24 / 0.23 |
| `rampdiagdt20`, seed 7 (20 ms) | 0.91 / 0.88 | 0.00 / 0.01 | one, stable | 3.9 / 4.3 s | 0.75 / 0.78 | 0.63 / 0.60 |
| `rampdiagdt20`, seed 8 (20 ms) | 0.99 / 0.96 | 0.00 / 0.00 | one, stable | 3.4 / 2.9 s | 0.84 / 0.87 | 0.65 / 0.60 |
| our setting, seed 7 | 0.88 / 0.76 | 0.71 / 0.79 | several: stable points and saddles on the ring, an unstable point inside it | (the ring persists) | 0.98 / 0.94 | not reached / 0.84 |

- **Response.** In the eight paper-like networks every trial ends at the same
  stable point (largest eigenvalue of its Jacobian 0.968 to 0.988 at 40 ms,
  0.993 to 0.995 at 20 ms). The response is read from the memory ring while
  it decays: at the end of the test trial's Response (320 ms) the ring has 91
  to 117% of its size at the end of Memory and the output amplitude is 0.99
  to 1.06; at the end of the longest Response of training (700 ms) the
  amplitude is 0.82 to 1.03.
- **One fixed point, and no unstable one inside the ring.** A damped Newton
  search for F(h) = h was started from 450 states per task
  (`rnn_response_fixed_point_search.py`): the trial states at the end of the
  test trial's Response and after 1, 2, 4, 8 and 20 s of held Response input,
  the end-of-Response ring shrunk toward its mean in five steps down to the
  mean itself, and the end-of-Memory states. Newton steps also reach unstable
  fixed points, which a simulation never does. In each of the eight networks
  and both tasks all 450 searches end at the same stable point. That point is
  not the centre of the ring: it lies 0.35 to 0.76 ring sizes from the ring's
  mean and its read-out amplitude is 0.01 to 0.57, so a network left in the
  Response period settles on one output whatever the stimulus was.
- **Under the paper's criterion.** The paper counts approximate fixed points,
  "where the update is small on the timescale of our task", with
  q = ½|F(h) − h|² "between 10⁻³ and 10⁻¹⁵", chosen case by case. The trial
  states of the six paper-like networks at 40 ms have a median q of 1.6e-3
  to 3.7e-3 at the end of the test trial's Response and of 3.6e-4 to 1.4e-3
  after 700 ms. A search with tolerance 1e-3 would return 55 to 94% of the
  ring, with 1e-4 23 to 51%, with 1e-6 2 to 8% (the 20 ms networks are in
  [The paper's time step](#the-papers-time-step)). The ring therefore counts
  as fixed points only at the loose end of the paper's range, and no
  unstable fixed point exists where the paper draws one.
- **Memory.** The ring persists, as in the paper (Fig. 2f, g): 36 to 99% of
  its size is left after 20 s. Its centre is weakly unstable or a slow point
  (largest eigenvalue 1.000 to 1.019). The paper draws a stable centre, but
  the centre of its own network is the same kind of point (two eigenvalues
  of 1.007 to 1.010); its figure marks a point unstable only above 1.05 (see
  [The paper's own network](#the-papers-own-network)).
  In `loonoise` the activity of 16 and 42 of the 120 trials grows without
  bound once the Memory input is held longer than 4.6 to 5.7 s (the longest
  Memory of training is 1.6 s).
- **Our setting** has the configuration the paper draws for the Response.
  The search finds 3 (MemoryPro) and 5 (MemoryAnti) exact fixed points:
  stable points and saddles on the ring (read-out amplitude 0.55 to 0.68)
  and one point with two unstable directions inside it (amplitude 0.22 and
  0.43). The other searches, 298 and 70 of 450, stop at slow points that are
  not exact fixed points.

The paper's time step was tested and is not the reason (next section). The
paper's own network was then run from its published weights: its Response
ring holds when the input stays on, so the difference is one between the
networks and not a matter of the tolerance on q (see
[The paper's own network](#the-papers-own-network)). Not tested: the paper's
training is about 30 to 40 times longer; the response error weighs five times more
in its cost mask; its network has 256 units; its stimulus takes any
direction (8 directions here); and noise was never combined with the 20 ms
step here. The paper notes that "the configuration of fixed
points is not consistent" across its own networks, citing the Stimulus
period; the Response ring attractor, however, is reported for both its
single-task and its two-task network.

### The paper's time step

The paper's networks take 20 ms steps with a unit time constant of 100 ms:
the same retention of 0.8 per step as ours, with twice as many steps in every
period (the Response of training lasts 15 to 34 steps instead of 7 to 17).
Three networks test whether this gives the Response ring attractor. They
differ only in the time step: `rampdiagdt20` (seeds 7 and 8) at 20 ms and
100 ms, `rampdiagdt40` (seed 7) at 40 ms and 200 ms. All use softplus,
diagonal initialization, a weight L2 of 1e-6, no noise, a constant learning
rate, and an activity penalty raised to 0.1 after the task was learned (the
two-stage schedule of the [training recipe](#training-recipe); the constant
penalty of `sp01fixlrdiag` does not train at 20 ms).

All three give the paper's Memory-period solution, more cleanly than the
constant penalty did (`sp01fixlrdiag`, −0.83 and −0.80): the cosine at the
end of Memory is −0.97, −0.95 and −0.97 (control); the Stimulus cue alone
decides the response in 16, 11 and 16 of the 16 cue combinations; the
response has a gain of ±1.00 to ±1.06 on `D` and of at most 0.02 on `S`; a
transplanted ring keeps its response (1.00 and 1.00); and in the paper's
view the MemoryPro panels are the MemoryAnti panels rotated by 180°.

The Response ring is not an attractor at 20 ms either:

| | `rampdiagdt40`, seed 7 (40 ms) | `rampdiagdt20`, seed 7 (20 ms) | `rampdiagdt20`, seed 8 (20 ms) |
|---|---|---|---|
| Fixed points under the Response input (450 searches per task) | one, stable | one, stable | one, stable |
| Its largest eigenvalue | 0.980 / 0.981 | 0.995 / 0.995 | 0.994 / 0.993 |
| Slowest time constant | 1.9 / 2.0 s (49 / 51 steps) | 3.9 / 4.3 s (196 / 217 steps) | 3.4 / 2.9 s (169 / 147 steps) |
| Response ring left after 2 s of held input | 0.30 / 0.32 | 0.45 / 0.43 | 0.45 / 0.38 |
| after 8 s | 0.01 / 0.02 | 0.16 / 0.12 | 0.09 / 0.05 |
| after 20 s | 0.00 / 0.00 | 0.00 / 0.01 | 0.00 / 0.00 |
| Output amplitude after 700 ms | 0.901 / 0.905 | 0.945 / 0.944 | 0.951 / 0.926 |
| Median q of the trial states after 700 ms | 1.1e-3 / 1.2e-3 | 3.0e-4 / 2.7e-4 | 2.3e-4 / 2.4e-4 |
| Response ring left when every trial has q < 1e-4 | 0.24 / 0.23 | 0.63 / 0.60 | 0.65 / 0.60 |
| q < 1e-5 | 0.08 / 0.09 | 0.47 / 0.41 | 0.30 / 0.24 |
| q < 1e-6 | 0.03 / 0.03 | 0.06 / 0.11 | 0.07 / 0.07 |
| Ring of the solved Response fixed points, relative to the trial ring | 0.07 / 0.07 | 0.33 / 0.28 | 0.21 / 0.14 |
| Memory ring left after 20 s | 0.82 / 0.86 | 0.91 / 0.88 | 0.99 / 0.96 |

Values are MemoryPro / MemoryAnti; ring sizes are relative to the end of the
period in the test trial.

- **Same configuration.** The Response input has one fixed point, it is
  stable, and all 120 trials of a task end there within 20 s. No unstable
  fixed point exists inside the ring.
- **Slower decay.** The slowest time constant of that point is 2.9 to 4.3 s
  against 1.9 to 2.0 s in the control: 147 to 217 steps against 49 to 51, a
  larger gain than the factor of two in the number of steps the response has
  to be held.
- **Under the paper's criterion** more of the ring counts as fixed points.
  Part of this is the step itself: q is half the squared update of one step, so
  the same speed in ms gives a q four times smaller at 20 ms, and after
  700 ms the median q is 4 to 5 times smaller than in the control. With a
  tolerance of 1e-4 a search would return 60 to 65% of the ring and with
  1e-5 24 to 47% (control 23 to 24% and 8 to 9%). Our solver, whose Response
  points end at a median q of 3e-7 to 1e-6, returns a ring of 14 to 33% of
  the trial ring (control 7%). A tolerance-based search would therefore draw
  a ring of approximate fixed points for these networks, but not the
  unstable point inside it.
- **Memory.** The ring holds better (88 to 99% left after 20 s, control 82
  to 86%), around a centre with two weakly unstable directions (largest
  eigenvalue 1.006 to 1.011; one direction at 1.000 to 1.003 in the control).

Two seeds at 20 ms against one at 40 ms; the control agrees with the five
networks trained earlier at 40 ms (time constants 1.2 to 3.2 s).

### The paper's own network

The network of the paper's Fig. 2 is public, together with the fixed points
the figure draws (bucket `aind-trained-networks`, folder
`multitask_processed/fig2/LeakyRNN_softplus_diag_2_tasks_256_n_rnn_lr7.0l2_w6.0_h6.0_delaygo_delayanti_0`).
Its `hp.json` and `log.json` give 256 softplus units, diagonal
initialization, Δt = 20 ms with a time constant of 100 ms, both L2
coefficients 1e-6, noise, Adam at 3.16e-4, batches of 64 and 5.3 × 10⁷
trials (8.3 × 10⁵ batches, 48 hours). The network stayed at chance for the
first 1.1 × 10⁷ trials; its lowest task accuracy stayed above 0.95 from
2.3 × 10⁷ trials on, so 57% of the training came after the task was solved.

The held-input and Newton checks of the two sections above were repeated on
a NumPy copy of this network (`paper_network/`, see
[Files](#files)), on the paper's own noise-free test trials: 40 directions
in each of the two modalities, Context 500 ms, Stimulus 500 ms, Memory
1000 ms, Response 500 ms. The copy answers all 80 trials of each task
(largest response error 4.3°) and reproduces the stored fixed points: their
q (median difference at most 0.1% in three of the four files examined; 6% in
the fourth, where single points differ by up to a factor of 56) and their
Jacobians (largest difference 3.5e-7).

| | The paper's network | `rampdiagdt20`, seeds 7; 8 (ours, 20 ms) |
|---|---|---|
| Same-stimulus cosine, end of Stimulus / middle of Memory / end of Memory / end of Response | −0.05 / −0.98 / −0.99 / −0.99 | −0.00 / −0.96 / −0.97 / −0.98; −0.01 / −0.92 / −0.95 / −0.97 |
| Memory ring left after 20 s of held input | 0.98 / 0.99 | 0.91 / 0.88; 0.99 / 0.96 |
| Largest eigenvalue at the centre of the Memory ring | 1.009 / 1.010 | 1.011 / 1.008; 1.009 / 1.006 |
| Response ring left after 2 s of held input | 1.00 / 1.00 | 0.45 / 0.43; 0.45 / 0.38 |
| after 8 s | 1.00 / 1.00 | 0.16 / 0.12; 0.09 / 0.05 |
| after 20 s | 0.98 / 1.00 | 0.00 / 0.01; 0.00 / 0.00 |
| Output amplitude after 700 ms | 1.015 / 1.015 | 0.945 / 0.944; 0.951 / 0.926 |
| Output amplitude after 20 s | 1.019 / 1.022 | 0.56 / 0.43; 0.54 / 0.39 (one output for every stimulus) |
| Median q of the trial states after 700 ms | 1.1e-6 / 1.5e-6 | 3.0e-4 / 2.7e-4; 2.3e-4 / 2.4e-4 |
| Response ring left when every trial has q < 1e-4 | 1.01 / 1.01 | 0.63 / 0.60; 0.65 / 0.60 |
| q < 1e-6 | 1.00 / 1.00 | 0.06 / 0.11; 0.07 / 0.07 |
| Exact fixed points under the Response input | a stable point and a saddle on the ring, one point with two unstable directions off the ring / two stable points and two saddles on the ring, one point with two unstable directions on its axis | one, stable |
| mean(h²) over the test trial | 0.0045 / 0.0044 | 0.052 / 0.053; 0.056 / 0.052 |
| Norm of the input, recurrent and read-out weights | 20.8, 96.4, 7.8 | 11.9, 23.0, 3.7; 11.5, 23.2, 3.5 |

Values are MemoryPro / MemoryAnti; ring sizes are relative to the end of the
period in each network's test trial (Response of 500 ms for the paper's
network, 320 ms for ours). The cosines of the paper's network are those of
modality 1; modality 2 gives −0.04 / −0.98 / −0.99 / −0.99.

- **Same solution up to the Response.** The same stimulus sits at opposite
  places in the two tasks from the Memory period on, as in our paper-like
  networks, and the Memory ring holds in the same way.
- **The Response ring holds.** With the Response input left on, the output
  amplitude of the paper's network stays at 1.02 for the 1000 s tested, and
  the ring of the 80 trial states keeps 98 to 100% of its size for 20 s. In
  ours 38 to 45% of the ring is left after 2 s and nothing after 20 s.
  Already at the end of the longest Response of training (700 ms) its
  states move 13 to 17 times more slowly than ours.
- **It is a slow ring with a few fixed points on it.** After 100 s the 80
  trials have gathered at 35 and 24 distinct states (ring size 80 and 95%),
  after 1000 s at one and at two points of the ring. The Newton search (520
  starting states per task) finds the exact fixed points. MemoryAnti: two
  stable points and two saddles alternating around the ring (largest
  eigenvalue 0.9969 and 0.9991, 1.0017 and 1.0021; time constants 6 to
  21 s) and one point with two unstable directions on the ring's axis (1.058
  and 1.040; radius 0.10 inside the ring's plane and one ring size out of
  it, read-out amplitude 0.12). MemoryPro: one stable point (0.9976) and one
  saddle (1.0024) on the ring, and one point with two unstable directions
  (1.148 and 1.047) far from the ring (3.3 ring sizes from the ring's mean,
  read-out amplitude 0.93); 236 of the 520 searches stop at slow points that
  are not fixed points (|F(h) − h| of 1e-4 to 2e-4), and no exact fixed
  point was found on the axis of this ring. This is the configuration our
  tanh setting has, and none of our paper-like networks.
- **The fixed points stored with the paper are the slow states of this
  ring.** The two Response files hold 261 points (MemoryAnti input) and 260
  points (interpolated input, 95% MemoryPro), found with a tolerance of 1e-6
  on q: their q is 5e-15 to 4e-6, with a median of 2.7e-8 and 2.3e-8. 258
  and 251 of them lie on the ring with a read-out amplitude of 1.00 to 1.03,
  3 and 9 inside it. A Newton search started at each stored point moves a
  median of 0.43 and 0.33 ring sizes to an exact fixed point (all 261 reach
  one of six; 101 of 260 reach one of two and the others stop at slow
  points). With their input held the stored points drift a median of 0.05
  ring sizes in 2 s and 0.46 to 0.49 in 20 s, and gather at two points and
  at one point within 1000 s. Over a Response of 0.3 to 0.7 s they barely
  move, which is what the paper calls a fixed point ("approximate fixed
  points, where the update is small on the timescale of our task").
- **How the figure marks stability.** The paper's Fig. 2 notebook
  (`analysis/fig2/fig2_BDFH.ipynb`) draws a point as unstable when the
  largest real part of its eigenvalues exceeds a threshold: 1.05 in the
  Memory panels and in the two task panels of the Response period, 2 in the
  interpolation panel of the Response period. The stored Response points on
  the ring have 0.997 to 1.003 (about half above 1), so the ring is drawn
  stable, and the 3 and 9 points inside it (1.055 to 1.080) are drawn
  unstable in the task panels. In the Memory period the 35 and 36 stored points inside the ring
  have 1.009 to 1.014 and are drawn stable: the stable centre of the paper's
  Memory ring is a point with two weakly unstable directions (exact fixed
  point 1.010 and 1.009 under the MemoryAnti input, time constant 2 s), as
  in our networks.
- **Memory.** The Memory ring has the same structure as the Response ring:
  98 to 99% of it is left after 20 s and 82 to 87% after 100 s, and the
  trials end at two points and at one point after 1000 s. Newton searches
  from the stored Memory points (283 and 289, median q 8.9e-9 and 4.8e-9)
  reach one or two stable points and as many saddles on the ring, and the
  centre.

**What differs in the network.** The paper's network works at a much lower
activity with much larger weights: on the test trials mean(h²) is 0.0044 to
0.0045 against 0.044 to 0.067 in our eight paper-like networks, and the
recurrent weight norm is 96 against 20 to 25 (input 21 against 10 to 15,
read-out 7.8 against 3.4 to 4.2). Its units sit deeper in the tail of the
softplus: on the Memory and Response rings the slope of the activation is
below 0.1 in 89 to 91% of the unit-state pairs, against 48 to 70% in ours
(mean slope 0.04 against 0.10 to 0.14; `rnn_response_gain_check.py`).

Its two penalty terms are equal. On a training batch (64 trials of 125 to
140 steps) the activity term 1e-6 × sum(h²)/2 is 0.0045 to 0.0052, and the
term of the recurrent and read-out weights, 1e-6 × (96.4² + 7.8²)/2, is
0.0047. The regularisation cost of its training log agrees with this
estimate: 0.0077 on evaluation batches of 32 trials, against 0.0049 for all
weights plus 0.0026 for the activity of 32 trials. In our networks the
activity term is 15 to 31 times that weight term where the coefficient is
0.1 (`rampdiagdt20`, seed 7: 0.1 × 0.052 = 5.2e-3 against 2.7e-4) and 210
to 250 times where it is 1.0 (`ld3cold`, `loonoise`). In the paper's log
the regularisation cost falls long after the task is learned: 0.021 to
0.029 while the accuracy first rises (1.2 to 1.3 × 10⁷ trials), 0.0098 at
2.3 × 10⁷ trials, 0.0080 at 3.2 × 10⁷, and flat at 0.0077 from 3.8 × 10⁷
trials to the end.

Suggested reading, not tested: for units in the exponential tail of the
softplus, lowering every activity by a factor c through the biases and
raising the recurrent and read-out weights by c leaves the dynamics and the
output unchanged, and the sum of the two penalty terms is smallest where
they are equal. The paper's training reached that point and ours stopped
far from it. If the same scaling held for `ld3cold` and `loonoise`, which
have the paper's coefficient, their balance point would be mean(h²) of about
0.003 with a recurrent norm of about 77, near the paper's 0.0044 and 96.

**Not established.** Which difference gives the Response ring. Our networks
hold a ring under the Memory input, so they can make one; what they lack is
specific to the Response input. There the largest eigenvalue at their
single fixed point is 0.968 to 0.995, while the paper's network has
eigenvalues within 0.004 of 1 along the ring and an unstable region on its
axis (1.06 to 1.08 at the stored points there). Candidates, none tested:
the training length (5.3 × 10⁷ trials, 3.0 × 10⁷ of them after the task was
solved, against 1.3 to 1.9 × 10⁶ in total here) and the low-activity,
large-weight regime it reaches; the weight of 25 on the squared response
error (5 here); the stimulus directions (any angle in the paper's trials,
8 directions here); noise during training at the 20 ms step; 256 units; the
learning rate of 3.16e-4.

Figure `twotasks_rnn/paper_network/held_response_input.png`:
for each task, the Response period in the plane of the trial ring with the
stored and the exact fixed points (those off the plane are labelled with
their distance from it), the trial states after 20, 100 and 1000 s of held
Response input, and ring size, output amplitude and number of distinct
states over time. Commands (the check takes 14 minutes on four CPU
cores, the figure 2 minutes; the download commands are in
`paper_network/README.md`):

```bash
NET=flexible_multitask/data/fig2/LeakyRNN_softplus_diag_2_tasks_256_n_rnn_lr7.0l2_w6.0_h6.0_delaygo_delayanti_0
OUT=twotasks_rnn/paper_network
python -I paper_network/held_input_check.py $NET | tee $OUT/held_input_check.log
python -I paper_network/held_input_figure.py $NET --out $OUT
# unit regime of our own networks
python -u two_task_rnn/rnn_response_gain_check.py 'delaygofamily_seed7_rnnrampdiagdt20+hidden200'
```

**The same solver as our networks.** `paper_network/convert_to_project_rnn.py`
writes the published weights as a `VanillaRNN` of this project
(`delaygofamily_seed0_rnndriscoll+hidden256` in `twotasks_rnn/`): the update
is the same (retention 0.8 per 20 ms step, softplus, zero initial state),
and of the paper's 20 inputs the 7 of this project's two-task layout are
kept (fixation, the two stimulus modalities, the rule inputs of MemoryPro
and MemoryAnti). On the paper's test trials the converted network's hidden
states differ from the NumPy copy by 6e-7 of the largest state and every
trial is answered. `rnn_two_task_fixed_points.py` then solves it like the
networks trained here (64 angles per rule, each period's input held from the
state at the end of that period in a trial of this project's task generator,
criterion ‖F(h) − h‖ / ‖h‖ ≤ 0.05):

| | The paper's network | `ld3cold`, seed 7 (ours) |
|---|---|---|
| Candidates meeting the criterion, every period | 64 / 64 of 64 | 64 / 64 of 64 |
| Candidates at q ≤ 1e-6, Context, Stimulus, Memory, Response | 0, 64, 64, 64 / 0, 64, 64, 64 | 64, 48, 29, 45 / 64, 45, 35, 36 |
| Largest q of these candidates | 1.2e-6 / 1.2e-6 | 7.7e-6 / 4.7e-6 |
| Ring radius of the candidates, Stimulus | 0.67 / 0.65 | 2.18 / 2.18 |
| Memory | 0.62 / 0.63 | 0.94 / 1.03 |
| Response | 0.69 / 0.69 | 0.13 / 0.12 |
| Largest output at the Response candidates | 1.03 / 1.04 | 0.35 / 0.24 |
| Cosine of the two tasks' centred rings at the same stimulus, Stimulus / Memory / Response | −0.38 / −0.77 / −0.83 | −0.01 / −0.89 / −0.77 |
| at the stimulus 180° away | +0.63 / +0.99 / +0.99 | +0.06 / +0.94 / +0.96 |

Values are MemoryPro / MemoryAnti. The criterion is relative; in
q = ½‖F(h) − h‖² it is about 1e-3 for the paper's network, a thousand times
the tolerance of the paper's stored fixed points (q ≤ 1e-6, the
`tol_q_e_6.0` folder of its deposit), so the script also counts the
candidates within that tolerance. The paper's network meets it in the
Stimulus, Memory and Response periods; its 64 Context candidates are one
state at q = 1.2e-6. Of our network's candidates 29 to 48 of 64 meet it
outside the Context period, and the others are within a factor 8 of it. The
solver's first stage stops when the mean squared residual of the batch
reaches 1e-8, a mean q of 1.0e-6 for 200 units and 1.3e-6 for 256, so a
batch can stop with part of its candidates above 1e-6.

The Response candidates of the paper's
network stay on the ring at the size of the Memory ring, and ours collapse
toward one point, as the held-input checks above found. The candidates on
the paper's ring are its slow states (median residual 2.1e-4 and 2.5e-4),
not 64 exact fixed points. Under a held Stimulus input the paper's network
already places the same stimulus at partly opposite states in the two tasks
(−0.38; +0.63 against the stimulus 180° away), where ours has no relation
between the two rings (−0.01, +0.06).

**The rule cue between the two tasks.** `rnn_two_task_interp_fixed_points.py`
repeats the solve on the paper's network while the rule cue goes from
MemoryAnti (α = 0) to MemoryPro (α = 1) in 11 steps, at 8 stimulus
directions: the trial is run with the mixed cue, and each period's input is
held from the state at the end of that period (the RNN counterpart of the
task-interpolation pass of `two_task_analysis.py`). The network was not
trained on a mixed cue.

| α | 0 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 1 |
|---|---|---|---|---|---|---|---|---|---|
| Stimulus: ring radius | 0.649 | 0.626 | 0.665 | 0.685 | 0.683 | 0.702 | 0.639 | 0.658 | 0.667 |
| cosine to the ring at α = 0 | +1.00 | +0.96 | +0.85 | +0.69 | +0.43 | +0.06 | −0.17 | −0.35 | −0.38 |
| Memory: ring radius | 0.632 | 0.625 | 0.600 | 0.481 | 0.400 | 0.519 | 0.617 | 0.623 | 0.625 |
| cosine to the ring at α = 0 | +1.00 | +1.00 | +0.90 | +0.63 | −0.07 | −0.65 | −0.78 | −0.78 | −0.77 |
| Response: ring radius | 0.694 | 0.689 | 0.683 | 0.663 | 0.549 | 0.676 | 0.690 | 0.691 | 0.692 |
| cosine to the ring at α = 0 | +1.00 | +1.00 | +1.00 | +0.65 | −0.04 | −0.72 | −0.83 | −0.83 | −0.83 |
| output along the MemoryPro answer | −1.02 | −1.02 | −1.01 | −0.64 | +0.16 | +0.86 | +1.02 | +1.02 | +1.02 |

The cosine pairs the same direction in the two rings, each centred on its
own mean; the output is the mean over the directions of the read-out along
the stimulus direction (+1 the answer of MemoryPro, −1 of MemoryAnti). All
8 candidates meet the solver's criterion at every α and period, and the
Context candidates are one state at every α.

- The ring is kept across the sweep in every period. Its size stays between
  0.63 and 0.70 in the Stimulus period and falls to 0.40 (Memory) and 0.55
  (Response) at α = 0.5.
- In the Memory and Response periods the candidates stay where they are up
  to α = 0.2 and 0.3, cross to the other side of the ring, and stay from
  α = 0.7 on; the answer read out at the Response candidates changes from
  MemoryAnti's to MemoryPro's between α = 0.3 and 0.7. In the Stimulus
  period the change is spread over the sweep (α = 0.1 to 0.9).
- The ends of the sweep reproduce the solve of the 64 angles (−0.38, −0.77
  and −0.83 at α = 1).
- By the tolerance of the paper's stored fixed points (q ≤ 1e-6) all 8
  candidates are within it at α ≤ 0.1 and α ≥ 0.9 in every period. Between,
  3 to 8 of the Stimulus, Memory and Response candidates are, and none of
  the Context candidates at α = 0.4 to 0.8, which stop at 1.2e-6 to 1.3e-6;
  the largest q of the sweep is 1.0e-5.

`paper_plot.py` draws these fixed points as the four
[`twotask_driscoll_*` figures](paper_figures.md#fixed-points-of-the-published-two-task-rnn).

```bash
python -I paper_network/convert_to_project_rnn.py $NET
python -u two_task_rnn/rnn_two_task_fixed_points.py 'delaygofamily_seed0_rnndriscoll+hidden256' 1 _driscoll
python -u two_task_rnn/rnn_two_task_interp_fixed_points.py 'delaygofamily_seed0_rnndriscoll+hidden256' _driscoll
for F in twotask_driscoll_fixed_points twotask_driscoll_fixed_points_3d \
         twotask_driscoll_interp_alpha_fixed_points_2d twotask_driscoll_interp_alpha_fixed_points_3d; do
    python figures/paper_plot.py --only $F
done
```

### What each component contributes

- **Activity penalty (needed).** Without it (`ld3noact`) the cosine stays
  positive (+0.66 at the end of Memory), the cue dependence is mixed and a
  transplanted MemoryAnti ring keeps its response in only 0.28 of the trials.
  The first attempt at the paper's setting (`ld`) had the same weak penalty
  and input noise 0.1; `ld3noact` repeats it with the paper's input noise
  0.316, so the noise level is not what was missing.
- **Softplus (needed).** With tanh (`lootanh`) the cosine at the end of
  Memory is +0.01 and the Memory cue weighs most (0.76).
- **Weak weight L2 (needed).** With 1e-3 (`loow1e3`) the cosine is +0.07. The
  weights stay small (`W_input` norm 3.9 and `W_rec` norm 8.1, against 9.5
  and 19.5 in the full setting) and the activity is larger (0.078 against
  0.045): reading out a small activity requires large weights, so the two
  penalties cannot both be strong.
- **Diagonal initialization (helps).** With Xavier (`looxavier`) the cosine
  reaches −0.74 and the transplant test passes (1.00 and 1.00), but
  disagreeing Stimulus and Memory cues give mixed responses. Without noise
  its removal costs more (−0.24 and −0.45 against −0.83 and −0.80, see
  [The needed components in our setting](#the-needed-components-in-our-setting)).
- **Noise (not needed).** Without any noise (`loonoise`) the result equals the
  full setting (−0.94, Stimulus cue alone in 16 of 16 combinations, gain on
  `D` about ±1.0). The paper's Extended Data also shows a 1024-unit two-task
  network, trained without input or private noise, whose tasks share fixed
  points.
- **No effect:** activity penalty 0.1 against 1.0, input noise 0.1 against
  0.316 (at the weak penalty), a start from trained weights against a start
  from scratch.
- **Combination effects.** The penalty with tanh and Xavier (`tanh3`,
  `tanh3w`) keeps a positive cosine; in `tanh3w` the Memory cue decides
  (0.94). Adding noise to that (`tanh3noise`) moves the cosine to −0.34 but
  not to the paper's solution.

### The needed components in our setting

Four networks change only the needed components in our setting, with the
penalty applied the way the paper applies it: constant from the first batch,
at a constant learning rate of 1e-3, for 10000 batches, without noise.

**Three components (`sp01fixlr`, seeds 7 and 8):** softplus, an activity
penalty of 0.1 and a weight L2 of 1e-6, with random initialization. Both
learn the task (validation accuracy 1.00 at the end, all 120 noise-free test
trials correct), after staying at chance for the first 3000 batches. They
move toward the paper's picture without reaching it:

- The cosine at the end of Memory is −0.24 and −0.45. The shared and
  task-specific parts of the ring are of similar size (`D` holds 0.62 and
  0.73 of the ring variance), so the two tasks keep their memory rings in
  largely different subspaces, neither at the same place nor at opposite
  places. In the paper's view the MemoryPro ring is small and flattened in
  the MemoryAnti Memory plane.
- The Memory cue weighs most (0.78 and 0.69) and the Stimulus cue little
  (0.50 and 0.56).
- The response follows `D` (gain 0.84 to 1.12; on `S` at most 0.23), and a
  transplanted ring keeps its response (1.00 and 1.00), as in the full
  setting.
- Their loss and activity were still falling at the end, so longer training
  might move them further; this was not tested.

**The same with diagonal initialization (`sp01fixlrdiag`, seeds 7 and 8):**
`W_rec` starts at 0.8 × identity, nothing else changes. Both give the paper's
solution:

- The cosine at the end of Memory is −0.83 and −0.80 (`D` holds 0.92 and
  0.90 of the ring variance), and −0.93 and −0.91 at the end of Response.
- The Stimulus cue decides the response (0.91 and 0.95; the three other
  periods 0.45 to 0.51). It is not as clean as the full setting: when the
  Stimulus and Memory cues disagree the response amplitude roughly halves and
  up to a third of the responses fall outside both answers.
- The response has a gain of ±1.00 to ±1.08 on `D` and of at most 0.06 on
  `S`; a transplanted ring keeps its response (1.00 and 1.00).
- In the paper's view the MemoryPro ring is the MemoryAnti ring rotated by
  180°, somewhat smaller.
- They learn much faster: validation accuracy 0.98 and 0.95 at batch 2000,
  with no plateau at chance.

Fixed points converge at 64 of 64 points in all 22 probes of each of the four
networks. All four have a memory ring (spectral radius 1.00). With diagonal
initialization the MemoryPro stimulus fixed points collapse near the centre
of the plane of the MemoryAnti Stimulus principal components, as in the full
paper setting; without it they form a smaller ring there.

So diagonal initialization is the fourth component in our setting. With noise
its removal cost less (`looxavier`, −0.74), so noise and diagonal
initialization partly stand in for each other; noise alone was not tested in
this constant-penalty schedule.

Suggested reading, not tested separately: the activity penalty removes the
stimulus-coded activity that the readout does not need (mean(h²) falls from
about 6 to about 0.04), which leaves the response-coded ring. A softplus unit
can be silent at no cost, so the rule cue can switch groups of units cheaply,
whereas a tanh unit has to be driven to a saturated or balanced state. The
paper makes a related remark: with an activity penalty and positive-only
units, separate computations align to unit axes.

## Training recipe

The trainer `two_task_rnn/rnn_two_task_variant.py` reuses the task and
training settings of `two_task/two_task.py` and changes only what its options
name.
The loss is `net.compute_loss` with separate coefficients for the two
penalties, and the private noise goes through the existing noise input of
`VanillaRNN.forward`:

```python
def activity_coefficient(dataset_index):
    """Activity L2 coefficient at one batch: a geometric ramp between its two ends."""
    start_coef = activity_coef if args.act_reg_start is None else args.act_reg_start
    begin, end = args.ramp
    if end <= begin or dataset_index >= end:
        return activity_coef
    if dataset_index <= begin:
        return start_coef
    fraction = (dataset_index - begin) / (end - begin)
    return float(start_coef * (activity_coef / start_coef) ** fraction)


class NoisyRNN(nets.VanillaRNN):
    def compute_loss(self, output, labels, output_mask, hidden):
        iteration = 0 if self.hist is None else int(self.hist["iter"])
        self.reg_lambda = activity_coefficient(iteration)     # activity: coef * mean(h^2)
        return super().compute_loss(output, labels, output_mask, hidden)

    def compute_reg_term(self):                                # weights: coef * sum(W^2) / 2
        weights = [p for name, p in self.named_parameters()
                   if name not in self.reg_omit and "W" in name]
        return self.weight_coef * sum(p.pow(2.0).sum() for p in weights) / 2

    def forward(self, inputs, run_mode="minimal", verbose=False):
        if self.training and self.noise_std > 0 and torch.is_tensor(inputs):
            noise = self.noise_std * torch.randn(inputs.shape[0], self.n_hidden,
                                                 device=inputs.device)
            inputs = (inputs, noise)
        return super().forward(inputs, run_mode=run_mode, verbose=verbose)
```

`net.fit` resets `reg_lambda` from `train_params` on every call, which is why
the coefficient is set inside `compute_loss`; the two-task training draws one
batch per dataset, so `net.hist['iter']` is the batch index.

**A constant penalty from the first batch fails when the learning rate
decays.** Five networks trained that way never learned the task:

- `ld2`, `ld2tanh`, `ld2nonoise`: coefficient 1.0, 10000 batches, learning
  rate halved every 2000. Validation accuracy 0.10 to 0.14, a loss at the
  level of a silent network, activity close to zero, and in the tanh run
  stimulus input weights of norm 0.03. The paper notes a related "quenching"
  of activity in tanh networks.
- `sp01const`, seeds 7 and 8: our setting with softplus, coefficient 0.1 and
  weight L2 1e-6 (Xavier initialization, no noise), 6000 batches, learning
  rate halved every 1000. Validation accuracy stayed at chance (0.08 and
  0.20), the validation loss fell only from 0.175 to 0.169 and from 0.173 to
  0.165 between batches 1000 and 6000, and the response amplitude is 0.01 or
  less. Both respond to the stimulus with a ring that is the same in both
  tasks and lose it during Memory (ring size 0.86, 0.07 and 0.009 at the end
  of Stimulus, the middle and the end of Memory for seed 7). Their fixed
  points converge at 64 of 64 points in every probe: one point in Context and
  Memory (no memory ring), one stimulus-coded ring shared by both tasks, one
  point in Response, all with spectral radius 0.84, so no slow direction
  exists.

**With a constant learning rate the same constant penalty trains.** The
`sp01fixlr` networks repeat `sp01const` with the learning rate held at 1e-3
for 10000 batches. They sit at chance for the first 3000 batches like
`sp01const` (validation accuracy 0.08 and 0.15 at batch 3000) and then learn
(0.98 and 0.87 at batch 5000, 1.00 at the end). With diagonal initialization
(`sp01fixlrdiag`) there is no plateau. `sp01const` had a learning
rate of 1.25e-4 by batch 3000, so its failure was the early decay, not the
constant penalty. A constant 1.0 with a constant learning rate was not
tested. The constant learning rate leaves the end of training noisy (seed 7
dropped to 0.61 at batch 9800 and recovered).

**At the 20 ms step the constant penalty fails even at a constant learning
rate.** `sp01fixlrdiagdt20` (seeds 7 and 8) repeats `sp01fixlrdiag` with
`--dt 20 --tau 100`. Both stay at chance for all 10000 batches (validation
accuracy never above 0.18; 0.16 and 0.10 at the end), with the loss of a
silent network (validation loss 0.178 and 0.179 at batch 1000, 0.163 and
0.164 at the end) and an activity that keeps falling (mean(h²) 0.19 and 0.21
at batch 500, 0.012 and 0.013 at the end). At 40 ms the same setting reached
0.98 and 0.95 by batch 2000. Twice as many steps per period are enough to
keep the network in the silent state under a constant penalty of 0.1;
whether a longer training escapes it was not tested. The paper's own
network, trained with a constant penalty from the first batch at a learning
rate of 3.16e-4, stayed at chance for 1.1 × 10⁷ trials (1.7 × 10⁵ batches of
64) before it learned, 8.5 times the trials these runs saw (see
[The paper's own network](#the-papers-own-network)).

**Two stages train at both time steps** (`run_two_stage.sh`). The first
holds the penalty at 1e-3 for 5000 batches (`s1dt20`, `s1dt40`); the second
starts from those weights, raises the penalty geometrically from 1e-3 to 0.1
over 6000 batches and holds it until batch 10000 (`rampdiagdt20`,
`rampdiagdt40`); the learning rate is 1e-3 throughout. The first stage
reaches a validation accuracy of 0.95 at batch 2600 and 2800 at 20 ms and at
batch 700 at 40 ms. In the second stage single evaluations dip (lowest 0.65,
0.82 and 0.76) and the last 1000 batches are at 0.98 to 1.00.

The runs of the results table, except `sp01fixlr` and `sp01fixlrdiag`, hold
the coefficient at 1e-3 for 2000 batches, raise it geometrically to its
target between batches 2000 and 8000, and hold it until batch 12000, with the
learning rate halved every 3000 batches. The objective at the end is the
paper's; the path to it is not (the paper trains at a constant coefficient
and learning rate for about 5 × 10⁷ trials). `sp01fixlrdiag` follows the
paper's path, over a much shorter training.

`--dt` sets the time step of the task and `--tau` the unit time constant;
the retention per step is 1 − Δt/τ. Both are needed for the paper's timing:
the task set-up of the repository (`convert_and_init_multitask_params` in
`core/mpn_tasks.py`) fixes the time constant at 200 ms and derives the
retention from Δt, so a 20 ms step alone gives a retention of 0.9 and a
Response that is no longer in units of the time constant.

Commands, from the repository root on a GPU node (35 to 55 minutes per run on
an A100 at 40 ms; the two stages take 13 and 27 minutes at 40 ms, 23 and 45
to 49 minutes at 20 ms):

```bash
PAPER="--activation softplus --rec-init diag --diag-scale 0.8 --input-noise 0.316 --rec-noise 0.158 --reg 1e-6"
RAMP="--act-reg 1.0 --act-reg-start 1e-3 --ramp 2000 8000 --n-datasets 12000 --lr-step 3000"

# full paper setting
python -u two_task_rnn/rnn_two_task_variant.py --seed 7 --tag ld3cold $PAPER $RAMP
# the paper setting without noise, ramped penalty
python -u two_task_rnn/rnn_two_task_variant.py --seed 7 --tag loonoise \
    --activation softplus --rec-init diag --diag-scale 0.8 --reg 1e-6 $RAMP

# the needed components in our setting: constant penalty, constant learning rate
python -u two_task_rnn/rnn_two_task_variant.py --seed 7 --tag sp01fixlr \
    --activation softplus --reg 1e-6 --act-reg 0.1 --n-datasets 10000 --lr-step 1000000
python -u two_task_rnn/rnn_two_task_variant.py --seed 7 --tag sp01fixlrdiag \
    --activation softplus --rec-init diag --diag-scale 0.8 --reg 1e-6 --act-reg 0.1 \
    --n-datasets 10000 --lr-step 1000000

# the paper's time step: two stages and every analysis (seed, time step, time constant)
bash two_task_rnn/run_two_stage.sh 7 20 100
# the two stages by hand
STEP="--activation softplus --rec-init diag --diag-scale 0.8 --reg 1e-6 --lr-step 1000000 --dt 20 --tau 100"
python -u two_task_rnn/rnn_two_task_variant.py --seed 7 --tag s1dt20 $STEP \
    --act-reg 1e-3 --n-datasets 5000
python -u two_task_rnn/rnn_two_task_variant.py --seed 7 --tag rampdiagdt20 $STEP \
    --init-from 'delaygofamily_seed7_rnns1dt20+hidden200' \
    --act-reg 0.1 --act-reg-start 1e-3 --ramp 0 6000 --n-datasets 10000

# causal tests, the paper's view and the fixed points of one network
NAME='delaygofamily_seed7_rnnld3cold+hidden200'
python -u two_task_rnn/rnn_inversion_stage.py "$NAME"
python -u two_task_rnn/rnn_driscoll_view.py "$NAME" 'paper setting'
python -u two_task_rnn/rnn_two_task_fixed_points.py "$NAME" 1 _paper_setting
# held inputs and the search for every Response fixed point (several networks at once)
python -u two_task_rnn/rnn_held_period_check.py "$NAME"
python -u two_task_rnn/rnn_response_fixed_point_search.py "$NAME"
```

`--reg` is the weight coefficient and `--act-reg` the activity coefficient;
`--input-noise` is the standard deviation actually added to the inputs (the
script divides by the task's √(2/α) factor). The fixed-point script sets the
input noise to zero for its templates, and its last argument is a figure tag.

## Relation to the MPN

The earlier question was whether the RNN's hidden state resembles the MPN's
hidden activity or its effective modulation W⊙M. For the RNN of our setting
(seed 7) against the MPN two-task runs:

- **Sharing across tasks and periods** (the `d_combine` measure: uncentered
  variance of one task and period inside the top two principal components of
  another, 56 off-diagonal cells, ten MPN networks on the same trials). The
  RNN's matrix correlates with the MPN's W⊙M matrix (r 0.85 to 0.90) and M
  matrix (0.62 to 0.66), not with the MPN's hidden matrix (−0.13 to −0.02).
  The RNN's hidden state is its memory, as W⊙M is the MPN's.
- **Same stimulus in the two tasks** (cosine between the two tasks' fixed
  points, Stimulus / Memory period, MPN seed 21). RNN hidden +0.91 / +0.84;
  MPN hidden +0.96 / +0.98; MPN W⊙M −0.22 / −0.53; MPN M +0.69 / −0.10. On
  this measure the RNN of our setting resembles the MPN's hidden activity.

The paper-setting RNN has a Memory cosine near −0.95, the sign of the MPN's
W⊙M. The two numbers come from different measures (trial states against
fixed points), so this is a lead, not a result.

### The MPN under the two penalties of the paper-setting RNN

`mpn_two_task_variant.py` trains the two-task MPN with every setting of
`two_task.py` (tanh, 200 units, 6000 batches, its scheduler, eight stimulus
directions, no noise) except the two L2 coefficients, which `two_task.py`
ties to one value (1e-3): weights 1e-6, hidden activity 0.1, both constant
from the first batch (`--tag w1e6a01 --reg 1e-6 --act-reg 0.1`).

**The networks.** Ten networks, on the seeds of the ten standard two-task
networks (21, 353, 487, 591, 593, 597, 613, 665, 800 and 922), trained and
analyzed on 2026-12-19 by `run_mpn_variant_cohort.py` (13.6 to 14.2 minutes
of training each on an H200; analysis
`two_task_analysis.py --fp-settle-ms 100000`). The training numbers below
and [the cohort's fixed points](#the-cohort-of-ten-solved-from-settled-states)
are of these ten. Two earlier networks of the setting (seeds 7 and 8,
2026-12-14) were deleted on 2026-12-19 with their folders in `twotasks/`
and their pickles in `twotasks_data/`; their logs remain, and
[the record of their fixed points](#fixed-points-of-seeds-7-and-8-deleted-networks)
is kept because the solve from settled states came out of it.

**The task is learned, at the speed of the standard setting.** Validation
accuracy at batch 100 is 0.475 in seed 665 and 0.85 to 1.00 in the other
nine, and 1.00 in all ten at batch 200 (standard run of seed 353: 0.90 and
1.00). Of the 60 monitored points of a network, one to four lie below 0.99;
the lowest after batch 200 are 0.50 (seed 591, batch 3800), 0.83 (seed 487,
batch 1800), 0.89 (seed 800, batch 2000) and 0.90 (seed 21, batch 1700). On
200 fresh trials per rule nine networks answer every trial of both rules.
Seed 21 answers 97.95% (MemoryPro 95.86%, MemoryAnti 100%): its saved
network is the one of a jump of the task loss at the last batch (below).

There is no silent phase. The softplus RNNs under the same constant
coefficient sit at chance for 3000 batches (`sp01fixlr`) or never leave it
(`sp01const`, see [the training recipe](#training-recipe)). The MPN's hidden
activity is low before any training: mean h² is 0.024 to 0.033 at the first
batch, so the penalty starts at 0.002 to 0.003, about a hundredth of the
loss there (0.20 to 0.49).

Against the ten standard two-task MPNs:

| | standard (both 1e-3), ten networks | weights 1e-6, activity 0.1, ten networks |
|---|---|---|
| Accuracy | 0.997 to 1.000 | 1.000 in nine, 0.980 in seed 21 |
| Mean h² | 0.011 to 0.015 | 0.0061 to 0.0110 |
| Mean \|M\| at the end of the trial | 0.14 to 0.23 | 0.12 to 0.16 |
| Share of M at its bound | 0.006 to 0.020 | 0.007 to 0.015 |
| Norm of `W_initial_linear` / `mp_layer1.W` / `W_output` | 2.5 to 3.1 / 2.4 to 2.6 / 1.8 | 4.8 to 5.3 / 14.3 to 14.7 / 2.6 to 2.9 |

The standard column is of each network on 200 test trials per rule drawn
with one seed. In the other column the accuracy and mean h² are of the
trainer's 200 fresh trials per rule, the two M rows of the last validation
batch (batch 6000, from the training log), and the norms of the saved
networks.

The hidden activity is about half the standard value in nine networks
(0.0061 to 0.0086; seed 591: 0.0110), although its coefficient is 100 times
larger, and the modulation has the standard size or a little less. The
weights stay at the scale of their initialization instead of shrinking: the
sum of their squares is 218 to 221 at the first batch and 236 to 250 at the
end, against 15 to 20 in the standard networks. The weight scale is
therefore the largest difference from the standard networks.

The networks are saved with their stage snapshots in the layout of
`two_task.py`.

**Most of the loss is penalty, outside the spikes of the task term.** The
loss of the validation batch is recorded every 100 batches with its three
terms (60 points per run). The two penalties are the larger part at 49 to
55 of the points of a network; the task term is the larger part at batch
100 in every network, at batch 200 in nine, and at its spikes. The largest
task term of a network after batch 200 is 3.2e-3 to 6.7e-2 (the 6.7e-2 is
seed 591's batch 3800, where the validation accuracy is 0.50). The weight
penalty stays between 1.14e-4 and 1.28e-4. At the last point (batch 6000,
after which the network is saved):

| | loss | activity penalty | weight penalty | task term |
|---|---|---|---|---|
| nine networks | 8.2e-4 to 1.4e-3 | 6.3e-4 to 1.1e-3 | 1.2e-4 to 1.3e-4 | 7.7e-5 to 2.5e-4 |
| seed 21 | 5.0e-3 | 6.5e-4 | 1.2e-4 | 4.2e-3 |

Seed 21's last point is a jump of its task term (7.3e-5 to 8.9e-4 at the
eleven points before it; validation accuracy 0.98 at the jump), so its
saved network is the one of that batch, and it misses 4% of the fresh
MemoryPro trials. The curves are in `training_history_{name}.json`, and
`paper_plot.py` draws them for the network it is pointed at
([`twotask_training_loss`](paper_figures.md#training-loss-of-the-two-task-network-twotask_training_loss)).

The two-task figures of `paper_plot.py` were drawn from the network of the
deleted seed 7 on 2026-12-15 and 2026-12-16 and are drawn from the standard
network of seed 21 again since (`TWOTASK_ANAME`, see
[docs/paper_figures.md](paper_figures.md#training-settings-of-the-single-task-and-two-task-example-networks)).

#### The cohort of ten, solved from settled states

Each of the ten analyses ended with exit code 0, without a line reporting a
failure and without a failed stability spectrum
(`twotasks_rnn/logs/two_task_analysis_mpnw1e6a01_seed<N>_settled.log`).
Seeds 21 and 353 ran one after the other on an H200; the other eight ran at
the same time on six GPUs, one driver per GPU with `--seeds`.

| GPU, CPUs of the job | Seeds | Time of an analysis |
|---|---|---|
| H200, 4 | 21, 353, 487, 800 | 1.17 to 1.52 h |
| L40S, 8 | 591, 922 | 0.85 and 1.09 h |
| RTX 8000, 8 | 593, 597, 613, 665 | 1.88 to 2.14 h |

Of an analysis on the H200 the dense solve of the two rules takes 40 to 65
min and the interpolation pass 26 to 30 min (seeds 21 and 353). The L40S
job is the fastest with a slower GPU than the H200 (a batched modulation
update takes 0.095 ms against 0.078 ms); it has twice the CPUs.

- **Period probes.** Every period of both tasks holds 64 of 64 strict
  fixed points in every network (5120 candidates), and so does the
  memory-seeded Context probe (1280). Seeds 7 and 8 had none in the solve
  from the period ends.
- **Stability.** Of the 640 candidates of a period over the ten networks:

| | Stable | Marginal | Unstable |
|---|---|---|---|
| MemoryPro Context | 640 | 0 | 0 |
| MemoryPro Stimulus | 635 | 5 | 0 |
| MemoryPro Memory | 640 | 0 | 0 |
| MemoryPro Response | 574 | 64 (seed 613) | 2 (seeds 21, 665) |
| MemoryAnti Context | 640 | 0 | 0 |
| MemoryAnti Stimulus | 635 | 4 | 1 |
| MemoryAnti Memory | 623 | 17 (seed 593) | 0 |
| MemoryAnti Response | 571 | 0 | 69 (64 of seed 922, 5 of seed 593) |

- **Synthesized-seed probes.** None of the twelve probes of a network
  holds a strict fixed point (0 of 768 in each of the ten); 0 to 256 of the
  768 candidates are approximate.
- **Interpolation pass** (started from the period ends, as before).
  Converged of the 88 solves of a period (11 mixtures of the two rule cues,
  8 stimuli): Stimulus 88 in every network; Memory 85 to 88; Context 88 in
  seven networks, 80 in seeds 487 and 593 and 64 in seed 613; Response 19
  to 53.

**The two tasks share less of the Memory ring, by an amount that differs
between the networks.** The two tasks' fixed points at the same stimulus,
each ring centred on its own mean, from the interpolation pass (eight
directions; the MemoryPro input against the MemoryAnti input on the same
trials). Lowest to highest of the ten networks of a setting, the median in
parentheses (the summary `mpn_fixed_point_comparison.py` prints after the
runs; log `settled_fixed_point_comparison_cohorts.log`):

| | standard, ten networks | this setting, ten networks |
|---|---|---|
| Cosine, hidden, Stimulus | +0.94 to +0.99 (+0.98) | +0.80 to +0.94 (+0.87) |
| Cosine, hidden, Memory | +0.91 to +1.00 (+0.97) | +0.14 to +0.76 (+0.47) |
| Cosine, W⊙M, Stimulus | −0.42 to −0.23 (−0.32) | +0.43 to +0.54 (+0.47) |
| Cosine, W⊙M, Memory | −0.52 to −0.36 (−0.45) | +0.01 to +0.15 (+0.07) |
| Cosine, M, Stimulus | +0.44 to +0.70 (+0.58) | +0.47 to +0.62 (+0.52) |
| Cosine, M, Memory | −0.10 to +0.17 (+0.04) | +0.06 to +0.26 (+0.17) |
| Distance of the two ring centres / ring radius, hidden, Memory | 0.25 to 0.67 (0.43) | 1.35 to 2.47 (1.79) |

- **Hidden activity, Memory period.** Every network of this setting lies
  below every standard network (highest +0.76, lowest standard +0.91), and
  its two ring centres are at least 1.35 radii apart where the standard
  ones are at most 0.67. The size of the drop differs between the
  networks: +0.57, +0.14, +0.40, +0.76, +0.61, +0.43, +0.50, +0.16, +0.72
  and +0.37 for seeds 21, 353, 487, 591, 593, 597, 613, 665, 800 and 922.
  Seeds 353 and 665 are close to orthogonal; seeds 591, 593 and 800 keep
  most of the shared code. The deleted seeds 7 and 8 gave +0.27 and +0.32
  ([their record](#fixed-points-of-seeds-7-and-8-deleted-networks)), which
  read alone suggested a Memory ring that is no longer shared.
- **Hidden activity, Stimulus period.** Most of the shared code is kept
  (+0.80 to +0.94), a little below the standard networks.
- **W⊙M.** In the Stimulus period its cosine is positive in every network
  of this setting and negative in every standard one. In the Memory period
  it is near zero here (+0.01 to +0.15) and −0.52 to −0.36 in the standard
  networks.
- **M.** The Stimulus period does not differ; in the Memory period the
  two ranges overlap.
- **Response period.** The cosine is 0.00 in every network of both
  settings, in the three representations (the per-run tables of the same
  log). The dense solve, converged at 64 of 64 points per task, gives 0 as
  well: the two tasks' Response points use separate hidden units.
- **Paper figures.** `twotask_ring_cosine_settings` draws the hidden and
  W⊙M cosines of the twenty networks beside the hidden ones of
  [the paper's network](#the-papers-own-network), and
  `twotask_interp_alpha_fixed_points_2d_strong_activity_penalty` the cue
  sweep of seed 353
  ([paper_figures.md](paper_figures.md#fixed-points-under-a-second-training-setting)).
- **The dense solver agrees where it compares the tasks on one input.**
  Its 64 angles come from one template trial per rule. In seven standard
  networks and eight of this setting the two templates show the stimulus
  in the same input channels, and the hidden Memory cosine there is +0.87
  to +0.99 (median +0.92) against +0.14 to +0.76 (+0.41). In the other
  five (standard seeds 593, 597 and 800; seeds 593 and 665 of this
  setting) the two templates use different stimulus modalities; the
  summary marks them and leaves them out of the dense ranges.
- **Not controlled.** Seed 21 of this setting is the network saved at a
  jump of its task loss. The interpolation pass converged at 85 to 88 of
  the 88 Memory solves and at all Stimulus solves of this setting; the
  points that did not converge are in the cosines.

#### Fixed points of seeds 7 and 8 (deleted networks)

This part is the record of the two networks trained on 2026-12-14 and
deleted on 2026-12-19. Every number in it that names seed 7 or seed 8 is
theirs, from the analyses of 2026-12-15 and 2026-12-16, and can no longer
be recomputed; "the two networks" and "the new setting" mean these two.
It is kept for what it found about the solver: started from the end of a
trial period the dense solve found no fixed point in them, and holding the
input first does. That became `--fp-settle-ms`, with which
[the ten networks of the setting](#the-cohort-of-ten-solved-from-settled-states)
and the ten standard networks were solved. The parts on the ten standard
networks, the plateau stop and the stability spectrum further down concern
the solver for every network.

The two runs were copied into `twotasks/` (the three files of a run:
`savednet_`, `stages_`, `param_`; `training_history_` was added there on
2026-12-15) and analyzed by the unchanged
`two_task/two_task_analysis.py --aname <run>` with its default of 500000
Adam steps, which then started every solve at the end of the trial period
(since 2026-12-20 the same command starts from settled states); the
analysis took 9 h 26 min for seed 7 and 18 h 17 min for seed 8. `mpn_fixed_point_comparison.py` printed the numbers below from the
saved pickles, with the standard network of seed 21
(`delaygofamily_seed21_reg1e3+hidden200`) beside them (log
`mpn_fixed_point_comparison.log`).

**The dense solver does not find the fixed points of these networks.** That
solver (64 stimulus angles per rule and period, seeded at the end of the
period in a trial of normal length) is the source of the two-task
fixed-point figures. Strict fixed points of 64 (normalized residual at most
0.01), MemoryPro / MemoryAnti:

| Period | standard, seed 21 | seed 7 | seed 8 |
|---|---|---|---|
| Context | 0 / 0 | 0 / 0 | 0 / 0 |
| Stimulus | 2 / 0 | 0 / 0 | 0 / 0 |
| Memory | 43 / 27 | 0 / 0 | 0 / 0 |
| Response | 0 / 0 | 0 / 0 | 0 / 0 |
| Median residual, Memory | 0.0075 / 0.015 | 0.104 / 0.075 | 0.086 / 0.067 |

The seed 21 column is its solve from the period ends (2026-09-20). Those
files were replaced on 2026-12-17 by the solve from settled states (see
[the ten standard networks](#the-ten-standard-networks-solved-from-settled-states)
below) and are kept in `twotasks_rnn/dense_unsettled/`; the distances of
seed 21's candidates quoted in this section were measured on them.

The loss of seed 7's MemoryPro Memory solve is flat from step 125000 on
(5.8e-4), so more steps do not help: Adam stops in a minimum of the speed
that is not a zero. Its end points are also not close to the fixed points
found below: at the eight trained directions they lie 1.0 to 2.7 ring radii
away in the hidden activity, as far as the other task's points (1.0 to 3.0),
where seed 21's lie 0.09 to 0.19 radii from them (seed 8: 0.8 to 2.2 radii,
the other task's points 0.9 to 3.0). For seeds 7 and 8 this distance mixes
two things: the dense solver's trial and the trials of the interpolation
pass show the stimulus in different modalities there (seed 7: ring 1 against
ring 2; seed 8: the reverse; seed 21: ring 1 in both), so only seed 21's
distance compares the two solvers on one input (found on 2026-12-16 by
`mpn_settle_check.py`, below). The Response candidates of MemoryPro
collapse to one point in both networks (hidden ring radius 0.03, against
0.90 and 0.93 at the fixed points). The stability classes and spectral radii
the analysis saves for these networks were computed at those candidates and
say nothing about the networks' fixed points.

**The fixed points exist.** The interpolation pass of the same analysis
solves the eight trained directions from the end of the trials with one
period stretched, at eleven mixtures of the two rule inputs (20000 Adam
steps). For seed 7 it meets the strict criterion at 8 of 8 points of the
Context period and at 7 or 8 of 8 of the Stimulus and Memory periods at
every mixture (seed 21: the same counts); in the Response period at 8 of 8
with the MemoryAnti input and 2 of 8 with the MemoryPro input (median
residual 0.011, just over the criterion; seed 21: 8 and 8). Seed 8 meets it
at 8 of 8 points of the Context and Stimulus periods and at 7 or 8 of 8 of
the Memory period at every mixture; in the Response period at 8 of 8 with
the MemoryPro input, 6 of 8 with the MemoryAnti input and 1 to 8 of 8 at
the mixtures between them (median residual 0.003 to 0.014). The read-out at
the Response points is the task's answer, opposite in the two tasks, at
0.67 to 0.75 (seed 7) and 0.67 to 0.69 (seed 8) where the target is ±1
(seed 21: 0.82 to 0.92). The
difference from the dense solve is the starting point: the state at the end
of a Memory period of normal length moves at a speed of 0.50 to 0.57 per
step, the state at the end of the stretched one at 0.0007 to 0.006
(`twotasks_rnn/logs/two_task_analysis_mpnw1e6a01_seed7_fp500k.log`).

**Leaving the input on reaches fixed points from the dense solver's own
starting states.** `mpn_settle_check.py` (2026-12-16) takes the 64 starting
states and the held input of each period from the dense solver's files and
steps the network forward for 100 s with that input on; nothing is
optimised. Per network, MemoryPro / MemoryAnti where two values are given:

| | standard, seed 21 | seed 7 | seed 8 |
|---|---|---|---|
| States of 64 meeting the criterion at the start, after 10 s, after 100 s (every period) | 0, 0, 64 | 0, 0, 64 | 0, 0, 64 |
| Normalized step at the start, median of a period (criterion 0.01) | 0.8 to 8.6 | 2.1 to 13.9 | 1.1 to 6.9 |
| Time to the criterion, median of a period | 14.6 to 20.7 s | 14.8 to 32.6 s | 13.3 to 25.9 s |
| Time to the criterion, slowest state | 34.8 s | 43.1 s | 45.2 s |
| Distinct states at 100 s, Stimulus | 64 / 64 | 64 / 64 | 64 / 64 |
| Distinct states at 100 s, Memory | 15 / 18 | 21 / 29 | 30 / 27 |
| Distinct states at 100 s, Response | 8 / 10 | 26 / 32 | 22 / 20 |
| Ring radius of M at 100 s over the start, Stimulus | 1.76 / 1.73 | 3.19 / 3.16 | 1.27 / 1.30 |
| the same, Memory | 0.73 / 0.77 | 1.26 / 1.33 | 0.80 / 0.75 |
| the same, Response | 0.65 / 0.69 | 1.45 / 1.66 | 0.91 / 0.90 |
| Answer read out in the Response period, start → 100 s | +0.91 → +0.80 / −0.93 → −0.83 | +0.92 → +0.67 / −0.91 → −0.69 | +0.96 → +0.63 / −0.97 → −0.67 |

Two states count as one where neighbouring stimulus angles end within 0.01
ring radii of each other.

- **Every state reaches a fixed point, and no starting state is near one.**
  In all three networks, the standard one included, no state at the end of
  a trial period meets the criterion (the periods last 0.2 to 1.6 s, the
  modulation time constant is 4 s), and all 64 meet it after 13 to 45 s of
  the input. What fails in the dense solve of the new setting is the
  optimisation from these states, not the existence of fixed points.
- **On one input, the held states are the fixed points of the interpolation
  pass.** In seed 21 the held states of the eight trained directions lie
  0.001 to 0.16 ring radii (M) and 0.000 to 0.10 (hidden) from the
  interpolation pass's points in the Stimulus, Memory and Response periods,
  the dense solver's candidates 0.22 to 0.59 and 0.09 to 0.19. The Context
  point, which no stimulus enters, lies 0.03 to 0.15 of its norm from the
  interpolation pass's in the three networks (the candidates: 0.54 to
  0.99). In seeds 7 and 8 the other periods cannot be compared (different
  modality, above).
- **The Stimulus period has a ring of fixed points, the Memory and Response
  periods separate ones.** With the stimulus on, the 64 angles end in 64
  distinct states (neighbouring angles 0.09 to 0.44 ring radii apart).
  Without it the radius of the ring stays, but neighbouring angles end in
  one state: at least half of the 64 neighbour pairs coincide, and the
  largest step between two neighbours is 0.85 to 1.03 ring radii. In the
  MemoryPro Response period of the standard network the 64 angles end in
  eight states, each holding the seven to nine angles around one trained
  direction (the boundaries lie at 22°, 68°, 107°, 158°, 208°, 259°, 298°
  and 338°, the trained directions at the multiples of 45°). In the new
  setting 20 to 32 states remain: the largest hold six to nine angles, and
  6 to 21 of them hold one angle (43 to 58 of the 64 angles share their
  state with a neighbour, against 62 to 64 in the standard network). Whether
  those single states are separate fixed points or states still creeping is
  not decided by the check (median normalized step at 100 s: 0 to 9e-5).
  The ring of the Memory and Response periods within a trial is thus a set
  of states in passage; the interpolation pass solves the eight trained
  directions only and cannot show the difference.
- **The answer is kept at a lower amplitude**, the one of the interpolation
  pass's Response points (last row of the table).
- **The dense solver's Response candidates of the new setting are
  elsewhere**: ring radius of M 0.9 to 11.4 against 39 to 49 in the held
  states, read-out 0.00 to −0.06.
- **Meeting the criterion is not yet rest.** Taken at the first step they
  meet the criterion, the Memory states of MemoryAnti are 27 (seed 21) and
  32 (seed 8) distinct states, against 18 and 27 at 100 s. The Context state
  of seed 8's MemoryAnti meets the criterion after 14.4 s, leaves it
  (normalized step 0.041 at 40 s) and rests at 100 s (2e-7), 0.10 of its
  norm from the interpolation pass's point where it was at 0.04.

**The dense solver can start from the held states.**
`solve_period_modulation_fixed_points` (`core/grad_fixed_points.py`) takes
`settle_ms`, 0 by default (the solve as before), and
`two_task_analysis.py --fp-settle-ms` passes it (`one_task_analysis.py` has
the same option since 2026-12-20). Until 2026-12-20 the option was 0 unless
given. Since then both scripts take the value of the run's modulation time
constant when it is not given (`resolve_settle_ms`: 0 at 400 ms, 100000 at
4000 ms, no analysis without a value at any other), so the commands below
give the same solve with or without it. Each probe seeded from a
recorded period state (the four periods and the memory-seed probe) first
runs the network that long on its held input, and the optimizer starts
where that arrives. Where every settled state meets the criterion, Adam is
skipped (its first step moves every entry by the learning rate) and only
the L-BFGS polish runs. The probes with synthesized seeds look for fixed
points off the trajectory and start where they did. The files record
`settle_ms`, and per probe the residual after the hold
(`settle_rel_step_undamped`); `init_M` then holds the settled states.

```bash
python two_task/two_task_analysis.py --aname delaygofamily_seed7_mpnw1e6a01+hidden200 --fp-settle-ms 100000
```

Tried on seed 7 with one template and the four period probes (2026-12-16,
into a scratch folder; log `settled_dense_smoke_seed7.log`): 64 of 64
strict fixed points in every period of both tasks (normalized step at most
1.2e-4), no Adam step, the polish moving a state by at most 4.5e-4 at a
norm of 53 to 90, in 100 s per task on eight CPU cores; the solve from the
period ends gave 0 of 64 after 9 h 26 min.

##### The ten standard networks, solved from settled states

The full analysis with the option was run on the ten standard networks
(`delaygofamily_seed<N>_reg1e3+hidden200`, N = 21, 353, 487, 591, 593, 597,
613, 665, 800, 922) on 2026-12-16 and 2026-12-17:

```bash
python two_task/two_task_analysis.py --aname delaygofamily_seed21_reg1e3+hidden200 --fp-settle-ms 100000
```

Their `fixed_points_grad_`, `interp_fixed_points_` and
`fixed_point_classification_` files in `twotasks/` are these solves, and
the two-task fixed-point figures of seed 21 are drawn from them. The other
nine networks had no fixed points before. Logs:
`twotasks_rnn/logs/two_task_analysis_settle100s_gpu_seed<N>.log` (seeds 613
and 922: `..._gpu2_seed<N>.log`). `mpn_fixed_point_comparison.py` printed
the numbers below (`settled_fixed_point_comparison.log`); the classes are
those of the analysis' own `fixed_point_classification_*.csv`. MemoryPro /
MemoryAnti where two values are given:

| | seed 21 | the ten networks |
|---|---|---|
| Strict fixed points of 64, each period and the memory-seed probe | 64 / 64 | 64 / 64 in every network (100 probes) |
| Largest normalized step at those points (criterion 0.01) | 4.6e-4 / 1.1e-3 | at most 1.9e-3 |
| Adam steps on those probes | none | none |
| Distinct points of the 64 angles, Stimulus | 64 / 64 | 64 / 64 |
| Distinct points, Memory | 15 / 15 | 13 to 23 |
| Distinct points, Response | 8 / 9 | 8 to 16 |
| Stable points of 64: Context, Memory, Response | 64 / 64 | 64 / 64 in every network |
| Stable, marginal, unstable points of 64, Stimulus | 63, 0, 1 / 60, 4, 0 | 618, 20, 2 / 634, 6, 0 of 640; at least 50 stable in a network |
| Spectral radius, median of a period | 0.9927 to 0.9953 / 0.9920 to 0.9971 | 0.9911 to 0.9989 |
| Time constant of the slowest direction, median of a period | 5.5 to 8.5 s / 5.0 to 13.5 s | 4.5 to 13.5 s; 37 s in the Context and Memory periods of seed 353's MemoryAnti |
| Strict fixed points of 64, the six probes with synthesized seeds | 3 in one probe, 0 in five / 0 | 0 in 114 of 120 probes |

Two points count as one where neighbouring stimulus angles lie within 0.01
ring radii of each other in M, as in the forward check above.

- **Every period-seeded probe converges, in every network.** After 100 s of
  the held input all 64 states of every probe meet the criterion, no Adam
  step is taken and the L-BFGS polish leaves them strict fixed points. The
  solve of seed 21 from the period ends had found 2, 43 and 27 of 64 in
  three of its eight period probes and none in the other five (first table
  of this section).
- **The fixed points are stable, and discrete outside the Stimulus
  period.** Every Context, Memory and Response point is stable, with a
  spectral radius of 0.991 to 0.999: the slowest direction relaxes in 4.5
  to 13.5 s (37 s in one network), against the 4 s of the modulation decay
  alone (λ = 0.99). The
  64 angles end in 64 distinct points with the stimulus on, and in 13 to 23
  (Memory) and 8 to 16 (Response) without it, as the forward check had
  shown for seed 21 (15 / 18 and 8 / 10 there, from the starting states of
  the old files). The Stimulus points are stable in 1252 of 1280 cases, 26
  are marginal and 2 unstable (spectral radius at most 1.0011).
- **The Context point is one of the Memory points in a quarter of the
  cases.** The Context and the Memory period have the same input (fixation
  and rule cue), so they share their fixed points. In 5 of the 20
  rule-network cases (seed 21 in both rules, seed 597 MemoryAnti, seed 613
  MemoryPro, seed 800 MemoryAnti) the Context state ends on one of the
  Memory points (distance 0.000); in the other 15 it ends at a point of its
  own, 0.57 to 1.18 Memory ring radii (M) from the nearest Memory point.
  The Context period of the test trials lasts 0.28 to 0.64 s, so a trial
  does not pass this state. `mpn_context_hold.py` follows seed 21 from the
  end of the Context period with the input left on (MemoryPro / MemoryAnti,
  distances in radii of the ring of Memory points, log
  `mpn_context_hold.log`): the trial state lies on the axis of the ring,
  0.02 / 0.14 radii from its centre within the ring plane and 2.2 / 2.1 in
  all of M, with a normalized step of 7.8 / 6.6. It stays on the axis for
  the first second (0.10 / 0.01 off it at 1 s), leaves it from 2 s (0.35 /
  0.27; 0.71 / 0.57 at 4 s) and meets the criterion at 20 s, 0.02 / 0.04
  radii from the Memory point it ends in. No stable fixed point lies at the
  centre: the synthesized-seed probe finds an unstable one on the axis in
  MemoryPro (strict, undamped spectral radius 5.7, 0.44 radii from the
  centre) and its closest MemoryAnti candidate does not converge (step
  0.14). The point the solve of 2026-09-20 drew at the centre was not a
  fixed point (0 of 64 strict, normalized step 0.41 / 0.53, log
  `context_point_check.log`).
- **The fixed-point figures start a period's path at the trial state, not
  at a fixed point.** `twotask_grad_fixed_points` and its 3D version drew
  the path of the exemplar stimulus from the fixed point of the period
  before. With the settled solve that put the start of the Stimulus path on
  the Memory ring, where the Context fixed point is, while the trial enters
  the Stimulus period at the centre. Since 2026-12-17 the path starts at
  the last recorded frame of the period before (`_grad_fp_traj_start` in
  `figures/paper_plot.py`) and ends, as before, at the period's own fixed
  point. The Context panel still shows the Context fixed point on the ring.
- **The same-stimulus cosines of the two tasks hold on all 64 angles.**
  Stimulus / Memory / Response, range of the ten networks: hidden +0.95 to
  +0.99 / +0.87 to +0.99 / 0.00; W⊙M −0.22 to −0.39 / −0.36 to −0.49 /
  0.00; M +0.44 to +0.72 / −0.09 to +0.15 / 0.00. Seed 21: hidden +0.96 /
  +0.87 / 0.00 and W⊙M −0.22 / −0.47 / 0.00, against +0.97 / +0.98 / 0.00
  and −0.23 / −0.52 / 0.00 at the eight trained directions of the
  interpolation pass (table below). Its Memory cosine is lower on the 64
  angles, which fall on 15 points per task there; whether that accounts
  for the difference was not tested.
- **The two solvers agree where both converge.** At the eight trained
  directions the dense points lie 0.000 to 0.19 (Stimulus), 0.000 to 0.40
  (Memory) and 0.001 to 0.66 (Response) ring radii (M) from the
  interpolation pass's points of the same rule over the ten networks, and
  1.3 to 4.4 radii from the other rule's. The interpolation pass starts at
  the end of a stretched period, not at a settled state; it meets the
  criterion at 7 or 8 of 8 points with either rule's input in every period
  and network. Between the two inputs it is less complete: at least 8 of
  the 11 mixtures reach 8 of 8 in every period and network, and the lowest
  count at a mixture is 0 of 8 in the Context period of seven networks and
  in the Response period of four.
  Rerun on seed 21, it reproduced its solve of 2026-09-20: the same strict
  counts at every mixture, the points within 0.003 ring radii.
- **The probes with synthesized seeds find almost nothing.** They start off
  the trajectory and are not settled; 114 of the 120 end at 0 of 64 after
  500 000 Adam steps. The other six are trajectory-seeded Context probes
  with 1 to 10 strict points (seeds 21, 591, 593: MemoryPro, 3, 3 and 1;
  seeds 597, 665, 922: MemoryAnti, 1, 1 and 10); all 19 points are
  unstable.

**Running it.** In these runs the time went to the twelve probes with
synthesized seeds of a network, each 500 000 Adam steps (they stop on a
loss plateau since 2026-12-17, see below); the period-seeded probes take
under a minute each.

| | Adam step | a network |
|---|---|---|
| 16 CPU cores | 16 ms | not completed (2.2 h a probe) |
| One process on an A100 | 1.7 ms | not run |
| Two processes on one A100 | 1.8 ms | 4 h 0 min (seeds 613 and 922) |
| Eight processes on one A100 | 7.7 ms | 14 h 35 min to 15 h 1 min (ten processes for the first hour and a half) |

- A process holds about 4 GB of GPU memory. Ten processes on one 40 GB
  A100 filled it, and two of them (seeds 613 and 922) lost one of the five
  templates of MemoryPro to `CUBLAS_STATUS_ALLOC_FAILED`; they were stopped
  and run again as a pair on a second GPU, where all five templates solved.
  The solver catches such an error per template and goes on, so a log has to
  be searched for `failed`; the exit code stays 0.
- Sharing a GPU gains little: a step takes 4.6 times as long with eight
  processes as with one, so the eight together do 1.7 times the work of
  one.
- A first attempt on 16 CPU cores per network (2026-12-16) was stopped
  after five hours, before any fixed-point file was written; the run
  folders were put back from the filesystem snapshot. The fixed-point
  scripts stop on a node without a GPU since 2026-12-17 unless given
  `--allow-cpu` (`core/compute_device.py`).
- A full analysis deletes the figures and analysis files of the run's
  folder when it starts, the `fixed_points_grad_` and
  `interp_fixed_points_` files included, and writes them back stage by
  stage. Copy them aside before starting one on a run that has them. Until
  2026-12-17 it also deleted the training curve `loss_<run>.png` of
  `two_task.py`, which the analysis does not redraw: this run removed the
  nine there were (copied back from the snapshot of 2026-12-15) and seed
  21's thirteen `m_pca_attractor_cycle_*` and `m_pca_ring_ALL_*` figures of
  2026-09-20, which no current code draws (kept in
  `twotasks_rnn/dense_unsettled/`).
- The per-candidate rescue of these runs improved candidates of the
  synthesized-seed probes and did not save them: the pass ended on an error
  (`get_speeds` of `core/fixed_point.py` received an array; fixed on
  2026-12-17, `test/test_grad_fixed_point_rescue.py`). None of its
  proposals met the strict criterion in any of the ten logs, so the counts
  above are those a saved rescue would give; the saved candidates of those
  probes are the ones before the rescue. The period-seeded probes need no
  rescue.

**The synthesized-seed probes now stop Adam on a plateau.** Of the 4 h of
seed 613 (two processes on one A100; from the write times of its output
files) the dense solve took 100 and 99 min for the two rules, the
interpolation pass 30 min and every other analysis 11 min. In the dense
solve the six synthesized-seed probes of a rule each ran all 500 000 Adam
steps (about 90 of the 100 min at 1.8 ms a step): Adam stops only when the
mean loss of the 64 candidates reaches 1e-8, and these probes end at 8.6e-5
to 6.1e-2. Their saved loss histories (120 probes of the ten networks,
6 × 10⁷ steps) are within 1% of their final level after a median of 10 000
steps, at the latest 47 000 (`mpn_plateau_replay.py`, log
`mpn_plateau_replay.log`).

`find_modulation_fixed_points` (`core/fixed_point.py`) takes
`plateau_window` and `plateau_rel_tol`: Adam also stops when the mean loss
of the last `plateau_window` steps is not more than the fraction
`plateau_rel_tol` below the mean of the window before (`loss_plateaued`;
checked once a window). `solve_period_modulation_fixed_points` passes it
to the synthesized-seed probes only and leaves it off by default (0), so
the single-task and the sibling analyses solve as before
(`one_task_analysis.py` takes `--fp-plateau-window` since 2026-12-20, off
by default); `two_task_analysis.py` turns it on with `--fp-plateau-window`
(default 5000, tolerance 1e-4; 0 gives the solve of the ten networks
above). The
files record `plateau_window` and `plateau_rel_tol`. Replayed on the 120
saved histories by the same script, this rule stops after 20 000 to 45 000
steps (median 25 000) and keeps 5.3% of them; the loss at the stop is
0.002% above the final one in the median, more than 0.1% above it in five
probes and 1.4% above it in one (the Response trajectory probe of seed
593's MemoryAnti, whose saved loss fell once more near step 47 000).

`mpn_plateau_stop_check.py` solved the six synthesized-seed probes again
with the stop for three rules (seed 21 MemoryPro and seed 922 MemoryAnti,
whose Context probes hold 3 and 10 strict points, and seed 593
MemoryAnti), on the saved template, seeds and settle time, without the
rescue on either side, and compared each candidate with the saved one
(2026-12-17; logs `mpn_plateau_stop_check_seed<N>_<rule>.log`, and
`mpn_plateau_stop_check_compare.log` with the script's comparison printed
again on the solved files after the count of moved candidates was added to
it; the three solved files were deleted after that):

| | with the stop | saved (all steps) |
|---|---|---|
| Adam steps of a probe | 20 000 to 35 000 | 500 000 |
| Adam steps of the 18 probes | 485 000 | 9 000 000 |
| Strict fixed points, Context trajectory probe of seed 21 MemoryPro / seed 922 MemoryAnti | 3 / 10 | 3 / 10 |
| Strict fixed points, the other 16 probes | 0 | 0 |
| Median normalized step of a probe | 0.041 to 0.52 | the same within 0.0003, one probe 0.403 against 0.401 |

- The 13 strict points are the same candidates, each within 0.0015 radii
  of the Memory ring (M) of its saved end state.
- The median distance of a probe's 64 candidates from their saved end
  states is 0.001 to 0.006 ring radii. 13 of the 1152 candidates end more
  than 0.05 radii away (at most 0.46), in five probes; none of them met
  the criterion in either solve.
- The last Adam loss is within 0.01% of the saved one in 12 probes and
  0.02% to 0.67% from it in the other six (above it in five). In the
  seed 593 probe named above it is 0.08% above the saved final loss: in
  this solve the loss was at that level by the stop at 30 000 steps.
- The check ran on 16 CPU cores (50 to 86 min a rule, the settling of the
  period probes included), the saved solves on a GPU; the starting states
  of the two differ by at most 7e-6 an entry. On the CPU the rule stopped
  the Context trajectory probes at the steps of the replay (25 000 and
  20 000).
- A full analysis with the stop first ran on a GPU on 2026-12-19, for the
  ten networks of the other setting
  ([above](#the-cohort-of-ten-solved-from-settled-states)): 1.17 to 1.52 h
  a network on an H200, where the ten standard networks took about 4 h
  each without the stop (about 3 h of it in the twelve probes).

**The stability spectrum is solved to a finite tolerance.** The first
analysis of the cohort (seed 21, 2026-12-19) reached the stability spectrum
of its settled fixed points and stayed one hour on the first candidate of
the first probe; it was stopped. `characterize_fixed_point_stability`
(`core/fixed_point.py`) asked ARPACK for the 16 leading eigenvalues of the
modulation Jacobian at machine precision, with a cap of 400 000 restarts a
candidate. The decay λ = 0.99 is an eigenvalue of that Jacobian of
multiplicity about 39 800 of 40 000, and at most 200 eigenvalues differ
from it. At the fixed points of the standard seed 21 the 16 leading
eigenvalues all lie above λ (0.9902 to 0.9964; one candidate of each
period looked at), and ARPACK returns after 285 to 647 products with the
Jacobian. At the settled fixed points of seed 21 of this setting 3 lie
above λ in the Context and Memory periods (0.99020, 0.99017, 0.99016) and
9 in the Stimulus and Response periods (two candidates of each period
looked at), so the 16 leading ones include copies of λ: at machine
precision none of the eight converged within 300 restarts (3 to 10 of the
16 eigenvalues did), and one did not within 40 000 products; at a
relative tolerance of 1e-6 all eight converged after 214 to 382 products
(logs `stability_stall_diagnosis.log`, `stability_stall_diagnosis_variant.log`).
The analyses of seeds 7 and 8, on candidates that were not settled, had
ended without a failed spectrum.

The function now takes `eig_tol` (1e-6) and `eig_maxiter` (1000 restarts;
a candidate that has not converged by then gets a NaN spectrum and a
printed line), for every analysis that computes this spectrum
(`one_task_analysis.py`, `two_task_analysis.py`;
`test/test_fixed_point_stability_tolerance.py`). Before the change the two
settings were tried by replacing scipy's `eigs` in a scratch script
(2026-12-19, on an H200; logs `stability_tolerance_dry_run.log`,
`stability_tolerance_tail_check.log`):

- Seed 21 of this setting, both rules solved as the analysis solves them:
  all 1408 candidates get a spectrum, in 4.1 and 3.6 min of the 19.6 and
  18.0 min a rule's dense solve takes.
- The 2816 saved candidates of the standard seeds 21 and 922, computed
  again: the spectral radius is within 1.5e-7 of the saved one, and the
  class (stable, marginal, unstable) and the counts of unstable and
  neutral eigenvalues are those of the saved file in every candidate.
- One of the other 15 magnitudes differs in a few candidates. At fixed
  points it is the 16th, by up to 6e-5 (3 of the 64 Stimulus candidates of
  seed 21's MemoryPro): the 15th and 16th eigenvalues are nearly equal
  there and the finite tolerance returns one of the two. At candidates of
  the synthesized-seed probes, which are not fixed points, one magnitude
  differs by up to 9e-3 (1 to 4 of 64 in the three probes looked at);
  there a solve at machine precision repeated on the H200 gives the
  values of the 1e-6 solve and not the saved ones, which were solved on an
  A100.

**Seeds 7 and 8: the two tasks' Memory rings.** The two tasks' fixed
points at the same stimulus, each ring centred on its own mean, from the
interpolation pass (eight directions; MemoryPro input against MemoryAnti
input), Stimulus / Memory / Response period:

| | standard, seed 21 | seed 7 | seed 8 |
|---|---|---|---|
| Cosine, hidden | +0.97 / +0.98 / 0.00 | +0.77 / +0.27 / 0.00 | +0.85 / +0.32 / 0.00 |
| Cosine, W⊙M | −0.23 / −0.52 / 0.00 | +0.53 / +0.06 / 0.00 | +0.52 / +0.08 / 0.00 |
| Cosine, M | +0.69 / −0.10 / 0.00 | +0.59 / +0.13 / 0.00 | +0.58 / +0.14 / 0.00 |
| Distance of the two ring centres / ring radius, hidden | 0.20 / 0.49 / 0.40 | 0.41 / 2.17 / 0.34 | 0.33 / 1.84 / 0.32 |
| Ring radius, hidden (MemoryPro) | 1.86 / 0.82 / 1.21 | 0.86 / 0.38 / 0.90 | 1.11 / 0.42 / 0.93 |

In the standard network the two tasks hold a stimulus in the same hidden
ring during the Memory period (cosine +0.98) and differ in W⊙M (−0.52); in
these two networks the Memory rings were close to orthogonal (+0.27 and
+0.32) and about two ring radii apart, and W⊙M did not have the opposite
sign (+0.06 and +0.08). The two networks differed by at most 0.08 in these
cosines, which the ten networks trained since do not confirm: their hidden
Memory cosine runs from +0.14 to +0.76
([the cohort](#the-cohort-of-ten-solved-from-settled-states)). The sign of
W⊙M, the distance of the ring centres and the unchanged Response period
hold in all ten.

The spectra of the two networks' fixed points and their same-stimulus
cosines at the held states of all 64 angles were not obtained before the
networks were deleted: the analysis under `--fp-settle-ms` was not run on
them. The cohort has both. Seed 8's saved network was the one of a jump of
its task loss (2.5e-4 to 8.7e-4 at the eleven points before the last,
1.6e-3 at the last).

## Caveats

- One network per leave-one-out cell. The full setting is confirmed on two
  seeds and four networks; "needed" and "helps" rest on one seed each. The
  comparison with and without diagonal initialization in our setting has two
  seeds per cell.
- The paper's network differs from the "paper setting" run here in size (256
  against 200 units), time step and time constant (except in
  `rampdiagdt20`), batch size, cost mask, stimulus directions (any angle
  against 8), fixation target, the draw of the period lengths (per batch
  against per trial), training length (about 5 × 10⁷ against 1.5 × 10⁶
  trials) and, except in `sp01fixlr` and `sp01fixlrdiag`, the constant
  against ramped penalty. Of the paper's trained networks only
  the Fig. 2 network (one network, seed 0) was examined, from its published
  weights; the others of the public deposit were not.
- The comparison with the paper's network uses each network's own test
  trials (the paper's: 80 trials, Memory 1000 ms, Response 500 ms; ours:
  120 trials, Memory 1040 ms, Response 320 ms). Ring sizes are relative to
  the end of the period in that test trial; the times of the held input are
  in ms for both.
- Which training difference gives the paper's Response ring is not known:
  no network was trained to test it.
- The time-step comparison has two networks at 20 ms and one control at
  40 ms, all without noise.
- Validation accuracy of the noisy runs is below 1 because the validation
  trials carry the training noise; the noise-free test trials are all correct.
- The cosine alone can mislead (see [Measures](#measures)).

## Files

The scripts are tracked by git since 2026-12-14, in `two_task_rnn/` (the
networks trained here) and `paper_network/` (the paper's network). They are
the working scripts of the study, copied from the scratch folder they were
written in with only their paths changed. Run them from the repository root.
Networks, pickles, figures and logs are in the gitignored `twotasks_rnn/`
(1.5 GB on 2026-12-17, 1.3 GB of it seed 21's fixed-point files and figures
from before the settled solve, in `dense_unsettled/`), so they stay on this
machine; the logs of the runs made before the move still name the old
locations in the paths they print.

| File in `two_task_rnn/` | Role |
|---|---|
| `rnn_two_task_variant.py` | trainer with the options above; writes `savednet_{name}.pt` and `param_{name}_param.json` into `twotasks_rnn/` |
| `rnn_two_task_feasibility.py` | trainer of the first networks of our setting (`...rnnreg1e3+hidden200` with the scheduler of `two_task.py`, `...+steplr` with the halved learning rate) |
| `rnn_inversion_stage.py` | measures 1 to 4 |
| `rnn_driscoll_view.py` | measure 5, writes `twotasks_rnn/driscoll_view_{name}.png` |
| `rnn_two_task_fixed_points.py` | hidden fixed points (`fixed_points_hidden_{name}_{rule}.pkl` and `.npz`), the two fixed-point figures, and a printout of each probe (candidates meeting the solver's criterion, and candidates within the tolerance q ≤ 1e-6 of the paper's stored fixed points) and of the two tasks' rings at the same stimulus |
| `rnn_two_task_interp_fixed_points.py` | hidden fixed points of the rule-cue sweep between the two tasks (`interp_fixed_points_{name}.pkl`; 8 directions, 11 values of α, same solver and criterion), the two α figures, and a table per period (candidates meeting the criterion and the paper's tolerance, ring radius, cosine to the ring at α = 0, answer read out); needs the fixed points of `rnn_two_task_fixed_points.py` |
| `rnn_response_ring_check.py` | Response input held for 20 s: decay of the ring, against the solved Response fixed points |
| `rnn_held_period_check.py` | Memory and Response input held for 20 s: q of the trial states, the ring left at each tolerance on q, stability of the ring's centre |
| `rnn_response_fixed_point_search.py` | damped Newton search for every fixed point of the Response input from 450 starting states per task (log `rnn_response_fixed_point_search.log`) |
| `rnn_response_gain_check.py` | activity, weight norms and the slope of the activation of every unit on the Memory and Response rings (log `rnn_response_gain_check.log`) |
| `rnn_trials.py` | helper of the analysis scripts: the test trials at the network's time step (`test_trials_for`) and their stimulus and rule labels (`test_trial_labels`) |
| `rnn_variance_partition.py` | share of the variance of the hidden trial states that depends on the stimulus, the rule, time and their interactions, over the whole trial and within each period (`variance_partition_{name}.pkl`; the split of `core/trial_variance_partition.py`, as `two_task_analysis.py` writes it for an MPN); the paper's network by default, read by the paper figures `twotask_variance_partition_settings` and `twotask_variance_partition_periods` ([paper_figures.md](paper_figures.md#variance-of-the-trial-states-by-stimulus-rule-and-time-twotask_variance_partition_settings-twotask_variance_partition_periods)) |
| `run_two_stage.sh` | the two-stage training at one time step followed by every analysis; logs into `twotasks_rnn/logs/` |
| `rnn_pro_anti_coding_check.py`, `rnn_vs_mpn_representation.py` | first cosine check and the comparison with the MPN |
| `mpn_two_task_variant.py` | trainer of the two-task MPN with separate weight and activity coefficients (`--reg`, `--act-reg`), every other setting from `two_task.py`; writes `savednet_{name}.pt`, `stages_{name}.pt` and `param_{name}_param.json` into `twotasks_rnn/`, with the loss and its terms at every monitored point in `training_history_{name}.json`, and prints the accuracy on fresh trials |
| `run_mpn_variant_cohort.py` | trains and analyzes a cohort of that setting one network after the other: per seed `mpn_two_task_variant.py --tag w1e6a01 --reg 1e-6 --act-reg 0.1`, a copy of the run's files into `twotasks/{name}/`, then `two_task_analysis.py --aname {name} --fp-settle-ms 100000`; default seeds those of the ten standard two-task networks, `--seed S ...` runs those given (one driver per GPU analyzed eight networks at the same time); `--skip-analysis` trains only; a rerun continues after the last finished step (logs `mpn_variant_w1e6a01_seed{N}.log`, `two_task_analysis_mpnw1e6a01_seed{N}_settled.log` and the drivers' `mpn_variant_cohort_driver*.log`) |
| `mpn_training_history.py` | the format of `training_history_{name}.json` (total loss of the validation batch, its task, activity and weight terms, total loss of the training batch, every 100 batches) and the conversion of the training log of a run trained before the trainer wrote the file (`python two_task_rnn/mpn_training_history.py LOG DIR [DIR ...]`) |
| `mpn_fixed_point_comparison.py` | prints the fixed points `two_task_analysis.py` saved for MPN runs in `twotasks/`, side by side: the dense solver per probe, the interpolation solver, the two tasks' rings at the same stimulus, the number of distinct points the dense solver's 64 angles end in, the distance of the Context point to the nearest Memory point and the distance between the two solvers' points; after the runs a summary of the cosines between the two tasks' rings, one line per run and the lowest, median and highest of the runs of one setting (default runs: seed 21 of the standard setting and of `mpnw1e6a01`; logs `mpn_fixed_point_comparison.log`, `settled_fixed_point_comparison.log` for the ten standard networks and `settled_fixed_point_comparison_cohorts.log` for the ten networks of each of the two settings; the distance between the solvers is on one input only where their trials share the stimulus modality, which `mpn_settle_check.py` prints) |
| `mpn_settle_check.py` | forward check of the dense solver's starting states: holds each period's input for 100 s from the states saved in `fixed_points_grad_{name}_{rule}.pkl` and prints when they meet the solver's criterion, the ring they end in (radius, distinct states, answer) and their distance to the interpolation pass's points; writes nothing (log `mpn_settle_check.log`). On files solved with `--fp-settle-ms` the saved starting states are already the held ones |
| `mpn_context_hold.py` | holds the Context input for 100 s from the exemplar trial's state at the end of the Context period (read from `fixed_points_grad_{name}_{rule}.pkl`) and prints, over time, the solver's step and the state's distance from the centre of the Memory fixed points, within their plane and from the Context fixed point, with the synthesized-seed candidate on the ring's axis; writes nothing (log `mpn_context_hold.log`) |
| `mpn_plateau_replay.py` | replays the solver's plateau rule on the Adam loss histories saved in the dense files of two-task runs and prints where it would have stopped each probe, the share of steps kept and the loss at the stop against the final one; reads files solved with every Adam step, solves and writes nothing, needs no GPU (log `mpn_plateau_replay.log`) |
| `mpn_plateau_stop_check.py` | solves the synthesized-seed probes of a saved dense file again with Adam stopped on a loss plateau (the solver itself, on the saved template, seeds and settle time, into `twotasks_rnn/plateau_check/`) and prints each probe against the saved one: Adam steps, last loss, strict candidates, distance of every candidate from its saved end state (logs `mpn_plateau_stop_check_seed<N>_<rule>.log`) |
| `d_combine_seeds.py` | the `d_combine` matrices of every saved MPN two-task run (the saved `d_combine_seeds.pkl` holds the six runs that existed before 2026-12-13); the other scripts import its helpers (`normal_trials_of`, `d_combine_of`) |
| `d_combine_cross.py`, `d_combine_ten.py` | the other matrices `rnn_vs_mpn_representation.py` reads: one MPN network on the test trials of another run (`d_combine_net21_trials593.pkl`), and the four runs of 2026-12-13 on their own and on the shared trials (`d_combine_new_{seed}.pkl`) |

| File in `paper_network/` | Role |
|---|---|
| `paper_network.py` | NumPy copy of the paper's network (update, Jacobian, read-out), its test trials and its performance measure; no TensorFlow, nothing of the paper's code is imported |
| `held_input_check.py` | the check of [The paper's own network](#the-papers-own-network): the copy against the published performance and stored fixed points, the same-stimulus cosine, the Memory and Response input held up to 1000 s, the Newton search for the Response fixed points, and the fixed points stored with the paper |
| `held_input_figure.py` | the figure `held_response_input.png` |
| `convert_to_project_rnn.py` | writes the published weights as a `VanillaRNN` of this project (`savednet_` and `param_` files of `delaygofamily_seed0_rnndriscoll+hidden256` in `twotasks_rnn/`) after checking the converted network against the NumPy copy on the paper's test trials |
| `README.md` | download and run commands |

| Path in `twotasks_rnn/` (gitignored) | Contents |
|---|---|
| `savednet_{name}.pt`, `param_{name}_param.json` | the 34 trained RNNs and their settings (one more settings file belongs to a run stopped early, `...rnnreg1e3+hidden200+n12000`), and the paper's network converted by `convert_to_project_rnn.py` (`delaygofamily_seed0_rnndriscoll+hidden256`, not trained here) |
| `savednet_{name}@d{batch}.pt` | 23 snapshots during the training of six runs |
| `savednet_{name}.pt`, `stages_{name}.pt`, `param_{name}_param.json` with `mpn` in the name | the MPN networks of `mpn_two_task_variant.py` (`delaygofamily_seed{N}_mpnw1e6a01+hidden200`), their five stage snapshots and settings, and `training_history_{name}.json`; logs `logs/mpn_variant_w1e6a01_seed{N}.log`. The runs are copied in `twotasks/`, where `two_task_analysis.py` writes their analysis (logs `logs/two_task_analysis_mpnw1e6a01_seed{N}_settled.log`). Seeds 7 and 8 (2026-12-14) were deleted on 2026-12-19; of them only the logs remain (`logs/two_task_analysis_mpnw1e6a01_seed{7,8}_fp500k.log`) |
| `fixed_points_hidden_{name}_{rule}.pkl`, `.npz` | solved hidden fixed points |
| `interp_fixed_points_{name}.pkl` | hidden fixed points of the rule-cue sweep (the paper's network only) |
| `variance_partition_{name}.pkl` | variance partition of the hidden trial states (the paper's network and the four RNNs named in [paper_figures.md](paper_figures.md#variance-of-the-trial-states-by-stimulus-rule-and-time-twotask_variance_partition_settings-twotask_variance_partition_periods)) |
| `driscoll_view_{name}.png`, `twotask_rnn_fixed_points_*.png`, `twotask_rnn_interp_alpha_fixed_points_*.png` | figures (table below) |
| `d_combine_*.pkl` | the MPN matrices of the `d_combine` scripts |
| `logs/rnn_variant_{tag}_seed{N}.log`, `..._analysis.log` | training and analysis logs of each run |
| `logs/two_stage_dt{20,40}_seed{N}.log`, `logs/rnn_held_period_check_{tag}_seed{N}.log`, `logs/rnn_response_ring_check_{tag}_seed{N}.log` | exit codes of each step and the held-input logs of the two-stage runs |
| `logs/` (the other files) | logs of the remaining scripts, named after the script |
| `paper_network/` | `held_input_check.log`, `held_input_figure.log`, `held_response_input.png`, `convert_to_project_rnn.log` |

The paper's code is cloned into `flexible_multitask/` in the repository root
(`github.com/lauradriscoll/flexible_multitask`, commit `2482af0`; 1.3 GB
with the downloads). The clone is not tracked: `/flexible_multitask/` is
listed in `.git/info/exclude` of this repository, a local setting that is
not pushed. Nothing of the paper's code was changed, and no script of this
study imports it; the clone holds the network the check reads, in
`flexible_multitask/data/fig2/LeakyRNN_softplus_diag_2_tasks_256_n_rnn_lr7.0l2_w6.0_h6.0_delaygo_delayanti_0/`
(882 MB, downloaded from the public bucket `aind-trained-networks`):
`hp.json`, `log.json`, `model_params.npz`, the TensorFlow checkpoint, and
four fixed-point files of
`interp_tasks_small_init_mov/delayanti_delaygo/tol_q_e_6.0/` (Memory and
Response, interpolation steps 0 and 19).

The copies of the figures once kept in the gitignored `paper_plot_preview/`
were deleted on 2026-12-14.

Run names are `delaygofamily_seed{seed}_rnn{tag}+hidden200`. The seven
networks that never learned at a constant penalty from scratch (`ld2`,
`ld2tanh`, `ld2nonoise`, `sp01const` of seeds 7 and 8, and
`sp01fixlrdiagdt20` of seeds 7 and 8) are kept only as the record of the
failure to learn. `s1dt20` (seeds 7 and 8) and `s1dt40` (seed 7) are the
first-stage networks of the two-stage runs.

| Figure in `twotasks_rnn/` | Network |
|---|---|
| `driscoll_view_{run name}.png` | the paper's view of each network analysed with `rnn_driscoll_view.py` |
| `twotask_rnn_fixed_points_3d_seed7_stimpc_hidden_n.png`, `twotask_rnn_fixed_points_seed7_stimpc_hidden_n.png` | our setting, seed 7 |
| `twotask_rnn_fixed_points_3d_paper_setting_seed7_stimpc_hidden_n.png`, `twotask_rnn_fixed_points_paper_setting_seed7_stimpc_hidden_n.png` | `ld3cold`, seed 7 |
| `twotask_rnn_fixed_points_3d_driscoll_seed0_stimpc_hidden_n.png`, `twotask_rnn_fixed_points_driscoll_seed0_stimpc_hidden_n.png` | the paper's network (`rnndriscoll`, 256 units) |
| `twotask_rnn_interp_alpha_fixed_points_2d_driscoll_seed0_hidden_n.png`, `twotask_rnn_interp_alpha_fixed_points_3d_driscoll_seed0_hidden_n.png` | the paper's network, rule-cue sweep |
| `twotask_rnn_fixed_points_3d_{tag}_seed{N}_stimpc_hidden_n.png`, `twotask_rnn_fixed_points_{tag}_seed{N}_stimpc_hidden_n.png` | `sp01const`, `sp01fixlr`, `sp01fixlrdiag` and `rampdiagdt20` (seeds 7 and 8), `rampdiagdt40` (seed 7), and the two `sp01fixlrdiagdt20` networks that did not learn |
