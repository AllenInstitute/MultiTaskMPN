# Two-task RNN: which training setting gives which solution

A record of the study of 2026-12-13 and 2026-12-14 that trained vanilla RNNs
on the two-task set of `two_task/` (MemoryPro `delaygo` and MemoryAnti
`delayanti`) and compared them with Fig. 2 of Driscoll, Shenoy and Sussillo,
"Flexible multitask computation in recurrent networks utilizes shared
dynamical motifs", Nature Neuroscience 2024
(doi 10.1038/s41593-024-01668-6), called "the paper" below.

**Status.** Everything here was run with scratch scripts and saved outside the
repository (see [Files](#files)). The repository has no two-task RNN script
yet; `one_task/one_task_rnn.py` trains the single-task RNN only. The numbers
below were read back from the run logs on 2026-12-14.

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
| diagonal initialization (random instead) | −0.74 | helps, not essential |
| input and private noise | −0.94 | not needed |

Relative to our setting, three changes are therefore required: softplus, an
activity penalty of 0.1 or more (in our units, see
[below](#the-activity-penalty-is-not-the-same-number-in-the-two-codes)) and a
weight L2 of 1e-6. Diagonal initialization is recommended. The activity
penalty has to be raised gradually (see [Training recipe](#training-recipe)).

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

with Δt = 40 ms, so the hidden time constant is 200 ms.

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
| Optimizer, learning rate | Adam, 1e-3 | Adam, 1e-3 | Adam, 1e-3 |
| Learning-rate schedule | halved every 1000 batches | constant | halved every 3000 batches |
| Training length | 6000 batches (7.7 × 10⁵ trials) | until the loss stops falling, about 5 × 10⁷ trials | 12000 batches (1.5 × 10⁶ trials) |
| Weight on the squared response error | 5 (fixation output × 0.5) | 25 (fixation output × 4) | 5 (fixation output × 0.5) |

Notes on the table:

- The period lengths of MemoryPro and MemoryAnti are the same in milliseconds
  in both codes (Context 300 to 700, Stimulus 200 to 1600, Memory 200 to 1600,
  Response 300 to 700). Because the paper's time constant is half of ours, its
  periods are twice as long in units of the time constant.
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
  `max_steps = 1e8` in the script).
- The default learning-rate scheduler of `two_task.py` (`ReduceLROnPlateau`)
  practically never fires in these runs, so every RNN run here uses `StepLR`
  instead, stepped every 50 batches by `net.fit`. The MPN two-task runs keep
  the default.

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
with the rule cue overwritten as each test requires.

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

Unless the row says otherwise, the runs with the strong activity penalty use
the ramp of the [training recipe](#training-recipe) over 12000 batches, and
the first four rows use 6000 batches with the learning rate halved every 1000.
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

Seed 8 (`base`) and the weaker L2 of `reg1e6` give the same kind of solution
with lower cosines (+0.72 and +0.81 at the end of Memory). The strength of the
L2 penalty alone, within the tanh setting, does not change the solution.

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
stimulus subspaces (the paper's Fig. 2a), and the response fixed points
spread along the output axis.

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
  disagreeing Stimulus and Memory cues give mixed responses.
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

Suggested reading, not tested separately: the activity penalty removes the
stimulus-coded activity that the readout does not need (mean(h²) falls from
about 6 to about 0.04), which leaves the response-coded ring. A softplus unit
can be silent at no cost, so the rule cue can switch groups of units cheaply,
whereas a tanh unit has to be driven to a saturated or balanced state. The
paper makes a related remark: with an activity penalty and positive-only
units, separate computations align to unit axes.

## Training recipe

The scratch trainer `rnn_two_task_variant.py` reuses the task and training
settings of `two_task/two_task.py` and changes only what its options name.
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

**The penalty has to be ramped.** Three networks trained from scratch at the
full coefficient 1.0 for 10000 batches (`ld2`, `ld2tanh`, `ld2nonoise`) never
learned the task: validation accuracy 0.10 to 0.14, a loss at the level of a
silent network, activity close to zero, and in the tanh run stimulus input
weights of norm 0.03. The paper notes a related "quenching" of activity in
tanh networks. The runs above hold the coefficient at 1e-3 for 2000 batches,
raise it geometrically to its target between batches 2000 and 8000, and hold
it until batch 12000, with the learning rate halved every 3000 batches. The
objective at the end is the paper's; the path to it is not (the paper trains
at a constant coefficient for about 5 × 10⁷ trials).

Commands, from the repository root on a GPU node (35 to 55 minutes per run on
an A100):

```bash
PAPER="--activation softplus --rec-init diag --diag-scale 0.8 --input-noise 0.316 --rec-noise 0.158 --reg 1e-6"
RAMP="--act-reg 1.0 --act-reg-start 1e-3 --ramp 2000 8000 --n-datasets 12000 --lr-step 3000"

# full paper setting
python -u ~/claude_preview/rnn_two_task_variant.py --seed 7 --tag ld3cold $PAPER $RAMP
# smallest change from our setting that gives the paper's solution (no noise)
python -u ~/claude_preview/rnn_two_task_variant.py --seed 7 --tag loonoise \
    --activation softplus --rec-init diag --diag-scale 0.8 --reg 1e-6 $RAMP

# causal tests, the paper's view and the fixed points of one network
NAME='delaygofamily_seed7_rnnld3cold+hidden200'
python -u ~/claude_preview/rnn_inversion_stage.py "$NAME"
python -u ~/claude_preview/rnn_driscoll_view.py "$NAME" 'paper setting'
python -u ~/claude_preview/rnn_two_task_fixed_points.py "$NAME" 1 _paper_setting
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

## Caveats

- One network per leave-one-out cell. The full setting is confirmed on two
  seeds and four networks; "needed" and "helps" rest on one seed each.
- The paper's network differs from the "paper setting" run here in size (256
  against 200 units), time step and time constant, batch size, cost mask,
  training length (about 5 × 10⁷ against 1.5 × 10⁶ trials) and the constant
  against ramped penalty. The paper's trained networks are deposited on the
  Allen Institute Code Ocean and were not examined.
- Validation accuracy of the noisy runs is below 1 because the validation
  trials carry the training noise; the noise-free test trials are all correct.
- The cosine alone can mislead (see [Measures](#measures)).

## Files

Nothing of this study is tracked by git. Scripts, logs and networks are in
`~/claude_preview/` (a home directory, not backed up with the repository);
copies of the figures are in the gitignored `paper_plot_preview/`.

| File in `~/claude_preview/` | Role |
|---|---|
| `rnn_two_task_variant.py` | trainer with the options above; writes `savednet_{name}.pt` and `param_{name}_param.json` into `rnn_two_task/` |
| `rnn_two_task_feasibility.py` | trainer of the first network of our setting (`...rnnreg1e3+hidden200+steplr`) |
| `rnn_inversion_stage.py` | measures 1 to 4 |
| `rnn_driscoll_view.py` | measure 5, writes `rnn_two_task/driscoll_view_{name}.png` |
| `rnn_two_task_fixed_points.py` | hidden fixed points and the two fixed-point figures |
| `rnn_pro_anti_coding_check.py`, `rnn_vs_mpn_representation.py` | first cosine check and the comparison with the MPN |
| `d_combine_seeds.py` | helper the analysis scripts import (`normal_trials_of`) |
| `rnn_variant_{tag}_seed{N}.log`, `..._analysis.log` | training and analysis logs of each run |
| `rnn_two_task/` | networks, fixed-point pickles and figures |

Run names are `delaygofamily_seed{seed}_rnn{tag}+hidden200`. The three
networks trained at the full penalty from scratch (`ld2`, `ld2tanh`,
`ld2nonoise`) are kept only as the record of the collapse.

| Figure in `paper_plot_preview/` | Network |
|---|---|
| `rnn_driscoll_view_seed7_our_setting.png` | our setting, seed 7 |
| `rnn_driscoll_view_seed7_paper_setting.png` | `ld3cold`, seed 7 |
| `rnn_driscoll_view_seed7_paper_setting_no_noise.png` | `loonoise` |
| `rnn_driscoll_view_seed7_paper_setting_weak_activity_penalty.png` | `ld` |
| `rnn_driscoll_view_seed7_tanh_noise_activity_penalty.png` | `tanh3noise` |
| `twotask_rnn_fixed_points_3d_seed7_stimpc_hidden_n.png`, `twotask_rnn_fixed_points_seed7_stimpc_hidden_n.png` | our setting, seed 7 |
| `twotask_rnn_fixed_points_3d_paper_setting_seed7_stimpc_hidden_n.png`, `twotask_rnn_fixed_points_paper_setting_seed7_stimpc_hidden_n.png` | `ld3cold`, seed 7 |
