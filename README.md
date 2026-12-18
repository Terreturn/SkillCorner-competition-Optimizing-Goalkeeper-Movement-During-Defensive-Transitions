# Optimizing Goalkeeper Movement During Defensive Transitions

SkillCorner × PySport Analytics Cup 2.0 · Football · [Open the notebook](submission.ipynb)

## Abstract

We simulate how a goalkeeper adjusts position during a counterattack by combining defensive cover, arrival times and movement constraints. Across four matches, the simulated keeper followed the recorded path more closely than a stationary baseline in **19 of 22** primary possessions. Mean position error fell from **3.349 m to 1.297 m**.

## 1. Introduction

After a turnover, should the keeper leave the line or trust a recovering defender? Even a few steps can change how much of the goal the attacker sees.

Our replay helps coaches assess when the keeper can challenge for the ball and where to move while waiting.

The attack follows the recording. Every 0.1 seconds, the simulated keeper checks defensive cover and plans the next movement. In [one training example](figures/goalkeeper_simulation.png), the keeper retreats as cover weakens because one ball path remains out of reach.

## 2. Methods

### Data selection

We combined SkillCorner’s 10 Hz tracking, phases of play and dynamic events from 20 Australian A-League matches (2024/25). We [split the matches](models/parameters.json) into 12 for training, four for validation and four for evaluation. The fixed movement policy and a separate expected-goals benchmark share the four evaluation matches. Expected goals serve only as a diagnostic.

We [selected transitions and quick breaks](src/data.py) in the defending half. Initialization requires five consecutive direct observations of the ball and keeper, with the keeper in view. We split clips at tracking gaps and stop before a shot or at phase end.

Of 80 candidate possessions, 42 offered at least one continuous second of tracking. This extended sample includes 22 primary possessions with at least two continuous seconds through the pre-shot or phase cutoff.

### Model architecture

Every 0.1 seconds, the [two-stage rush-out decision model (RDM)](src/decision.py) assesses the scene and selects an action.

![One frame from tracking inputs to keeper movement.](figures/goalkeeper_model.svg)

**1. Input**

Inputs include tracking, events and the simulated keeper’s position, velocity, acceleration and prior intent.

**2. Scene assessment**

A rule-based classifier identifies ball control. For a loose ball, the M0 constant-velocity model varies speed and direction to project five paths over 1.5 seconds.

**3. Intervention decision**

TTA-Quantile uses gradient-boosted quantile regression to estimate the first percentile of outfield players’ arrival times. We test three motion scenarios per path. Safe defensive cover in all 15 scenarios leads to Wait. Otherwise, model predictive control (MPC) checks whether the keeper can beat the attacker safely on every path.

**4. Movement optimization**

- **Go.** MPC minimizes the sum of squared accelerations for the earliest feasible interception. The keeper executes the first planned action.
- **Wait.** Linear quantile regression estimates median depth. The [controller](src/movement.py) tracks that depth and its rate of change. Swing adjusts lateral position using the shooting-angle bisector.
- **Brake.** If the decision remains unresolved, the keeper retains a valid Wait intent or brakes within physical limits.

**5. Output**

The [simulator](src/simulation.py) integrates acceleration to update position and velocity. Under attacker control, logistic regression estimates expected goals (xG) after action selection.

Average displacement error (ADE) measures mean distance from the recorded keeper. The baseline stays at the starting point. We weight possessions equally, averaging clip ADE within each primary possession and pooling steps within each extended possession. Error reduction equals `1 − (simulated ADE / stationary ADE)` before rounding.

## 3. Results

| Sample | Possessions | Stationary ADE (m) | Simulated ADE (m) | Error reduction |
| --- | ---: | ---: | ---: | ---: |
| Primary | 22 | 3.349 | 1.297 | 61.3% |
| Extended | 42 | 2.508 | 0.986 | 60.7% |

The simulation outperformed the stationary baseline on primary ADE in all four matches. Two possessions accounted for all 46 primary steps with errors above five metres. Shorter clips in the extended sample leave less time for errors to accumulate.

Across all four matches, the keeper repositioned or braked on every step, with **zero interception attempts**.

## 4. Conclusion

Coaches can use the replay to identify when a retreat begins. In the notebook’s second training example, the simulated keeper brakes for 1.3 seconds while the recorded keeper retreats. Pausing where the paths diverge lets coaches examine the keeper’s momentum, the ball’s direction and the nearest defender’s cover.

## 5. Open-source potential

Analysts can reuse [clip selection](src/data.py), [simulation](src/simulation.py) and [evaluation](src/evaluation.py) to compare learned and fixed depth while keeping the same plays and shooting-angle rule.

## 6. Reproducibility

Use Python 3.13.5 and an internet connection. On macOS or Linux, run

```bash
git clone https://github.com/Terreturn/SkillCorner-competition.git
cd SkillCorner-competition
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab submission.ipynb
```

Set the switches in the first code cell, restart the kernel and run all cells in order.

- **Demo.** Both switches default to `False`. Replay two training examples and view saved evaluation results.
- **Reproduce the table.** Set `RUN_FULL_EVALUATION = True`. The notebook rebuilds both samples from four matches and checks counts exactly and distances within 0.000001 m.
- **Optional training.** Set `TRAIN_MODELS = True` to [fit the components](src/training.py) on 16 development matches. Training writes to `outputs/`. Evaluation uses the [included models](models/).

## Data and license

The notebook downloads, verifies and caches [SkillCorner Open Data](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656) locally in `data/`. SkillCorner retains rights to the match files. The [MIT-licensed code](LICENSE.md) uses NumPy, SciPy, scikit-learn, Matplotlib and Jupyter. See [requirements.txt](requirements.txt) for the full dependency list.
