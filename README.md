# Optimizing Goalkeeper Movement During Defensive Transitions

SkillCorner × PySport Analytics Cup 2.0 · Football · [Open the notebook](submission.ipynb)

## Abstract

We simulate how a goalkeeper adjusts position during a counterattack by combining defensive cover, arrival times and movement constraints. Across four matches, the simulated keeper followed the recorded path more closely than a stationary baseline in **19 of 22** transitions. Mean position error fell from **3.349 m to 1.297 m**.

## 1. Introduction

After a turnover, should the keeper leave the line or trust a recovering defender? Even a few steps can change how much of the goal the attacker sees.

Our replay helps coaches assess when the keeper can challenge for the ball and where to move while waiting.

The attack follows the recording. Every 0.1 seconds, the simulated keeper checks defensive cover and plans the next movement. In [one training example](figures/goalkeeper_simulation.png), the keeper retreats as cover weakens because one ball path remains out of reach.

## 2. Methods

### Data selection

We combined SkillCorner’s 10 Hz tracking, phases of play and dynamic events from 20 Australian A-League matches (2024/25). We [split the matches](models/parameters.json) into 12 for training, four for validation and four for evaluation. The fixed movement policy and a separate expected-goals benchmark share the four evaluation matches. Expected goals serve only as a diagnostic.

We [selected transitions and quick breaks](src/data.py) in the defending half. Initialization requires five consecutive direct observations of the ball and keeper, with the keeper in view. We split clips at tracking gaps and stop before a shot or at phase end.

Of 80 candidate possessions, 22 had at least two seconds of continuous tracking up to a shot or phase end.

### Model architecture

Every 0.1 seconds, the [two-stage rush-out decision model (RDM)](src/decision.py) assesses the scene and selects an action.

[View the model diagram for a single frame](figures/goalkeeper_model.svg)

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

We average position errors within each possession, then across possessions. The stationary baseline stays at the starting point.

## 3. Results

Across 22 transitions, the simulated keeper travelled **12.3% less** and attempted no interceptions. Two plays with position errors above five metres accounted for most of the distance difference. Across 11 shots, the median position error 0.1 seconds before the shot was **0.90 m**.

For seven shots, we could estimate xG 0.2 seconds before contact by changing only the keeper’s position. The simulated position lowered xG in four cases. One play drove the overall decrease.

| Metric | Recorded GK | Simulated GK |
|:---|---:|---:|
| Total distance | 135.44 m | 118.75 m |
| Mean distance per transition | 6.16 m | 5.40 m |
| Median pre-shot position error | Reference | 0.90 m |
| Pre-shot positions within 2 m | Reference | 9/11 |
| Mean pre-shot xG | 10.51% | 9.89% |

![Full-pitch replay of Phase 420 at half speed. At the right goal, the solid blue line tracks the recorded keeper and the dashed purple line tracks the simulated keeper.](figures/phase_420.gif)

**Phase 420** · The simulated keeper travelled 9.11 m versus 10.78 m and finished 0.17 m from the recorded position. Neither keeper has a pre-shot xG score for this play.

## 4. Conclusion

Coaches can use the replay to identify when a retreat begins. In the notebook’s second training example, the simulated keeper brakes for 1.3 seconds while the recorded keeper retreats. Pausing where the paths diverge lets coaches examine the keeper’s momentum, the ball’s direction and the nearest defender’s cover.

## 5. Open-source potential

Analysts can reuse [clip selection](src/data.py), [simulation](src/simulation.py) and [evaluation](src/evaluation.py) to compare learned and fixed depth while keeping the same plays and shooting-angle rule.

## 6. Reproducibility

Use Python 3.13.5 and an internet connection. On macOS or Linux, run

```bash
git clone https://github.com/Terreturn/SkillCorner-competition-Optimizing-Goalkeeper-Movement-During-Defensive-Transitions.git
cd SkillCorner-competition-Optimizing-Goalkeeper-Movement-During-Defensive-Transitions
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab submission.ipynb
```

Set the switches in the first code cell, restart the kernel and run all cells in order.

- **Demo.** Leave both switches at `False` for two training examples and the saved results table.
- **Reproduce the table.** Set `RUN_FULL_EVALUATION = True` to replay four matches and verify [all five rows](src/evaluation.py) against saved results.
- **Rebuild the GIF.** Run `python -m src.phase_420` from the repository root. The [renderer](src/phase_420.py) writes `outputs/phase_420.gif`.
- **Optional training.** Set `TRAIN_MODELS = True` to [fit the components](src/training.py) on 16 development matches. Training writes to `outputs/`. Evaluation uses the [included models](models/).

## Data and license

The notebook downloads, verifies and caches [SkillCorner Open Data](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656) locally in `data/`. SkillCorner retains rights to the match files. The [MIT-licensed code](LICENSE.md) uses NumPy, SciPy, scikit-learn, Matplotlib and Jupyter. See [requirements.txt](requirements.txt) for the full dependency list.
