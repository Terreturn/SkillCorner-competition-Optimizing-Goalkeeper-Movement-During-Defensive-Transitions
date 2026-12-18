# Optimizing Goalkeeper Movement During Defensive Transitions

SkillCorner × PySport Analytics Cup 2.0 · Football · [Open the notebook](submission.ipynb)

## Abstract

Across four matches, our simulated goalkeeper followed the recorded path more closely than a stationary baseline in **19 of 22** primary possessions. Mean position error fell from **3.349 m to 1.297 m**. No simulated interceptions occurred.

## 1. Introduction

After a turnover, a through ball can force a goalkeeper to choose between leaving the line and trusting a recovering defender. Even if the keeper stays back, a few steps can change how much of the goal the attacker sees.

Our aim is to help coaches assess when a keeper can challenge for the ball and where to move while waiting. We optimize each movement under physical constraints and test how closely the resulting path matches recorded play.

We replay the recorded attack and simulate only the keeper. Every 0.1 seconds, the model checks defensive cover and plans the next movement. In [one training example](figures/goalkeeper_simulation.png), cover weakens but the keeper retreats because one possible ball path remains out of reach.

## 2. Methods

### Data selection

We combined SkillCorner’s 10 Hz tracking, phases of play and dynamic events from 20 Australian A-League matches (2024/25). The [split](models/parameters.json) assigns 12 matches to training, four to validation and four to evaluation. We froze the policy before evaluation. An earlier expected-goals benchmark used the evaluation matches, but its scores never guide movement.

We [selected transitions and quick breaks](src/data.py) in the defending half. Initialization requires five consecutive direct observations of the ball and keeper, with the keeper in view. We split clips at tracking gaps and stop before a shot or at phase end.

Of 80 candidate possessions, 42 offered at least one continuous second of tracking. This extended sample includes 22 primary possessions with at least two continuous seconds through the pre-shot or phase cutoff.

### Model architecture

![Goalkeeper decision loop with Go, Wait and Brake actions and simulated state feedback.](figures/goalkeeper_model.svg)

1. **Observe the play.** After initialization, decisions use current and past tracking plus the simulated keeper’s own motion. Later recorded keeper positions serve only for evaluation.
2. **Assess the race.** For a loose ball, we vary speed and direction to project five paths. A gradient-boosted model estimates arrival times under three player motion assumptions per path. We check whether a defender has time and space to clear in each scenario.
3. **Choose an action.** If defenders can clear in all 15 scenarios, the keeper waits. [Go](src/decision.py) requires a feasible interception on every path and a lead over the attacker exceeding 0.3 seconds, rising to 0.4 seconds with the goal exposed. Partial cover also requires beating the defender and confirmation on the next frame. With incomplete evidence, the keeper can continue waiting or brake.
4. **Move and repeat.** For **Go**, the keeper takes the first planned interception step. For **Wait**, the [controller](src/movement.py) adjusts depth toward a learned median and tracks the shooting angle laterally. It minimizes deviation from the requested acceleration subject to movement and stopping limits. The updated position and velocity inform the next decision.

Average displacement error (ADE) measures mean distance from the recorded keeper. The baseline stays at the starting point. We weight possessions equally, averaging clip ADE within each primary possession and pooling steps within each extended possession. Error reduction equals `1 − (simulated ADE / stationary ADE)` before rounding.

## 3. Results

| Sample | Possessions | Stationary ADE (m) | Simulated ADE (m) | Error reduction |
| --- | ---: | ---: | ---: | ---: |
| Primary | 22 | 3.349 | 1.297 | 61.3% |
| Extended | 42 | 2.508 | 0.986 | 60.7% |

Simulated ADE was lower than stationary ADE in all four matches on the primary sample. Two possessions accounted for all 46 primary steps with errors above five metres. Shorter clips in the extended sample leave less time for errors to accumulate.

## 4. Conclusion and limitations

The replay helps coaches spot timing differences. In the second training example, the simulated keeper spends 1.3 seconds braking while the recorded keeper is already retreating.

Missing observations restrict coverage, and standing still is a weak baseline. Agreement with observed movement cannot establish optimal positioning. With no simulated interceptions, we cannot judge whether rushing out would prevent goals.

## 5. Open-source potential

Analysts can reuse [clip selection](src/data.py), [simulation](src/simulation.py) and [evaluation](src/evaluation.py) to compare alternative movement rules on identical plays. A fixed-depth keeper tracking the shooting angle would help isolate the value of learning depth.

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
- **Optional training.** Set `TRAIN_MODELS = True` to [refit the components](src/training.py) on the 16 development matches. The new bundle goes in `outputs/`. Evaluation always uses the verified [V1.0 models](models/).

## Data and license

The notebook downloads, verifies and caches files from [SkillCorner Open Data](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656) in `data/`. SkillCorner retains rights to the match files, which are excluded from this repository. The [MIT-licensed code](LICENSE.md) uses NumPy, SciPy, scikit-learn, Matplotlib and Jupyter. See [dependencies](requirements.txt) for versions.
