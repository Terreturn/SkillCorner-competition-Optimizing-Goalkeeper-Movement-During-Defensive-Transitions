# How Should a Goalkeeper Move During a Counterattack?

SkillCorner × PySport Analytics Cup 2.0 · Football · [Open the notebook](submission.ipynb)

## Abstract

A through ball splits the defence. Should the goalkeeper come out, or leave the clearance to a defender and adjust their position? We simulate that choice every 0.1 seconds. Across four evaluation matches, the simulated keeper followed the recorded trajectory more closely than a stationary keeper in **19 of 22** primary possessions. Mean position error fell from **3.349 m to 1.297 m**. The simulated keeper never committed to an interception, so these results describe positioning while waiting.

## 1. Introduction

Two keepers can stay back yet leave different shooting angles open. When did the covering defender lose their advantage? Did the keeper retreat early enough?

Our replay lets a coach pause at the moment defensive cover changes and see why the keeper continues to wait.

## 2. Methods

### Data and sample selection

We used 10 Hz tracking, phases of play and dynamic events from 20 Australian A-League matches in 2024/25. The [split](models/parameters.json) assigns 12 matches to training, four to validation and four to evaluation. We froze the policy before evaluation. An earlier expected-goals benchmark used those four matches, but its scores never guide movement.

We selected transitions and quick breaks in the defending half. Initialization requires five consecutive direct observations of the ball and keeper, with the keeper in view. Tracking gaps split the replay into separate clips.

### Interception decision

For a loose ball, the [decision model](src/decision.py) considers five ground-ball paths under three motion assumptions each. If a defender can clear in all 15 scenarios, the keeper waits. To come out, the keeper must reach every path with a lead over the attacker exceeding 0.3 seconds, rising to 0.4 seconds when the goal is exposed. Partial cover also requires a lead over defenders and confirmation on the next frame.

### Goalkeeper positioning and movement

**Waiting still involves movement.** The keeper moves toward a typical depth for the situation, estimated by median regression on training clips. Sideways movement follows the changing shooting angle. The [controller](src/movement.py) limits acceleration and speed and checks that the keeper can stop safely.

The attack follows the recording. Each decision uses past and current observations and the simulated keeper’s own position. Subsequent recorded keeper positions serve only for scoring.

![The ball runs wide. Both keepers retreat toward the near post, but the simulated keeper finishes closer to the goal line.](figures/goalkeeper_simulation.png)

*Training match 1874553, phase 406. From 0.1 to 0.2 seconds, defensive cover drops from 15 scenarios to 12. The keeper waits because one path is out of reach. The cross marks the stationary baseline.*

### Evaluation

Average displacement error (ADE) measures the mean distance to the recorded keeper at matching times. The stationary baseline stays at the shared starting point. We weight possessions equally.

Of 80 candidates, 42 possessions had at least one continuous second of usable tracking. These include 22 primary possessions with at least two seconds of coverage up to the shot or phase cutoff. Within each possession we average clip ADE for the primary sample and pool steps for the extended sample. We calculate error reduction as `1 − (simulated ADE / stationary ADE)` before rounding.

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
