# How should a goalkeeper move during a counterattack?

SkillCorner × PySport Analytics Cup 2.0 · Football

When a through ball beats the defensive line, should the goalkeeper come out or adjust their position in front of goal? [Open the notebook](submission.ipynb) to follow two attacks frame by frame, including a rapid retreat that the simulation gets wrong.

## What the simulation does

Every 0.1 seconds, the keeper checks whether a defender can clear the ball and whether the keeper can beat the attacker to it. The simulation considers five possible ground-ball paths under three motion assumptions. If the keeper cannot reliably win the race, they can still move to cover the shooting angle at a depth learned from recorded play.

The attack follows the original recording. Only the simulated keeper changes position. We measure average displacement error (ADE), the mean distance between the simulated and recorded keeper positions. The baseline stays at the starting point.

## Results and limits

Across four evaluation matches, 22 possessions had at least two seconds of continuous coverage through the shot or phase cutoff. With each possession weighted equally, mean ADE was **1.297 m** for the simulation and **3.349 m** for the stationary baseline. The simulation was closer in **19 of 22** possessions.

Missing keeper observations limit which attacks we can evaluate. The keeper never chose to intercept in these four matches. The results show how closely the model follows observed movement. They cannot establish whether coming out would prevent goals.

## Run the notebook

Use Python 3.13.5. From a terminal on macOS or Linux, run

```bash
git clone https://github.com/Terreturn/SkillCorner-competition.git
cd SkillCorner-competition
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab submission.ipynb
```

Choose the switches in the first code cell, restart the kernel and run all cells in order.

- **Explore two plays.** Leave both switches off. The notebook loads one training match and displays the saved evaluation summary.
- **Reproduce the results.** Set `RUN_FULL_EVALUATION = True`. The notebook rebuilds both evaluation samples from the four matches and checks the counts and distances against the published results.
- **Refit the components.** Set `TRAIN_MODELS = True` to refit arrival time, positioning depth and diagnostic expected goals on the development data. The new bundle goes in `outputs/`. Evaluation always uses the checksum-verified V1.0 files in [models/](models/).

## Data and license

The notebook downloads the required matches from [SkillCorner Open Data](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656) and verifies the files cached in `data/`. The [match split](models/parameters.json) covers 20 Australian A-League matches from 2024/25, with 12 for training, four for validation and four for evaluation. A separate expected-goals benchmark previously used the evaluation matches. Its scores do not guide keeper movement.

The code is available under the [MIT license](LICENSE.md). Match data remain subject to SkillCorner's terms and are excluded from this repository.
