# Optimizing Goalkeeper Movement During Defensive Transitions

SkillCorner × PySport Analytics Cup 2.0 · Football · [Open the notebook](submission.ipynb)

## Abstract

#### Introduction

We built a model to simulate how a goalkeeper moves during defensive transitions. Using SkillCorner tracking and event data, we replayed each attack with the ball and outfield players following their recorded paths. Every 0.1 seconds, the model assessed defensive cover and, when the ball was loose, estimated who could reach it first. It then chose whether to rush out, adjust position or brake, accounting for the keeper’s speed and direction. We evaluated the model across 22 transitions from four matches.

The model recommends a physically feasible path for the goalkeeper to follow during a counterattack. When reviewing a single match, coaches can use the suggested path to show the keeper when and where to move in a specific situation. By comparing the keeper’s actual and recommended paths across many matches, coaches can identify recurring issues with positioning or timing and design training drills to address them.

#### Methods

**Data selection**

We used SkillCorner’s 10 Hz tracking data, phases of play and dynamic events from 20 Australian A-League matches in 2024/25. We split the matches into 12 for training, four for validation and four for testing. We fitted a separate expected goals (xG) model on the 16 training and validation matches.

We selected phases labelled as transitions or quick breaks with the ball in the goalkeeper’s half. Of 80 candidate possessions in the test set, 22 had at least two seconds of uninterrupted ball and goalkeeper tracking up to the frame before a shot or the end of the phase.

**Model architecture**

Every 0.1 seconds, the model checks ball control and defensive cover. For loose balls and ground passes behind the defence, it tests five ball paths over 1.5 seconds with three player movement scenarios per path. Gradient-boosted quantile regression estimates how soon players can reach the ball. The keeper waits if an attacker has control or defenders can clear the ball in all 15 scenarios. Otherwise, the model evaluates an interception.

**Go.** Model predictive control (MPC) uses the keeper’s position and velocity to find the earliest feasible interception on each path. The keeper must beat the fastest attacker in every scenario by more than 0.3 seconds, or 0.4 seconds if the goal is exposed. MPC minimises the sum of squared accelerations within physical limits and applies only the first acceleration before replanning.

**Wait.** Linear quantile regression estimates the keeper’s median distance from the goal line using the ball’s position, velocity towards goal and control status. The keeper tracks this depth and moves laterally to bisect the shooting angle. Both Go and Wait produce an acceleration that updates the keeper’s position and velocity, building the recommended trajectory frame by frame.

#### Results

Across the 22 transitions in the test set, the simulated keeper travelled **12.3% less** and attempted no interceptions. The simulated path was shorter in 14 transitions. Two plays with position errors above five metres accounted for 68.9% of the total distance reduction. Across 11 shots, the median position error 0.1 seconds before the shot was **0.90 m**.

For seven shots, we could estimate xG 0.2 seconds before contact by changing only the keeper’s position. The simulated position lowered xG in four cases. Phase 486 drove the overall decrease.

| Metric | Recorded GK | Simulated GK |
|:---|---:|---:|
| Total distance | 135.44 m | 118.75 m |
| Mean distance per transition | 6.16 m | 5.40 m |
| Median pre-shot position error | Reference | 0.90 m |
| Pre-shot positions within 2 m | Reference | 9/11 |
| Mean pre-shot xG | 10.51% | 9.89% |

![Full-pitch replay of Phase 420 at half speed. At the right goal, the solid blue line tracks the recorded keeper and the dashed purple line tracks the simulated keeper.](figures/phase_420.gif)

**Phase 420** · The simulated keeper travelled 9.11 m versus 10.78 m and finished 0.17 m from the recorded position. Neither keeper has a pre-shot xG score for this play.

#### Conclusion

The simulated keeper covered less ground overall, and mean pre-shot xG fell from 10.51% to 9.89% across seven shots. Excluding Phase 486, the remaining six shots averaged 6.83% with the recorded positions and 6.85% with the simulated positions. The model can help coaches identify shorter routes, but the test set provides little evidence of a consistent reduction in shot threat.

The model never recommended rushing out to intercept the ball. It may underestimate the keeper’s ability to reach loose balls, so some of the shorter paths could reflect missed opportunities to intervene. The next step is to test the model on a larger dataset and refine how it chooses between Go and Wait so it can better identify when the keeper should rush out.

#### Reproducibility

Use Python 3.13.5 and an internet connection. From the repository root, create a clean environment and launch JupyterLab.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab submission.ipynb
```

In the first code cell, set `RUN_FULL_EVALUATION = True` and leave `TRAIN_MODELS = False`. Restart the kernel and run all cells. The notebook downloads and verifies the SkillCorner data, then uses the included models to reproduce and check the results table. The default demo displays saved test results.
