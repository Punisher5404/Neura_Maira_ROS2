# Real Gazebo Controller Comparison

## 1. Executive summary

- Best ordering accuracy: `rl_rl` (10/10)
- Best motion execution success: `rl_rl` (5/10)
- Fastest total runtime: `greedy` (148.44 s average scene time)
- Physical pickup and retrieval are still not confirmed metrics in this evaluation.

## 2. Controller definitions

- RL ordering: deterministic argmax from the trained `gazebo_ordering_v2` checkpoint probabilities.
- RL grasp: deterministic mean action from the trained `gazebo_grasp_sac` checkpoint through the existing bounded action mapping.
- Heuristic ordering: exact requested-class match, then lowest risk, then lowest difficulty, then shortest Cartesian distance to `HOME_READY`, then stable index.
- Heuristic grasp: centered tool pose, zero local correction, tool-yaw-following through the existing motion bridge, fixed class-specific close fraction.
- Greedy ordering cost: `distance + 0.75*risk + 0.55*difficulty + 0.01*stable_index + wrong_class_penalty(100)` when a requested-class match exists.
- Greedy grasp: bounded candidate search over small `dx, dy, dz, dyaw, close_fraction` sets, minimizing `25*offset + 4*|dyaw| + 2*|close-preferred| + 3*risk + 2*difficulty + boundary_penalty`.

## 3. Fairness verification

- Seed list: `[701, 702, 703, 704, 705, 706, 707, 708, 709, 710]`
- Reset mode: `relaunch`
- Motion mode: `full`
- Scene generation equivalent across controllers: `False`
- Checkpoint and state files unchanged: `True`

## 4. Aggregate comparison table

| controller | ordering accuracy | execution success | avg total reward | avg ordering reward | avg grasp reward | avg planning time s | avg scene time s | infra failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rl | 10/10 (100.0%) | 5/10 (50.0%) | 78.177 | 80.971 | -2.794 | 93.03 | 181.28 | 0/10 |
| heuristic | 10/10 (100.0%) | 5/10 (50.0%) | 79.010 | 80.943 | -1.933 | 87.30 | 182.14 | 0/10 |
| greedy | 10/10 (100.0%) | 4/10 (40.0%) | 65.018 | 76.751 | -11.733 | 78.11 | 148.44 | 0/10 |

## 5. Paired 10-scene table

| seed | requested class | RL selected class | heuristic selected class | greedy selected class | RL execution | heuristic execution | greedy execution | RL scene time | heuristic scene time | greedy scene time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 701 | wrench | wrench | wrench | wrench | False | False | False | 153.28 | 115.32 | 115.20 |
| 702 | hammer | hammer | hammer | hammer | True | True | True | 186.39 | 180.16 | 161.92 |
| 703 | hammer | hammer | hammer | hammer | False | False | False | 120.11 | 131.32 | 94.11 |
| 704 | wrench | wrench | wrench | wrench | True | False | False | 197.79 | 180.48 | 130.25 |
| 705 | wrench | wrench | wrench | wrench | False | False | False | 205.69 | 200.83 | 161.72 |
| 706 | wrench | wrench | wrench | wrench | True | True | True | 227.12 | 217.07 | 178.81 |
| 707 | hammer | hammer | hammer | hammer | True | True | True | 199.22 | 233.37 | 185.81 |
| 708 | hammer | hammer | hammer | hammer | False | False | False | 125.32 | 132.02 | 104.05 |
| 709 | wrench | wrench | wrench | wrench | True | True | True | 220.03 | 224.42 | 190.56 |
| 710 | plier | plier | plier | plier | False | True | False | 177.89 | 206.36 | 161.96 |

## 6. Per-tool analysis

### rl

| requested class | scenes | ordering accuracy | execution success | avg grasp reward | avg planning time s | failure reasons |
| --- | --- | --- | --- | --- | --- | --- |
| hammer | 4 | 4/4 (100.0%) | 2/4 (50.0%) | 1.976 | 47.38 | execution_failed |
| plier | 1 | 1/1 (100.0%) | 0/1 (0.0%) | -56.039 | 161.61 | execution_failed |
| wrench | 5 | 5/5 (100.0%) | 3/5 (60.0%) | 4.039 | 115.84 | execution_failed |

### heuristic

| requested class | scenes | ordering accuracy | execution success | avg grasp reward | avg planning time s | failure reasons |
| --- | --- | --- | --- | --- | --- | --- |
| hammer | 4 | 4/4 (100.0%) | 2/4 (50.0%) | 2.304 | 58.88 | execution_failed |
| plier | 1 | 1/1 (100.0%) | 1/1 (100.0%) | 44.844 | 84.32 | none |
| wrench | 5 | 5/5 (100.0%) | 2/5 (40.0%) | -14.679 | 110.64 | execution_failed |

### greedy

| requested class | scenes | ordering accuracy | execution success | avg grasp reward | avg planning time s | failure reasons |
| --- | --- | --- | --- | --- | --- | --- |
| hammer | 4 | 4/4 (100.0%) | 2/4 (50.0%) | 2.440 | 40.80 | execution_failed |
| plier | 1 | 1/1 (100.0%) | 0/1 (0.0%) | -54.345 | 157.81 | execution_failed |
| wrench | 5 | 5/5 (100.0%) | 2/5 (40.0%) | -14.549 | 92.01 | execution_failed |

## 7. Failure analysis

- `rl` failure reasons: {'execution_failed': 5, 'none': 5}
- `heuristic` failure reasons: {'execution_failed': 5, 'none': 5}
- `greedy` failure reasons: {'execution_failed': 6, 'none': 4}

## 8. Interpretation

- Paired win/loss/tie counts: `{'rl': 1, 'heuristic': 1, 'greedy': 8, 'ties': 0}`
- Ordering comparisons are meaningful for requested-class selection because seeds were matched and scenes were regenerated from the same spawn plan.
- Execution success still means successful motion-sequence execution, not confirmed physical pickup.
- The recommended deployment controller should prioritize execution success and deterministic behavior, not only ordering accuracy.

## 9. Limitations

- Only 10 scenes per controller.
- No confirmed physical pickup, retention, or retrieval ground-truth metric.
- Execution success is not equivalent to pickup success.
- Simulation-only comparison.
- Scene mismatch observed: `True`

## 10. Recommendation

- Recommended controller based on these 30 real Gazebo scenes: `full heuristic`
- Use this only as a measured small-sample recommendation, not a definitive statistical ranking.