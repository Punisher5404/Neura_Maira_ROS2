# MAiRA RL and Heuristic Evaluation Summary

## 1. Project Context

This project targets a NEURA MAiRA 7M robot arm with an RG6 gripper using:

- ROS 2 Jazzy
- Gazebo Harmonic
- MoveIt 2

The task context is tool retrieval and pick-and-place style motion. The engineering work split into two tracks:

1. Establish a stable robot motion baseline first
2. Evaluate heuristic and reinforcement-learning controllers around that baseline

The current focus has been:

- reliable point-to-point and pick-place style arm motion
- local grasp behavior near the pickup pose
- high-level retrieval ordering logic

The central design choice was to keep MoveIt responsible for arm motion and use RL only as an experimental decision layer around it, not as a replacement for full 7-DOF joint control.

## 2. Stable Motion Controller Baseline

Before any RL work, a clean sim-to-real motion sequence was built and verified.

Key properties:

- no fake object movement
- no hammer in the clean motion demo
- no SetEntityPose carry logic
- no fallback attachment behavior
- vertical `rg6_grasp_frame` approach preserved
- MoveIt OMPL / RRTConnect planning
- controller gain held at `1.0`
- motion controller was not replaced by RL

Baseline phase sequence:

1. `HOME_READY`
2. `PICK_PREGRASP`
3. `PICK_GRASP_DESCEND`
4. `PICK_LIFT`
5. `PLACE_HOVER`
6. `PLACE_LOWER`
7. `PLACE_RETREAT`
8. `HOME_FINAL`

Key files:

- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/sim_to_real_motion_sequence_node.py`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/launch/sim_to_real_motion_sequence_demo.launch.py`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/motion_only_reach_node.py`

This motion baseline is the reliable reference system. RL experiments were built around it, not inside it.

## 3. Heuristic Baselines

The project implemented explicit non-RL baselines so RL performance could be compared against something useful, not just against random behavior.

### Grasp baselines

- `random_grasp`
  - samples arbitrary local grasp corrections and close commands
- `fixed_center_close`
  - keeps the local correction at zero and uses a fixed close command
- `heuristic_alignment`
  - aligns the end-effector correction directly to the surrogate object offset and yaw error, then uses a fixed close value

### Ordering baselines

- `random_ordering`
  - randomly selects the next object
- `fixed_user_order`
  - obeys the requested order directly
- `nearest_object_first`
  - selects the closest remaining object
- `lowest_risk_first`
  - selects the object with the lowest combined difficulty/risk
- `weighted_heuristic`
  - uses a weighted score over distance, difficulty, and collision risk
- `greedy_time_heuristic`
  - uses an estimated time-to-object plus grasp/place time heuristic

These baselines matter because they establish whether RL is actually learning something useful or merely beating a weak random reference.

## 4. Reinforcement Learning Modules

Two RL controllers were implemented.

### Low-level grasp RL

- algorithm: `SAC`
- environment: `MairaGraspTuningEnv`
- file: `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/grasp_env.py`

Action space:

- `dx`
- `dy`
- `dz`
- `dyaw`
- `gripper_close`

Goal:

- improve local grasp correction and close behavior near the grasp pose

### High-level ordering RL

- algorithm: `PPO`
- environment: `MairaTaskOrderingEnv`
- file: `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/task_order_env.py`

Action space:

- select the next object/tool to retrieve

Goal:

- optimize the retrieval sequence and overall task order

### Important constraints

- RL is currently **surrogate-trained**
- RL does **not** control all 7 robot joints
- RL does **not** replace MoveIt
- Gazebo-backed motion metrics exist, but Gazebo-backed multi-object RL deployment is **not complete**

## 5. Evaluation Metrics

The project used a broad metric set so the comparison would not collapse into a single reward number.

### 1. Cumulative Joint Space Trajectory Cost

- Measures the total amount of motion in joint space
- Matters because it approximates effort, wear, and unnecessary movement
- Status:
  - surrogate-only in RL environments
  - Gazebo-backed for the clean motion sequence

### 2. Makespan

- Total elapsed time from the first command until the sequence finishes
- Matters because faster completion is operationally useful
- Status:
  - surrogate-only in RL environments
  - Gazebo-backed for the clean motion sequence

### 3. Trajectory Length / Path Length

- Measures how far the robot or TCP moved
- Matters because shorter paths often reduce time and inefficiency
- Status:
  - surrogate-only for RL evaluations
  - continuous TCP path length unavailable in the current Gazebo-backed motion logger

### 4. Task Completion Time

- Total time needed to complete the episode/task
- Closely related to makespan
- Status:
  - surrogate-only in RL evaluations
  - Gazebo-backed for the clean motion sequence

### 5. Cumulative Force / Force Proxy

- Intended to measure interaction aggressiveness
- Matters for safe grasping and avoiding unstable contact
- Status:
  - surrogate-only force proxy in RL environments
  - real Gazebo contact/force not available in the clean motion sequence

### 6. Sequencing Accuracy

- Measures whether the selected order matches the intended order
- Matters for ordered retrieval tasks and user trust
- Status:
  - surrogate-only in RL ordering evaluation
  - not applicable for the single fixed Gazebo motion sequence

### 7. Trajectory Tracking Accuracy

- Measures how closely executed motion matches the intended target pose
- Matters for motion fidelity and control quality
- Status:
  - surrogate-only proxy in RL environments
  - Gazebo-backed final TCP error available for the clean motion sequence

### 8. Smoothness / Jerk Proxy

- Measures how abrupt or jerky the motion is
- Matters for mechanical stability and control quality
- Status:
  - surrogate-only proxy in RL environments
  - Gazebo-backed joint-delta-based smoothness proxy available for the clean motion sequence

### 9. Success Rate Under Ambiguity

- Measures behavior under ambiguous retrieval instructions
- Matters for future human-robot interaction scenarios
- Status:
  - surrogate-only
  - unavailable in Gazebo-backed motion evaluation

### 10. Operational Latency

- Time from command receipt to execution start
- Matters for responsiveness
- Status:
  - surrogate-only proxy in RL environments
  - Gazebo-backed for the clean motion sequence

### 11. Completion Rate

- Fraction of episodes that succeed
- Matters because it is the most direct reliability measure
- Status:
  - surrogate-only in RL training/evaluation

### 12. Average Reward

- RL objective summary over episodes
- Matters as a training signal, but should not be used alone
- Status:
  - surrogate-only

### 13. Safety Score

- Composite metric based on drops, blocked paths, force proxy, and smoothness
- Matters because raw success alone can hide unsafe behavior
- Status:
  - surrogate-only

### 14. Retry Count

- Measures how often the agent fails and retries
- Matters because a high retry count usually means poor policy quality
- Status:
  - surrogate-only

## 6. Gazebo-Backed Motion Metrics

The project implemented real Gazebo-backed metric collection for the clean motion sequence.

These are **real Gazebo-backed motion metrics**, not RL-driven multi-object Gazebo evaluation results.

Key measured values:

- cumulative joint cost: `18.570267331034394`
- squared joint cost: `0.03595682802595251`
- makespan: `139.8657233140002 s`
- task completion time: `139.8657233140002 s`
- final position error: `4.342745519070714e-08 m`
- final orientation error: `4.2146848510894035e-08 rad`
- operational latency: `0.7358092040012707 s`
- force/contact: unavailable
- continuous TCP path length: unavailable

Important interpretation:

- these values come from the stable clean motion sequence
- they validate the motion pipeline and metric collection path
- they do **not** show RL controlling a multi-object Gazebo task
- force/contact values were unavailable and were **not faked**

Relevant files:

- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/gazebo_motion_metrics_summary.json`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/gazebo_motion_metrics_report.txt`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/gazebo_motion_metrics_episodes.csv`

## 7. 100-Iteration RL Training Run

The RL long-run harness completed a 100-iteration surrogate run.

Run summary:

- completed iterations: `100`
- evaluated iterations: `20`
- policy checkpoints: `51`
- validation domain: **Surrogate-only**
- run folder:
  - `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/iteration_runs/run_20260607_001823`

Operational notes:

- evaluation occurred every `5` iterations
- save/checkpointing worked correctly
- resumable training/evaluation infrastructure worked
- the runner is reusable
- however, the results do **not** justify continuing long training without reward/state redesign

## 8. Final Iteration Results

Final evaluated iteration: `100`

| policy | completion_rate | average_reward | joint_cost | makespan | path_length | tracking_error | smoothness | force_proxy | safety_score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| grasp_random | 0.4600 | -8.9863 | 3.0793 | 0.6960 | 0.0568 | 0.0648 | 0.0927 | 0.5501 | 89.7362 |
| grasp_fixed_center | 0.8600 | 4.4200 | 0.0000 | 0.6280 | 0.0000 | 0.0279 | 0.0000 | 0.9840 | 96.0640 |
| grasp_heuristic_alignment | 0.9800 | 19.3917 | 0.8416 | 0.2240 | 0.0142 | 0.0000 | 0.0134 | 0.8200 | 96.2530 |
| grasp_rl | 0.6400 | -0.4351 | 0.7755 | 0.6040 | 0.0536 | 0.0391 | 0.0169 | 0.6436 | 92.9412 |
| ordering_random | 0.5667 | -114.6741 | 41.1037 | 8.3700 | 2.8242 | 0.4282 | 0.1488 | 0.0160 | 95.5920 |
| ordering_fixed_order | 0.7400 | -6.2975 | 26.0151 | 5.9400 | 0.9550 | 0.5058 | 0.1140 | 0.0000 | 98.4300 |
| ordering_nearest | 0.7267 | -14.6866 | 25.6329 | 6.3000 | 0.7732 | 0.5187 | 0.1244 | 0.0000 | 98.1780 |
| ordering_lowest_risk | 0.8667 | 14.5061 | 25.5044 | 5.6550 | 1.1078 | 0.5746 | 0.0988 | 0.0000 | 99.3060 |
| ordering_weighted | 0.8267 | 8.8274 | 24.4961 | 5.7750 | 0.9451 | 0.5310 | 0.1044 | 0.0000 | 99.2780 |
| ordering_greedy_time | 0.8733 | 15.4434 | 27.3770 | 5.6100 | 1.3532 | 0.4748 | 0.0972 | 0.0000 | 99.1140 |
| ordering_rl | 0.7067 | -53.3427 | 31.5484 | 7.1550 | 1.4054 | 0.4421 | 0.1484 | 0.0000 | 98.6580 |

## 9. Trend Analysis

Key trend values:

- grasp first evaluated completion rate: `0.72`
- grasp final completion rate: `0.64`
- grasp delta: `-0.08`
- best grasp iteration: `85`
- best grasp completion rate: `0.76`

- ordering first evaluated completion rate: `0.8267`
- ordering final completion rate: `0.7067`
- ordering delta: `-0.12`
- best ordering iteration: `80`
- best ordering completion rate: `0.8533`

Trend table:

| checkpoint | iteration | grasp_rl_completion_rate | grasp_best_heuristic_completion_rate | grasp_rl_vs_best_gap | ordering_rl_completion_rate | ordering_best_heuristic_completion_rate | ordering_rl_vs_best_gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first evaluated | 5 | 0.7200 | 0.9800 | -0.2600 | 0.8267 | 0.8733 | -0.0467 |
| mid evaluated | 55 | 0.4400 | 0.9800 | -0.5400 | 0.8333 | 0.8733 | -0.0400 |
| final evaluated | 100 | 0.6400 | 0.9800 | -0.3400 | 0.7067 | 0.8733 | -0.1667 |
| best grasp iteration | 85 | 0.7600 | 0.9800 | -0.2200 | 0.8467 | 0.8733 | -0.0267 |
| best ordering iteration | 80 | 0.6800 | 0.9800 | -0.3000 | 0.8533 | 0.8733 | -0.0200 |

Overall trend conclusion:

- grasp RL did not improve reliably across the run
- ordering RL showed a better peak than grasp RL, but still degraded by the final evaluated iteration

## 10. Interpretation of Results

### Grasp RL

Observed outcome:

- RL beat random
- RL did **not** beat fixed-center-close
- RL did **not** beat heuristic alignment
- heuristic alignment is clearly the strongest grasp policy in the current surrogate setting

Likely reasons:

- reward shaping still overweights intermediate proxy signals relative to robust mini-lift success
- the surrogate grasp environment is highly stochastic
- deterministic SAC evaluation appears noisy and possibly overfit
- the observation state is still too weak compared with what the heuristic already uses directly
- the heuristic baseline is already very strong, which narrows the margin for RL benefit

### Ordering RL

Observed outcome:

- RL beat random
- RL approached the best heuristic around iteration 80
- RL did **not** consistently beat greedy-time or lowest-risk baselines
- final iteration performance fell below all non-random heuristics

Likely reasons:

- PPO learned some useful ordering structure
- but the reward/path-cost tradeoff is not yet balanced well enough
- the surrogate environment still favors heuristic assumptions strongly
- completion reward and path efficiency are not producing a stable optimum

## 11. Main Takeaways

- the stable motion controller is mature enough for a clean sim-to-real demo
- heuristic baselines are currently the strongest reliable controllers
- the RL infrastructure is functional and usable for future experimentation
- the 100-iteration experiment produced useful evidence rather than a marketing result
- RL is **not** ready to replace heuristic control
- ordering RL is more promising than grasp RL
- grasp RL needs reward redesign or imitation-style bootstrapping
- Gazebo-backed metric collection is working for the clean motion sequence
- multi-object Gazebo RL evaluation remains future work

## 12. Recommendation

Current recommendation:

- do **not** run 1000 more iterations yet
- do **not** claim RL outperforms heuristics
- use heuristic alignment and greedy/lowest-risk ordering baselines as the current best-performing controllers
- keep RL results as experimental comparison evidence, not deployment logic

Recommended next technical work:

1. reward tuning
2. behavior cloning from heuristic alignment
3. curriculum learning for ordering
4. Gazebo-connected multi-object evaluation

Practical conclusion:

- the motion controller baseline is good enough to support future RL integration work
- the grasp RL policy is not good enough yet
- the ordering RL policy is promising, but still below the best heuristics and unstable

## 13. Useful File Paths

### Motion controller files

- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/sim_to_real_motion_sequence_node.py`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/launch/sim_to_real_motion_sequence_demo.launch.py`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/motion_only_reach_node.py`

### RL environment and training files

- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/grasp_env.py`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/task_order_env.py`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/rewards.py`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/baselines.py`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/evaluation_metrics.py`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/evaluate_rl_vs_baselines.py`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/evaluate_gazebo_motion_metrics.py`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/gazebo_metric_adapter.py`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/run_rl_iterations.py`

### Results and analysis files

- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/iteration_runs/run_20260607_001823/`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/iteration_runs/run_20260607_001823/analysis_report.md`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/iteration_runs/run_20260607_001823/analysis_summary.json`

### Plot folder

- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/iteration_runs/run_20260607_001823/analysis_plots/`

### Gazebo metrics files

- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/gazebo_motion_metrics_summary.json`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/gazebo_motion_metrics_report.txt`
- `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/gazebo_motion_metrics_episodes.csv`

## 14. Presentation Notes

Suggested slide organization:

1. project goal
2. system pipeline
3. stable motion baseline
4. RL controller design
5. evaluation metrics
6. heuristic baselines
7. 100-iteration results
8. grasp result
9. ordering result
10. Gazebo-backed metrics
11. conclusion and future work

Recommended framing:

- start from the stable motion baseline
- present heuristics first as the current reliable controllers
- present RL as a rigorous experiment, not a success story
- separate **Surrogate-only** RL results from **Gazebo-backed** motion metrics clearly
- emphasize that the ordering RL is promising, but not yet better than strong heuristics
- emphasize that grasp RL requires redesign before more training
