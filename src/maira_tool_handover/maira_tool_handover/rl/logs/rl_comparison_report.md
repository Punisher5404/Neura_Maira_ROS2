# RL Comparison Report

- surrogate_only: yes
- episodes: 100
- fixed_order: False

## Comparison

| policy | completion_rate | average_reward | joint_cost | makespan | path_length | tracking_error | smoothness | force_proxy | latency_ms | sequencing_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| grasp_random | 0.480 | -8.505 | 3.186 | 0.702 | 0.059 | 0.062 | 0.082 | 0.544 | 4.420 | 1.000 |
| grasp_fixed_center | 0.840 | 4.850 | 0.000 | 0.594 | 0.000 | 0.027 | 0.000 | 0.935 | 4.420 | 1.000 |
| grasp_heuristic_alignment | 0.980 | 19.410 | 0.749 | 0.230 | 0.014 | 0.000 | 0.014 | 0.820 | 4.420 | 1.000 |
| grasp_rl | 0.170 | -24.800 | 8.816 | 1.016 | 0.119 | 0.304 | 0.003 | 0.415 | 4.420 | 1.000 |
| ordering_random | 0.590 | -115.437 | 44.939 | 8.572 | 3.228 | 0.394 | 0.155 | 0.008 | 7.462 | 0.590 |
| ordering_fixed_order | 0.743 | -7.917 | 25.986 | 6.090 | 0.994 | 0.450 | 0.118 | 0.000 | 7.462 | 0.743 |
| ordering_nearest | 0.723 | -16.069 | 25.252 | 6.397 | 0.779 | 0.473 | 0.127 | 0.008 | 7.462 | 0.723 |
| ordering_lowest_risk | 0.823 | 3.169 | 25.419 | 6.000 | 1.062 | 0.511 | 0.111 | 0.000 | 7.462 | 0.823 |
| ordering_weighted | 0.783 | -5.684 | 25.105 | 6.247 | 0.909 | 0.488 | 0.120 | 0.008 | 7.462 | 0.783 |
| ordering_greedy_time | 0.857 | 5.051 | 28.877 | 6.022 | 1.438 | 0.470 | 0.109 | 0.008 | 7.462 | 0.857 |
| ordering_rl | 0.803 | -7.014 | 28.812 | 6.263 | 1.328 | 0.420 | 0.119 | 0.008 | 7.462 | 0.803 |

## Interpretation

- Results here are surrogate simulation only.
- RL does not replace MoveIt; it only scores against surrogate decision and grasp baselines.
- If RL trails a heuristic baseline, the reward and state design still need tuning.
