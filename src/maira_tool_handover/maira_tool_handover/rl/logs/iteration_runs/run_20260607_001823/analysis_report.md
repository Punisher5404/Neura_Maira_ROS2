# RL 100-Iteration Analysis Report

## Run overview

- run directory: `/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/iteration_runs/run_20260607_001823`
- completed iterations: 100
- evaluated iterations: 20
- policy checkpoints found: 51
- validation domain: surrogate-only, not Gazebo-backed RL control

## Final iteration comparison

| policy | completion_rate | average_reward | joint_cost | makespan | path_length | tracking_error | smoothness | force_proxy | latency_ms | sequencing_accuracy | safety_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| grasp_random | 0.460000 | -8.986348 | 3.079313 | 0.696000 | 0.056775 | 0.064809 | 0.092695 | 0.550083 | 4.435896 | 1.000000 | 89.736192 |
| grasp_fixed_center | 0.860000 | 4.420000 | 0.000000 | 0.628000 | 0.000000 | 0.027930 | 0.000000 | 0.984000 | 4.435896 | 1.000000 | 96.064000 |
| grasp_heuristic_alignment | 0.980000 | 19.391676 | 0.841618 | 0.224000 | 0.014179 | 0.000000 | 0.013402 | 0.820000 | 4.435896 | 1.000000 | 96.252992 |
| grasp_rl | 0.640000 | -0.435094 | 0.775470 | 0.604000 | 0.053593 | 0.039070 | 0.016897 | 0.643576 | 4.435896 | 1.000000 | 92.941209 |
| ordering_random | 0.566667 | -114.674113 | 41.103682 | 8.370000 | 2.824226 | 0.428225 | 0.148800 | 0.016000 | 7.671317 | 0.566667 | 95.592000 |
| ordering_fixed_order | 0.740000 | -6.297507 | 26.015079 | 5.940000 | 0.955014 | 0.505839 | 0.114000 | 0.000000 | 7.671317 | 0.740000 | 98.430000 |
| ordering_nearest | 0.726667 | -14.686588 | 25.632858 | 6.300000 | 0.773175 | 0.518699 | 0.124400 | 0.000000 | 7.671317 | 0.726667 | 98.178000 |
| ordering_lowest_risk | 0.866667 | 14.506116 | 25.504383 | 5.655000 | 1.107769 | 0.574551 | 0.098800 | 0.000000 | 7.671317 | 0.866667 | 99.306000 |
| ordering_weighted | 0.826667 | 8.827438 | 24.496057 | 5.775000 | 0.945123 | 0.531035 | 0.104400 | 0.000000 | 7.671317 | 0.826667 | 99.278000 |
| ordering_greedy_time | 0.873333 | 15.443386 | 27.376975 | 5.610000 | 1.353228 | 0.474805 | 0.097200 | 0.000000 | 7.671317 | 0.873333 | 99.114000 |
| ordering_rl | 0.706667 | -53.342716 | 31.548360 | 7.155000 | 1.405432 | 0.442104 | 0.148400 | 0.000000 | 7.671317 | 0.706667 | 98.658000 |

## Trend summary

| label | iteration | grasp_rl_completion_rate | grasp_best_heuristic_completion_rate | grasp_rl_vs_best_gap | ordering_rl_completion_rate | ordering_best_heuristic_completion_rate | ordering_rl_vs_best_gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| first_evaluated | 5 | 0.720000 | 0.980000 | -0.260000 | 0.826667 | 0.873333 | -0.046667 |
| mid_evaluated | 55 | 0.440000 | 0.980000 | -0.540000 | 0.833333 | 0.873333 | -0.040000 |
| final_evaluated | 100 | 0.640000 | 0.980000 | -0.340000 | 0.706667 | 0.873333 | -0.166667 |
| best_grasp_rl_iter | 85 | 0.760000 | 0.980000 | -0.220000 | 0.846667 | 0.873333 | -0.026667 |
| best_ordering_rl_iter | 80 | 0.680000 | 0.980000 | -0.300000 | 0.853333 | 0.873333 | -0.020000 |

## Best policy by metric on final iteration

| metric | policy | value |
| --- | --- | --- |
| completion_rate | grasp_heuristic_alignment | 0.980000 |
| average_reward | grasp_heuristic_alignment | 19.391676 |
| joint_cost | grasp_fixed_center | 0.000000 |
| makespan | grasp_heuristic_alignment | 0.224000 |
| path_length | grasp_fixed_center | 0.000000 |
| tracking_error | grasp_heuristic_alignment | 0.000000 |
| smoothness | grasp_fixed_center | 0.000000 |
| force_proxy | ordering_fixed_order | 0.000000 |
| latency_ms | grasp_random | 4.435896 |
| sequencing_accuracy | grasp_random | 1.000000 |
| safety_score | ordering_lowest_risk | 99.306000 |

## Grasp diagnosis

- first evaluated grasp RL completion rate: 0.720
- final grasp RL completion rate: 0.640
- best grasp RL iteration: 85 (0.760)
- worst grasp RL iteration: 55 (0.440)
- conclusion: grasp RL did not show reliable improvement across 100 iterations and never beat the heuristic alignment baseline.
- likely issue: reward shaping favors contact/between-prongs proxies but not robust mini-lift success strongly enough under stochastic resets
- likely issue: surrogate environment remains highly stochastic, so deterministic SAC evaluation is noisy and may overfit narrow action patterns
- likely issue: heuristic alignment baseline is very strong and near-solved for this surrogate, leaving little room for SAC to win without imitation or richer state
- likely issue: observation omits richer local geometry/contact history and the policy may exploit low-motion behavior instead of reliable grasp closure

## Ordering diagnosis

- first evaluated ordering RL completion rate: 0.827
- final ordering RL completion rate: 0.707
- best ordering RL iteration: 80 (0.853)
- worst ordering RL iteration: 100 (0.707)
- conclusion: ordering PPO beats random, but does not beat the strongest heuristics and degraded by the final evaluated iteration.
- likely issue: reward balances completion and path cost, but PPO is not consistently converging to the best heuristics under current stochastic success model
- likely issue: ordering reward still punishes failed retrievals heavily, and PPO appears sensitive to surrogate randomness and retry noise
- likely issue: greedy-time and lowest-risk heuristics remain strong because the surrogate dynamics are close to the assumptions those heuristics encode

## Recommendation

- run 1000 iterations now: no
- primary next task: Tune grasp reward and state design, then rerun 100-iteration grasp-only training.
- backup next task: Train ordering-only for a longer run after reward tuning or curriculum adjustment.
- exact next command: `cd /home/zaryab_khan/maira_ws && PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_rl_iterations --mode train-and-evaluate --controllers grasp --iterations 100 --grasp-timesteps-per-iter 2000 --ordering-timesteps-per-iter 0 --eval-episodes 50 --save-every 5 --eval-every 5 --resume --no-gazebo`

## Plots

- `grasp_rl_completion_rate.png`
- `grasp_rl_vs_heuristic_alignment.png`
- `ordering_rl_completion_rate.png`
- `ordering_rl_vs_best_heuristic.png`
- `rl_joint_cost_over_time.png`
- `rl_makespan_over_time.png`
- `rl_reward_over_time.png`