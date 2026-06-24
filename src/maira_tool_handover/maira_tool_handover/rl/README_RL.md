# MAiRA RL Scaffolding

## What the two models do

1. Low-level grasp RL:
   - learns local Cartesian correction and gripper close behavior near a grasp pose
   - does not replace MoveIt
   - operates after the stable motion stack reaches a pregrasp/grasp pose

2. High-level task-ordering RL:
   - chooses the next object or retry/skip action
   - can optimize ordering only when the user request is unordered
   - must respect fixed user order when `fixed_order=True`

## Why RL does not replace MoveIt

MoveIt remains responsible for arm motion planning and execution. RL sits around the existing pipeline:

- ordering RL chooses the next retrieval target
- MoveIt drives MAiRA to the target region
- grasp RL adjusts the final local pose and gripper close command
- mini-lift validates grasp quality

## Dependency install

Use the project venv, not the system Python:

```bash
cd /home/zaryab_khan/maira_ws
.venv/bin/python -m pip install -r src/maira_tool_handover/rl_requirements.txt
```

## Train grasp SAC

```bash
PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.train_grasp_sac --timesteps 5000
```

## Evaluate grasp SAC

Random policy:

```bash
PYTHONPATH=src/maira_tool_handover python3 -m maira_tool_handover.rl.evaluate_grasp_policy --episodes 20 --random-policy
```

Trained policy:

```bash
PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.evaluate_grasp_policy --episodes 20
```

## Train ordering PPO / DQN

```bash
PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.train_ordering_ppo --timesteps 10000
PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.train_ordering_dqn --timesteps 10000
```

## Iteration runner

5-iteration smoke test:

```bash
cd /home/zaryab_khan/maira_ws
PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_rl_iterations \
  --mode train-and-evaluate \
  --controllers both \
  --iterations 5 \
  --grasp-timesteps-per-iter 500 \
  --ordering-timesteps-per-iter 500 \
  --eval-episodes 10 \
  --save-every 1 \
  --eval-every 1 \
  --no-gazebo
```

100-iteration background run:

```bash
cd /home/zaryab_khan/maira_ws
nohup bash -lc 'PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_rl_iterations --mode train-and-evaluate --controllers both --iterations 100 --grasp-timesteps-per-iter 5000 --ordering-timesteps-per-iter 5000 --eval-episodes 50 --save-every 5 --eval-every 5 --resume --no-gazebo' \
  > /home/zaryab_khan/maira_ws/rl_long_run.log 2>&1 &
```

1000-iteration background run:

```bash
cd /home/zaryab_khan/maira_ws
nohup bash -lc 'PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_rl_iterations --mode train-and-evaluate --controllers both --iterations 1000 --grasp-timesteps-per-iter 5000 --ordering-timesteps-per-iter 5000 --eval-episodes 50 --save-every 10 --eval-every 10 --resume --no-gazebo' \
  > /home/zaryab_khan/maira_ws/rl_1000_iter.log 2>&1 &
```

Convenience helper:

```bash
cd /home/zaryab_khan/maira_ws
./run_rl_background.sh smoke
./run_rl_background.sh 100
./run_rl_background.sh 1000
```

Status and monitoring:

```bash
ps -eo pid,etime,cmd | grep run_rl_iterations | grep -v grep
tail -f /home/zaryab_khan/maira_ws/rl_background_<timestamp>.log
pkill -f "maira_tool_handover.rl.run_rl_iterations"
cat /home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/iteration_runs/latest_run_summary.json
```

Artifacts:

- policies:
  - `rl/policies/grasp_sac_iter_XXXX.zip`
  - `rl/policies/grasp_sac_latest.zip`
  - `rl/policies/ordering_ppo_iter_XXXX.zip`
  - `rl/policies/ordering_ppo_latest.zip`
- reports:
  - `rl/logs/iteration_runs/run_<timestamp>/iteration_XXXX_summary.json`
  - `rl/logs/iteration_runs/run_<timestamp>/iteration_XXXX_metrics.csv`
  - `rl/logs/iteration_runs/run_<timestamp>/iteration_XXXX_report.txt`

Default behavior is surrogate training and evaluation. Gazebo is optional and should be enabled only through explicit `--gazebo-validate-every N` runs.

## Evaluate ordering

Random policy:

```bash
PYTHONPATH=src/maira_tool_handover python3 -m maira_tool_handover.rl.evaluate_ordering_policy --episodes 100 --random-policy
```

Trained PPO:

```bash
PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.evaluate_ordering_policy --episodes 100
```

## Surrogate simulation vs Gazebo validation

Current implementation is surrogate-first:

- fast randomized state sampling
- simplified contact and lift success model
- simplified travel, risk, and grasp difficulty model

Gazebo integration is not enabled yet. The environments include explicit extension points for:

- object pose reads
- contact reads
- gripper commands
- mini-lift validation
- MoveIt-driven reach execution

## Current limitations

- grasp RL is not connected to Gazebo contacts yet
- ordering RL uses stochastic surrogate success probabilities
- Stable-Baselines3 training requires extra packages not present in base system Python
- trained policies are not yet wired into the live pick-place stack

## Gazebo-backed evaluation

The RL training environments are still surrogate-first, but the project now has a separate Gazebo-backed motion metrics path for the clean sim-to-real sequence.

Headless metrics collection:

```bash
cd /home/zaryab_khan/maira_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
MAIRA_GZ_GUI=0 MAIRA_VISUAL_VERIFY=0 ros2 launch maira_tool_handover sim_to_real_motion_sequence_demo.launch.py
```

After the run finishes, parse the latest metrics log:

```bash
cd /home/zaryab_khan/maira_ws
PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.evaluate_gazebo_motion_metrics --parse-latest --save-json --save-csv
```

Final GUI verification:

```bash
cd /home/zaryab_khan/maira_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
MAIRA_GZ_GUI=1 MAIRA_VISUAL_VERIFY=1 ros2 launch maira_tool_handover sim_to_real_motion_sequence_demo.launch.py
```

If manual start is enabled:

```bash
ros2 topic pub --once /maira_tool_handover/start_demo std_msgs/msg/Bool "{data: true}"
```

Real vs proxy metrics:

- real Gazebo-backed now:
  - joint-space trajectory cost from `/joint_states`
  - makespan from wall-clock metric events emitted by the sim-to-real sequence node
  - per-phase final TCP tracking error from the node's real TF validation
  - smoothness proxies from joint sample deltas
  - operational latency from start event to first trajectory send
  - phase timings and success/failure from metric events
- still unavailable or not yet connected:
  - continuous TCP path length
  - mean/max tracking error over the whole episode
  - contact force / wrench metrics
  - object-grasp success in strict physics terms
  - multi-object Gazebo ordering rollouts

The Gazebo-backed path does not replace MoveIt. It only measures the existing motion sequence with real ROS/Gazebo data.

## Full Gazebo RL Epoch Runner

The full Gazebo epoch runner is a separate testing harness for repeated Gazebo-backed episodes. It does not replace the stable motion controller and does not train direct 7-joint policies.

Current scope:

- implemented now:
  - `motion_only_gazebo`
  - one-object clean motion sequence relaunch per episode
  - real Gazebo-backed motion metrics collection
- not implemented yet:
  - `physics_grasp_gazebo`
  - multi-object Gazebo ordering execution
  - real Gazebo grasp-policy comparison

Run 5 headless episodes:

```bash
cd /home/zaryab_khan/maira_ws
source /opt/ros/jazzy/setup.bash
PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_gazebo_rl_epochs \
  --episodes 5 \
  --mode motion_only_gazebo \
  --ordering-policy ordering_rl_best \
  --grasp-policy heuristic_alignment \
  --headless \
  --reset-mode relaunch \
  --timeout-sec 240 \
  --save-json \
  --save-csv
```

Run 100 headless epochs after validation:

```bash
nohup bash -lc 'cd /home/zaryab_khan/maira_ws && source /opt/ros/jazzy/setup.bash && PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_gazebo_rl_epochs --episodes 100 --mode motion_only_gazebo --ordering-policy ordering_rl_best --grasp-policy heuristic_alignment --headless --reset-mode relaunch --timeout-sec 240 --save-json --save-csv' \
  > /home/zaryab_khan/maira_ws/gazebo_rl_100_epochs.log 2>&1 &
```

Where logs are saved:

- per-run folder:
  - `rl/logs/gazebo_epochs/run_<timestamp>/`
- latest summary:
  - `rl/logs/gazebo_epochs/latest_gazebo_epoch_summary.json`

Real vs unavailable metrics in the current Gazebo epoch runner:

- real:
  - joint cost
  - squared joint cost
  - makespan
  - task completion time
  - final tracking error
  - smoothness proxy
  - operational latency
  - completion rate
- unavailable:
  - continuous TCP path length
  - mean/max full-trajectory tracking error
  - force/contact wrench

Known limitations:

- current Gazebo epoch execution is motion-only
- current ordering policy is recorded as metadata, but not yet connected to a real multi-object Gazebo ordering task
- full physics-based grasp epochs are not yet stable enough for unattended long runs

## Next steps for Gazebo-connected RL

1. Feed real object pose and alignment metrics into `MairaGraspTuningEnv`
2. Replace surrogate contact/lift model with Gazebo contact and mini-lift checks
3. Feed real retrieval success/failure and travel cost into `MairaTaskOrderingEnv`
4. Wrap current MoveIt phases as callable primitives for RL rollout execution

## Real Gazebo Online RL Training

This is the first real Gazebo-connected online RL path in the workspace.

It is different from the earlier two stages:

- surrogate RL:
  - no Gazebo process required
  - fast reward experimentation
  - no real robot or tool state
- motion-only Gazebo epochs:
  - real Gazebo robot execution
  - real motion metrics
  - no policy learning
  - no real multi-tool task selection
- real Gazebo online RL:
  - spawns multiple real tool entities in Gazebo
  - queries real tool poses from `/world/empty/pose/info` using `gz topic`
  - ordering RL chooses which spawned tool to target
  - grasp RL changes local pickup correction and the gripper close command
  - the stable sim-to-real MoveIt motion sequence executes the action
  - policy weights update after each episode
  - checkpoints and training state are saved so `--resume` continues from prior learning

Current scope:

- implemented:
  - real multi-tool Gazebo spawn
  - real Gazebo pose query
  - real ordering-policy tool selection
  - real grasp-policy local correction
  - real MoveIt-backed execution
  - online per-episode policy updates
  - checkpoint and training-state resume
- not yet implemented:
  - stable physics-based retrieval success
  - real contact/force reward
  - full multi-step multi-object retrieval in one episode

Main smoke test:

```bash
cd /home/zaryab_khan/maira_ws
source /opt/ros/jazzy/setup.bash
PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_gazebo_online_rl_training \
  --episodes 3 \
  --mode full_gazebo_tools \
  --train-both \
  --num-tools 3 \
  --tool-classes hammer,screwdriver,wrench \
  --headless \
  --reset-mode relaunch \
  --timeout-sec 300 \
  --save-every 1 \
  --update-every 1 \
  --resume
```

12-episode continuation:

```bash
cd /home/zaryab_khan/maira_ws
source /opt/ros/jazzy/setup.bash
PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_gazebo_online_rl_training \
  --episodes 12 \
  --mode full_gazebo_tools \
  --train-both \
  --num-tools 4 \
  --tool-classes hammer,screwdriver,wrench,plier \
  --headless \
  --reset-mode relaunch \
  --timeout-sec 300 \
  --save-every 1 \
  --update-every 1 \
  --resume
```

50-episode continuation:

```bash
nohup bash -lc 'cd /home/zaryab_khan/maira_ws && source /opt/ros/jazzy/setup.bash && PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_gazebo_online_rl_training --episodes 50 --mode full_gazebo_tools --train-both --num-tools 4 --tool-classes hammer,screwdriver,wrench,plier --headless --reset-mode relaunch --timeout-sec 300 --save-every 1 --update-every 1 --resume' \
  > /home/zaryab_khan/maira_ws/gazebo_online_rl_50.log 2>&1 &
```

Where outputs are saved:

- run folders:
  - `rl/logs/gazebo_online_rl/run_<timestamp>/`
- latest summary:
  - `rl/logs/gazebo_online_rl/latest_gazebo_online_rl_summary.json`
- checkpoints:
  - `rl/policies/gazebo_ordering_ppo_latest.zip`
  - `rl/policies/gazebo_ordering_ppo_best.zip`
  - `rl/policies/gazebo_grasp_sac_latest.zip`
  - `rl/policies/gazebo_grasp_sac_best.zip`
- training state:
  - `rl/policies/gazebo_ordering_training_state.json`
  - `rl/policies/gazebo_grasp_training_state.json`

Known limitations:

- current reward is real Gazebo-backed for motion outcome, tool selection, and target pose, but not for physical retrieval
- `retrieval_success` is still unavailable in this motion-sequence backend
- force/contact is still unavailable here
- the online trainer is currently one selected tool per episode, not a full multi-step retrieval episode
