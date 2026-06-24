#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/zaryab_khan/maira_ws"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_PATH="$ROOT/rl_background_${STAMP}.log"

MODE_ARG="${1:-100}"

case "$MODE_ARG" in
  smoke)
    CMD="PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_rl_iterations --mode train-and-evaluate --controllers both --iterations 5 --grasp-timesteps-per-iter 500 --ordering-timesteps-per-iter 500 --eval-episodes 10 --save-every 1 --eval-every 1 --no-gazebo"
    ;;
  100)
    CMD="PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_rl_iterations --mode train-and-evaluate --controllers both --iterations 100 --grasp-timesteps-per-iter 5000 --ordering-timesteps-per-iter 5000 --eval-episodes 50 --save-every 5 --eval-every 5 --resume --no-gazebo"
    ;;
  1000)
    CMD="PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_rl_iterations --mode train-and-evaluate --controllers both --iterations 1000 --grasp-timesteps-per-iter 5000 --ordering-timesteps-per-iter 5000 --eval-episodes 50 --save-every 10 --eval-every 10 --resume --no-gazebo"
    ;;
  *)
    CMD="PYTHONPATH=src/maira_tool_handover .venv/bin/python -m maira_tool_handover.rl.run_rl_iterations --mode train-and-evaluate --controllers both --iterations ${MODE_ARG} --grasp-timesteps-per-iter 5000 --ordering-timesteps-per-iter 5000 --eval-episodes 50 --save-every 5 --eval-every 5 --resume --no-gazebo"
    ;;
esac

cd "$ROOT"
nohup bash -lc "$CMD" > "$LOG_PATH" 2>&1 &
PID=$!

echo "Started PID: $PID"
echo "Log: $LOG_PATH"
echo "Tail: tail -f $LOG_PATH"

# Examples:
#   ./run_rl_background.sh smoke
#   ./run_rl_background.sh 100
#   ./run_rl_background.sh 1000
