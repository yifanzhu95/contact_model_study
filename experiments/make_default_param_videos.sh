#!/usr/bin/env bash
# Record N_EPISODES videos per object x contact model x hand geometry, at
# run_episodes.py's default planner settings (MPPI, eval sim MuJoCo CPU).
#
#   bash experiments/make_default_param_videos.sh            # all cells
#   OBJECTS="cube" MODELS="M2 M5" bash experiments/make_default_param_videos.sh
#
# Videos:  videos/default_params/<object>/<object>_<model>_hand-<acc>_obj-<acc>_ep<k>.mp4
# Results: results/default_param_videos/<object>_<model>_hand-<acc>_obj-<acc>.json
# A cell whose results JSON already exists is skipped, so a rerun resumes.
set -u
cd "$(dirname "$0")/.."

OBJECTS=${OBJECTS:-"cube duck ball"}
MODELS=${MODELS:-"M1 M2 M3 M4 M5 M6"}
HAND_ACCS=${HAND_ACCS:-"low med high"}
OBJ_ACC=${OBJ_ACC:-high}
N_EPISODES=${N_EPISODES:-5}
VIDEO_DIR=${VIDEO_DIR:-videos/default_params}
RESULTS_DIR=${RESULTS_DIR:-results/default_param_videos}

mkdir -p "$RESULTS_DIR"
for obj in $OBJECTS; do
  mkdir -p "$VIDEO_DIR/$obj"
  for model in $MODELS; do
    for hand in $HAND_ACCS; do
      name="${obj}_${model}_hand-${hand}_obj-${OBJ_ACC}"
      if [[ -f "$RESULTS_DIR/$name.json" ]]; then
        echo "skip $name (done)"; continue
      fi
      echo "=== $name  $(date +%H:%M:%S)"
      python ContactModelStudy/Drivers/run_episodes_pooled.py \
        --task "${obj}_reorient" --rollout-model "$model" \
        --hand-acc "$hand" --obj-acc "$OBJ_ACC" \
        --n-episodes "$N_EPISODES" --planners-per-gpu 2 --workers "$N_EPISODES" \
        --video "$VIDEO_DIR/$obj/$name.mp4" \
        --results "$RESULTS_DIR/$name.json" \
        > "$RESULTS_DIR/$name.log" 2>&1
      status=$?
      grep -E "episodes: |episodes in " "$RESULTS_DIR/$name.log" || true
      [[ $status -ne 0 ]] && echo "FAILED $name (exit $status), see $RESULTS_DIR/$name.log"
    done
  done
done
echo "all done $(date +%H:%M:%S)"
