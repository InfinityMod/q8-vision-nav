#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:-teleop}"
shift || true

# A flight needs the graphics chip and the memory: beside Memor the obstacle readings fell from 13 to 3 a second. What it
# was doing stays in runs/room/waiting.txt. The pattern leaves an editor or a search with the file's name in it alone.
pkill -f '^[^ ]*[Pp]ython[^ ]* localization/memor_worker\.py( [^ ]+)*$' || true

case "$MODE" in
  teleop)
    exec python3 mac_teleop.py --config "$SCRIPT_DIR/config.yaml" "$@"
    ;;
  explore)
    # RViz, depth and the room map behind the flying window. The window alone talks to the drone.
    if ! command -v ros2 >/dev/null; then
      echo "NOT STARTED: ros2 was not found. Activate your ROS 2 Jazzy environment first." >&2
      exit 1
    fi
    # With other programs on 9 of 14 cores the window used only 1 in 4 pictures in which the board can be read.
    IDLE="$(top -l 2 -s 3 -n 0 | awk '/CPU usage/ {idle = int($7)} END {print idle}' || true)"
    if [[ -z "${Q8_BUSY_OK:-}" ]] && (( ${IDLE:-100} < 50 )); then
      echo "NOT STARTED: the Mac is too busy, only $IDLE % of the processor is free (50 % needed). Quit first, or start with Q8_BUSY_OK=1:" >&2
      ps -Aro pcpu=,comm= | awk 'NR <= 4 {pcpu = $1; $1 = ""; sub(/.*\//, ""); print "  " pcpu " %  " $0}' >&2
      exit 1
    fi
    set -m  # otherwise bash lets the stack ignore the Ctrl-C signal below
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI="file://$SCRIPT_DIR/cyclonedds_local.xml"
    ROOMS="runs/room"
    mkdir -p "$ROOMS"
    ROOM="$(find "$ROOMS" -maxdepth 1 -name 'room_*.npz' | sort | tail -1)"
    RECORD="" BEFORE="" LIVE_MAP="$([[ -n "$ROOM" ]] && echo false || echo memor)"
    FRESH=false
    TELEOP_ARGS=()
    for ARGUMENT in "$@"; do
      if [[ "$ARGUMENT" == --fresh-memor ]]; then
        FRESH=true
        BEFORE=""
        continue
      fi
      if [[ "$ARGUMENT" == --live-memor ]]; then
        LIVE_MAP="memor"
        TELEOP_ARGS+=(--depth-timeout 0.8)
        BEFORE=""
        continue
      fi
      TELEOP_ARGS+=("$ARGUMENT")
      [[ "$BEFORE" == --record ]] && RECORD="$ARGUMENT"
      [[ "$ARGUMENT" == --record=* ]] && RECORD="${ARGUMENT#*=}"
      BEFORE="$ARGUMENT"
    done
    [[ -n "$RECORD" ]] || { RECORD="runs/hover/$(date +%Y%m%d-%H%M%S)"; TELEOP_ARGS+=(--record "$RECORD"); }
    if [[ "$FRESH" == true ]]; then
      # Keep both the MLX bootstrap and post-flight reconstruction independent of prior rooms.
      LIVE_MAP="memor"
      ROOM=""
      mkdir -p runs/fresh
      ROOMS="$(mktemp -d "runs/fresh/$(date +%Y%m%d-%H%M%S)-XXXXXX")/rooms"
      mkdir -p "$ROOMS"
      echo "Fresh Memor map will be built in $ROOMS"
    fi
    after_flight() {
      kill -INT -- "-$STACK" 2>/dev/null || true
      wait "$STACK" || true
      # Also after --live-memor: saved on its own the live map took the place of a good room, 0.4 m too low.
      if [[ -s "$RECORD/log.csv" ]]; then
        echo "$RECORD" >> "$ROOMS/waiting.txt"
        if [[ ! -x localization/third_party/memor/env/bin/python ]]; then
          echo "The flight waits in $ROOMS/waiting.txt: run localization/install_memor.sh to add it to the room map" >&2
          return
        fi
        # ROS's PYTHONPATH loaded its incompatible OpenCV inside Memor.
        # Close stdin explicitly so backgrounding from a non-interactive shell cannot fail Python init_sys_streams.
        PYTHONPATH= nohup nice -n 10 localization/third_party/memor/env/bin/python localization/memor_worker.py --rooms "$ROOMS" </dev/null >> "$ROOMS/worker.log" 2>&1 &
      fi
    }
    ros2 launch "$SCRIPT_DIR/launch/hasakee_stack.launch.py" "config:=$SCRIPT_DIR/config.yaml" "live_map:=$LIVE_MAP" ${ROOM:+"stored_room:=$ROOM"} > runs/explore.log 2>&1 &
    STACK=$!
    trap after_flight EXIT
    python3 mac_teleop.py --config "$SCRIPT_DIR/config.yaml" --explore --no-depth "${TELEOP_ARGS[@]}"
    ;;
  *)
    echo "Usage: $0 [teleop|explore] [--fresh-memor|--live-memor] [extra args...]" >&2
    exit 1
    ;;
esac
