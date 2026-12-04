#!/bin/bash
#
# JITTER SWEEP DRIVER (drift-only, strictly sequential, single-machine)
#
# Runs ONE (receiver + jittered-sender) pair at a time, fully to
# completion, before starting the next. No parallel terminal windows --
# everything happens in this one script/session, since it's all on one
# laptop and speakers/mic are a shared, single resource.
#
# Per grid point:
#   1. Start recv.py in the BACKGROUND, output tee'd to a log file.
#   2. Wait briefly for it to be listening.
#   3. Run jitter_sender.py in the FOREGROUND (blocks until it's done
#      sending -- this is real audio playback out of your speakers,
#      picked up by your real mic).
#   4. Give the receiver a moment to finish processing tail audio.
#   5. Kill the receiver.
#   6. Grade the log, record result, move to next grid point.
#
# Usage:
#   ./sweep_jitter.sh <test_number> <input_file>
#
# It will PROMPT you (interactively) for the drift grid to sweep --
# just press Enter at each prompt to accept the shown default.

set -e

if [ -z "$2" ]; then
    echo "Usage: $0 <test_number> <input_file>"
    exit 1
fi

TEST="$1"
INPUT="$2"

RECEIVER="recv.py"
JITTER_SENDER="jitter_sender.py"

if [ ! -f "$INPUT" ]; then
    echo "Input file not found: $INPUT"
    exit 1
fi

# ---- Interactive grid input ----
echo "=================================================="
echo "Drift sweep configuration (press Enter for default)"
echo "=================================================="

read -p "Drift step sizes in ms, space-separated [default: 10 20 40]: " DRIFT_MS_INPUT
DRIFT_MS_VALUES=(${DRIFT_MS_INPUT:-10 20 40})

read -p "Drift 'every N bits' values, space-separated [default: 5 10]: " EVERY_N_INPUT
EVERY_N_VALUES=(${EVERY_N_INPUT:-5 10})

read -p "Drift directions to test, space-separated [default: alternate]: " DIRECTIONS_INPUT
DIRECTIONS=(${DIRECTIONS_INPUT:-alternate})

read -p "Seconds to wait after sender finishes before killing receiver [default: 5]: " SETTLE_INPUT
SETTLE_SECONDS="${SETTLE_INPUT:-5}"

echo ""
echo "Grid: drift_ms=${DRIFT_MS_VALUES[*]} | every_n_bits=${EVERY_N_VALUES[*]} | directions=${DIRECTIONS[*]}"
TOTAL=$(( ${#DRIFT_MS_VALUES[@]} * ${#EVERY_N_VALUES[@]} * ${#DIRECTIONS[@]} ))
echo "Total runs: ${TOTAL} (sequential, real playback each -- this will take a while)"
read -p "Press Enter to begin, or Ctrl+C to abort..."

RESULT_DIR="sweep_results/${TEST}"
mkdir -p "$RESULT_DIR"
SUMMARY="${RESULT_DIR}/summary.csv"
echo "drift_ms,every_n_bits,direction,output_file,frames_delivered,frames_valid" > "$SUMMARY"

run_number=0

for drift_ms in "${DRIFT_MS_VALUES[@]}"; do
    for every_n in "${EVERY_N_VALUES[@]}"; do
        for direction in "${DIRECTIONS[@]}"; do

            run_number=$((run_number + 1))
            tag="drift${drift_ms}_every${every_n}_${direction}"
            outfile="${RESULT_DIR}/result_${tag}.txt"

            echo ""
            echo "=================================================="
            echo "RUN ${run_number}/${TOTAL}: drift_ms=${drift_ms} every_n_bits=${every_n} direction=${direction}"
            echo "=================================================="

            # 1. Start receiver in background, logging to outfile.
            python3 -u "$RECEIVER" > "$outfile" 2>&1 &
            RECV_PID=$!

            # 2. Give it a moment to open the input stream.
            sleep 1.5

            # 3. Run sender in FOREGROUND -- blocks until done (real audio).
            echo "Transmitting..."
            python3 -u "$JITTER_SENDER" \
                --drift-ms "$drift_ms" \
                --drift-every-n-bits "$every_n" \
                --drift-direction "$direction" \
                --auto-ack < "$INPUT"

            # 4. Let the receiver finish processing any tail audio
            #    (post-frame silence, final bit classification, etc.)
            echo "Settling for ${SETTLE_SECONDS}s..."
            sleep "$SETTLE_SECONDS"

            # 5. Stop the receiver cleanly before starting the next run,
            #    so only one recv.py is ever touching the mic at a time.
            kill "$RECV_PID" 2>/dev/null || true
            wait "$RECV_PID" 2>/dev/null || true

            # 6. Grade this run.
            delivered=$(grep -c "FULL FRAME RECEIVED" "$outfile" 2>/dev/null || echo 0)
            valid=$(grep -c "FRAME VALID" "$outfile" 2>/dev/null || echo 0)

            echo "${drift_ms},${every_n},${direction},${outfile},${delivered},${valid}" >> "$SUMMARY"
            echo "Result: frames_delivered=${delivered} frames_valid=${valid}"

        done
    done
done

echo ""
echo "=================================================="
echo "Sweep complete. Summary: $SUMMARY"
echo "=================================================="
column -s, -t "$SUMMARY"
