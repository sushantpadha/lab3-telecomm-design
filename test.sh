#!/bin/bash

if [ -z "$2" ]; then
    echo "Usage: $0 {kitty|gnome} <test_number>"
    exit 1
fi

TERMINAL="$1"
TEST="$2"

INPUT="tests/input${TEST}.txt"
OUTPUT="tests/output${TEST}.txt"

if [ ! -f "$INPUT" ]; then
    echo "Input file not found: $INPUT"
    exit 1
fi

case "$TERMINAL" in
    kitty)
        kitty @ launch --type=window --cwd=current \
            bash -c "python3 -u receiver.py | tee '$OUTPUT'; exec bash"

        sleep 1

        kitty @ launch --location=vsplit --cwd=current \
            bash -c "python3 -u sender.py < '$INPUT'; exec bash"
        ;;

    gnome)
        gnome-terminal -- bash -c \
            "python3 -u receiver.py | tee '$OUTPUT'; exec bash"

        sleep 1

        gnome-terminal -- bash -c \
            "python3 -u sender.py < '$INPUT'; exec bash"
        ;;

    *)
        echo "Usage: $0 {kitty|gnome} <test_number>"
        exit 1
        ;;
esac