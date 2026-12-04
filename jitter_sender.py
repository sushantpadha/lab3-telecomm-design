"""
JITTER SENDER (drift-only)

Same protocol/frame logic as sender.py (bit stuffing, Hamming encode,
SOF, ACK listening). The only change: bit boundary timing can drift --
i.e. every so often, the silence gap between two bits is nudged off
by a bit, simulating the sender's clock slipping relative to the
receiver's assumed timing. This is NOT a constant offset and NOT a
smooth per-bit ramp -- it's an occasional, discrete shift, which is
what "drift" means for this test: the clock doesn't stay put, it
slips now and then.

--drift-ms D
    Size of each drift event, in milliseconds. When a drift event
    fires on bit i, that bit's silence gap becomes:
        SYMBOL_OFF + D/1000  (if direction is +)
        SYMBOL_OFF - D/1000  (if direction is -)
    and every bit AFTER it inherits that same shifted gap (since a
    real clock slip doesn't un-slip on its own) until the next drift
    event fires.

--drift-every-n-bits N
    A drift event fires every N bits (deterministic spacing, so you
    can reproduce/compare runs). E.g. N=5 means bits 5, 10, 15, ...
    each apply one more drift step.

--drift-direction {plus,minus,alternate}
    plus     : every drift event adds D ms (gap keeps growing)
    minus    : every drift event subtracts D ms (gap keeps shrinking)
    alternate: drift events alternate +D, -D, +D, -D... (gap wobbles
               around the nominal value rather than running away)

Usage (mirrors sender.py, reads the same stdin script via test.sh):

    python3 jitter_sender.py --drift-ms 20 --drift-every-n-bits 5 --drift-direction alternate < input1.txt
"""

import argparse
import time
import sys
import numpy as np
import sounddevice as sd

# ============================================================
# Physical-layer parameters (identical to sender.py)
# ============================================================

LOW_FREQ = 500
HIGH_FREQ = 1500
SAMPLE_RATE = 44100

SYMBOL_ON = 0.4
SYMBOL_OFF = 0.1
SYMBOL_PERIOD = SYMBOL_ON + SYMBOL_OFF

PRE_SILENCE = 2.0
POST_SILENCE = 2.0
ACK_TIMEOUT = 4.0

AMPLITUDE = 0.25

SOF = "101010101110"

## utils
RESET = "\033[0m"
GREEN = "\033[92m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
BOLD = "\033[1m"


def color_codeword(codeword, error_index=-1):
    parts = []
    for i, bit in enumerate(codeword):
        pos = i + 1
        color = GREEN if (pos & (pos - 1)) else CYAN
        if i == error_index:
            color = YELLOW
        parts.append(f"{color}{bit}{RESET}")
    return "".join(parts)


def bit_stuff(bits):
    stuffed = ""
    stuffed_indices = []
    for bit in bits:
        stuffed += bit
        if stuffed.endswith("10101010111"):
            stuffed += "1"
            stuffed_indices.append(len(stuffed) - 1)
    return stuffed, stuffed_indices


def color_frame(seq, size, codeword, error_index=-1):
    frame_data = seq + size + codeword
    stuffed_data, stuffed_indices = bit_stuff(frame_data)
    result = f"{BOLD}{SOF}{RESET}"
    codeword_start = len(seq) + len(size)
    codeword_pos = 0
    for i, bit in enumerate(stuffed_data):
        if i in stuffed_indices:
            result += f"{BLUE}{bit}{RESET}"
            continue
        if i >= codeword_start:
            pos = codeword_pos + 1
            color = GREEN if (pos & (pos - 1)) else CYAN
            if codeword_pos == error_index:
                color = YELLOW
            result += f"{color}{bit}{RESET}"
            codeword_pos += 1
        else:
            result += bit
    return result


# ============================================================
# Hamming code (identical to sender.py)
# ============================================================

def hamming_encode(message):
    m = len(message)
    k = 0
    while 2 ** k < m + k + 1:
        k += 1
    n = m + k
    codeword = [0] * (n + 1)
    j = 0
    for pos in range(1, n + 1):
        if pos & (pos - 1):
            codeword[pos] = int(message[j])
            j += 1
    for p in [1 << i for i in range(k)]:
        parity = 0
        for pos in range(1, n + 1):
            if pos & p:
                parity ^= codeword[pos]
        codeword[p] = parity
    return "".join(map(str, codeword[1:]))


def message_index_to_codeword_position(message_index):
    message_pos = 0
    for codeword_pos in range(1, 26):
        if codeword_pos & (codeword_pos - 1):
            if message_pos == message_index:
                return codeword_pos
            message_pos += 1
    return 0


def build_frame(message, error_index, seq):
    original_codeword = hamming_encode(message)
    codeword = original_codeword

    if error_index != -1:
        codeword_list = list(codeword)
        codeword_list[error_index] = "1" if codeword_list[error_index] == "0" else "0"
        codeword = "".join(codeword_list)

    size = f"{len(codeword):05b}"
    frame_data = f"{seq}{size}{codeword}"
    stuffed_data, stuffed_indices = bit_stuff(frame_data)
    frame = SOF + stuffed_data

    print()
    print("==================================================")
    print(f"Message           : {message}")
    print(f"Original codeword : {color_codeword(original_codeword)}")
    if error_index == -1:
        print("Injected error    : none")
    else:
        print(f"Injected error    : codeword position {error_index + 1}")
        print(f"Corrupted codeword: {color_codeword(codeword, error_index)}")
    print(f"SEQ               : {seq}")
    print(f"Size              : {size} ({len(codeword)} bits)")
    print(f"SOF               : {SOF}")
    print(f"FRAME             : {color_frame(str(seq), size, codeword, error_index)}")
    print("==================================================")
    print()

    return frame


# ============================================================
# Audio generation -- DRIFT ONLY
# ============================================================

def make_tone(freq, duration=SYMBOL_ON):
    n = int(SAMPLE_RATE * duration)
    t = np.arange(n) / SAMPLE_RATE
    return (AMPLITUDE * np.sin(2 * np.pi * freq * t)).astype(np.float32)


LOW_TONE = make_tone(LOW_FREQ)
HIGH_TONE = make_tone(HIGH_FREQ)


def silence_samples(duration_s):
    duration_s = max(0.0, duration_s)  # never go negative
    return np.zeros(int(SAMPLE_RATE * duration_s), dtype=np.float32)


def compute_drifted_gaps(num_bits, drift_ms, every_n_bits, direction):
    """Return a list of silence-gap durations (seconds), one per bit,
    implementing occasional discrete drift events rather than a smooth
    per-bit ramp.

    Every `every_n_bits` bits (i.e. after bit index every_n_bits-1,
    2*every_n_bits-1, ...), a drift STEP is applied. The step's sign
    depends on `direction`:
        plus      -> always +drift_ms
        minus     -> always -drift_ms
        alternate -> +drift_ms, -drift_ms, +drift_ms, ... (toggles
                     each time a drift event fires)

    Once a step is applied, it persists (added to a running total)
    for all subsequent bits -- a clock slip doesn't undo itself --
    until the next drift event fires and shifts it again.
    """
    gaps = []
    running_offset_ms = 0.0
    drift_event_count = 0

    for i in range(num_bits):
        # Check if a drift event fires AFTER this bit (i.e. affects the
        # gap that follows it). We apply it before appending bit i's
        # gap if (i+1) is a multiple of every_n_bits -- meaning "every
        # N bits, the clock slips again."
        if every_n_bits > 0 and (i + 1) % every_n_bits == 0:
            if direction == "plus":
                step = drift_ms
            elif direction == "minus":
                step = -drift_ms
            else:  # alternate
                step = drift_ms if drift_event_count % 2 == 0 else -drift_ms
            running_offset_ms += step
            drift_event_count += 1

        gap_s = SYMBOL_OFF + running_offset_ms / 1000.0
        gaps.append(gap_s)

    return gaps


def send_frame_drifted(frame, drift_ms, every_n_bits, direction):
    silence_before = silence_samples(PRE_SILENCE)
    silence_after = silence_samples(POST_SILENCE)

    gaps = compute_drifted_gaps(len(frame), drift_ms, every_n_bits, direction)

    audio = [silence_before]
    for bit, gap_s in zip(frame, gaps):
        audio.append(HIGH_TONE if bit == "1" else LOW_TONE)
        audio.append(silence_samples(gap_s))

    audio.append(silence_after)
    audio = np.concatenate(audio)

    drift_events = [i for i in range(len(frame)) if every_n_bits > 0 and (i + 1) % every_n_bits == 0]

    print(f"Transmitting DRIFTED frame "
          f"(drift_ms={drift_ms}, every_n_bits={every_n_bits}, direction={direction}):")
    print(frame)
    print(f"Drift events at bit indices: {drift_events}")
    print(f"Gap sequence (ms), first 10: {[round(g*1000,1) for g in gaps[:10]]}")
    print(f"Gap sequence (ms), last 5  : {[round(g*1000,1) for g in gaps[-5:]]}")

    sd.play(audio, SAMPLE_RATE)
    sd.wait()

    print("Transmission complete.")


# ============================================================
# ACK detection (identical to sender.py)
# ============================================================

CHUNK_DURATION = 0.02
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

FREQ_TOLERANCE = 80
ENERGY_THRESHOLD = 0.005
TONE_RATIO_THRESHOLD = 2.0


def detect_tone(samples):
    window = np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)

    low_band = np.abs(freqs - LOW_FREQ) <= FREQ_TOLERANCE
    high_band = np.abs(freqs - HIGH_FREQ) <= FREQ_TOLERANCE

    low_power = np.max(spectrum[low_band])
    high_power = np.max(spectrum[high_band])
    energy = np.sqrt(np.mean(samples ** 2))

    if energy < ENERGY_THRESHOLD:
        return None
    if low_power > TONE_RATIO_THRESHOLD * high_power:
        return "0"
    if high_power > TONE_RATIO_THRESHOLD * low_power:
        return "1"
    return None


def listen_for_ack(timeout=ACK_TIMEOUT, expected_seq=0):
    print("Listening for audio ACK...")
    listen_for_ack._ack_bits = ""

    start_time = time.monotonic()
    synced = False
    slot_start = 0
    sample_clock = 0
    slot_votes = []

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=CHUNK_SIZE
    ) as stream:

        while time.monotonic() - start_time < timeout:
            chunk, overflowed = stream.read(CHUNK_SIZE)
            if overflowed:
                print("WARNING: input overflow")

            chunk = chunk[:, 0]
            detected = detect_tone(chunk)
            chunk_start = sample_clock
            sample_clock += len(chunk)

            if not synced:
                if detected is not None:
                    synced = True
                    slot_start = chunk_start
                    slot_votes = [detected]
                    print(f"ACK tone detected: {detected}")
                continue

            slot_length = int(SYMBOL_PERIOD * SAMPLE_RATE)

            while chunk_start >= (slot_start + slot_length):
                if slot_votes:
                    zeros = slot_votes.count("0")
                    ones = slot_votes.count("1")
                    bit = "1" if ones > zeros else "0"
                    print(f"ACK SLOT | 0={zeros} | 1={ones} | bit={bit}")

                    listen_for_ack._ack_bits += bit

                    if len(listen_for_ack._ack_bits) >= 3:
                        ack = listen_for_ack._ack_bits[:3]
                        listen_for_ack._ack_bits = ""
                        expected_ack = "10" + str(expected_seq)
                        if ack == expected_ack:
                            print(f"*** AUDIO ACK RECEIVED: {ack} ***")
                            return True

                slot_start += slot_length
                slot_votes = []

            offset = chunk_start - slot_start
            slot_time = offset / SAMPLE_RATE
            if slot_time < SYMBOL_ON:
                if detected is not None:
                    slot_votes.append(detected)

    listen_for_ack._ack_bits = ""
    print("No valid audio ACK received.")
    return False


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drift-ms", type=float, default=0.0,
                         help="Size of each drift step, in ms")
    parser.add_argument("--drift-every-n-bits", type=int, default=0,
                         help="A drift step fires every N bits (0 = never, no drift)")
    parser.add_argument("--drift-direction", choices=["plus", "minus", "alternate"],
                         default="alternate",
                         help="plus=keeps growing, minus=keeps shrinking, "
                              "alternate=wobbles around nominal (default)")
    parser.add_argument("--auto-ack", action="store_true",
                         help="Skip manual Y/N and audio ACK listening; send once and move on")
    args, _ = parser.parse_known_args()

    interactive = sys.stdin.isatty()

    print("DRIFT-ONLY AUDIO PROTOCOL SENDER")
    print(f"SYMBOL_ON         = {SYMBOL_ON}s")
    print(f"SYMBOL_OFF        = {SYMBOL_OFF}s (nominal)")
    print(f"drift_ms          = {args.drift_ms}")
    print(f"drift_every_n_bits= {args.drift_every_n_bits}")
    print(f"drift_direction   = {args.drift_direction}")

    seq = 0

    while True:
        try:
            num_frames_str = input("\nEnter number of frames to send (or 'q' to quit): ").strip()
            if num_frames_str.lower() == "q":
                break
            num_frames = int(num_frames_str)
        except EOFError:
            print("\nEnd of input stream reached. Exiting.")
            break
        except ValueError:
            print("Invalid input. Defaulting to 2 frames.")
            num_frames = 2

        for frame_idx in range(num_frames):
            print(f"\n--- [FRAME {frame_idx}] ---")

            while True:
                try:
                    message = input(
                        f"[Frame {frame_idx}] Enter message bits (1-20 bits), or 'q' to quit: "
                    ).strip()
                except EOFError:
                    print("\nEnd of input stream reached. Exiting.")
                    return

                if message.lower() == "q":
                    return
                if not message or any(c not in "01" for c in message):
                    print("Invalid input. Enter only 0 and 1.")
                    continue
                if len(message) > 20:
                    print("Message must be at most 20 bits.")
                    continue
                break

            error_index = -1
            while True:
                try:
                    error_input = input(
                        f"[Frame {frame_idx}] Enter MESSAGE bit index to flip (0-{len(message) - 1}), -1 for none: "
                    ).strip()
                except EOFError:
                    print("\nEnd of input stream reached. Exiting.")
                    return
                try:
                    error_index = int(error_input)
                except ValueError:
                    print("Enter an integer.")
                    continue
                if error_index == -1 or (0 <= error_index < len(message)):
                    break
                print(f"Index must be -1 or between 0 and {len(message) - 1}.")

            if error_index != -1:
                codeword_error_index = message_index_to_codeword_position(error_index) - 1
            else:
                codeword_error_index = -1

            frame = build_frame(message, codeword_error_index, seq)
            retransmissions = 0

            while True:
                send_frame_drifted(
                    frame,
                    drift_ms=args.drift_ms,
                    every_n_bits=args.drift_every_n_bits,
                    direction=args.drift_direction,
                )

                if args.auto_ack:
                    print(f"[Frame {frame_idx}] auto-ack: not waiting for ACK, moving on.")
                    seq ^= 1
                    break

                if interactive:
                    try:
                        ack = input(
                            f"[Frame {frame_idx}] Did receiver decode packet correctly? [Y/N]: "
                        ).strip().lower()
                    except EOFError:
                        return
                    if ack == "y":
                        print(f"[Frame {frame_idx}] ACK confirmed manually.")
                        seq ^= 1
                        break
                else:
                    if listen_for_ack(timeout=ACK_TIMEOUT, expected_seq=seq):
                        print(f"[Frame {frame_idx}] ACK 10{seq} confirmed via audio.")
                        seq ^= 1
                        break

                retransmissions += 1
                print(
                    f"[Frame {frame_idx}] No ACK. Retransmitting EXACT SAME frame "
                    f"(retransmission #{retransmissions})."
                )


if __name__ == "__main__":
    main()
