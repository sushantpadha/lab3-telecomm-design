import time
import sys
import numpy as np
import sounddevice as sd

# ============================================================
# Physical-layer parameters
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

        if pos & (pos - 1):
            color = GREEN
        else:
            color = CYAN

        if i == error_index:
            color = YELLOW

        parts.append(
            f"{color}{bit}{RESET}"
        )

    return "".join(parts)


def bit_stuff(bits):
    stuffed = ""
    stuffed_indices = []
    ones = 0

    for bit in bits:
        stuffed += bit

        if bit == "1":
            ones += 1
        else:
            ones = 0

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

            if pos & (pos - 1):
                color = GREEN
            else:
                color = CYAN

            if codeword_pos == error_index:
                color = YELLOW

            result += f"{color}{bit}{RESET}"
            codeword_pos += 1
        else:
            result += bit

    return result


# ============================================================
# Hamming code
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

        codeword_list[error_index] = (
            "1" if codeword_list[error_index] == "0" else "0"
        )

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
        print(
            f"Injected error    : "
            f"codeword position {error_index + 1}"
        )
        print(
            f"Corrupted codeword: "
            f"{color_codeword(codeword, error_index)}"
        )

    print(f"SEQ               : {seq}")
    print(f"Size              : {size} ({len(codeword)} bits)")
    print(f"SOF               : {SOF}")
    print(
        "Legend            : "
        f"{GREEN}M = message{RESET}, "
        f"{CYAN}H = Hamming parity{RESET}, "
        f"{YELLOW}yellow = induced error{RESET}, "
        f"{BLUE}blue = stuffed bit{RESET}, "
        f"{BOLD}bold = SOF{RESET}"
    )
    print(
        f"FRAME             : "
        f"{color_frame(str(seq), size, codeword, error_index)}"
    )
    print("==================================================")
    print()

    return frame


# ============================================================
# Audio generation
# ============================================================

def make_tone(freq):
    n = int(SAMPLE_RATE * SYMBOL_ON)

    t = np.arange(n) / SAMPLE_RATE

    return (
        AMPLITUDE * np.sin(2 * np.pi * freq * t)
    ).astype(np.float32)


LOW_TONE = make_tone(LOW_FREQ)
HIGH_TONE = make_tone(HIGH_FREQ)

SYMBOL_SILENCE = np.zeros(
    int(SAMPLE_RATE * SYMBOL_OFF),
    dtype=np.float32,
)


def send_frame(frame):
    silence_before = np.zeros(
        int(PRE_SILENCE * SAMPLE_RATE),
        dtype=np.float32,
    )

    silence_after = np.zeros(
        int(POST_SILENCE * SAMPLE_RATE),
        dtype=np.float32,
    )

    audio = [silence_before]

    for bit in frame:
        audio.append(
            HIGH_TONE if bit == "1" else LOW_TONE
        )

        audio.append(SYMBOL_SILENCE)

    audio.append(silence_after)

    audio = np.concatenate(audio)

    print("Transmitting exact frame:")
    print(frame)

    sd.play(audio, SAMPLE_RATE)
    sd.wait()

    print("Transmission complete.")


# ============================================================
# ACK detection
# ============================================================

CHUNK_DURATION = 0.02
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

FREQ_TOLERANCE = 80
ENERGY_THRESHOLD = 0.005
TONE_RATIO_THRESHOLD = 2.0


def detect_tone(samples):
    window = np.hanning(len(samples))

    spectrum = np.abs(
        np.fft.rfft(samples * window)
    )

    freqs = np.fft.rfftfreq(
        len(samples),
        1 / SAMPLE_RATE
    )

    low_band = (
        np.abs(freqs - LOW_FREQ)
        <= FREQ_TOLERANCE
    )

    high_band = (
        np.abs(freqs - HIGH_FREQ)
        <= FREQ_TOLERANCE
    )

    low_power = np.max(
        spectrum[low_band]
    )

    high_power = np.max(
        spectrum[high_band]
    )

    energy = np.sqrt(
        np.mean(samples ** 2)
    )

    if energy < ENERGY_THRESHOLD:
        return None

    if low_power > TONE_RATIO_THRESHOLD * high_power:
        return "0"

    if high_power > TONE_RATIO_THRESHOLD * low_power:
        return "1"

    return None


def listen_for_ack(timeout=ACK_TIMEOUT, expected_seq=0):
    print("Listening for audio ACK...")

    # FIX 1: Reset bit buffer on entry so stale noise from past runs doesn't corrupt state
    listen_for_ack._ack_bits = ""

    start_time = time.monotonic()
    synced = False
    slot_start = 0
    sample_clock = 0
    slot_votes = []

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=CHUNK_SIZE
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
    interactive = sys.stdin.isatty()

    print("AUDIO PROTOCOL SENDER")
    print(f"SYMBOL_ON     = {SYMBOL_ON}s")
    print(f"SYMBOL_OFF    = {SYMBOL_OFF}s")
    print(f"SYMBOL_PERIOD = {SYMBOL_PERIOD}s")

    if interactive:
        print("Mode            = INTERACTIVE")
        print("ACK handling    = manual Y/N")
    else:
        print("Mode            = AUTOMATED")
        print("ACK handling    = audio")

    seq = 0
    
    while True:
        # Prompt for number of frames to send in this batch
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

        # Process each frame sequentially
        for frame_idx in range(num_frames):
            print(f"\n--- [FRAME {frame_idx}] ---")

            # 1. Read message bits for current frame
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

            # 2. Read error index for current frame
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
                codeword_error_index = (
                    message_index_to_codeword_position(error_index) - 1
                )
            else:
                codeword_error_index = -1

            # 3. Build & Transmit frame
            frame = build_frame(message, codeword_error_index, seq)
            retransmissions = 0

            while True:
                send_frame(frame)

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
                    if listen_for_ack(
                        timeout=ACK_TIMEOUT,
                        expected_seq=seq
                    ):
                        print(
                            f"[Frame {frame_idx}] "
                            f"ACK 10{seq} confirmed via audio."
                        )

                        seq ^= 1
                        break

                retransmissions += 1
                print(
                    f"[Frame {frame_idx}] No ACK. Retransmitting EXACT SAME frame "
                    f"(retransmission #{retransmissions})."
                )


if __name__ == "__main__":
    main()