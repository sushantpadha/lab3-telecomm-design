import time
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

PRE_SILENCE = 3.0
POST_SILENCE = 2.0

AMPLITUDE = 0.25

SOF = "101010101110"

## utils
RESET = "\033[0m"
GREEN = "\033[92m"   # message bits
CYAN = "\033[96m"    # Hamming parity bits
YELLOW = "\033[93m"  # injected error

def color_codeword(codeword, error_index=-1):
    parts = []

    for i, bit in enumerate(codeword):
        pos = i + 1

        if pos & (pos - 1):
            color = GREEN
            label = "M"
        else:
            color = CYAN
            label = "H"

        if i == error_index:
            color = YELLOW

        parts.append(
            f"{color}{bit}{RESET}"
        )

    return "".join(parts)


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


def build_frame(message, error_index):
    original_codeword = hamming_encode(message)
    codeword = original_codeword

    if error_index != -1:
        codeword_list = list(codeword)

        codeword_list[error_index] = (
            "1" if codeword_list[error_index] == "0" else "0"
        )

        codeword = "".join(codeword_list)

    size = f"{len(codeword):05b}"

    frame = SOF + size + codeword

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

    print(f"Size              : {size} ({len(codeword)} bits)")
    print(f"SOF               : {SOF}")
    print("Legend            : "
        f"{GREEN}M = message{RESET}, "
        f"{CYAN}H = Hamming parity{RESET}, "
        f"{YELLOW}yellow = error{RESET}")
    print(f"FRAME             : {SOF}{size}{color_codeword(codeword, error_index)}")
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
# Main
# ============================================================

def main():
    print("AUDIO PROTOCOL SENDER")
    print(f"SYMBOL_ON     = {SYMBOL_ON}s")
    print(f"SYMBOL_OFF    = {SYMBOL_OFF}s")
    print(f"SYMBOL_PERIOD = {SYMBOL_PERIOD}s")

    while True:
        message = input(
            "\nEnter message bits (1-20 bits), or 'q' to quit: "
        ).strip()

        if message.lower() == "q":
            break

        if not message or any(c not in "01" for c in message):
            print("Invalid input. Enter only 0 and 1.")
            continue

        if len(message) > 20:
            print("Message must be at most 20 bits.")
            continue

        codeword = hamming_encode(message)

        while True:
            error_index = input(
                f"Enter MESSAGE bit index to flip "
                f"(0-{len(message) - 1}), -1 for none: "
            ).strip()

            try:
                error_index = int(error_index)
            except ValueError:
                print("Enter an integer.")
                continue

            if error_index == -1:
                break

            if 0 <= error_index < len(message):
                break

            print(
                f"Index must be -1 or between "
                f"0 and {len(message) - 1}."
            )
            
        if error_index != -1:
            codeword_error_index = (
                message_index_to_codeword_position(error_index) - 1
            )
        else:
            codeword_error_index = -1

        frame = build_frame(
            message,
            codeword_error_index
        )

        retransmissions = 0

        while True:
            send_frame(frame)

            print("Waiting up to 3 seconds for ACK...")
            time.sleep(3)

            ack = input(
                "Did receiver send ACK? [y/N]: "
            ).strip().lower()

            if ack == "y":
                print("ACK received.")
                break

            retransmissions += 1

            print(
                f"No ACK. Retransmitting EXACT SAME frame "
                f"(retransmission #{retransmissions})."
            )


if __name__ == "__main__":
    main()
