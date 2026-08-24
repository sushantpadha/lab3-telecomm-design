import time
import numpy as np
import sounddevice as sd

LOW_FREQ = 500
HIGH_FREQ = 1500
SAMPLE_RATE = 44100

SYMBOL_ON = 0.4
SYMBOL_OFF = 0.1

PRE_SILENCE = 3.0
POST_SILENCE = 2.0

AMPLITUDE = 0.25

SOF = "101010101110"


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


def build_frame(message):
    codeword = hamming_encode(message)
    size = f"{len(codeword):05b}"

    frame = SOF + size + codeword

    print(f"Message : {message}")
    print(f"Size    : {size} ({len(codeword)} bits)")
    print(f"Codeword: {codeword}")
    print(f"SOF     : {SOF}")
    print(f"FRAME   : {frame}")

    return frame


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

    print("\nTransmitting:")
    print(frame)

    sd.play(audio, SAMPLE_RATE)
    sd.wait()

    print("Transmission complete.")


def main():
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

        frame = build_frame(message)

        while True:
            send_frame(frame)

            print("\nWaiting for ACK...")
            time.sleep(3)

            ack = input(
                "Did receiver send ACK? [y/N]: "
            ).strip().lower()

            if ack == "y":
                print("ACK received.")
                break

            print(
                "No ACK. Retransmitting exact same frame."
            )


if __name__ == "__main__":
    main()
