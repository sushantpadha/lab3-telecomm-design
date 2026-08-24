import numpy as np
import sounddevice as sd
from collections import deque

LOW_FREQ = 500
HIGH_FREQ = 1500
SAMPLE_RATE = 44100
SYMBOL_DURATION = 0.5

CHUNK_DURATION = 0.1
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

FREQ_TOLERANCE = 80
ENERGY_THRESHOLD = 0.005
TONE_RATIO_THRESHOLD = 2.0

SOF = "101010101110"


def hamming_decode(codeword):
    bits = [0] + [int(x) for x in codeword]
    n = len(codeword)

    syndrome = 0

    p = 1
    while p <= n:
        parity = 0

        for pos in range(1, n + 1):
            if pos & p:
                parity ^= bits[pos]

        if parity:
            syndrome |= p

        p <<= 1

    print(f"Codeword: {codeword}")
    print(f"Syndrome: {syndrome:05b} ({syndrome})")

    if syndrome > n:
        print("ERROR: syndrome outside codeword.")
        return None

    if syndrome:
        print(f"Correcting bit at position {syndrome}.")
        bits[syndrome] ^= 1
    else:
        print("No error detected.")

    for p in [1 << i for i in range(n.bit_length())]:
        if p > n:
            break

        parity = 0

        for pos in range(1, n + 1):
            if pos & p:
                parity ^= bits[pos]

        if parity:
            print("Hamming validation FAILED.")
            return None

    message = []

    for pos in range(1, n + 1):
        if pos & (pos - 1):
            message.append(str(bits[pos]))

    message = "".join(message)

    print(f"Decoded message: {message}")

    return message


def detect_tone(samples):
    window = np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(
        len(samples),
        1 / SAMPLE_RATE,
    )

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


class Receiver:
    def __init__(self):
        self.state = "IDLE"
        self.history = deque(maxlen=70)

        self.symbol_chunks = []
        self.bits = []

        self.size = None
        self.payload = ""

    def transition(self, new_state):
        print(f"\nSTATE: {self.state} -> {new_state}")
        self.state = new_state

    def process_chunk(self, chunk):
        tone = detect_tone(chunk)

        self.history.append(tone)

        if self.state == "IDLE":
            self.search_sof()

        elif self.state == "READ_SIZE":
            self.read_symbol(tone)

        elif self.state == "READ_PAYLOAD":
            self.read_symbol(tone)

    def search_sof(self):
        history = list(self.history)

        observed = "".join(
            "?" if x is None else x
            for x in history
        )

        pattern = "".join(bit * 5 for bit in SOF)

        if len(observed) < len(pattern):
            return

        for start in range(len(observed) - len(pattern) + 1):
            candidate = observed[
                start:start + len(pattern)
            ]

            if all(
                a == "?" or a == b
                for a, b in zip(candidate, pattern)
            ):
                print("\n================================")
                print("SOF DETECTED")
                print(f"SOF: {SOF}")
                print("================================")

                self.transition("READ_SIZE")

                self.bits = []
                self.symbol_chunks = []

                self.history.clear()
                return

    def read_symbol(self, tone):
        self.symbol_chunks.append(tone)

        if len(self.symbol_chunks) < 5:
            return

        values = [
            x for x in self.symbol_chunks
            if x is not None
        ]

        self.symbol_chunks = []

        if not values:
            print("ERROR: could not decode symbol.")
            self.reset()
            return

        bit = max(set(values), key=values.count)

        self.bits.append(bit)

        print(
            f"STATE={self.state:12s} "
            f"READ BIT={bit} "
            f"bits={' '.join(self.bits)}"
        )

        if self.state == "READ_SIZE":
            if len(self.bits) == 5:
                self.size = int("".join(self.bits), 2)

                print(
                    f"\nSIZE = {self.size} bits"
                )

                self.bits = []

                if self.size <= 0:
                    print("ERROR: invalid size.")
                    self.reset()
                    return

                self.transition("READ_PAYLOAD")

        elif self.state == "READ_PAYLOAD":
            if len(self.bits) == self.size:
                self.payload = "".join(self.bits)

                print(
                    f"\nCOMPLETE PAYLOAD: "
                    f"{self.payload}"
                )

                self.transition("HAMMING_VALIDATE")
                self.process_payload()

    def process_payload(self):
        result = hamming_decode(self.payload)

        if result is None:
            print("Frame rejected.")
            print("NO ACK SENT.")
            self.reset()
            return

        print(f"Message bits: {result}")

        self.transition("SEND_ACK")
        self.send_ack()

    def send_ack(self):
        print("\nACK = 10")

        n = int(SAMPLE_RATE * SYMBOL_DURATION)
        t = np.arange(n) / SAMPLE_RATE

        low = (
            0.25 * np.sin(
                2 * np.pi * LOW_FREQ * t
            )
        ).astype(np.float32)

        high = (
            0.25 * np.sin(
                2 * np.pi * HIGH_FREQ * t
            )
        ).astype(np.float32)

        sd.play(
            np.concatenate([low, high]),
            SAMPLE_RATE,
        )

        sd.wait()

        print("ACK SENT.")

        self.reset()

    def reset(self):
        print("\nSTATE: -> IDLE\n")

        self.state = "IDLE"
        self.history.clear()
        self.symbol_chunks = []
        self.bits = []
        self.size = None
        self.payload = ""


def main():
    receiver = Receiver()

    print("================================")
    print("AUDIO PROTOCOL RECEIVER")
    print("================================")
    print(f"LOW  = {LOW_FREQ} Hz")
    print(f"HIGH = {HIGH_FREQ} Hz")
    print(f"SYMBOL = {SYMBOL_DURATION}s")
    print("\nListening...\n")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=CHUNK_SIZE,
    ) as stream:

        while True:
            chunk, overflowed = stream.read(CHUNK_SIZE)

            if overflowed:
                print("WARNING: audio input overflow")

            receiver.process_chunk(chunk[:, 0])


if __name__ == "__main__":
    main()
