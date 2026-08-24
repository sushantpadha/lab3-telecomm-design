import numpy as np
import sounddevice as sd
from collections import deque

LOW_FREQ = 500
HIGH_FREQ = 1500
SAMPLE_RATE = 44100

SYMBOL_ON = 0.4
SYMBOL_OFF = 0.1

CHUNK_DURATION = 0.05
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

FREQ_TOLERANCE = 80
ENERGY_THRESHOLD = 0.005
TONE_RATIO_THRESHOLD = 2.0

MIN_TONE_DURATION = 0.25
MAX_TONE_DURATION = 0.55
MIN_SILENCE_DURATION = 0.05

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

    p = 1
    while p <= n:
        parity = 0

        for pos in range(1, n + 1):
            if pos & p:
                parity ^= bits[pos]

        if parity:
            print("Hamming validation FAILED.")
            return None

        p <<= 1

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

        self.current_tone = None
        self.tone_chunks = 0
        self.silence_chunks = 0

        self.bits = []
        self.size = None
        self.payload = ""

    def transition(self, new_state):
        print(f"\nSTATE: {self.state} -> {new_state}")
        self.state = new_state

    def process_chunk(self, chunk):
        tone = detect_tone(chunk)

        self.history.append(tone)

        if tone is not None:
            self.process_tone(tone)
        else:
            self.process_silence()

    def process_tone(self, tone):
        if self.current_tone is None:
            self.current_tone = tone
            self.tone_chunks = 1
            self.silence_chunks = 0
            return

        if tone == self.current_tone:
            self.tone_chunks += 1
            self.silence_chunks = 0
            return

        self.finish_symbol()

        self.current_tone = tone
        self.tone_chunks = 1
        self.silence_chunks = 0

    def process_silence(self):
        if self.current_tone is None:
            return

        self.silence_chunks += 1

        silence_duration = (
            self.silence_chunks * CHUNK_DURATION
        )

        if silence_duration >= MIN_SILENCE_DURATION:
            self.finish_symbol()

    def finish_symbol(self):
        if self.current_tone is None:
            return

        tone_duration = (
            self.tone_chunks * CHUNK_DURATION
        )

        bit = self.current_tone

        self.current_tone = None
        self.tone_chunks = 0
        self.silence_chunks = 0

        if tone_duration < MIN_TONE_DURATION:
            return

        if tone_duration > MAX_TONE_DURATION:
            print(
                f"Ignoring long tone: "
                f"{tone_duration:.2f}s"
            )
            return

        self.process_bit(bit, tone_duration)

    def process_bit(self, bit, duration):
        print(
            f"STATE={self.state:20s} "
            f"READ BIT={bit} "
            f"TONE={duration:.2f}s"
        )

        if self.state == "IDLE":
            self.process_sof_bit(bit)

        elif self.state == "READ_SIZE":
            self.bits.append(bit)

            print(
                f"SIZE BITS: "
                f"{''.join(self.bits)}"
            )

            if len(self.bits) == 5:
                self.size = int(
                    "".join(self.bits),
                    2,
                )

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
            self.bits.append(bit)

            print(
                f"PAYLOAD BITS: "
                f"{''.join(self.bits)}"
            )

            if len(self.bits) == self.size:
                self.payload = "".join(self.bits)

                print(
                    f"\nCOMPLETE PAYLOAD: "
                    f"{self.payload}"
                )

                self.transition(
                    "HAMMING_VALIDATE"
                )

                self.process_payload()

    def process_sof_bit(self, bit):
        self.bits.append(bit)

        if len(self.bits) > len(SOF):
            self.bits.pop(0)

        candidate = "".join(self.bits)

        print(f"SOF SEARCH: {candidate}")

        if candidate == SOF:
            print("\n================================")
            print("SOF DETECTED")
            print(f"SOF: {SOF}")
            print("================================")

            self.bits = []
            self.transition("READ_SIZE")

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

        n = int(SAMPLE_RATE * SYMBOL_ON)
        t = np.arange(n) / SAMPLE_RATE

        low = (
            0.25
            * np.sin(2 * np.pi * LOW_FREQ * t)
        ).astype(np.float32)

        high = (
            0.25
            * np.sin(2 * np.pi * HIGH_FREQ * t)
        ).astype(np.float32)

        silence = np.zeros(
            int(SYMBOL_OFF * SAMPLE_RATE),
            dtype=np.float32,
        )

        audio = np.concatenate([
            low,
            silence,
            high,
            silence,
        ])

        sd.play(audio, SAMPLE_RATE)
        sd.wait()

        print("ACK SENT.")

        self.reset()

    def reset(self):
        print("\nSTATE: -> IDLE\n")

        self.state = "IDLE"
        self.history.clear()

        self.current_tone = None
        self.tone_chunks = 0
        self.silence_chunks = 0

        self.bits = []
        self.size = None
        self.payload = ""


def main():
    receiver = Receiver()

    print("================================")
    print("AUDIO PROTOCOL RECEIVER")
    print("================================")
    print(f"LOW       = {LOW_FREQ} Hz")
    print(f"HIGH      = {HIGH_FREQ} Hz")
    print(f"SYMBOL ON = {SYMBOL_ON}s")
    print(f"SYMBOL OFF= {SYMBOL_OFF}s")
    print("\nListening...\n")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=CHUNK_SIZE,
    ) as stream:

        while True:
            chunk, overflowed = stream.read(
                CHUNK_SIZE
            )

            if overflowed:
                print(
                    "WARNING: audio input overflow"
                )

            receiver.process_chunk(chunk[:, 0])


if __name__ == "__main__":
    main()
