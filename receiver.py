import numpy as np
import sounddevice as sd
from collections import deque

# ============================================================
# Physical-layer parameters
# ============================================================

LOW_FREQ = 500
HIGH_FREQ = 1500
SAMPLE_RATE = 44100

SYMBOL_ON = 0.4
SYMBOL_OFF = 0.1
SYMBOL_PERIOD = SYMBOL_ON + SYMBOL_OFF

CHUNK_DURATION = 0.02
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

FREQ_TOLERANCE = 80
ENERGY_THRESHOLD = 0.005
TONE_RATIO_THRESHOLD = 2.0

# Timing tolerances.
MIN_TONE_DURATION = 0.25
MAX_TONE_DURATION = 0.65
MIN_SILENCE_DURATION = 0.04

SOF = "101010101110"


# ============================================================
# Hamming code
# ============================================================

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

    print()
    print(f"Received codeword : {codeword}")
    print(f"Syndrome           : {syndrome:05b} ({syndrome})")

    if syndrome == 0:
        print("No error detected.")

    elif syndrome <= n:
        print(
            f"1-bit error detected at "
            f"codeword position {syndrome}."
        )

        bits[syndrome] ^= 1

        print(
            f"Corrected position : {syndrome}"
        )

    else:
        print(
            "ERROR: syndrome points outside "
            "the received codeword."
        )
        return None

    # Verify that all parity checks now pass.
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

    print(f"Corrected codeword : {''.join(map(str, bits[1:]))}")
    print(f"Decoded message     : {message}")

    return message


# ============================================================
# Tone detection
# ============================================================

def detect_tone(samples):
    window = np.hanning(len(samples))

    spectrum = np.abs(
        np.fft.rfft(samples * window)
    )

    freqs = np.fft.rfftfreq(
        len(samples),
        1 / SAMPLE_RATE,
    )

    low_band = (
        np.abs(freqs - LOW_FREQ)
        <= FREQ_TOLERANCE
    )

    high_band = (
        np.abs(freqs - HIGH_FREQ)
        <= FREQ_TOLERANCE
    )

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


# ============================================================
# Receiver
# ============================================================

class Receiver:
    MAX_DROPOUT_CHUNKS = 2
    
    def __init__(self):
        self.state = "IDLE"

        # ----------------------------------------------------
        # Physical-layer symbol tracking
        # ----------------------------------------------------

        self.current_tone = None

        self.tone_chunks = 0
        self.silence_chunks = 0

        # ----------------------------------------------------
        # Decoded bit stream
        # ----------------------------------------------------

        self.decoded_bits = deque(
            maxlen=len(SOF)
        )

        # ----------------------------------------------------
        # Frame state
        # ----------------------------------------------------

        self.size = None
        self.payload = ""

        self.bits = []
        
        self.last_detected_tone = None
        self.dropout_chunks = 0

    # ========================================================
    # State machine
    # ========================================================

    def transition(self, new_state):
        print(
            f"\nSTATE: {self.state} -> {new_state}"
        )

        self.state = new_state

    # ============================================================
# Audio processing
# ============================================================

    def process_chunk(self, chunk):
        detected = detect_tone(chunk)

        if detected is not None:
            self.last_detected_tone = detected
            self.dropout_chunks = 0
            self.process_tone(detected)
            return

        if self.current_tone is not None:
            self.dropout_chunks += 1

            if self.dropout_chunks <= self.MAX_DROPOUT_CHUNKS:
                # Brief detector dropout inside a tone.
                # Do NOT treat it as silence.
                self.process_tone(self.current_tone)
                return

        self.dropout_chunks = 0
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

        # A frequency change is a genuine tone transition.
        # Finish the previous symbol before starting the new one.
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

        # Silence is an alignment opportunity.
        #
        # It does NOT mean "the bit is definitely over" immediately.
        # We only accept it as a boundary after the preceding tone
        # has lasted long enough to be a valid symbol.
        tone_duration = (
            self.tone_chunks * CHUNK_DURATION
        )

        if (
            tone_duration >= MIN_TONE_DURATION
            and silence_duration >= MIN_SILENCE_DURATION
        ):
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
                f"Ignoring invalid tone "
                f"({tone_duration:.3f}s)"
            )
            return

        print(
            f"\nPHYSICAL SYMBOL:"
            f" bit={bit}"
            f" tone={tone_duration:.3f}s"
        )

        # Exactly one decoded bit is produced here.
        self.process_decoded_bit(bit)

    # ========================================================
    # Decoded-bit stream
    # ========================================================

    def process_decoded_bit(self, bit):
        print(
            f"DECODED BIT: {bit}    "
            f"STATE={self.state}"
        )

        if self.state == "IDLE":
            self.search_sof(bit)

        elif self.state == "READ_SIZE":
            self.read_size_bit(bit)

        elif self.state == "READ_PAYLOAD":
            self.read_payload_bit(bit)

    # ========================================================
    # SOF detection
    # ========================================================

    def search_sof(self, bit):
        # SOF detection happens ONLY on decoded bits.
        self.decoded_bits.append(bit)

        candidate = "".join(self.decoded_bits)

        print(
            f"SOF SEARCH: {candidate}"
        )

        if candidate == SOF:
            print()
            print("========================================")
            print("SOF DETECTED")
            print(f"SOF = {SOF}")
            print("========================================")

            self.decoded_bits.clear()
            self.bits = []

            self.transition("READ_SIZE")

    # ========================================================
    # Size
    # ========================================================

    def read_size_bit(self, bit):
        self.bits.append(bit)

        print(
            f"SIZE BIT: {bit}    "
            f"SIZE STREAM: {''.join(self.bits)}"
        )

        if len(self.bits) != 5:
            return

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

    # ========================================================
    # Payload
    # ========================================================

    def read_payload_bit(self, bit):
        self.bits.append(bit)

        print(
            f"PAYLOAD BIT: {bit}    "
            f"PAYLOAD: {''.join(self.bits)}"
        )

        if len(self.bits) != self.size:
            return

        self.payload = "".join(self.bits)

        print()
        print(
            f"COMPLETE PAYLOAD: "
            f"{self.payload}"
        )

        self.transition(
            "HAMMING_VALIDATE"
        )

        self.process_payload()

    # ========================================================
    # Hamming validation/correction
    # ========================================================

    def process_payload(self):
        result = hamming_decode(
            self.payload
        )

        if result is None:
            print()
            print("FRAME REJECTED.")
            print("NO ACK SENT.")
            self.reset()
            return

        print(
            f"\nMESSAGE = {result}"
        )

        self.transition("SEND_ACK")

        self.send_ack()

    # ========================================================
    # ACK
    # ========================================================

    def send_ack(self):
        print()
        print("ACK = 10")

        n = int(
            SAMPLE_RATE * SYMBOL_ON
        )

        t = np.arange(n) / SAMPLE_RATE

        low = (
            0.25
            * np.sin(
                2 * np.pi * LOW_FREQ * t
            )
        ).astype(np.float32)

        high = (
            0.25
            * np.sin(
                2 * np.pi * HIGH_FREQ * t
            )
        ).astype(np.float32)

        silence = np.zeros(
            int(
                SYMBOL_OFF
                * SAMPLE_RATE
            ),
            dtype=np.float32,
        )

        # ACK has exactly the same physical
        # symbol structure: tone + silence.
        audio = np.concatenate([
            low,
            silence,
            high,
            silence,
        ])

        sd.play(
            audio,
            SAMPLE_RATE,
        )

        sd.wait()

        print("ACK SENT.")

        self.reset()

    # ========================================================
    # Reset
    # ========================================================

    def reset(self):
        print("\nSTATE: -> IDLE\n")

        self.state = "IDLE"

        self.current_tone = None
        self.tone_chunks = 0
        self.silence_chunks = 0

        self.decoded_bits.clear()

        self.size = None
        self.payload = ""
        self.bits = []


# ============================================================
# Main
# ============================================================

def main():
    receiver = Receiver()

    print("========================================")
    print("AUDIO PROTOCOL RECEIVER")
    print("========================================")
    print(f"LOW FREQ       = {LOW_FREQ} Hz")
    print(f"HIGH FREQ      = {HIGH_FREQ} Hz")
    print(f"SYMBOL ON      = {SYMBOL_ON}s")
    print(f"SYMBOL OFF     = {SYMBOL_OFF}s")
    print(f"SYMBOL PERIOD  = {SYMBOL_PERIOD}s")
    print(f"PROCESS CHUNK  = {CHUNK_DURATION}s")
    print()
    print("Listening...")
    print()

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

            receiver.process_chunk(
                chunk[:, 0]
            )


if __name__ == "__main__":
    main()
