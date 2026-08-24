"""
AUDIO-BASED RELIABLE PROTOCOL RECEIVER

The receiver continuously listens to audio and converts the transmission
into a stream of bits.

Physical layer:
    0 = 500 Hz tone
    1 = 1500 Hz tone

Each bit occupies exactly one 0.5-second slot:

    0.4 s tone + 0.1 s silence

Audio is processed in small 0.02-second chunks. These chunks are only
used for tone detection; they are NOT individual bits.

The receiver initially does not know where the first bit starts. The
first detected tone establishes the start of the physical symbol clock.
After that, the receiver processes one fixed 0.5-second slot at a time.

Within each slot, all detected tones are collected as votes. The
majority frequency determines the decoded bit. A brief detector
dropout therefore does not immediately terminate or create a symbol.

Silence is not decoded as a bit. It is simply the expected OFF portion
of each physical slot.

After physical decoding, the resulting bits are passed to the protocol
state machine.

Protocol:

    IDLE
      -> detect SOF
      -> READ_SIZE
      -> READ_PAYLOAD
      -> HAMMING_VALIDATE
      -> SEND_ACK
      -> IDLE

SOF is:

    101010101110

Once SOF is detected, the next 5 bits specify the payload size. The
receiver then reads exactly that many bits; it does not use trailing
silence to determine the payload length.

The payload is a Hamming-protected codeword. Parity bits are at
positions 1, 2, 4, 8, 16, ... . The syndrome identifies a single
corrupted codeword position. After correction, the parity checks are
performed again and the message bits are extracted.

If Hamming validation fails, no ACK is sent.

If validation succeeds, the receiver sends ACK = 10 using the same
0.4-second tone + 0.1-second silence physical format.
"""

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
SYMBOL_PERIOD = 0.5

CHUNK_DURATION = 0.02
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

FREQ_TOLERANCE = 80
ENERGY_THRESHOLD = 0.005
TONE_RATIO_THRESHOLD = 2.0

SOF = "101010101110"


# ============================================================
# Hamming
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
            f"1-bit error at codeword position {syndrome}"
        )

        bits[syndrome] ^= 1

        print(
            f"Corrected position : {syndrome}"
        )

    else:
        print("Invalid syndrome. Frame rejected.")
        return None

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

    corrected = "".join(
        str(x) for x in bits[1:]
    )

    print(f"Corrected codeword : {corrected}")
    print(f"Decoded message    : {message}")

    return message


# ============================================================
# Tone detector
# ============================================================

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


# ============================================================
# Receiver
# ============================================================

class Receiver:

    def __init__(self):
        self.state = "IDLE"

        # Physical synchronization
        self.synced = False
        self.slot_start = 0
        self.sample_clock = 0

        # Current physical slot
        self.slot_votes = []

        # Logical bit stream
        self.sof_bits = deque(maxlen=len(SOF))

        # Current frame
        self.bits = []
        self.size = None
        self.payload = ""

    # ========================================================
    # State
    # ========================================================

    def transition(self, new_state):
        print(
            f"\nSTATE: {self.state} -> {new_state}"
        )

        self.state = new_state

    # ========================================================
    # Audio
    # ========================================================

    def process_chunk(self, chunk):
        detected = detect_tone(chunk)

        chunk_start = self.sample_clock
        self.sample_clock += len(chunk)

        if not self.synced:
            self.try_initial_sync(
                detected,
                chunk_start
            )
            return

        self.process_synced_chunk(
            detected,
            chunk_start
        )

    def try_initial_sync(self, detected, chunk_start):
        if detected is None:
            return

        print(
            f"\nINITIAL TONE DETECTED: {detected}"
        )

        self.synced = True
        self.slot_start = chunk_start
        self.slot_votes = [detected]

    def process_synced_chunk(self, detected, chunk_start):
        slot_length = int(
            SYMBOL_PERIOD * SAMPLE_RATE
        )

        while chunk_start >= (
            self.slot_start + slot_length
        ):
            self.finish_slot()

            self.slot_start += slot_length
            self.slot_votes = []

        offset = chunk_start - self.slot_start
        slot_time = offset / SAMPLE_RATE

        # Tone is expected during the ON portion.
        if slot_time < SYMBOL_ON:
            if detected is not None:
                self.slot_votes.append(detected)

        # During OFF, we deliberately do nothing.
        # Silence does not create or terminate a bit.

    # ========================================================
    # Complete one physical slot
    # ========================================================

    def finish_slot(self):
        if not self.slot_votes:
            print("\nSLOT: no tone evidence")

            self.synced = False
            return

        zeros = self.slot_votes.count("0")
        ones = self.slot_votes.count("1")

        bit = "1" if ones > zeros else "0"

        print()
        print("========================================")
        print("SLOT COMPLETE")
        print(f"Votes         : 0={zeros}, 1={ones}")
        print(f"Decoded bit   : {bit}")
        print("========================================")

        self.process_decoded_bit(bit)

    # ========================================================
    # Logical bit stream
    # ========================================================

    def process_decoded_bit(self, bit):
        print(f"\nDECODED BIT = {bit}")
        print(f"STATE = {self.state}")

        if self.state == "IDLE":
            self.search_sof(bit)

        elif self.state == "READ_SIZE":
            self.read_size(bit)

        elif self.state == "READ_PAYLOAD":
            self.read_payload(bit)

    # ========================================================
    # SOF
    # ========================================================

    def search_sof(self, bit):
        self.sof_bits.append(bit)

        candidate = "".join(self.sof_bits)

        print(f"SOF SEARCH = {candidate}")

        if candidate == SOF:
            print()
            print("========================================")
            print("SOF DETECTED")
            print(f"SOF = {SOF}")
            print("========================================")

            self.sof_bits.clear()
            self.bits = []

            self.transition("READ_SIZE")

    # ========================================================
    # Size
    # ========================================================

    def read_size(self, bit):
        self.bits.append(bit)

        print(f"SIZE BIT = {bit}")
        print(
            f"SIZE STREAM = {''.join(self.bits)}"
        )

        if len(self.bits) != 5:
            return

        self.size = int(
            "".join(self.bits),
            2
        )

        print(f"\nSIZE = {self.size}")

        self.bits = []

        if self.size <= 0:
            print("Invalid size.")
            self.reset()
            return

        self.transition("READ_PAYLOAD")

    # ========================================================
    # Payload
    # ========================================================

    def read_payload(self, bit):
        self.bits.append(bit)

        print(f"PAYLOAD BIT = {bit}")
        print(
            f"PAYLOAD = {''.join(self.bits)}"
        )

        if len(self.bits) != self.size:
            return

        self.payload = "".join(self.bits)

        print(
            f"\nCOMPLETE PAYLOAD = {self.payload}"
        )

        self.transition("HAMMING_VALIDATE")

        self.validate_payload()

    # ========================================================
    # Hamming
    # ========================================================

    def validate_payload(self):
        message = hamming_decode(
            self.payload
        )

        if message is None:
            print("FRAME REJECTED.")
            print("NO ACK SENT.")

            self.reset()
            return

        print(f"\nMESSAGE = {message}")

        self.transition("SEND_ACK")

        self.send_ack()

    # ========================================================
    # ACK
    # ========================================================

    def send_ack(self):
        print("\nACK = 10")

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
            int(SAMPLE_RATE * SYMBOL_OFF),
            dtype=np.float32
        )

        audio = np.concatenate(
            [
                low,
                silence,
                high,
                silence
            ]
        )

        sd.play(audio, SAMPLE_RATE)
        sd.wait()

        print("ACK SENT.")

        self.reset()

    # ========================================================
    # Reset
    # ========================================================

    def reset(self):
        print("\nSTATE: -> IDLE\n")

        self.state = "IDLE"

        self.synced = False
        self.slot_start = self.sample_clock

        self.slot_votes = []

        self.sof_bits.clear()

        self.bits = []
        self.size = None
        self.payload = ""


# ============================================================
# Main
# ============================================================

def main():
    receiver = Receiver()

    print("========================================")
    print("AUDIO PROTOCOL RECEIVER")
    print("========================================")

    print(f"LOW FREQ      = {LOW_FREQ} Hz")
    print(f"HIGH FREQ     = {HIGH_FREQ} Hz")
    print(f"SYMBOL ON     = {SYMBOL_ON}s")
    print(f"SYMBOL OFF    = {SYMBOL_OFF}s")
    print(f"SYMBOL PERIOD = {SYMBOL_PERIOD}s")

    print()
    print("Listening...")
    print()

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=CHUNK_SIZE
    ) as stream:

        while True:
            chunk, overflowed = stream.read(
                CHUNK_SIZE
            )

            if overflowed:
                print(
                    "WARNING: input overflow"
                )

            receiver.process_chunk(
                chunk[:, 0]
            )


if __name__ == "__main__":
    main()