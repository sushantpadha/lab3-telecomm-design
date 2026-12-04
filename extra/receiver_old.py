"""
RECEIVER

The receiver continuously listens to audio and incrementally converts it
into bits. It never records the entire transmission before processing.

Physical layer:

    0 = 500 Hz tone
    1 = 1500 Hz tone

Each bit occupies one 0.5-second slot:

    0.4 s tone + 0.1 s silence

The receiver processes audio in small chunks. Chunks are only used for
tone detection and are NOT individual bits.

The first detected tone establishes the physical symbol clock. After
that, one complete 0.5-second slot produces exactly one decoded bit.

The 0.1-second silence is used only as a symbol-boundary opportunity.
Silence itself is never decoded as a bit.

Protocol:

    IDLE
      -> detect SOF
      -> READ_SEQ
      -> READ_SIZE
      -> READ_PAYLOAD
      -> HAMMING_VALIDATE
      -> SEND_ACK
      -> IDLE

SOF:

    101010101110

After SOF, the frame contains:

    SEQ (1 bit)
    SIZE (5 bits)
    PAYLOAD (Hamming codeword)

The SIZE field gives the exact number of payload bits. Trailing silence
is therefore not used to determine the end of the payload.

The sender bit-stuffs the data after SOF. Whenever the transmitted
data contains:

    10101010111

an additional 1 is inserted. The receiver removes that inserted bit
before interpreting SEQ, SIZE, and PAYLOAD.

SEQ is used for ARQ. The receiver maintains the sequence number of the
next frame it expects.

If the expected SEQ is received and the Hamming code is valid, the
message is delivered and the receiver advances its expected SEQ.

If the previous SEQ is received again, it is a duplicate caused by a
lost ACK. The receiver does not deliver the message again, but resends
the ACK.

If the payload is incomplete, malformed, or fails Hamming validation,
no ACK is sent.

After a valid frame, the receiver waits for the 2-second EOF period and
then sends:

    ACK = 10<SEQ>

The ACK uses the same 0.4-second tone + 0.1-second silence physical
format.
"""

import numpy as np
import sounddevice as sd
from collections import deque


# ============================================================
# Terminal colors
# ============================================================

RESET = "\033[0m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"
BOLD = "\033[1m"


# ============================================================
# Physical-layer parameters
# ============================================================

LOW_FREQ = 500
HIGH_FREQ = 1500
SAMPLE_RATE = 44100

SYMBOL_ON = 0.4
SYMBOL_OFF = 0.1
SYMBOL_PERIOD = SYMBOL_ON + SYMBOL_OFF

POST_SILENCE = 2.0

CHUNK_DURATION = 0.02
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

FREQ_TOLERANCE = 80
ENERGY_THRESHOLD = 0.005
TONE_RATIO_THRESHOLD = 2.0

SOF = "101010101110"
STUFF_PATTERN = "10101010111"

MIN_TONE_DURATION = 0.25
MAX_TONE_DURATION = 0.55
MIN_SILENCE_DURATION = 0.05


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

    print(
        f"HAMMING | codeword={codeword} | "
        f"syndrome={syndrome:05b} ({syndrome})"
    )

    if syndrome == 0:
        print("HAMMING | no error detected")

    elif syndrome <= n:
        print(
            f"{YELLOW}"
            f"HAMMING | 1-bit error at position {syndrome}"
            f"{RESET}"
        )

        bits[syndrome] ^= 1

        print(
            f"{YELLOW}"
            f"HAMMING | corrected position={syndrome}"
            f"{RESET}"
        )

    else:
        print(
            f"{RED}"
            f"HAMMING | invalid syndrome {syndrome}; frame rejected"
            f"{RESET}"
        )
        return None

    # Recheck all parity constraints after correction.
    p = 1

    while p <= n:
        parity = 0

        for pos in range(1, n + 1):
            if pos & p:
                parity ^= bits[pos]

        if parity:
            print(
                f"{RED}HAMMING | validation FAILED{RESET}"
            )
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

    print(
        f"HAMMING | corrected={corrected} | message={message}"
    )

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
        self.current_tone = None
        self.tone_votes = []
        self.silence_chunks = 0

        # SOF detection
        self.sof_bits = deque(maxlen=len(SOF))

        # Current frame
        self.bits = []
        self.size = None
        self.received_seq = None

        # ARQ
        self.expected_seq = 0

        # Bit stuffing
        self.skip_stuffed_bit = False

    # ========================================================
    # State
    # ========================================================

    def transition(self, new_state):
        if self.state != new_state:
            print(
                f"{BOLD}{MAGENTA}"
                f"STATE: {self.state} -> {new_state}"
                f"{RESET}"
            )

        self.state = new_state

    # ========================================================
    # Audio processing
    # ========================================================

        # ========================================================
    # Audio processing
    # ========================================================

    def process_chunk(self, chunk):
        detected = detect_tone(chunk)

        if not self.synced:
            if detected is not None:
                self.synced = True
                self.current_tone = detected
                self.tone_votes = [detected]
                self.silence_chunks = 0

                print(
                    f"{CYAN}"
                    f"SYNC: first tone detected = {detected}"
                    f"{RESET}"
                )

            return

        self.process_synced_chunk(detected)

    def process_synced_chunk(self, detected):
        if detected is not None:
            if self.current_tone is None:
                self.current_tone = detected
                self.tone_votes = [detected]
                self.silence_chunks = 0
                return

            self.tone_votes.append(detected)
            self.silence_chunks = 0
            return

        if self.current_tone is None:
            return

        self.silence_chunks += 1

        silence_duration = (
            self.silence_chunks * CHUNK_DURATION
        )

        if silence_duration >= MIN_SILENCE_DURATION:
            self.finish_tone()

            self.current_tone = None
            self.tone_votes = []
            self.silence_chunks = 0

    # ========================================================
    # Complete one physical symbol
    # ========================================================

    def finish_tone(self):
        if not self.tone_votes:
            return

        zeros = self.tone_votes.count("0")
        ones = self.tone_votes.count("1")

        bit = "1" if ones > zeros else "0"

        duration = len(self.tone_votes) * CHUNK_DURATION

        if duration < MIN_TONE_DURATION:
            print(
                f"{YELLOW}"
                f"SHORT TONE: {duration:.2f}s -> ignored"
                f"{RESET}"
            )
            return

        if duration > MAX_TONE_DURATION:
            print(
                f"{YELLOW}"
                f"LONG TONE: {duration:.2f}s -> decoding anyway"
                f"{RESET}"
            )

        print(
            f"BIT={bit} | "
            f"tone={duration:.2f}s | "
            f"votes 0:{zeros} 1:{ones} | "
            f"state={self.state}"
        )

        self.process_decoded_bit(bit)

    # ========================================================
    # Physical slot -> logical bit
    # ========================================================

    def finish_slot(self):
        if not self.slot_votes:
            print(
                f"{RED}"
                f"SLOT: no tone evidence -> lost sync"
                f"{RESET}"
            )

            self.synced = False
            return

        zeros = self.slot_votes.count("0")
        ones = self.slot_votes.count("1")

        bit = "1" if ones > zeros else "0"

        print(
            f"BIT={bit} | votes 0:{zeros} 1:{ones} | "
            f"state={self.state}"
        )

        #self.process_physical_bit(bit)
        self.process_decoded_bit(bit)

    # ========================================================
    # Protocol state machine
    # ========================================================

    def process_payload_bit(self, bit):
        if self.skip_stuffed_bit:
            self.skip_stuffed_bit = False
            print(f"{CYAN}STUFFED BIT REMOVED: {bit}{RESET}")
            return

        self.unstuff_pattern += bit

        if self.unstuff_pattern.endswith("10101010111"):
            self.skip_stuffed_bit = True

        self.read_payload(bit)

    def process_decoded_bit(self, bit):
        if self.state == "IDLE":
            self.search_sof(bit)

        elif self.state == "READ_SEQ":
            self.read_seq(bit)

        elif self.state == "READ_SIZE":
            self.read_size(bit)

        elif self.state == "READ_PAYLOAD":
            self.process_payload_bit(bit)

    # ========================================================
    # SOF
    # ========================================================

    def search_sof(self, bit):
        self.sof_bits.append(bit)

        candidate = "".join(
            self.sof_bits
        )

        print(f"SOF={candidate}")

        if candidate != SOF:
            return

        print(
            f"{BOLD}{GREEN}*** SOF DETECTED: {SOF} ***{RESET}"
        )

        self.sof_bits.clear()
        self.bits = []
        self.unstuff_pattern = ""
        self.skip_stuffed_bit = False
        self.transition("READ_SEQ")

    # ========================================================
    # SEQ
    # ========================================================

    def read_seq(self, bit):
        self.received_seq = int(bit)

        print(
            f"{BOLD}{GREEN}"
            f"SEQ RECEIVED: {self.received_seq}"
            f"{RESET}"
        )

        self.bits = []
        self.transition("READ_SIZE")

    # ========================================================
    # SIZE
    # ========================================================

    def read_size(self, bit):
        self.bits.append(bit)

        print(
            f"SIZE={''.join(self.bits)} | "
            f"{len(self.bits)}/5"
        )

        if len(self.bits) != 5:
            return

        self.size = int(
            "".join(self.bits),
            2
        )

        print(
            f"{BOLD}{GREEN}"
            f"SIZE RECEIVED: {self.size} bits"
            f"{RESET}"
        )

        self.bits = []

        if self.size <= 0:
            print(
                f"{RED}"
                f"Invalid payload size. NO ACK."
                f"{RESET}"
            )
            self.reset()
            return

        self.transition("READ_PAYLOAD")

    # ========================================================
    # Payload
    # ========================================================

    def read_payload(self, bit):
        self.bits.append(bit)

        print(
            f"PAYLOAD={''.join(self.bits)} | "
            f"{len(self.bits)}/{self.size}"
        )

        if len(self.bits) != self.size:
            return

        payload = "".join(self.bits)

        print(
            f"{BOLD}{GREEN}"
            f"*** FULL FRAME RECEIVED ***"
            f"{RESET}"
        )

        print(
            f"{BOLD}{GREEN}"
            f"SEQ={self.received_seq} | "
            f"CODEWORD={payload}"
            f"{RESET}"
        )

        self.transition("HAMMING_VALIDATE")

        self.validate_payload(payload)

    # ========================================================
    # Hamming + ARQ validation
    # ========================================================

    def validate_payload(self, payload):
        message = hamming_decode(payload)

        if message is None:
            print(
                f"{RED}"
                f"FRAME REJECTED — NO ACK SENT"
                f"{RESET}"
            )

            self.reset()
            return

        print(
            f"{BOLD}{GREEN}"
            f"*** HAMMING VALID — MESSAGE: {message} ***"
            f"{RESET}"
        )

        if self.received_seq == self.expected_seq:
            print(
                f"{BOLD}{GREEN}"
                f"SEQ {self.received_seq} = EXPECTED — "
                f"DELIVERING MESSAGE"
                f"{RESET}"
            )

            self.expected_seq ^= 1

            self.transition("SEND_ACK")

            print(
                f"{BOLD}{CYAN}"
                f"EOF: waiting {POST_SILENCE:.1f}s before ACK"
                f"{RESET}"
            )

            self.send_ack(
                self.received_seq
            )

        elif self.received_seq == (
            self.expected_seq ^ 1
        ):
            print(
                f"{YELLOW}"
                f"*** DUPLICATE FRAME: "
                f"SEQ {self.received_seq} ***"
                f"{RESET}"
            )

            print(
                f"{YELLOW}"
                f"Message already delivered — "
                f"resending ACK"
                f"{RESET}"
            )

            self.transition("SEND_ACK")

            print(
                f"{BOLD}{CYAN}"
                f"EOF: waiting {POST_SILENCE:.1f}s before ACK"
                f"{RESET}"
            )

            self.send_ack(
                self.received_seq
            )

        else:
            print(
                f"{RED}"
                f"Invalid SEQ {self.received_seq}. "
                f"Expected {self.expected_seq}. NO ACK."
                f"{RESET}"
            )

            self.reset()

    # ========================================================
    # ACK
    # ========================================================

    def send_ack(self, seq):
        print(
            f"{BOLD}{CYAN}"
            f"*** SENDING ACK: 10{seq} ***"
            f"{RESET}"
        )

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

        eof = np.zeros(
            int(POST_SILENCE * SAMPLE_RATE),
            dtype=np.float32
        )

        seq_tone = (
            high if seq == 1 else low
        )

        audio = np.concatenate(
            [
                eof,

                high,
                silence,

                low,
                silence,

                seq_tone,
                silence
            ]
        )

        sd.play(
            audio,
            SAMPLE_RATE
        )

        sd.wait()

        print(
            f"{BOLD}{CYAN}"
            f"*** ACK SENT: 10{seq} ***"
            f"{RESET}"
        )

        self.reset()

    # ========================================================
    # Reset
    # ========================================================

    def reset(self):
        print(
            f"{MAGENTA}"
            f"RESET -> IDLE"
            f"{RESET}"
        )

        self.state = "IDLE"

        self.synced = False
        self.current_tone = None
        self.tone_votes = []
        self.silence_chunks = 0

        self.sof_bits.clear()

        self.bits = []
        self.size = None
        self.received_seq = None

        self.skip_stuffed_bit = False


# ============================================================
# Main
# ============================================================

def main():
    receiver = Receiver()

    print(
        f"{BOLD}{CYAN}"
        f"AUDIO PROTOCOL RECEIVER"
        f"{RESET}"
    )

    print(f"LOW FREQ      = {LOW_FREQ} Hz")
    print(f"HIGH FREQ     = {HIGH_FREQ} Hz")
    print(f"SYMBOL ON     = {SYMBOL_ON}s")
    print(f"SYMBOL OFF    = {SYMBOL_OFF}s")
    print(f"SYMBOL PERIOD = {SYMBOL_PERIOD}s")
    print(f"EOF           = {POST_SILENCE}s")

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