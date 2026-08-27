"""
RECEIVER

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

Silence is not decoded as a bit. It is simply the expected OFF portion
of each physical slot.

After physical decoding, the resulting bits are passed to the protocol
state machine.

Protocol:

    IDLE
      -> detect SOF
      -> READ_SEQ
      -> READ_SIZE
      -> READ_PAYLOAD
      -> HAMMING_VALIDATE
      -> SEND_ACK
      -> IDLE

SOF is:

    101010101110

SOF, SEQ, and SIZE are NOT bit-stuffed.

Bit stuffing is removed only while reading the payload. The payload
size specifies the number of UNSTUFFED payload bits, so stuffed bits do
not count toward size.

The payload is a Hamming-protected codeword. Parity bits are at
positions 1, 2, 4, 8, 16, ... . The syndrome identifies a single
corrupted codeword position. After correction, the parity checks are
performed again and the message bits are extracted.

If Hamming validation fails, no ACK is sent.

If validation succeeds for the expected sequence number, the message
is delivered and ACK = 10<seq> is sent.

If a valid frame has the previous sequence number, it is a duplicate.
The message is not delivered again, but its ACK is retransmitted.
"""

import numpy as np
import sounddevice as sd
from collections import deque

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
SYMBOL_PERIOD = SYMBOL_OFF + SYMBOL_ON

POST_SILENCE = 2.0

CHUNK_DURATION = 0.02
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

FREQ_TOLERANCE = 80
ENERGY_THRESHOLD = 0.005
TONE_RATIO_THRESHOLD = 2.0

SOF = "101010101110"
STUFF_PATTERN = "10101010111"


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
            f"Invalid syndrome. Frame rejected."
            f"{RESET}"
        )
        return None

    p = 1

    while p <= n:
        parity = 0

        for pos in range(1, n + 1):
            if pos & p:
                parity ^= bits[pos]

        if parity:
            print(
                f"{RED}"
                f"Hamming validation FAILED."
                f"{RESET}"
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
        self.slot_start = 0
        self.sample_clock = 0
        self.slot_votes = []

        # SOF detection
        self.sof_bits = deque(maxlen=len(SOF))

        # Current frame
        self.bits = []
        self.size = None
        self.payload = ""

        # Sequence numbers
        self.expected_seq = 0
        self.received_seq = None

        # Payload bit unstuffing
        self.unstuff_pattern = ""
        self.skip_stuffed_bit = False

    # ========================================================
    # State
    # ========================================================

    def transition(self, new_state):
        print(
            f"{BOLD}{MAGENTA}"
            f"STATE: {self.state} -> {new_state}"
            f"{RESET}"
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
            f"{CYAN}"
            f"SYNC: first tone detected = {detected}, "
            f"symbol clock established"
            f"{RESET}"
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

        if slot_time < SYMBOL_ON:
            if detected is not None:
                self.slot_votes.append(detected)

    # ========================================================
    # Complete physical slot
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

        self.process_bit(bit)

    # ========================================================
    # Logical bit stream
    # ========================================================

    def process_bit(self, bit):
        if self.state == "IDLE":
            self.search_sof(bit)

        elif self.state == "READ_SEQ":
            self.read_seq(bit)

        elif self.state == "READ_SIZE":
            self.read_size(bit)

        elif self.state == "READ_PAYLOAD":
            self.read_payload_bit(bit)

    # ========================================================
    # SOF
    # ========================================================

    def search_sof(self, bit):
        self.sof_bits.append(bit)

        candidate = "".join(self.sof_bits)

        print(f"SOF={candidate}")

        if candidate == SOF:
            print(
                f"{BOLD}{GREEN}"
                f"*** SOF DETECTED: {SOF} ***"
                f"{RESET}"
            )

            self.sof_bits.clear()
            self.bits = []
            self.transition("READ_SEQ")

    # ========================================================
    # Sequence number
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
    # Size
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
                f"Invalid size."
                f"{RESET}"
            )
            self.reset()
            return

        self.unstuff_pattern = ""
        self.skip_stuffed_bit = False

        self.transition("READ_PAYLOAD")

    # ========================================================
    # Payload + bit unstuffing
    # ========================================================

    def read_payload_bit(self, bit):
        if self.skip_stuffed_bit:
            self.skip_stuffed_bit = False

            print(
                f"{CYAN}"
                f"STUFFED BIT REMOVED: {bit}"
                f"{RESET}"
            )

            return

        self.unstuff_pattern += bit

        if len(self.unstuff_pattern) > len(STUFF_PATTERN):
            self.unstuff_pattern = (
                self.unstuff_pattern[-len(STUFF_PATTERN):]
            )

        self.bits.append(bit)

        print(
            f"PAYLOAD={''.join(self.bits)} | "
            f"{len(self.bits)}/{self.size}"
        )

        if self.unstuff_pattern == STUFF_PATTERN:
            self.skip_stuffed_bit = True

        if len(self.bits) != self.size:
            return

        self.payload = "".join(self.bits)

        print(
            f"{BOLD}{GREEN}"
            f"*** FULL FRAME RECEIVED ***"
            f"{RESET}"
        )

        print(
            f"{BOLD}{GREEN}"
            f"PAYLOAD/CODEWORD: {self.payload}"
            f"{RESET}"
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
            print(
                f"{RED}"
                f"FRAME REJECTED."
                f"{RESET}"
            )
            print("NO ACK SENT.")

            self.reset()
            return

        print(
            f"{BOLD}{GREEN}"
            f"*** FRAME VALID — MESSAGE: {message} ***"
            f"{RESET}"
        )

        if self.received_seq == self.expected_seq:
            print(
                f"{BOLD}{GREEN}"
                f"SEQ {self.received_seq} = EXPECTED — "
                f"DELIVERING"
                f"{RESET}"
            )

            self.expected_seq ^= 1

            self.transition("SEND_ACK")
            self.send_ack(self.received_seq)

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
                "Message already delivered. "
                "Resending ACK."
            )

            self.transition("SEND_ACK")
            self.send_ack(self.received_seq)

        else:
            print(
                f"{RED}"
                f"Invalid sequence number."
                f"{RESET}"
            )
            print("NO ACK SENT.")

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

        seq_tone = (
            high if seq == 1 else low
        )

        silence = np.zeros(
            int(SAMPLE_RATE * SYMBOL_OFF),
            dtype=np.float32
        )

        post_silence = np.zeros(
            int(POST_SILENCE * SAMPLE_RATE),
            dtype=np.float32
        )

        audio = np.concatenate(
            [
                post_silence,

                high,
                silence,

                low,
                silence,

                seq_tone,
                silence
            ]
        )

        sd.play(audio, SAMPLE_RATE)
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
            f"STATE: -> IDLE"
            f"{RESET}"
        )

        self.state = "IDLE"

        self.synced = False
        self.slot_start = self.sample_clock
        self.slot_votes = []

        self.sof_bits.clear()

        self.bits = []
        self.size = None
        self.payload = ""

        self.received_seq = None

        self.unstuff_pattern = ""
        self.skip_stuffed_bit = False


# ============================================================
# Main
# ============================================================
import sys
import select
import tty
import termios

def is_ctrl_p_pressed():
    # Non-blocking check for pending keypress on stdin
    if select.select([sys.stdin], [], [], 0)[0]:
        char = sys.stdin.read(1)
        if char == '\x10':  # \x10 is ASCII for Ctrl+P
            return True
    return False

def main():
    receiver = Receiver()

    print(f"{BOLD}{CYAN}AUDIO PROTOCOL RECEIVER{RESET}")
    print(f"LOW FREQ      = {LOW_FREQ} Hz")
    print(f"HIGH FREQ     = {HIGH_FREQ} Hz")
    print(f"SYMBOL ON     = {SYMBOL_ON}s")
    print(f"SYMBOL OFF    = {SYMBOL_OFF}s")
    print(f"SYMBOL PERIOD = {SYMBOL_PERIOD}s")
    print("\nListening... (Press Ctrl+P to Pause/Resume)\n")

    # Put terminal into raw mode so Ctrl+P is read instantly
    old_settings = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=CHUNK_SIZE
        ) as stream:

            paused = False

            while True:
                # Check for Ctrl+P
                if is_ctrl_p_pressed():
                    paused = not paused
                    if paused:
                        print("\n[PAUSED - Listening stopped. Press Ctrl+P to resume/restart]\n")
                    else:
                        print("\n[RESUMED - Resetting receiver state...]\n")
                        receiver = Receiver()  # Restart receiver state from scratch

                if not paused:
                    chunk, overflowed = stream.read(CHUNK_SIZE)
                    receiver.process_chunk(chunk[:, 0])

    finally:
        # Restore terminal settings on exit
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)

if __name__ == "__main__":
    main()