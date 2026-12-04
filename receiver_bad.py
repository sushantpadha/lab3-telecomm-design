"""
RECEIVER (edge-synchronized version)

Key change from the original: instead of locking a fixed sample-clock
grid once (on the first detected tone) and then propagating it forward
by fixed increments forever, this version re-anchors to the true
silence->tone edge at the START of every single bit.

Why: with no external clock, any single-shot sync point is just a
guess at phase. Chunking is coarse (20ms), so the "first tone detected"
chunk could be anywhere up to 20ms after the tone actually started.
That error, uncorrected, persists (and can compound) for the rest of
the frame. But the physical layer's 0.1s OFF gap between bits gives us
a FRESH edge to re-sync against on every bit -- so there is no reason
to ever let drift accumulate past one bit.

Algorithm per bit:
  1. We have a predicted bit-start sample (from the previous edge +
     one SYMBOL_PERIOD).
  2. We scan a small search window around that prediction for the
     actual silence->tone transition (energy/tone crossing).
  3. If found, that becomes the new anchor (drift correction).
  4. If not found (still silence through the whole search window),
     we've hit EOF / end of transmission, not a sync failure.
  5. We then classify the bit using majority vote over chunks within
     the (corrected) ON window, exactly as before.

This turns "sync once, hope it holds" into "sync continuously,
every bit is self-correcting."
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
ENERGY_THRESHOLD = 0.005          # kept for compatibility; ratio is the real gate
TONE_RATIO_THRESHOLD = 2.0

SOF = "101010101110"
STUFF_PATTERN = "10101010111"

# ---- New: edge-search tuning ----
# How far (in seconds) around the predicted bit-start we search for the
# true silence->tone edge. Must be well under SYMBOL_OFF (0.1s) so we
# can't accidentally walk into the previous or next bit's ON period.
EDGE_SEARCH_WINDOW = 0.06          # +/- 60ms around prediction
EDGE_SEARCH_STEP = CHUNK_DURATION  # scan at chunk granularity (20ms)


# ============================================================
# Hamming (unchanged)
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

    print(f"HAMMING | codeword={codeword} | syndrome={syndrome:05b} ({syndrome})")

    if syndrome == 0:
        print("HAMMING | no error detected")
    elif syndrome <= n:
        print(f"{YELLOW}HAMMING | 1-bit error at position {syndrome}{RESET}")
        bits[syndrome] ^= 1
        print(f"{YELLOW}HAMMING | corrected position={syndrome}{RESET}")
    else:
        print(f"{RED}Invalid syndrome. Frame rejected.{RESET}")
        return None

    p = 1
    while p <= n:
        parity = 0
        for pos in range(1, n + 1):
            if pos & p:
                parity ^= bits[pos]
        if parity:
            print(f"{RED}Hamming validation FAILED.{RESET}")
            return None
        p <<= 1

    message = []
    for pos in range(1, n + 1):
        if pos & (pos - 1):
            message.append(str(bits[pos]))
    message = "".join(message)
    corrected = "".join(str(x) for x in bits[1:])

    print(f"HAMMING | corrected={corrected} | message={message}")
    return message


# ============================================================
# Tone detector (unchanged logic; validated by your diagnostics)
# ============================================================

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


def is_tone_present(samples):
    """Cheaper boolean version for edge scanning: just band-ratio gate,
    no need to know which tone yet -- we only care 'silence' vs 'tone'."""
    return detect_tone(samples) is not None


# ============================================================
# Receiver
# ============================================================

class Receiver:

    def __init__(self):
        self.state = "IDLE"

        # Physical synchronization
        self.synced = False
        self.next_bit_start = None   # predicted sample index of next bit's ON edge
        self.sample_clock = 0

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

        # Buffer of raw samples so we can re-scan for edges without
        # needing to re-read the audio device.
        self._raw = np.zeros(0, dtype=np.float32)
        self._raw_start_sample = 0

    # ========================================================
    # State
    # ========================================================

    def transition(self, new_state):
        print(f"{BOLD}{MAGENTA}STATE: {self.state} -> {new_state}{RESET}")
        self.state = new_state

    # ========================================================
    # Audio ingestion
    # ========================================================

    def process_chunk(self, chunk):
        chunk_start = self.sample_clock
        self.sample_clock += len(chunk)

        # Append to rolling raw buffer, trim old samples we no longer need.
        self._raw = np.concatenate([self._raw, chunk])
        max_keep = int(SAMPLE_RATE * (SYMBOL_PERIOD + 2 * EDGE_SEARCH_WINDOW + 0.5))
        if len(self._raw) > max_keep:
            trim = len(self._raw) - max_keep
            self._raw = self._raw[trim:]
            self._raw_start_sample += trim

        if not self.synced:
            self.try_initial_sync(chunk, chunk_start)
            return

        self.try_consume_ready_bits()

    def _sample_at(self, idx):
        """Get a window of raw samples starting at absolute sample idx,
        of length CHUNK_SIZE, or None if not enough data buffered yet."""
        local = idx - self._raw_start_sample
        if local < 0 or local + CHUNK_SIZE > len(self._raw):
            return None
        return self._raw[local:local + CHUNK_SIZE]

    # ========================================================
    # Initial sync: find the FIRST silence->tone edge precisely
    # ========================================================

    def try_initial_sync(self, chunk, chunk_start):
        present = is_tone_present(chunk)
        if not present:
            return

        refined_start = self._refine_edge_backward(chunk_start)

        print(f"{CYAN}SYNC: tone edge located at sample {refined_start} "
              f"(chunk reported tone at {chunk_start}){RESET}")

        self.synced = True
        self.next_bit_start = refined_start

    def _refine_edge_backward(self, approx_start):
        """Given an approximate sample index where tone was detected,
        step backward in small increments to find the earliest sample
        window that still shows tone -- i.e. walk toward the true edge
        rather than trusting the coarse 20ms chunk boundary."""
        step = int(SAMPLE_RATE * 0.005)  # 5ms fine steps
        best = approx_start
        probe = approx_start - step

        while probe >= self._raw_start_sample:
            win = self._sample_at(probe)
            if win is None:
                break
            if is_tone_present(win):
                best = probe
                probe -= step
            else:
                break

        return best

    # ========================================================
    # Steady-state: predict next bit edge, re-anchor, classify
    # ========================================================

    def try_consume_ready_bits(self):
        while True:
            predicted = self.next_bit_start
            search_span = int(SAMPLE_RATE * EDGE_SEARCH_WINDOW)
            on_len = int(SAMPLE_RATE * SYMBOL_ON)

            needed_end = predicted + search_span + on_len
            if needed_end > self.sample_clock:
                return  # wait for more audio

            edge = self._locate_edge_near(predicted, search_span)

            if edge is None:
                print(f"{YELLOW}EDGE: no tone near predicted {predicted} "
                      f"-> treating as EOF/idle{RESET}")
                self.synced = False
                self.next_bit_start = None
                return

            if edge != predicted:
                drift = edge - predicted
                print(f"{CYAN}EDGE: drift corrected by {drift:+d} samples "
                      f"({drift/SAMPLE_RATE*1000:+.1f}ms){RESET}")

            bit = self._classify_on_window(edge)

            print(f"BIT={bit} | anchor={edge} | state={self.state}")

            self.process_bit(bit)

            self.next_bit_start = edge + int(SAMPLE_RATE * SYMBOL_PERIOD)

    def _locate_edge_near(self, predicted, search_span):
        step = int(SAMPLE_RATE * 0.005)
        lo = predicted - search_span
        hi = predicted + search_span

        probe = lo
        while probe <= hi:
            win = self._sample_at(probe)
            if win is not None and is_tone_present(win):
                return self._refine_edge_backward(probe)
            probe += step

        return None

    def _classify_on_window(self, edge):
        on_len = int(SAMPLE_RATE * SYMBOL_ON)
        votes = []

        pos = edge
        end = edge + on_len
        while pos + CHUNK_SIZE <= end:
            win = self._sample_at(pos)
            if win is not None:
                d = detect_tone(win)
                if d is not None:
                    votes.append(d)
            pos += CHUNK_SIZE

        zeros = votes.count("0")
        ones = votes.count("1")

        if not votes:
            print(f"{RED}WARN: no tone evidence in ON window at {edge}, "
                  f"defaulting to '0'{RESET}")
            return "0"

        return "1" if ones > zeros else "0"

    # ========================================================
    # Logical bit stream (unchanged)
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
            print(f"{BOLD}{GREEN}*** SOF DETECTED: {SOF} ***{RESET}")
            self.sof_bits.clear()
            self.bits = []
            self.transition("READ_SEQ")

    # ========================================================
    # Sequence number
    # ========================================================

    def read_seq(self, bit):
        self.received_seq = int(bit)
        print(f"{BOLD}{GREEN}SEQ RECEIVED: {self.received_seq}{RESET}")
        self.bits = []
        self.transition("READ_SIZE")

    # ========================================================
    # Size
    # ========================================================

    def read_size(self, bit):
        self.bits.append(bit)
        print(f"SIZE={''.join(self.bits)} | {len(self.bits)}/5")

        if len(self.bits) != 5:
            return

        self.size = int("".join(self.bits), 2)
        print(f"{BOLD}{GREEN}SIZE RECEIVED: {self.size} bits{RESET}")
        self.bits = []

        if self.size <= 0:
            print(f"{RED}Invalid size.{RESET}")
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
            print(f"{CYAN}STUFFED BIT REMOVED: {bit}{RESET}")
            return

        self.unstuff_pattern += bit
        if len(self.unstuff_pattern) > len(STUFF_PATTERN):
            self.unstuff_pattern = self.unstuff_pattern[-len(STUFF_PATTERN):]

        self.bits.append(bit)
        print(f"PAYLOAD={''.join(self.bits)} | {len(self.bits)}/{self.size}")

        if self.unstuff_pattern == STUFF_PATTERN:
            self.skip_stuffed_bit = True

        if len(self.bits) != self.size:
            return

        self.payload = "".join(self.bits)
        print(f"{BOLD}{GREEN}*** FULL FRAME RECEIVED ***{RESET}")
        print(f"{BOLD}{GREEN}PAYLOAD/CODEWORD: {self.payload}{RESET}")

        self.transition("HAMMING_VALIDATE")
        self.validate_payload()

    # ========================================================
    # Hamming
    # ========================================================

    def validate_payload(self):
        message = hamming_decode(self.payload)

        if message is None:
            print(f"{RED}FRAME REJECTED.{RESET}")
            print("NO ACK SENT.")
            self.reset()
            return

        print(f"{BOLD}{GREEN}*** FRAME VALID — MESSAGE: {message} ***{RESET}")

        if self.received_seq == self.expected_seq:
            print(f"{BOLD}{GREEN}SEQ {self.received_seq} = EXPECTED — DELIVERING{RESET}")
            self.expected_seq ^= 1
            self.transition("SEND_ACK")
            self.send_ack(self.received_seq)

        elif self.received_seq == (self.expected_seq ^ 1):
            print(f"{YELLOW}*** DUPLICATE FRAME: SEQ {self.received_seq} ***{RESET}")
            print("Message already delivered. Resending ACK.")
            self.transition("SEND_ACK")
            self.send_ack(self.received_seq)

        else:
            print(f"{RED}Invalid sequence number.{RESET}")
            print("NO ACK SENT.")
            self.reset()

    # ========================================================
    # ACK
    # ========================================================

    def send_ack(self, seq):
        print(f"{BOLD}{CYAN}*** SENDING ACK: 10{seq} ***{RESET}")

        n = int(SAMPLE_RATE * SYMBOL_ON)
        t = np.arange(n) / SAMPLE_RATE

        low = (0.25 * np.sin(2 * np.pi * LOW_FREQ * t)).astype(np.float32)
        high = (0.25 * np.sin(2 * np.pi * HIGH_FREQ * t)).astype(np.float32)
        seq_tone = high if seq == 1 else low

        silence = np.zeros(int(SAMPLE_RATE * SYMBOL_OFF), dtype=np.float32)
        post_silence = np.zeros(int(POST_SILENCE * SAMPLE_RATE), dtype=np.float32)

        audio = np.concatenate([
            post_silence,
            high, silence,
            low, silence,
            seq_tone, silence,
        ])

        sd.play(audio, SAMPLE_RATE)
        sd.wait()

        print(f"{BOLD}{CYAN}*** ACK SENT: 10{seq} ***{RESET}")
        self.reset()

    # ========================================================
    # Reset
    # ========================================================

    def reset(self):
        print(f"{MAGENTA}STATE: -> IDLE{RESET}")

        self.state = "IDLE"
        self.synced = False
        self.next_bit_start = None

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
    if select.select([sys.stdin], [], [], 0)[0]:
        char = sys.stdin.read(1)
        if char == '\x10':
            return True
    return False


def main():
    receiver = Receiver()

    print(f"{BOLD}{CYAN}AUDIO PROTOCOL RECEIVER (edge-synced){RESET}")
    print(f"LOW FREQ      = {LOW_FREQ} Hz")
    print(f"HIGH FREQ     = {HIGH_FREQ} Hz")
    print(f"SYMBOL ON     = {SYMBOL_ON}s")
    print(f"SYMBOL OFF    = {SYMBOL_OFF}s")
    print(f"SYMBOL PERIOD = {SYMBOL_PERIOD}s")
    print(f"EDGE SEARCH   = +/-{EDGE_SEARCH_WINDOW*1000:.0f}ms")
    print("\nListening... (Press Ctrl+P to Pause/Resume)\n")

    old_settings = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=CHUNK_SIZE,
        ) as stream:

            paused = False

            while True:
                if is_ctrl_p_pressed():
                    paused = not paused
                    if paused:
                        print("\n[PAUSED]\n")
                    else:
                        print("\n[RESUMED - resetting]\n")
                        receiver = Receiver()

                if not paused:
                    chunk, overflowed = stream.read(CHUNK_SIZE)
                    receiver.process_chunk(chunk[:, 0])

    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)


if __name__ == "__main__":
    main()