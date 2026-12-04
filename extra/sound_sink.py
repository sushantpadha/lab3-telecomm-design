import sys
import time
import numpy as np
import sounddevice as sd

# ============================================================
# Parameters matching reference script
# ============================================================
LOW_FREQ = 500
HIGH_FREQ = 1500
SAMPLE_RATE = 44100

CHUNK_DURATION = 0.02  # 20 ms chunks
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

PRINT_INTERVAL = 1.0   # Print diagnostics every 1.0 seconds
FREQ_TOLERANCE = 80
ENERGY_THRESHOLD = 0.005
TONE_RATIO_THRESHOLD = 2.0


def analyze_chunk(samples):
    """Original detect_tone criteria with additional diagnostic outputs."""
    # 1. RMS Energy
    energy = float(np.sqrt(np.mean(samples ** 2)))

    # 2. Windowing & Spectrum
    window = np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)

    # 3. Target band powers
    low_band = np.abs(freqs - LOW_FREQ) <= FREQ_TOLERANCE
    high_band = np.abs(freqs - HIGH_FREQ) <= FREQ_TOLERANCE

    low_power = float(np.max(spectrum[low_band])) if np.any(low_band) else 0.0
    high_power = float(np.max(spectrum[high_band])) if np.any(high_band) else 0.0

    # 4. Dominant frequency across entire spectrum (diagnostic)
    max_bin = np.argmax(spectrum)
    dom_freq = float(freqs[max_bin])

    # 5. Original Detection Logic
    detected = "-"
    if energy >= ENERGY_THRESHOLD:
        if low_power > TONE_RATIO_THRESHOLD * high_power:
            detected = "0"
        elif high_power > TONE_RATIO_THRESHOLD * low_power:
            detected = "1"

    return {
        "energy": energy,
        "dom_freq": dom_freq,
        "low_power": low_power,
        "high_power": high_power,
        "detected": detected
    }


def listen_diagnostics():
    print(f"Listening continuously... Printing stats every {PRINT_INTERVAL}s")
    print("-" * 75)
    print(f"{'Detected':<10} | {'RMS Energy':<12} | {'Dom Freq (Hz)':<15} | {'Low Pwr (500Hz)':<16} | {'High Pwr (1500Hz)'}")
    print("-" * 75)

    accumulated_metrics = []
    last_print_time = time.monotonic()

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=CHUNK_SIZE
        ) as stream:
            while True:
                chunk, overflowed = stream.read(CHUNK_SIZE)
                if overflowed:
                    print("\n[WARNING: Input overflow]", file=sys.stderr)

                samples = chunk[:, 0]
                metrics = analyze_chunk(samples)
                accumulated_metrics.append(metrics)

                now = time.monotonic()
                if now - last_print_time >= PRINT_INTERVAL:
                    # Average metrics across all chunks in the interval
                    avg_energy = np.mean([m["energy"] for m in accumulated_metrics])
                    avg_dom_freq = np.mean([m["dom_freq"] for m in accumulated_metrics])
                    avg_low = np.mean([m["low_power"] for m in accumulated_metrics])
                    avg_high = np.mean([m["high_power"] for m in accumulated_metrics])

                    # Get most frequent detection in this interval
                    detections = [m["detected"] for m in accumulated_metrics]
                    most_common_det = max(set(detections), key=detections.count)

                    print(
                        f"{most_common_det:^10} | "
                        f"{avg_energy:^12.5f} | "
                        f"{avg_dom_freq:^15.1f} | "
                        f"{avg_low:^16.5f} | "
                        f"{avg_high:^17.5f}"
                    )

                    accumulated_metrics = []
                    last_print_time = now

    except KeyboardInterrupt:
        print("\nStopped listening.")


if __name__ == "__main__":
    listen_diagnostics()