import numpy as np
import sounddevice as sd

SAMPLE_RATE = 44100
AMPLITUDE = 0.25
DURATION = 5.0  # seconds


def play_tone(freq, duration=DURATION):
    """Generates and plays a pure sine wave at the specified frequency."""
    n_samples = int(SAMPLE_RATE * duration)
    t = np.arange(n_samples) / SAMPLE_RATE

    # Generate sine wave: A * sin(2 * pi * f * t)
    audio = (AMPLITUDE * np.sin(2 * np.pi * freq * t)).astype(np.float32)

    print(f"Playing {freq} Hz for {duration} seconds...")
    sd.play(audio, SAMPLE_RATE)
    sd.wait()  # Block execution until the audio finishes playing
    print("Finished playing.\n")


def main():
    print("--- Pure Tone Generator Loop ---")
    print("Type 'q' or press Ctrl+C to quit.")

    while True:
        try:
            user_input = input("Enter frequency in Hz (e.g., 440): ").strip()

            if user_input.lower() == "q":
                print("Exiting tone generator.")
                break

            freq = float(user_input)

            # Basic frequency bounds check for safety/audibility
            if freq <= 0 or freq > 20000:
                print("Please enter a frequency between 1 Hz and 20000 Hz.")
                continue

            play_tone(freq)

        except ValueError:
            print("Invalid input. Please enter a valid numerical frequency.")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting tone generator.")
            break


if __name__ == "__main__":
    main()