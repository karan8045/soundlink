# SoundLink — Local Acoustic AFSK Modem

Send and receive UTF-8 text messages between laptops/devices using **pure sound waves** over standard speakers and microphones. Runs **100% locally** with Python (FastAPI + NumPy + SciPy + `sounddevice`) and a zero-build HTML5/Canvas/JS HUD — no internet, no Bluetooth, no Wi-Fi required.

## Project Structure

```text
Sound Modem/
├── backend/
│   ├── __init__.py
│   ├── modem.py        # AFSK modulator/demodulator, CRC-8, Hann FFT, edge detector
│   ├── audio_io.py     # sounddevice I/O streams & telemetry replay engine
│   └── main.py         # FastAPI REST endpoints, static hosting & /ws/telemetry
├── frontend/
│   ├── index.html      # Single-page RF/acoustic telemetry HUD
│   ├── style.css       # Dark-mode HUD styling (system fonts only — zero CDN calls)
│   └── app.js          # Live WebSocket telemetry, Canvas spectrogram & controls
├── tests/
│   └── test_modem.py   # End-to-end modem, noise, reverb, CRC & API tests
├── requirements.txt
└── README.md
```

## Frequency Profiles

| Mode | Bit `0` | Bit `1` | `SYNC` | Waterfall Band |
| :--- | :--- | :--- | :--- | :--- |
| **Audible** *(default)* | `1000 Hz` | `2000 Hz` | `3000 Hz` | `500–4000 Hz` |
| **Ultrasonic** *(stealth)* | `17000 Hz` | `18000 Hz` | `19000 Hz` | `16000–20000 Hz` |

- **Sample rate:** `44100 Hz` mono (`float32`)
- **Timing:** `80 ms` tone / `25 ms` silence gap (Normal default); Slow (`140 ms / 40 ms`), Fast (`45 ms / 18 ms`)
- **Envelope:** 10% raised-cosine fade-in / fade-out per tone to prevent speaker clicks
- **Packet format:** `[SYNC (2x)] -> [UTF-8 payload] -> [CRC-8 (0x07)] -> [SYNC (2x)]`
- **Detection:** Zero-padded Hann-window FFT (`±150 Hz` tolerance), tonal SNR rejection, adaptive noise floor, silence-gap **and** energy-drop edge detection for consecutive identical bits (`00`, `11`).

## Quick Start (macOS)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in Chrome or Safari.

> **macOS Microphone Permission:** The first time you click **Start Mic**, macOS will prompt your terminal/Python app for Microphone access. Allow it so `sounddevice` can capture live audio.

## Demo & Testing

1. **Instant Software Loopback (no speakers/mic needed):** Click **Test Loopback** in the HUD to run the generated waveform straight through the decoder and watch the horizontal spectrogram waterfall light up at `1000 / 2000 / 3000 Hz`.
2. **Air-gap Transfer:** Open SoundLink on Laptop A and Laptop B (or test on one MacBook with mic on), click **Start Mic** on the receiver, and click **Transmit via Sound** on the transmitter.
3. **Automated Tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```
