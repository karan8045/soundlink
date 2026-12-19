# SoundLink — Local Acoustic AFSK Modem

Send and receive UTF-8 text messages between laptops/devices using **pure sound waves** over standard speakers and microphones. Runs **100% locally** with Python (FastAPI + NumPy + SciPy + `sounddevice`) and a zero-build HTML5/Canvas/JS HUD — no internet, no Bluetooth, no Wi-Fi required.

## Project Structure

```text
Sound Modem/
├── backend/
│   ├── __init__.py
│   ├── modem.py        # Wideband non-harmonic AFSK modem, CRC-8, local-SNR FFT
│   ├── audio_io.py     # sounddevice I/O streams, sample-rate fallback & telemetry
│   └── main.py         # FastAPI REST endpoints, beacon & /ws/telemetry stream
├── frontend/
│   ├── index.html      # Single-page RF/acoustic telemetry HUD
│   ├── style.css       # Dark-mode HUD styling (system fonts only — zero CDN calls)
│   └── app.js          # Live WebSocket telemetry, Canvas spectrogram & controls
├── tests/
│   └── test_modem.py   # Loopback, noise, clipping, rumble, reverb, 48 kHz & API tests
├── requirements.txt
└── README.md
```

## Frequency Profiles (Wideband Non-Harmonic)

Standard laptop speakers and microphones cap out at ~22 kHz (Nyquist limit at 44.1 kHz sample rate), so MHz isn't physically possible over speakers. Instead, SoundLink uses **maximally spaced, non-harmonic kHz bands** (no harmonic collisions up to the 7th harmonic!) so speaker distortion never mimics another bit:

| Mode | Bit `0` | Bit `1` | `SYNC` | Min Gap | Waterfall Band |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Audible** *(default, phone-safe)* | `850 Hz` | `2150 Hz` | `3700 Hz` | **`1300 Hz`** | `400–4500 Hz` |
| **Ultrasonic** *(stealth)* | `16000 Hz` | `18000 Hz` | `20000 Hz` | **`2000 Hz`** | `15000–21000 Hz` |

### Acoustic Reliability Features
- **Per-symbol local SNR detection:** Compares each tone against its own surrounding guard-ring noise floor (`±850 Hz`), so low-end room rumble or fan noise never blinds `Bit 1` or `SYNC`.
- **Phone-recording friendly & harmonic-free:** Audible tones (`850 / 2150 / 3700 Hz`) stay inside even narrowband 8 kHz phone/voice-memo compression while keeping every harmonic (2×–7×) ≥300 Hz away from other symbols (`±200 Hz` tolerance).
- **Live RX Diagnostics strip:** Displays `MIC` live RMS (immediately flags `SILENT` if macOS mic permission is denied/muted), `SYNC` hit counter, and exact last framing event right inside the Receiver card.
- **Inter-symbol dominance gate:** Rejects broadband claps, speech, and rustling.
- **Speaker pre-emphasis:** Slightly boosts higher-frequency tones (`0.78 / 0.86 / 0.92` in Audible; `0.85 / 0.90 / 0.95` in Ultrasonic) to compensate for laptop speaker roll-off.
- **Multi-frame gap + energy-drop edge detector:** Cleanly splits consecutive identical bits (`00`, `11`) even in echoey rooms.
- **Automatic sample-rate adaptation:** Detects and adapts to `44.1 kHz` or `48 kHz` microphones automatically.
- **Packet format:** `[SYNC (2x)] -> [UTF-8 payload] -> [CRC-8 (0x07)] -> [SYNC (2x)]`
- **Timing:** Normal `90 ms` tone / `35 ms` gap (default); Slow (`150 ms / 50 ms`), Fast (`55 ms / 25 ms`).

## Quick Start (macOS)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in Chrome or Safari.

> **macOS Tips:**
> - Allow **Microphone permission** when you first click **Start Mic**.
> - In macOS Control Center (orange mic icon while listening), set Mic Mode to **Standard** — **Voice Isolation** actively filters out sine-wave tones!

## Demo & Testing

1. **Beacon Sweep:** Click **Start Mic** then **Beacon** to play `SYNC → 0 → 1 → SYNC` and verify all three bands (`850 / 2150 / 3700 Hz`) light up on the waterfall spectrogram.
2. **Software Loopback:** Click **Loopback** to verify encoding, CRC-8, and animated waterfall decoding directly in memory.
3. **Air-gap Transfer:** Open SoundLink on two laptops (or bounce speaker → mic on one MacBook), click **Start Mic**, and click **Transmit via Sound**.
4. **Automated Tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```
