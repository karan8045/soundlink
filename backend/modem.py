"""Core AFSK (Audio Frequency-Shift Keying) modulation and demodulation engine.

Designed for maximum real-world speaker-to-microphone AND phone-recording reliability
using wideband, non-harmonic frequency spacing:

- audible (default — survives even 8 kHz phone/voice-memo compression):
    0    =  850 Hz
    1    = 2150 Hz  (1,300 Hz above 0)
    SYNC = 3700 Hz  (1,550 Hz above 1, 2,850 Hz total spread)
    Spectrum band: 400-4500 Hz, tolerance: ±200 Hz

- ultrasonic (stealth):
    0    = 16000 Hz
    1    = 18000 Hz (2,000 Hz above 0)
    SYNC = 20000 Hz (2,000 Hz above 1, 4,000 Hz total spread, under 22.05 kHz Nyquist)
    Spectrum band: 15000-21000 Hz, tolerance: ±250 Hz

Packet format:
    [SYNC (2x tone_ms)] -> [UTF-8 payload bytes (MSB first)]
    -> [CRC-8 checksum (MSB first)] -> [SYNC (2x tone_ms)]
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
from scipy.signal import get_window

SAMPLE_RATE = 44100
DEFAULT_TONE_MS = 90
DEFAULT_GAP_MS = 35
DEFAULT_AMPLITUDE = 0.85
DEFAULT_TOLERANCE_HZ = 250.0
SPECTRUM_BINS = 160

ModeName = Literal["audible", "ultrasonic"]


@dataclass(frozen=True)
class FrequencyProfile:
    name: ModeName
    label: str
    freq_0: float
    freq_1: float
    freq_sync: float
    spec_min: float
    spec_max: float
    tolerance_hz: float = DEFAULT_TOLERANCE_HZ
    min_threshold: float = 0.004
    # Subtle pre-emphasis compensates for laptop tweeter/mic roll-off at higher kHz
    tx_gain_0: float = 0.78
    tx_gain_1: float = 0.85
    tx_gain_sync: float = 0.92
    # Lower SNR gate slightly when frequencies sit near speaker roll-off
    min_local_snr: float = 4.0

    @property
    def symbol_freqs(self) -> Dict[str, float]:
        return {
            "0": self.freq_0,
            "1": self.freq_1,
            "SYNC": self.freq_sync,
        }

    @property
    def symbol_gains(self) -> Dict[str, float]:
        return {
            "0": self.tx_gain_0,
            "1": self.tx_gain_1,
            "SYNC": self.tx_gain_sync,
        }


PROFILES: Dict[ModeName, FrequencyProfile] = {
    "audible": FrequencyProfile(
        name="audible",
        label="Audible (0.85/2.15/3.7 kHz)",
        freq_0=850.0,
        freq_1=2150.0,
        freq_sync=3700.0,
        spec_min=400.0,
        spec_max=4500.0,
        tolerance_hz=200.0,
        min_threshold=0.0025,
        tx_gain_0=0.80,
        tx_gain_1=0.85,
        tx_gain_sync=0.92,
        min_local_snr=3.0,
    ),
    "ultrasonic": FrequencyProfile(
        name="ultrasonic",
        label="Ultrasonic (16/18/20 kHz)",
        freq_0=16000.0,
        freq_1=18000.0,
        freq_sync=20000.0,
        spec_min=15000.0,
        spec_max=21000.0,
        tolerance_hz=250.0,
        min_threshold=0.0015,
        tx_gain_0=0.85,
        tx_gain_1=0.90,
        tx_gain_sync=0.95,
        min_local_snr=2.8,
    ),
}

SPEED_PRESETS: Dict[str, Dict[str, int]] = {
    "slow": {"tone_ms": 150, "gap_ms": 50},
    "normal": {"tone_ms": 90, "gap_ms": 35},
    "fast": {"tone_ms": 55, "gap_ms": 25},
}


def resolve_profile(mode: str) -> FrequencyProfile:
    key = mode.strip().lower()
    if key not in PROFILES:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'audible' or 'ultrasonic'.")
    return PROFILES[key]  # type: ignore[index]


def default_gap_for_tone(tone_ms: int) -> int:
    """Return preset gap when matching a preset, otherwise scale gracefully."""
    for preset in SPEED_PRESETS.values():
        if preset["tone_ms"] == tone_ms:
            return preset["gap_ms"]
    return max(18, min(70, int(round(tone_ms * 0.39))))


def crc8(data: bytes, poly: int = 0x07, init: int = 0x00) -> int:
    """Compute standard CRC-8 (SMB / ATM HEC polynomial 0x07, init 0x00)."""
    crc = init
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ poly) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def bytes_to_bits(data: bytes) -> str:
    return "".join(f"{b:08b}" for b in data)


def bits_to_bytes(bits: str) -> bytes:
    if len(bits) % 8 != 0:
        raise ValueError("Bitstring length must be a multiple of 8.")
    return bytes(int(bits[i : i + 8], 2) for i in range(0, len(bits), 8))


def generate_tone(
    freq_hz: float,
    duration_ms: float,
    sample_rate: int = SAMPLE_RATE,
    amplitude: float = DEFAULT_AMPLITUDE,
    fade_ratio: float = 0.10,
) -> np.ndarray:
    """Generate a float32 sine wave with a smooth 10% cosine fade-in/fade-out envelope."""
    num_samples = max(1, int(round(sample_rate * duration_ms / 1000.0)))
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    wave = np.sin(2.0 * np.pi * freq_hz * t) * amplitude

    fade_samples = max(1, int(round(num_samples * fade_ratio)))
    if fade_samples * 2 > num_samples:
        fade_samples = num_samples // 2
    if fade_samples > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float64)))
        wave[:fade_samples] *= ramp
        wave[-fade_samples:] *= ramp[::-1]

    return wave.astype(np.float32)


def generate_test_beacon(
    mode: ModeName = "audible",
    sample_rate: int = SAMPLE_RATE,
) -> Tuple[np.ndarray, float]:
    """Generate a quick acoustic test sweep: SYNC -> 0 -> 1 -> SYNC.

    Lets users verify speaker -> mic pickup and see all three bands light up
    on the waterfall spectrogram in under 1.5 seconds.
    """
    profile = resolve_profile(mode)
    gap = np.zeros(int(round(sample_rate * 0.08)), dtype=np.float32)
    lead = np.zeros(int(round(sample_rate * 0.08)), dtype=np.float32)
    seq = [
        lead,
        generate_tone(profile.freq_sync, 220.0, sample_rate, profile.tx_gain_sync),
        gap,
        generate_tone(profile.freq_0, 260.0, sample_rate, profile.tx_gain_0),
        gap,
        generate_tone(profile.freq_1, 260.0, sample_rate, profile.tx_gain_1),
        gap,
        generate_tone(profile.freq_sync, 220.0, sample_rate, profile.tx_gain_sync),
        lead,
    ]
    audio = np.concatenate(seq).astype(np.float32)
    return audio, len(audio) / float(sample_rate)


@dataclass
class EncodedPacket:
    message: str
    mode: ModeName
    tone_ms: int
    gap_ms: int
    payload_bytes: bytes
    payload_bits: str
    crc_value: int
    crc_bits: str
    crc_hex: str
    raw_bits: str
    duration_s: float
    sample_rate: int
    audio: np.ndarray

    def to_metadata(self) -> Dict[str, object]:
        return {
            "message": self.message,
            "mode": self.mode,
            "tone_ms": self.tone_ms,
            "gap_ms": self.gap_ms,
            "payload_bits": self.payload_bits,
            "crc_value": self.crc_value,
            "crc_bits": self.crc_bits,
            "crc_hex": self.crc_hex,
            "raw_bits": self.raw_bits,
            "byte_count": len(self.payload_bytes),
            "bit_count": len(self.raw_bits),
            "duration_s": round(self.duration_s, 3),
            "sample_rate": self.sample_rate,
            "samples": int(len(self.audio)),
        }


def encode_message(
    message: str,
    mode: ModeName = "audible",
    tone_ms: int = DEFAULT_TONE_MS,
    gap_ms: Optional[int] = None,
    sample_rate: int = SAMPLE_RATE,
    amplitude: float = DEFAULT_AMPLITUDE,
    lead_silence_ms: int = 120,
    trail_silence_ms: int = 160,
) -> EncodedPacket:
    """Encode a UTF-8 string into an AFSK float32 audio waveform with pre-emphasis."""
    if not isinstance(message, str) or len(message) == 0:
        raise ValueError("Message must be a non-empty string.")
    if tone_ms < 25 or tone_ms > 500:
        raise ValueError("tone_ms must be between 25 and 500.")

    profile = resolve_profile(mode)
    resolved_gap_ms = default_gap_for_tone(tone_ms) if gap_ms is None else int(gap_ms)
    if resolved_gap_ms < 10 or resolved_gap_ms > 200:
        raise ValueError("gap_ms must be between 10 and 200.")

    payload_bytes = message.encode("utf-8")
    crc_val = crc8(payload_bytes)
    payload_bits = bytes_to_bits(payload_bytes)
    crc_bits = f"{crc_val:08b}"
    raw_bits = payload_bits + crc_bits

    gain_scale = amplitude / DEFAULT_AMPLITUDE
    sync_tone = generate_tone(
        profile.freq_sync, tone_ms * 2.0, sample_rate, min(0.96, profile.tx_gain_sync * gain_scale)
    )
    tone_0 = generate_tone(
        profile.freq_0, float(tone_ms), sample_rate, min(0.96, profile.tx_gain_0 * gain_scale)
    )
    tone_1 = generate_tone(
        profile.freq_1, float(tone_ms), sample_rate, min(0.96, profile.tx_gain_1 * gain_scale)
    )
    gap = np.zeros(max(1, int(round(sample_rate * resolved_gap_ms / 1000.0))), dtype=np.float32)

    segments: List[np.ndarray] = []
    if lead_silence_ms > 0:
        segments.append(np.zeros(int(round(sample_rate * lead_silence_ms / 1000.0)), dtype=np.float32))

    # Start SYNC (2x duration)
    segments.append(sync_tone)
    segments.append(gap)

    # Payload + 8-bit CRC bits
    for bit in raw_bits:
        segments.append(tone_1 if bit == "1" else tone_0)
        segments.append(gap)

    # End SYNC (2x duration)
    segments.append(sync_tone)

    if trail_silence_ms > 0:
        segments.append(np.zeros(int(round(sample_rate * trail_silence_ms / 1000.0)), dtype=np.float32))

    audio = np.concatenate(segments).astype(np.float32)
    duration_s = len(audio) / float(sample_rate)

    return EncodedPacket(
        message=message,
        mode=profile.name,
        tone_ms=tone_ms,
        gap_ms=resolved_gap_ms,
        payload_bytes=payload_bytes,
        payload_bits=payload_bits,
        crc_value=crc_val,
        crc_bits=crc_bits,
        crc_hex=f"0x{crc_val:02X}",
        raw_bits=raw_bits,
        duration_s=duration_s,
        sample_rate=sample_rate,
        audio=audio,
    )


@dataclass
class FrameAnalysis:
    spectrum: List[float]
    detected_symbol: Optional[str]
    peak_freq: float
    peak_mag: float
    signal_level: float
    noise_floor: float
    threshold: float
    snr_db: float
    symbol_energies: Dict[str, float]
    symbol_snrs: Dict[str, float]
    timestamp: float = field(default_factory=time.time)


@dataclass
class DecodedPacket:
    packet_id: int
    decoded_message: str
    crc_valid: bool
    state: Literal["MESSAGE_OK", "CRC_ERROR"]
    raw_bits: str
    payload_bits: str
    crc_expected: Optional[str]
    crc_received: Optional[str]
    mode: ModeName
    timestamp: float = field(default_factory=time.time)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "packet_id": self.packet_id,
            "decoded_message": self.decoded_message,
            "crc_valid": self.crc_valid,
            "state": self.state,
            "raw_bits": self.raw_bits,
            "payload_bits": self.payload_bits,
            "crc_expected": self.crc_expected,
            "crc_received": self.crc_received,
            "mode": self.mode,
            "timestamp": self.timestamp,
            "error": self.error,
        }


class AFSKDecoder:
    """Robust streaming Hann-window FFT AFSK demodulator.

    Key acoustic reliability features:
    - Wide non-harmonic tone spacing (850/3000/5550 Hz audible, 16/18/20 kHz ultrasonic)
    - Per-symbol local SNR evaluation (low-end room rumble never blinds SYNC/Bit-1)
    - Inter-symbol dominance check (rejects broadband claps, speech, and rustling)
    - Multi-frame gap confirmation + energy-drop edge detection for clean 00/11 splits
    - Dynamic sample-rate aware FFT masks (handles 44.1 kHz & 48 kHz mics accurately)
    """

    def __init__(
        self,
        mode: ModeName = "audible",
        sample_rate: int = SAMPLE_RATE,
        window_size: int = 768,
        fft_size: int = 4096,
        hop_size: int = 384,
        spectrum_bins: int = SPECTRUM_BINS,
        threshold_scale: float = 1.0,
        on_packet: Optional[Callable[[DecodedPacket], None]] = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.window_size = int(window_size)
        self.fft_size = int(fft_size)
        self.hop_size = int(hop_size)
        self.spectrum_bins = int(spectrum_bins)
        self.threshold_scale = float(threshold_scale)
        self.on_packet = on_packet

        self._rebuild_fft_basis()

        self.profile: FrequencyProfile = resolve_profile(mode)
        self._setup_profile_masks()

        self._buffer = np.zeros(0, dtype=np.float32)
        self._packet_counter = 0
        self.reset_state(keep_mode=True)

    def _rebuild_fft_basis(self) -> None:
        self._window = get_window("hann", self.window_size, fftbins=True).astype(np.float32)
        self._window_scale = float(2.0 / np.sum(self._window))
        self._freqs = np.fft.rfftfreq(self.fft_size, d=1.0 / self.sample_rate)
        self._hop_ms = (self.hop_size / float(self.sample_rate)) * 1000.0

    def set_sample_rate(self, sample_rate: int) -> None:
        sr = int(round(sample_rate))
        if sr > 0 and sr != self.sample_rate:
            self.sample_rate = sr
            # Keep roughly ~17 ms window & ~8.7 ms hop even at 48 kHz
            self.window_size = max(512, int(round(sr * 0.0174)))
            self.hop_size = max(256, self.window_size // 2)
            self._rebuild_fft_basis()
            self._setup_profile_masks()
            self.reset_state(keep_mode=True)

    def _setup_profile_masks(self) -> None:
        p = self.profile
        self._band_mask = (self._freqs >= p.spec_min) & (self._freqs <= p.spec_max)
        self._band_freqs = self._freqs[self._band_mask]

        self._sym_masks: Dict[str, np.ndarray] = {}
        self._sym_noise_masks: Dict[str, np.ndarray] = {}
        self._sym_freqs_map: Dict[str, np.ndarray] = {}
        for sym, freq in p.symbol_freqs.items():
            sig_mask = (self._freqs >= (freq - p.tolerance_hz)) & (
                self._freqs <= (freq + p.tolerance_hz)
            )
            # Local guard-ring noise mask around each tone (±700 Hz, excluding ±260 Hz core)
            # gives per-symbol SNR resistant to low-frequency rumble & speaker tilt!
            noise_mask = (
                (self._freqs >= max(p.spec_min, freq - 700.0))
                & (self._freqs <= min(p.spec_max, freq + 700.0))
                & ~((self._freqs >= (freq - (p.tolerance_hz + 60.0))) & (self._freqs <= (freq + (p.tolerance_hz + 60.0))))
            )
            self._sym_masks[sym] = sig_mask
            self._sym_noise_masks[sym] = noise_mask
            self._sym_freqs_map[sym] = self._freqs[sig_mask]

        # Precompute index ranges for max-pooling spectrogram to exact SPECTRUM_BINS
        edges = np.linspace(p.spec_min, p.spec_max, self.spectrum_bins + 1)
        self._spec_bin_ranges: List[Tuple[int, int]] = []
        n_band = int(self._band_freqs.size)
        for i in range(self.spectrum_bins):
            lo, hi = float(edges[i]), float(edges[i + 1])
            idx_lo = int(np.searchsorted(self._band_freqs, lo, side="left"))
            idx_hi = int(np.searchsorted(self._band_freqs, hi, side="right"))
            if idx_hi <= idx_lo:
                idx_hi = min(n_band, idx_lo + 1)
            self._spec_bin_ranges.append((idx_lo, idx_hi))

    def set_mode(self, mode: ModeName) -> None:
        new_profile = resolve_profile(mode)
        if new_profile.name != self.profile.name:
            self.profile = new_profile
            self._setup_profile_masks()
            self.reset_state(keep_mode=True)

    def set_threshold_scale(self, scale: float) -> None:
        self.threshold_scale = max(0.2, min(4.0, float(scale)))

    def reset_state(self, keep_mode: bool = True) -> None:
        if not keep_mode:
            self.profile = resolve_profile("audible")
            self._setup_profile_masks()

        self._buffer = np.zeros(0, dtype=np.float32)
        self._noise_floor = self.profile.min_threshold * 0.45

        # Symbol edge-detector state
        self._active_symbol: Optional[str] = None
        self._active_ms: float = 0.0
        self._active_peak_mag: float = 0.0
        self._valley_mag: float = 0.0
        self._in_dip: bool = False
        self._gap_ms: float = 0.0

        # Packet framing state
        self.state: str = "LISTENING"
        self.live_bits: str = ""
        self._since_last_symbol_ms: float = 0.0
        self._state_hold_until: float = 0.0
        self._last_packet: Optional[DecodedPacket] = None

        # Live diagnostics so users can immediately tell if mic sees tones / SYNC
        self.input_rms: float = 0.0
        self.sync_hits: int = 0
        self.last_event: str = "Awaiting SYNC marker…"

        # Latest telemetry snapshot
        self.last_frame = FrameAnalysis(
            spectrum=[0.0] * self.spectrum_bins,
            detected_symbol=None,
            peak_freq=0.0,
            peak_mag=0.0,
            signal_level=0.0,
            noise_floor=self._noise_floor,
            threshold=self._effective_threshold(),
            snr_db=0.0,
            symbol_energies={"0": 0.0, "1": 0.0, "SYNC": 0.0},
            symbol_snrs={"0": 0.0, "1": 0.0, "SYNC": 0.0},
        )

    def _effective_threshold(self) -> float:
        base = self.profile.min_threshold * self.threshold_scale
        adaptive = self._noise_floor * 2.8 * self.threshold_scale
        return max(base, adaptive)

    @property
    def last_packet(self) -> Optional[DecodedPacket]:
        return self._last_packet

    @property
    def display_state(self) -> str:
        if self.state in ("MESSAGE_OK", "CRC_ERROR") and time.time() < self._state_hold_until:
            return self.state
        if self.state in ("MESSAGE_OK", "CRC_ERROR"):
            self.state = "LISTENING"
        return self.state

    def _analyze_window(self, chunk: np.ndarray) -> FrameAnalysis:
        windowed = chunk * self._window
        spectrum_mag = np.abs(np.fft.rfft(windowed, n=self.fft_size)) * self._window_scale

        # Per-symbol peak magnitude, exact frequency, and local guard-ring SNR
        sym_energies: Dict[str, float] = {}
        sym_peaks_hz: Dict[str, float] = {}
        sym_snrs: Dict[str, float] = {}
        for sym in ("0", "1", "SYNC"):
            sig_mask = self._sym_masks[sym]
            if np.any(sig_mask):
                vals = spectrum_mag[sig_mask]
                idx = int(np.argmax(vals))
                mag = float(vals[idx])
                sym_energies[sym] = mag
                sym_peaks_hz[sym] = float(self._sym_freqs_map[sym][idx])
                nmask = self._sym_noise_masks[sym]
                local_floor = float(np.median(spectrum_mag[nmask])) if np.any(nmask) else 1e-9
                sym_snrs[sym] = mag / max(local_floor, 1e-6)
            else:
                sym_energies[sym] = 0.0
                sym_peaks_hz[sym] = self.profile.symbol_freqs[sym]
                sym_snrs[sym] = 0.0

        # Monitored band stats for spectrogram & fallback display
        band_mags = spectrum_mag[self._band_mask]
        peak_local_idx = int(np.argmax(band_mags))
        global_peak_mag = float(band_mags[peak_local_idx])
        global_peak_freq = float(self._band_freqs[peak_local_idx])

        # Max-pool spectrogram to fixed bin count so narrow tone bands look razor-sharp
        pooled = np.empty(self.spectrum_bins, dtype=np.float32)
        n_band = band_mags.size
        for i, (idx_lo, idx_hi) in enumerate(self._spec_bin_ranges):
            pooled[i] = float(np.max(band_mags[idx_lo:idx_hi])) if idx_lo < n_band else 0.0

        floor_db = -66.0 if self.profile.name == "ultrasonic" else -60.0
        ceil_db = -6.0 if self.profile.name == "ultrasonic" else -3.0
        db = 20.0 * np.log10(np.maximum(pooled, 1e-6))
        norm_spec = np.clip((db - floor_db) / (ceil_db - floor_db), 0.0, 1.0)

        # Pick symbol with the highest LOCAL SNR (robust against room rumble tilt & speaker roll-off!)
        threshold = self._effective_threshold()
        ordered = sorted(("0", "1", "SYNC"), key=lambda s: sym_snrs[s], reverse=True)
        best_sym = ordered[0]
        runner_sym = ordered[1]
        best_mag = sym_energies[best_sym]
        best_snr = sym_snrs[best_sym]
        runner_snr = sym_snrs[runner_sym]
        runner_mag = sym_energies[runner_sym]

        snr_gate = self.profile.min_local_snr * max(0.65, min(1.8, self.threshold_scale ** 0.45))

        # Accept symbol if it clears amplitude floor, local SNR gate, AND beats runner-up cleanly
        detected: Optional[str] = None
        if (
            best_mag >= threshold
            and best_snr >= snr_gate
            and best_snr >= max(runner_snr * 1.28, runner_snr + 0.7)
            and best_mag >= runner_mag * 1.08
        ):
            detected = best_sym
            peak_freq = sym_peaks_hz[best_sym]
            peak_mag = best_mag
        else:
            peak_freq = global_peak_freq
            peak_mag = global_peak_mag
            # Track slow noise floor using quiet frames (never jump on loud bursts)
            band_med = float(np.median(band_mags))
            alpha = 0.05 if band_med < self._noise_floor * 2.5 else 0.01
            self._noise_floor = (1.0 - alpha) * self._noise_floor + alpha * min(
                band_med * 1.8, self.profile.min_threshold * 2.2
            )

        snr_db = float(20.0 * np.log10(max(best_snr, 1.0))) if best_snr > 0 else 0.0

        # Normalize overall signal level meter (0..1)
        level_floor = -62.0 if self.profile.name == "ultrasonic" else -56.0
        level_db = 20.0 * np.log10(max(peak_mag, 1e-6))
        signal_level = float(np.clip((level_db - level_floor) / (-3.0 - level_floor), 0.0, 1.0))

        return FrameAnalysis(
            spectrum=[round(float(x), 4) for x in norm_spec],
            detected_symbol=detected,
            peak_freq=round(peak_freq, 1),
            peak_mag=round(peak_mag, 5),
            signal_level=round(signal_level, 4),
            noise_floor=round(self._noise_floor, 5),
            threshold=round(threshold, 5),
            snr_db=round(snr_db, 1),
            symbol_energies={k: round(v, 5) for k, v in sym_energies.items()},
            symbol_snrs={k: round(v, 2) for k, v in sym_snrs.items()},
        )

    def _emit_symbol(self, symbol: str, duration_ms: float) -> Optional[DecodedPacket]:
        """Feed a finalized symbol segment into the packet framer."""
        min_bit_ms = 22.0
        min_sync_ms = 52.0  # forgiving for clipped/AGC'd phone recordings; still rejects brief blips

        if symbol == "SYNC":
            if duration_ms < min_sync_ms:
                return None
            self.sync_hits += 1
            if self.state != "RECEIVING":
                self.state = "RECEIVING"
                self.live_bits = ""
                self._since_last_symbol_ms = 0.0
                self.last_event = f"Start SYNC locked ({int(round(duration_ms))} ms) — receiving bits…"
                return None
            if len(self.live_bits) == 0:
                # Preamble bounce / continuation
                self._since_last_symbol_ms = 0.0
                self.last_event = f"SYNC continued ({int(round(duration_ms))} ms) — waiting for bits…"
                return None
            return self._finalize_packet()

        if duration_ms < min_bit_ms:
            return None
        if self.state == "RECEIVING":
            self.live_bits += symbol
            self._since_last_symbol_ms = 0.0
            self.last_event = f"Bit #{len(self.live_bits)} = {symbol} ({int(round(duration_ms))} ms)"
        else:
            self.last_event = f"Saw {symbol} tone ({int(round(duration_ms))} ms) — no Start SYNC yet"
        return None

    def _finalize_packet(self) -> DecodedPacket:
        self._packet_counter += 1
        bits = self.live_bits
        self._since_last_symbol_ms = 0.0

        if len(bits) < 16 or (len(bits) % 8) != 0:
            pkt = DecodedPacket(
                packet_id=self._packet_counter,
                decoded_message="",
                crc_valid=False,
                state="CRC_ERROR",
                raw_bits=bits,
                payload_bits=bits[:-8] if len(bits) > 8 else "",
                crc_expected=None,
                crc_received=f"0x{int(bits[-8:], 2):02X}" if len(bits) >= 8 else None,
                mode=self.profile.name,
                error=f"Invalid bit count ({len(bits)} bits; expected multiple of 8 >= 16).",
            )
            self.state = "CRC_ERROR"
            self.last_event = f"Partial/bad frame ({len(bits)} bits) — CRC ERROR"
            self._state_hold_until = time.time() + 4.5
            self._last_packet = pkt
            if self.on_packet:
                self.on_packet(pkt)
            return pkt

        payload_bits = bits[:-8]
        crc_bits = bits[-8:]
        payload_bytes = bits_to_bytes(payload_bits)
        received_crc = int(crc_bits, 2)
        expected_crc = crc8(payload_bytes)
        crc_ok = received_crc == expected_crc

        try:
            decoded_text = payload_bytes.decode("utf-8")
            utf8_ok = True
            decode_err: Optional[str] = None
        except UnicodeDecodeError as exc:
            decoded_text = payload_bytes.decode("utf-8", errors="replace")
            utf8_ok = False
            decode_err = f"UTF-8 decode error: {exc}"

        valid = crc_ok and utf8_ok
        state: Literal["MESSAGE_OK", "CRC_ERROR"] = "MESSAGE_OK" if valid else "CRC_ERROR"
        if not crc_ok and decode_err is None:
            decode_err = f"CRC mismatch (expected 0x{expected_crc:02X}, got 0x{received_crc:02X})"

        pkt = DecodedPacket(
            packet_id=self._packet_counter,
            decoded_message=decoded_text,
            crc_valid=valid,
            state=state,
            raw_bits=bits,
            payload_bits=payload_bits,
            crc_expected=f"0x{expected_crc:02X}",
            crc_received=f"0x{received_crc:02X}",
            mode=self.profile.name,
            error=decode_err,
        )
        self.state = state
        self.last_event = (
            f"Decoded OK: {decoded_text!r} ({expected_crc:#04x})"
            if valid
            else f"CRC ERROR ({len(bits)} bits, exp 0x{expected_crc:02X}, got 0x{received_crc:02X})"
        )
        self._state_hold_until = time.time() + 4.5
        self._last_packet = pkt
        if self.on_packet:
            self.on_packet(pkt)
        return pkt

    def _step_symbol_tracker(self, frame: FrameAnalysis) -> Optional[DecodedPacket]:
        sym = frame.detected_symbol
        mag = frame.peak_mag
        emitted_pkt: Optional[DecodedPacket] = None

        # Require ~15 ms (2 consecutive drop frames) to close a symbol, preventing
        # single-frame acoustic multipath glitches from splitting one bit in half.
        min_gap_ms = 14.5

        if sym is None:
            if self._active_symbol is not None:
                self._gap_ms += self._hop_ms
                if self._gap_ms >= min_gap_ms:
                    emitted_pkt = self._emit_symbol(self._active_symbol, self._active_ms)
                    self._active_symbol = None
                    self._active_ms = 0.0
                    self._active_peak_mag = 0.0
                    self._valley_mag = 0.0
                    self._in_dip = False
            else:
                self._gap_ms += self._hop_ms
        else:
            if self._active_symbol is None:
                self._active_symbol = sym
                self._active_ms = self._hop_ms
                self._active_peak_mag = mag
                self._valley_mag = mag
                self._in_dip = False
                self._gap_ms = 0.0
            elif sym == self._active_symbol:
                # Clear brief 1-frame dropout if it didn't reach min_gap_ms
                if self._gap_ms > 0.0:
                    self._active_ms += self._gap_ms
                    self._gap_ms = 0.0

                # Energy-drop edge detector for reverberant rooms where echoes fill silence gaps
                if not self._in_dip:
                    if mag > self._active_peak_mag:
                        self._active_peak_mag = mag
                    elif mag < self._active_peak_mag * 0.52 and self._active_ms >= 28.0:
                        self._in_dip = True
                        self._valley_mag = mag
                    self._active_ms += self._hop_ms
                else:
                    if mag < self._valley_mag:
                        self._valley_mag = mag
                    if mag >= max(self._valley_mag * 1.42, self._active_peak_mag * 0.65):
                        emitted_pkt = self._emit_symbol(self._active_symbol, self._active_ms)
                        self._active_ms = self._hop_ms
                        self._active_peak_mag = mag
                        self._valley_mag = mag
                        self._in_dip = False
                    else:
                        self._active_ms += self._hop_ms
            else:
                # Direct transition to a different symbol
                emitted_pkt = self._emit_symbol(self._active_symbol, self._active_ms)
                self._active_symbol = sym
                self._active_ms = self._hop_ms
                self._active_peak_mag = mag
                self._valley_mag = mag
                self._in_dip = False
                self._gap_ms = 0.0

        # Watchdog timeout if a transmission stops mid-packet
        if self.state == "RECEIVING":
            self._since_last_symbol_ms += self._hop_ms
            if self._active_symbol is None and self._since_last_symbol_ms > 2400.0:
                if len(self.live_bits) > 0:
                    emitted_pkt = self._finalize_packet()
                else:
                    self.state = "LISTENING"
                self._since_last_symbol_ms = 0.0

        return emitted_pkt

    def process_samples(
        self, samples: np.ndarray
    ) -> Tuple[List[FrameAnalysis], List[DecodedPacket]]:
        """Process a chunk of mono float32 audio samples."""
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1)
        chunk = np.asarray(samples, dtype=np.float32)
        if chunk.size == 0:
            return [], []

        self.input_rms = float(np.sqrt(np.mean(chunk * chunk)))

        if self._buffer.size == 0:
            self._buffer = chunk.copy()
        else:
            self._buffer = np.concatenate([self._buffer, chunk])

        frames: List[FrameAnalysis] = []
        packets: List[DecodedPacket] = []

        idx = 0
        limit = self._buffer.size - self.window_size
        while idx <= limit:
            window_chunk = self._buffer[idx : idx + self.window_size]
            frame = self._analyze_window(window_chunk)
            self.last_frame = frame
            frames.append(frame)
            pkt = self._step_symbol_tracker(frame)
            if pkt is not None:
                packets.append(pkt)
            idx += self.hop_size

        if idx > 0:
            self._buffer = self._buffer[idx:]

        return frames, packets

    def flush(self) -> List[DecodedPacket]:
        """Push short trailing silence so a final END SYNC marker gets finalized."""
        silence = np.zeros(self.window_size * 4, dtype=np.float32)
        _, packets = self.process_samples(silence)
        return packets


def run_loopback(
    message: str,
    mode: ModeName = "audible",
    tone_ms: int = DEFAULT_TONE_MS,
    gap_ms: Optional[int] = None,
    noise_level: float = 0.0,
) -> Tuple[EncodedPacket, Optional[DecodedPacket], List[FrameAnalysis]]:
    """Run software loopback: encode -> (optional noise) -> decode directly in memory."""
    encoded = encode_message(message=message, mode=mode, tone_ms=tone_ms, gap_ms=gap_ms)
    signal = encoded.audio.copy()
    if noise_level > 0.0:
        rng = np.random.default_rng(42)
        signal = signal + rng.normal(0.0, noise_level, size=signal.shape).astype(np.float32)

    decoder = AFSKDecoder(mode=mode, sample_rate=encoded.sample_rate)
    all_frames: List[FrameAnalysis] = []
    all_packets: List[DecodedPacket] = []

    block_size = 1024
    for start in range(0, len(signal), block_size):
        frames, packets = decoder.process_samples(signal[start : start + block_size])
        all_frames.extend(frames)
        all_packets.extend(packets)

    all_packets.extend(decoder.flush())
    decoded = all_packets[-1] if all_packets else None
    return encoded, decoded, all_frames
