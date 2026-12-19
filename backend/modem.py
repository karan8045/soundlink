"""Core AFSK (Audio Frequency-Shift Keying) modulation and demodulation engine.

Supports two switchable frequency profiles:
- audible:    1000 Hz (0), 2000 Hz (1), 3000 Hz (SYNC), spectrum 500-4000 Hz
- ultrasonic: 17000 Hz (0), 18000 Hz (1), 19000 Hz (SYNC), spectrum 16000-20000 Hz

Packet format:
    [SYNC (2x tone_ms)] -> [UTF-8 payload bytes (MSB first)]
    -> [CRC-8 checksum (MSB first)] -> [SYNC (2x tone_ms)]
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
from scipy.signal import get_window

SAMPLE_RATE = 44100
DEFAULT_TONE_MS = 80
DEFAULT_GAP_MS = 25
DEFAULT_AMPLITUDE = 0.75
DEFAULT_TOLERANCE_HZ = 150.0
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
    min_threshold: float = 0.015

    @property
    def symbol_freqs(self) -> Dict[str, float]:
        return {
            "0": self.freq_0,
            "1": self.freq_1,
            "SYNC": self.freq_sync,
        }


PROFILES: Dict[ModeName, FrequencyProfile] = {
    "audible": FrequencyProfile(
        name="audible",
        label="Audible (1/2/3 kHz)",
        freq_0=1000.0,
        freq_1=2000.0,
        freq_sync=3000.0,
        spec_min=500.0,
        spec_max=4000.0,
        tolerance_hz=150.0,
        min_threshold=0.018,
    ),
    "ultrasonic": FrequencyProfile(
        name="ultrasonic",
        label="Ultrasonic (17/18/19 kHz)",
        freq_0=17000.0,
        freq_1=18000.0,
        freq_sync=19000.0,
        spec_min=16000.0,
        spec_max=20000.0,
        tolerance_hz=150.0,
        min_threshold=0.004,
    ),
}

SPEED_PRESETS: Dict[str, Dict[str, int]] = {
    "slow": {"tone_ms": 140, "gap_ms": 40},
    "normal": {"tone_ms": 80, "gap_ms": 25},
    "fast": {"tone_ms": 45, "gap_ms": 18},
}


def resolve_profile(mode: str) -> FrequencyProfile:
    key = mode.strip().lower()
    if key not in PROFILES:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'audible' or 'ultrasonic'.")
    return PROFILES[key]  # type: ignore[index]


def default_gap_for_tone(tone_ms: int) -> int:
    """Return exact 25 ms gap for default 80 ms tones, scaling smoothly for other speeds."""
    for preset in SPEED_PRESETS.values():
        if preset["tone_ms"] == tone_ms:
            return preset["gap_ms"]
    return max(12, min(60, int(round(tone_ms * 0.3125))))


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
    lead_silence_ms: int = 100,
    trail_silence_ms: int = 120,
) -> EncodedPacket:
    """Encode a UTF-8 string into an AFSK float32 audio waveform."""
    if not isinstance(message, str) or len(message) == 0:
        raise ValueError("Message must be a non-empty string.")
    if tone_ms < 20 or tone_ms > 500:
        raise ValueError("tone_ms must be between 20 and 500.")

    profile = resolve_profile(mode)
    resolved_gap_ms = default_gap_for_tone(tone_ms) if gap_ms is None else int(gap_ms)
    if resolved_gap_ms < 8 or resolved_gap_ms > 200:
        raise ValueError("gap_ms must be between 8 and 200.")

    payload_bytes = message.encode("utf-8")
    crc_val = crc8(payload_bytes)
    payload_bits = bytes_to_bits(payload_bytes)
    crc_bits = f"{crc_val:08b}"
    raw_bits = payload_bits + crc_bits

    sync_tone = generate_tone(profile.freq_sync, tone_ms * 2.0, sample_rate, amplitude)
    tone_0 = generate_tone(profile.freq_0, float(tone_ms), sample_rate, amplitude)
    tone_1 = generate_tone(profile.freq_1, float(tone_ms), sample_rate, amplitude)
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
    symbol_energies: Dict[str, float]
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
    """Streaming Hann-window FFT AFSK demodulator with energy-drop edge detection.

    Handles:
    - Both Audible (1/2/3 kHz) and Ultrasonic (17/18/19 kHz) profiles
    - Consecutive identical bits (00, 11) via silence-gap AND energy-drop edge detection
    - Slow / Normal / Fast speeds seamlessly without requiring hardcoded tone_ms
    - Adaptive noise-floor rejection plus configurable sensitivity threshold
    - Crisp zero-padded FFT bins for real-time spectrogram rendering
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
        self.sample_rate = sample_rate
        self.window_size = window_size
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.spectrum_bins = spectrum_bins
        self.threshold_scale = float(threshold_scale)
        self.on_packet = on_packet

        self._window = get_window("hann", window_size, fftbins=True).astype(np.float32)
        # Coherent gain normalization so a unit-amplitude sine wave reads ~1.0 at peak
        self._window_scale = float(2.0 / np.sum(self._window))
        self._freqs = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)
        self._hop_ms = (hop_size / float(sample_rate)) * 1000.0

        self.profile: FrequencyProfile = resolve_profile(mode)
        self._setup_profile_masks()

        self._buffer = np.zeros(0, dtype=np.float32)
        self._packet_counter = 0
        self.reset_state(keep_mode=True)

    def _setup_profile_masks(self) -> None:
        p = self.profile
        self._band_mask = (self._freqs >= p.spec_min) & (self._freqs <= p.spec_max)
        self._band_freqs = self._freqs[self._band_mask]
        self._band_indices = np.nonzero(self._band_mask)[0]

        self._sym_masks: Dict[str, np.ndarray] = {}
        for sym, freq in p.symbol_freqs.items():
            self._sym_masks[sym] = (self._freqs >= (freq - p.tolerance_hz)) & (
                self._freqs <= (freq + p.tolerance_hz)
            )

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
        self.threshold_scale = max(0.25, min(4.0, float(scale)))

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

        # Latest telemetry snapshot
        self.last_frame = FrameAnalysis(
            spectrum=[0.0] * self.spectrum_bins,
            detected_symbol=None,
            peak_freq=0.0,
            peak_mag=0.0,
            signal_level=0.0,
            noise_floor=self._noise_floor,
            threshold=self._effective_threshold(),
            symbol_energies={"0": 0.0, "1": 0.0, "SYNC": 0.0},
        )

    def _effective_threshold(self) -> float:
        base = self.profile.min_threshold * self.threshold_scale
        adaptive = self._noise_floor * 3.4 * self.threshold_scale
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

        # Per-symbol peak magnitude within ±tolerance_hz
        sym_energies: Dict[str, float] = {}
        for sym, mask in self._sym_masks.items():
            sym_energies[sym] = float(np.max(spectrum_mag[mask])) if np.any(mask) else 0.0

        # Monitored band stats
        band_mags = spectrum_mag[self._band_mask]
        peak_local_idx = int(np.argmax(band_mags))
        peak_mag = float(band_mags[peak_local_idx])
        peak_freq = float(self._band_freqs[peak_local_idx])
        band_median = float(np.median(band_mags)) + 1e-9

        # Resample monitored band to fixed bin count using max-pooling per bin so thin
        # tone lines stay razor-sharp on the waterfall spectrogram.
        pooled = np.empty(self.spectrum_bins, dtype=np.float32)
        n_band = band_mags.size
        for i, (idx_lo, idx_hi) in enumerate(self._spec_bin_ranges):
            pooled[i] = float(np.max(band_mags[idx_lo:idx_hi])) if idx_lo < n_band else 0.0

        # Convert magnitude to normalized [0, 1] log scale for crisp spectrogram contrast
        # -54 dB floor -> 0.0, -2 dB -> 1.0 (adjust slightly higher sensitivity in ultrasonic mode)
        floor_db = -62.0 if self.profile.name == "ultrasonic" else -54.0
        ceil_db = -4.0 if self.profile.name == "ultrasonic" else -2.0
        db = 20.0 * np.log10(np.maximum(pooled, 1e-6))
        norm_spec = np.clip((db - floor_db) / (ceil_db - floor_db), 0.0, 1.0)

        # Tone detection with adaptive threshold + tonal dominance check
        threshold = self._effective_threshold()
        best_sym = max(sym_energies, key=sym_energies.get)  # type: ignore[arg-type]
        best_mag = sym_energies[best_sym]

        # Check peak frequency falls within ±tolerance_hz of best_sym AND dominates band floor
        target_freq = self.profile.symbol_freqs[best_sym]
        within_tol = abs(peak_freq - target_freq) <= self.profile.tolerance_hz
        tonal_snr = peak_mag / band_median

        detected: Optional[str] = None
        if within_tol and best_mag >= threshold and tonal_snr >= 4.2:
            detected = best_sym
            # Ensure we only match the strongest tone if peak is genuinely there
        else:
            # Update noise floor slowly using quiet frames (never jump up on loud bursts)
            alpha = 0.06 if peak_mag < self._noise_floor * 2.5 else 0.008
            self._noise_floor = (1.0 - alpha) * self._noise_floor + alpha * min(
                peak_mag, self.profile.min_threshold * 2.0
            )

        # Normalize overall signal level meter (0..1)
        level_floor = -58.0 if self.profile.name == "ultrasonic" else -50.0
        level_db = 20.0 * np.log10(max(peak_mag, 1e-6))
        signal_level = float(np.clip((level_db - level_floor) / (-2.0 - level_floor), 0.0, 1.0))

        return FrameAnalysis(
            spectrum=[round(float(x), 4) for x in norm_spec],
            detected_symbol=detected,
            peak_freq=round(peak_freq, 1),
            peak_mag=round(peak_mag, 5),
            signal_level=round(signal_level, 4),
            noise_floor=round(self._noise_floor, 5),
            threshold=round(threshold, 5),
            symbol_energies={k: round(v, 5) for k, v in sym_energies.items()},
        )

    def _emit_symbol(self, symbol: str, duration_ms: float) -> Optional[DecodedPacket]:
        """Feed a finalized symbol segment into the packet framer."""
        min_bit_ms = 22.0
        min_sync_ms = 58.0  # 2x tone_ms in Fast (90ms), Normal (160ms), Slow (280ms)

        if symbol == "SYNC":
            if duration_ms < min_sync_ms:
                return None
            if self.state != "RECEIVING":
                # Start of a new packet
                self.state = "RECEIVING"
                self.live_bits = ""
                self._since_last_symbol_ms = 0.0
                return None
            # Already receiving: if no bits yet, treat as preamble continuation/bounce
            if len(self.live_bits) == 0:
                self._since_last_symbol_ms = 0.0
                return None
            # End of packet -> verify CRC and decode UTF-8
            return self._finalize_packet()

        # Bit symbol ("0" or "1")
        if duration_ms < min_bit_ms:
            return None
        if self.state == "RECEIVING":
            self.live_bits += symbol
            self._since_last_symbol_ms = 0.0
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
            self._state_hold_until = time.time() + 4.0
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
        self._state_hold_until = time.time() + 4.0
        self._last_packet = pkt
        if self.on_packet:
            self.on_packet(pkt)
        return pkt

    def _step_symbol_tracker(self, frame: FrameAnalysis) -> Optional[DecodedPacket]:
        sym = frame.detected_symbol
        mag = frame.peak_mag
        emitted_pkt: Optional[DecodedPacket] = None

        min_gap_ms = 8.5  # single hop (~8.7 ms) of clear silence breaks consecutive identical bits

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
            # We heard a valid symbol in this frame
            if self._active_symbol is None:
                self._active_symbol = sym
                self._active_ms = self._hop_ms
                self._active_peak_mag = mag
                self._valley_mag = mag
                self._in_dip = False
                self._gap_ms = 0.0
            elif sym == self._active_symbol:
                # Check for an energy-drop dip inside a held identical tone (handles room echo!)
                if self._gap_ms > 0.0:
                    # Brief single-frame drop that rebounded: treat as gap split if already had decent tone
                    if self._active_ms >= 28.0 and mag >= self._active_peak_mag * 0.50:
                        emitted_pkt = self._emit_symbol(self._active_symbol, self._active_ms)
                        self._active_ms = self._hop_ms
                        self._active_peak_mag = mag
                        self._valley_mag = mag
                        self._in_dip = False
                        self._gap_ms = 0.0
                        return emitted_pkt
                    self._gap_ms = 0.0

                if not self._in_dip:
                    if mag > self._active_peak_mag:
                        self._active_peak_mag = mag
                    elif mag < self._active_peak_mag * 0.42 and self._active_ms >= 25.0:
                        self._in_dip = True
                        self._valley_mag = mag
                    self._active_ms += self._hop_ms
                else:
                    if mag < self._valley_mag:
                        self._valley_mag = mag
                    if mag >= max(self._valley_mag * 1.55, self._active_peak_mag * 0.62):
                        # Rebound after dip -> consecutive identical bit edge!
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
            if self._active_symbol is None and self._since_last_symbol_ms > 2200.0:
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
        silence = np.zeros(self.window_size * 2, dtype=np.float32)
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
