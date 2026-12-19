"""Real-time audio I/O engine powered by sounddevice and AFSKDecoder."""

from __future__ import annotations

import collections
import threading
import time
from typing import Deque, Dict, List, Optional

import numpy as np

from .modem import (
    AFSKDecoder,
    DecodedPacket,
    EncodedPacket,
    FrameAnalysis,
    ModeName,
    SAMPLE_RATE,
    SPECTRUM_BINS,
    resolve_profile,
)

try:
    import sounddevice as sd

    SD_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - hardware/OS dependent
    sd = None  # type: ignore[assignment]
    SD_IMPORT_ERROR = str(exc)


class AudioEngine:
    """Manages microphone capture, speaker playback, and live telemetry state."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.mode: ModeName = "audible"
        self.decoder = AFSKDecoder(mode=self.mode, sample_rate=SAMPLE_RATE)

        self.listening: bool = False
        self.transmitting: bool = False
        self.input_device: Optional[int] = None
        self.output_device: Optional[int] = None
        self.input_samplerate: int = SAMPLE_RATE
        self.last_error: Optional[str] = None

        self._stream: Optional[object] = None
        self._tx_thread: Optional[threading.Thread] = None
        self._tx_cancel = threading.Event()

        # Live telemetry packet tracking
        self._latest_packet: Optional[Dict[str, object]] = None
        self._latest_packet_source: str = "mic"
        self._packet_seq: int = 0

        # Software loopback waterfall replay buffer (~25 Hz frames)
        self._replay_queue: Deque[Dict[str, object]] = collections.deque(maxlen=400)
        self._last_tx_end: float = 0.0

        # Also hook decoder callback so live mic packets are immediately captured
        self.decoder.on_packet = self._on_live_packet

    def _on_live_packet(self, pkt: DecodedPacket) -> None:
        with self._lock:
            self._packet_seq += 1
            data = pkt.to_dict()
            data["packet_id"] = self._packet_seq
            data["source"] = "mic"
            self._latest_packet = data
            self._latest_packet_source = "mic"

    def _ensure_sounddevice(self) -> None:
        if sd is None:
            raise RuntimeError(
                f"sounddevice is unavailable: {SD_IMPORT_ERROR or 'PortAudio not loaded'}. "
                "Install requirements in your venv (pip install sounddevice)."
            )

    def list_devices(self) -> Dict[str, object]:
        if sd is None:
            return {
                "available": False,
                "error": SD_IMPORT_ERROR or "sounddevice unavailable",
                "default_input": None,
                "default_output": None,
                "inputs": [],
                "outputs": [],
            }

        try:
            devices = sd.query_devices()
            default_in, default_out = sd.default.device
        except Exception as exc:
            return {
                "available": False,
                "error": str(exc),
                "default_input": None,
                "default_output": None,
                "inputs": [],
                "outputs": [],
            }

        inputs: List[Dict[str, object]] = []
        outputs: List[Dict[str, object]] = []
        for idx, dev in enumerate(devices):
            info = {
                "index": idx,
                "name": str(dev.get("name", f"Device {idx}")),
                "max_input_channels": int(dev.get("max_input_channels", 0)),
                "max_output_channels": int(dev.get("max_output_channels", 0)),
                "default_samplerate": float(dev.get("default_samplerate", SAMPLE_RATE)),
                "is_default_input": idx == default_in,
                "is_default_output": idx == default_out,
            }
            if info["max_input_channels"] > 0:
                inputs.append(info)
            if info["max_output_channels"] > 0:
                outputs.append(info)

        return {
            "available": True,
            "error": None,
            "default_input": int(default_in) if default_in is not None and default_in >= 0 else None,
            "default_output": int(default_out) if default_out is not None and default_out >= 0 else None,
            "inputs": inputs,
            "outputs": outputs,
        }

    def set_mode(self, mode: ModeName) -> ModeName:
        profile = resolve_profile(mode)
        with self._lock:
            changed = profile.name != self.mode
            self.mode = profile.name
            self.decoder.set_mode(profile.name)
            if changed:
                self._replay_queue.clear()
        return profile.name

    def set_sensitivity(self, threshold_scale: float) -> float:
        with self._lock:
            self.decoder.set_threshold_scale(threshold_scale)
            return self.decoder.threshold_scale

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        if status:
            # Keep non-fatal xrun messages quiet unless severe
            pass
        mono = indata[:, 0] if indata.ndim > 1 else indata
        with self._lock:
            if not self.listening:
                return
            self.decoder.process_samples(mono)

    def start_listener(self, device: Optional[int] = None) -> Dict[str, object]:
        self._ensure_sounddevice()
        with self._lock:
            if self.listening and self._stream is not None:
                return {"listening": True, "device": self.input_device, "mode": self.mode}

            self.decoder.reset_state(keep_mode=True)
            self.last_error = None
            target_device = device if device is not None else self.input_device

            try:
                stream = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    blocksize=1024,
                    device=target_device,
                    channels=1,
                    dtype="float32",
                    callback=self._audio_callback,
                )
                stream.start()
                actual_sr = int(round(stream.samplerate))
            except Exception as first_exc:
                # Fallback to device's native default sample rate (e.g. 48 kHz mics / headsets)
                try:
                    dev_info = sd.query_devices(target_device, "input")
                    fallback_sr = int(round(float(dev_info.get("default_samplerate", SAMPLE_RATE))))
                    stream = sd.InputStream(
                        samplerate=fallback_sr,
                        blocksize=1024,
                        device=target_device,
                        channels=1,
                        dtype="float32",
                        callback=self._audio_callback,
                    )
                    stream.start()
                    actual_sr = int(round(stream.samplerate))
                except Exception as exc:
                    self.last_error = str(exc)
                    raise RuntimeError(f"Failed to start microphone stream: {first_exc} (fallback failed: {exc})") from exc

            self.input_samplerate = actual_sr
            self.decoder.set_sample_rate(actual_sr)
            self._stream = stream
            self.input_device = target_device
            self.listening = True
            return {
                "listening": True,
                "device": self.input_device,
                "mode": self.mode,
                "sample_rate": actual_sr,
            }

    def stop_listener(self) -> Dict[str, object]:
        with self._lock:
            stream = self._stream
            self._stream = None
            self.listening = False
            self.decoder.reset_state(keep_mode=True)

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

        return {"listening": False, "mode": self.mode}

    def play_waveform(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        device: Optional[int] = None,
        blocking: bool = False,
    ) -> None:
        """Play a raw float32 mono waveform through the speaker."""
        self._ensure_sounddevice()

        with self._lock:
            if self.transmitting:
                raise RuntimeError("A transmission is already in progress.")
            self.transmitting = True
            self.last_error = None
            self._tx_cancel.clear()
            target_device = device if device is not None else self.output_device
            self.output_device = target_device

        duration_s = len(audio) / float(sample_rate)

        def _worker() -> None:
            try:
                sd.play(
                    audio,
                    samplerate=sample_rate,
                    device=target_device,
                    blocking=False,
                )
                start_t = time.monotonic()
                while time.monotonic() - start_t < duration_s + 0.05:
                    if self._tx_cancel.is_set():
                        sd.stop()
                        break
                    time.sleep(0.02)
                sd.wait()
            except Exception as exc:
                with self._lock:
                    self.last_error = f"Playback error: {exc}"
            finally:
                with self._lock:
                    self.transmitting = False
                    self._last_tx_end = time.time()

        if blocking:
            _worker()
        else:
            t = threading.Thread(target=_worker, name="soundlink-tx", daemon=True)
            self._tx_thread = t
            t.start()

    def play_encoded(
        self,
        encoded: EncodedPacket,
        device: Optional[int] = None,
        blocking: bool = False,
    ) -> None:
        """Play encoded float32 PCM waveform through the speaker."""
        self.play_waveform(
            encoded.audio,
            sample_rate=encoded.sample_rate,
            device=device,
            blocking=blocking,
        )

    def stop_playback(self) -> None:
        self._tx_cancel.set()
        if sd is not None:
            try:
                sd.stop()
            except Exception:
                pass

    def enqueue_loopback_replay(
        self,
        encoded: EncodedPacket,
        decoded: Optional[DecodedPacket],
        frames: List[FrameAnalysis],
    ) -> Dict[str, object]:
        """Queue decoded loopback spectrum frames so the HUD waterfall animates cleanly."""
        profile = resolve_profile(encoded.mode)
        with self._lock:
            self._packet_seq += 1
            seq = self._packet_seq

            pkt_dict: Optional[Dict[str, object]] = None
            if decoded is not None:
                pkt_dict = decoded.to_dict()
                pkt_dict["packet_id"] = seq
                pkt_dict["source"] = "loopback"
                self._latest_packet = pkt_dict
                self._latest_packet_source = "loopback"

            # Subsample FFT frames to ~25 Hz (every ~4th frame since hop_ms ~8.7ms -> 115 Hz)
            step = max(1, int(round(40.0 / ((self.decoder.hop_size / SAMPLE_RATE) * 1000.0))))
            sampled = frames[::step] if frames else []
            # Cap replay frames so long messages still animate briskly (~1-2.5s max)
            if len(sampled) > 65:
                stride = len(sampled) / 65.0
                sampled = [sampled[int(i * stride)] for i in range(65)]

            self._replay_queue.clear()
            n_frames = len(sampled)
            total_bits = len(encoded.raw_bits)
            for idx, frame in enumerate(sampled):
                progress = (idx + 1) / float(max(1, n_frames))
                bits_shown = int(round(progress * total_bits))
                is_last = idx == n_frames - 1
                self._replay_queue.append(
                    {
                        "mode": profile.name,
                        "freq_min": profile.spec_min,
                        "freq_max": profile.spec_max,
                        "symbol_freqs": profile.symbol_freqs,
                        "spectrum": frame.spectrum,
                        "detected_symbol": frame.detected_symbol,
                        "peak_freq": frame.peak_freq,
                        "signal_level": frame.signal_level,
                        "noise_floor": frame.noise_floor,
                        "threshold": frame.threshold,
                        "snr_db": frame.snr_db,
                        "symbol_energies": frame.symbol_energies,
                        "symbol_snrs": frame.symbol_snrs,
                        "sample_rate": self.input_samplerate,
                        "input_rms": round(float(frame.peak_mag * 0.7), 4),
                        "sync_hits": 1 if is_last else 0,
                        "last_event": (
                            f"Loopback decoded: {pkt_dict['decoded_message']!r}"
                            if (is_last and pkt_dict and pkt_dict.get("crc_valid"))
                            else "Loopback replay in progress…"
                        ),
                        "state": (
                            pkt_dict["state"]
                            if (is_last and pkt_dict is not None)
                            else "RECEIVING"
                        ),
                        "live_bits": encoded.raw_bits[:bits_shown],
                        "decoded_message": pkt_dict["decoded_message"] if (is_last and pkt_dict) else None,
                        "crc_valid": pkt_dict["crc_valid"] if (is_last and pkt_dict) else None,
                        "crc_expected": pkt_dict["crc_expected"] if (is_last and pkt_dict) else None,
                        "crc_received": pkt_dict["crc_received"] if (is_last and pkt_dict) else None,
                        "packet_id": seq if (is_last and pkt_dict) else None,
                        "packet_error": pkt_dict.get("error") if (is_last and pkt_dict) else None,
                        "source": "loopback",
                        "listening": self.listening,
                        "transmitting": self.transmitting,
                        "timestamp": time.time(),
                        "error": self.last_error,
                    }
                )

            return pkt_dict or {}

    def get_telemetry(self) -> Dict[str, object]:
        with self._lock:
            # Play back queued software loopback frames first so the waterfall visibly sweeps
            if self._replay_queue:
                item = self._replay_queue.popleft()
                item["listening"] = self.listening
                item["transmitting"] = self.transmitting
                return item

            profile = self.decoder.profile
            frame = self.decoder.last_frame
            if self.listening:
                state = self.decoder.display_state
                spectrum = frame.spectrum
                detected = frame.detected_symbol
                peak_freq = frame.peak_freq
                signal_level = frame.signal_level
                sym_energies = frame.symbol_energies
                live_bits = self.decoder.live_bits
            else:
                state = "IDLE"
                spectrum = [0.0] * SPECTRUM_BINS
                detected = None
                peak_freq = 0.0
                signal_level = 0.0
                sym_energies = {"0": 0.0, "1": 0.0, "SYNC": 0.0}
                live_bits = ""

            pkt = self._latest_packet
            return {
                "mode": profile.name,
                "freq_min": profile.spec_min,
                "freq_max": profile.spec_max,
                "symbol_freqs": profile.symbol_freqs,
                "spectrum": spectrum,
                "detected_symbol": detected,
                "peak_freq": peak_freq,
                "signal_level": signal_level,
                "noise_floor": frame.noise_floor,
                "threshold": frame.threshold,
                "snr_db": frame.snr_db if self.listening else 0.0,
                "symbol_energies": sym_energies,
                "symbol_snrs": frame.symbol_snrs if self.listening else {"0": 0.0, "1": 0.0, "SYNC": 0.0},
                "sample_rate": self.input_samplerate,
                "input_rms": round(self.decoder.input_rms, 5) if self.listening else 0.0,
                "sync_hits": self.decoder.sync_hits if self.listening else 0,
                "last_event": self.decoder.last_event if self.listening else "Microphone stopped",
                "state": state,
                "live_bits": live_bits,
                "decoded_message": pkt["decoded_message"] if pkt else None,
                "crc_valid": pkt["crc_valid"] if pkt else None,
                "crc_expected": pkt["crc_expected"] if pkt else None,
                "crc_received": pkt["crc_received"] if pkt else None,
                "packet_id": pkt["packet_id"] if pkt else None,
                "packet_error": pkt.get("error") if pkt else None,
                "packet_timestamp": pkt["timestamp"] if pkt else None,
                "source": pkt.get("source", "mic") if pkt else "mic",
                "listening": self.listening,
                "transmitting": self.transmitting,
                "threshold_scale": self.decoder.threshold_scale,
                "timestamp": time.time(),
                "error": self.last_error,
            }

    def shutdown(self) -> None:
        self.stop_playback()
        self.stop_listener()
