"""Automated verification tests for SoundLink wideband AFSK modem and FastAPI backend."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from backend.modem import (
    AFSKDecoder,
    PROFILES,
    SAMPLE_RATE,
    crc8,
    encode_message,
    run_loopback,
)


class TestSoundLinkModem(unittest.TestCase):
    def test_crc8_known_vector(self) -> None:
        self.assertEqual(crc8(b"123456789"), 0xF4)

    def test_audible_profiles_have_no_close_harmonics(self) -> None:
        p = PROFILES["audible"]
        freqs = [p.freq_0, p.freq_1, p.freq_sync]
        # Verify adjacent symbols are widely spaced (>= 1250 Hz) and inside 8 kHz phone-recording band
        self.assertGreaterEqual(p.freq_1 - p.freq_0, 1250.0)
        self.assertGreaterEqual(p.freq_sync - p.freq_1, 1250.0)
        self.assertLessEqual(p.freq_sync, 3900.0)
        # Verify no harmonic (2x..7x) of any lower tone lands within tolerance + 100 Hz of a higher tone
        for lo in freqs:
            for hi in freqs:
                if hi <= lo:
                    continue
                for n in range(2, 8):
                    self.assertGreaterEqual(
                        abs(lo * n - hi),
                        p.tolerance_hz + 100.0,
                        f"Harmonic {n}x{lo}={lo*n} too close to {hi}",
                    )

    def test_loopback_audible_all_speeds(self) -> None:
        messages = [
            "HELLO WORLD",
            "0000",
            "~~~~",
            "A",
            "Hi 123!",
            "Ping 📡",
        ]
        for tone_ms, gap_ms in ((150, 50), (90, 35), (55, 25)):
            for msg in messages:
                with self.subTest(mode="audible", tone_ms=tone_ms, msg=msg):
                    enc, dec, frames = run_loopback(msg, mode="audible", tone_ms=tone_ms, gap_ms=gap_ms)
                    self.assertIsNotNone(dec, f"Failed to decode {msg!r} at {tone_ms}ms")
                    self.assertTrue(dec.crc_valid, f"CRC invalid for {msg!r}: {dec.error}")
                    self.assertEqual(dec.decoded_message, msg)
                    self.assertEqual(dec.raw_bits, enc.raw_bits)
                    self.assertGreater(len(frames), 10)

    def test_loopback_ultrasonic_all_speeds(self) -> None:
        for tone_ms, gap_ms in ((150, 50), (90, 35), (55, 25)):
            msg = "STEALTH 18k"
            with self.subTest(mode="ultrasonic", tone_ms=tone_ms):
                enc, dec, _ = run_loopback(msg, mode="ultrasonic", tone_ms=tone_ms, gap_ms=gap_ms)
                self.assertIsNotNone(dec)
                self.assertTrue(dec.crc_valid, dec.error)
                self.assertEqual(dec.decoded_message, msg)
                self.assertEqual(dec.raw_bits, enc.raw_bits)

    def test_noisy_channel_loopback(self) -> None:
        msg = "NOISE TEST 0011"
        enc, dec, _ = run_loopback(msg, mode="audible", tone_ms=90, gap_ms=35, noise_level=0.06)
        self.assertIsNotNone(dec)
        self.assertTrue(dec.crc_valid, dec.error)
        self.assertEqual(dec.decoded_message, msg)
        self.assertEqual(dec.raw_bits, enc.raw_bits)

    def test_quiet_speaker_pickup_across_room(self) -> None:
        msg = "QUIET RX 00"
        enc = encode_message(msg, mode="audible", tone_ms=90, gap_ms=35)
        rng = np.random.default_rng(11)
        # Only 3% amplitude + gentle ambient room noise
        rx = (enc.audio * 0.03 + rng.normal(0.0, 0.0012, size=enc.audio.shape)).astype(np.float32)

        decoder = AFSKDecoder(mode="audible", sample_rate=SAMPLE_RATE)
        pkts = []
        for i in range(0, len(rx), 1024):
            _, p = decoder.process_samples(rx[i : i + 1024])
            pkts.extend(p)
        pkts.extend(decoder.flush())
        self.assertTrue(len(pkts) >= 1, "Failed to decode quiet 3% amplitude signal")
        self.assertTrue(pkts[-1].crc_valid, pkts[-1].error)
        self.assertEqual(pkts[-1].decoded_message, msg)

    def test_harmonic_distortion_and_low_rumble(self) -> None:
        msg = "HARMONICS OK"
        enc = encode_message(msg, mode="audible", tone_ms=90, gap_ms=35)
        # Nonlinear soft-clipping produces strong 2nd & 3rd harmonics on real laptop speakers
        distorted = np.tanh(enc.audio * 2.4).astype(np.float32) * 0.35
        t = np.arange(len(distorted), dtype=np.float64) / SAMPLE_RATE
        # Add heavy low-frequency fan/AC rumble at 180 Hz and 420 Hz
        rumble = (0.14 * np.sin(2 * np.pi * 180 * t) + 0.08 * np.sin(2 * np.pi * 420 * t)).astype(np.float32)
        rx = distorted + rumble

        decoder = AFSKDecoder(mode="audible", sample_rate=SAMPLE_RATE)
        pkts = []
        for i in range(0, len(rx), 1024):
            _, p = decoder.process_samples(rx[i : i + 1024])
            pkts.extend(p)
        pkts.extend(decoder.flush())
        self.assertTrue(len(pkts) >= 1, "Failed to decode distorted + rumble signal")
        self.assertTrue(pkts[-1].crc_valid, pkts[-1].error)
        self.assertEqual(pkts[-1].decoded_message, msg)

    def test_attenuated_and_reverberant_channel(self) -> None:
        msg = "ECHO 000"
        enc = encode_message(msg, mode="audible", tone_ms=90, gap_ms=35)
        delay = int(SAMPLE_RATE * 0.020)
        sig = enc.audio * 0.18
        echo = np.zeros_like(sig)
        echo[delay:] = sig[:-delay] * 0.35
        rng = np.random.default_rng(7)
        rx = (sig + echo + rng.normal(0.0, 0.005, size=sig.shape)).astype(np.float32)

        decoder = AFSKDecoder(mode="audible", sample_rate=SAMPLE_RATE)
        pkts = []
        for i in range(0, len(rx), 1024):
            _, p = decoder.process_samples(rx[i : i + 1024])
            pkts.extend(p)
        pkts.extend(decoder.flush())
        self.assertTrue(len(pkts) >= 1, "No packet decoded from reverberant channel")
        self.assertTrue(pkts[-1].crc_valid, pkts[-1].error)
        self.assertEqual(pkts[-1].decoded_message, msg)

    def test_48khz_mic_sample_rate_adaptation(self) -> None:
        msg = "48KHZ OK"
        enc = encode_message(msg, mode="audible", tone_ms=90, gap_ms=35, sample_rate=44100)
        # Resample 44.1 kHz -> 48 kHz (48000/44100 = 160/147)
        rx_48k = resample_poly(enc.audio, 160, 147).astype(np.float32)

        decoder = AFSKDecoder(mode="audible", sample_rate=44100)
        decoder.set_sample_rate(48000)
        pkts = []
        for i in range(0, len(rx_48k), 1024):
            _, p = decoder.process_samples(rx_48k[i : i + 1024])
            pkts.extend(p)
        pkts.extend(decoder.flush())
        self.assertTrue(len(pkts) >= 1, "Failed to decode at 48 kHz mic sample rate")
        self.assertTrue(pkts[-1].crc_valid, pkts[-1].error)
        self.assertEqual(pkts[-1].decoded_message, msg)

    def test_phone_recording_and_playback_simulation(self) -> None:
        """Simulate recording on a phone (narrowband + reverb + clipping + noise) and playing back."""
        msg = "PHONE OK 00"
        enc = encode_message(msg, mode="audible", tone_ms=90, gap_ms=35)
        # Band-limit like a phone speaker/voice memo (550-3900 Hz)
        sos = butter(4, [550.0, 3900.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        phone = sosfilt(sos, enc.audio).astype(np.float32)
        # Nonlinear speaker clipping
        phone = np.tanh(phone * 2.2).astype(np.float32) * 0.08
        # Room reverb (two reflections at 18 ms and 32 ms)
        d1, d2 = int(SAMPLE_RATE * 0.018), int(SAMPLE_RATE * 0.032)
        rx = phone.copy()
        rx[d1:] += phone[:-d1] * 0.28
        rx[d2:] += phone[:-d2] * 0.14
        rng = np.random.default_rng(99)
        rx = (rx + rng.normal(0.0, 0.0025, size=rx.shape)).astype(np.float32)

        decoder = AFSKDecoder(mode="audible", sample_rate=SAMPLE_RATE)
        pkts = []
        for i in range(0, len(rx), 1024):
            _, p = decoder.process_samples(rx[i : i + 1024])
            pkts.extend(p)
        pkts.extend(decoder.flush())
        self.assertTrue(len(pkts) >= 1, f"No packet decoded from phone simulation (last_event={decoder.last_event})")
        self.assertTrue(pkts[-1].crc_valid, pkts[-1].error)
        self.assertEqual(pkts[-1].decoded_message, msg)

    def test_crc_error_detection(self) -> None:
        enc = encode_message("OK", mode="audible", tone_ms=90, gap_ms=35)
        corrupted = enc.audio.copy()
        tone_samples = int(SAMPLE_RATE * 0.090)
        gap_samples = int(SAMPLE_RATE * 0.035)
        lead_samples = int(SAMPLE_RATE * 0.120)
        sync_samples = int(SAMPLE_RATE * 0.180)
        first_bit_start = lead_samples + sync_samples + gap_samples
        t = np.arange(tone_samples, dtype=np.float64) / SAMPLE_RATE
        # Flip first bit ('0' at 850 Hz -> '1' at 2150 Hz)
        corrupted[first_bit_start : first_bit_start + tone_samples] = (
            np.sin(2.0 * np.pi * 2150.0 * t) * 0.85
        ).astype(np.float32)

        decoder = AFSKDecoder(mode="audible", sample_rate=SAMPLE_RATE)
        pkts = []
        for i in range(0, len(corrupted), 1024):
            _, p = decoder.process_samples(corrupted[i : i + 1024])
            pkts.extend(p)
        pkts.extend(decoder.flush())
        self.assertTrue(len(pkts) >= 1)
        self.assertFalse(pkts[-1].crc_valid)
        self.assertEqual(pkts[-1].state, "CRC_ERROR")

    def test_fastapi_endpoints_and_websocket(self) -> None:
        from fastapi.testclient import TestClient
        from backend.main import app

        with TestClient(app) as client:
            r = client.get("/")
            self.assertEqual(r.status_code, 200)
            self.assertIn("SoundLink", r.text)
            self.assertIn("0.85/2.15/3.7 kHz", r.text)

            r = client.get("/style.css")
            self.assertEqual(r.status_code, 200)
            r = client.get("/app.js")
            self.assertEqual(r.status_code, 200)

            r = client.get("/api/status")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["mode"], "audible")

            r = client.get("/api/devices")
            self.assertEqual(r.status_code, 200)
            self.assertIn("inputs", r.json())
            self.assertIn("outputs", r.json())

            r = client.post(
                "/api/loopback",
                json={"message": "DEMO", "mode": "audible", "tone_ms": 90},
            )
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertTrue(body["ok"], body)
            self.assertTrue(body["crc_valid"])
            self.assertEqual(body["decoded_message"], "DEMO")

            with client.websocket_connect("/ws/telemetry") as ws:
                frame = ws.receive_json()
                self.assertIn("spectrum", frame)
                self.assertEqual(len(frame["spectrum"]), 160)
                self.assertIn("snr_db", frame)
                self.assertIn("symbol_snrs", frame)
                self.assertIn("input_rms", frame)
                self.assertIn("sync_hits", frame)
                self.assertIn("last_event", frame)
                self.assertIn("state", frame)
                self.assertIn("peak_freq", frame)
                self.assertIn("signal_level", frame)
                self.assertIn("detected_symbol", frame)
                self.assertIn("live_bits", frame)


if __name__ == "__main__":
    unittest.main()
