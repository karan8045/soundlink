"""Automated verification tests for SoundLink AFSK modem and FastAPI backend."""

from __future__ import annotations

import unittest

import numpy as np

from backend.modem import (
    AFSKDecoder,
    SAMPLE_RATE,
    crc8,
    encode_message,
    run_loopback,
)


class TestSoundLinkModem(unittest.TestCase):
    def test_crc8_known_vector(self) -> None:
        # Standard CRC-8/SMBUS check value for b"123456789" is 0xF4
        self.assertEqual(crc8(b"123456789"), 0xF4)

    def test_loopback_audible_all_speeds(self) -> None:
        messages = [
            "HELLO WORLD",
            "0000",          # lots of consecutive identical bits
            "~~~~",          # lots of 1s
            "A",             # single byte
            "Hi 123!",
            "Ping 📡",       # multi-byte UTF-8
        ]
        for tone_ms, gap_ms in ((140, 40), (80, 25), (45, 18)):
            for msg in messages:
                with self.subTest(mode="audible", tone_ms=tone_ms, msg=msg):
                    enc, dec, frames = run_loopback(msg, mode="audible", tone_ms=tone_ms, gap_ms=gap_ms)
                    self.assertIsNotNone(dec, f"Failed to decode {msg!r} at {tone_ms}ms")
                    self.assertTrue(dec.crc_valid, f"CRC invalid for {msg!r}: {dec.error}")
                    self.assertEqual(dec.decoded_message, msg)
                    self.assertEqual(dec.raw_bits, enc.raw_bits)
                    self.assertGreater(len(frames), 10)

    def test_loopback_ultrasonic_all_speeds(self) -> None:
        for tone_ms, gap_ms in ((140, 40), (80, 25), (45, 18)):
            msg = "STEALTH 18k"
            with self.subTest(mode="ultrasonic", tone_ms=tone_ms):
                enc, dec, _ = run_loopback(msg, mode="ultrasonic", tone_ms=tone_ms, gap_ms=gap_ms)
                self.assertIsNotNone(dec)
                self.assertTrue(dec.crc_valid, dec.error)
                self.assertEqual(dec.decoded_message, msg)
                self.assertEqual(dec.raw_bits, enc.raw_bits)

    def test_noisy_channel_loopback(self) -> None:
        msg = "NOISE TEST 0011"
        enc, dec, _ = run_loopback(msg, mode="audible", tone_ms=80, gap_ms=25, noise_level=0.05)
        self.assertIsNotNone(dec)
        self.assertTrue(dec.crc_valid, dec.error)
        self.assertEqual(dec.decoded_message, msg)
        self.assertEqual(dec.raw_bits, enc.raw_bits)

    def test_attenuated_and_reverberant_channel(self) -> None:
        msg = "ECHO 000"
        enc = encode_message(msg, mode="audible", tone_ms=80, gap_ms=25)
        # Simulate quiet mic pickup (0.2x) + room echo (0.32x delayed by 18 ms) + noise
        delay = int(SAMPLE_RATE * 0.018)
        sig = enc.audio * 0.22
        echo = np.zeros_like(sig)
        echo[delay:] = sig[:-delay] * 0.32
        rng = np.random.default_rng(7)
        rx = (sig + echo + rng.normal(0.0, 0.008, size=sig.shape)).astype(np.float32)

        decoder = AFSKDecoder(mode="audible", sample_rate=SAMPLE_RATE)
        pkts = []
        for i in range(0, len(rx), 1024):
            _, p = decoder.process_samples(rx[i : i + 1024])
            pkts.extend(p)
        pkts.extend(decoder.flush())
        self.assertTrue(len(pkts) >= 1, "No packet decoded from reverberant channel")
        self.assertTrue(pkts[-1].crc_valid, pkts[-1].error)
        self.assertEqual(pkts[-1].decoded_message, msg)

    def test_crc_error_detection(self) -> None:
        enc = encode_message("OK", mode="audible", tone_ms=80, gap_ms=25)
        # Flip one payload bit by replacing its tone region with a 2000 Hz or 1000 Hz tone
        corrupted = enc.audio.copy()
        tone_samples = int(SAMPLE_RATE * 0.080)
        gap_samples = int(SAMPLE_RATE * 0.025)
        lead_samples = int(SAMPLE_RATE * 0.100)
        sync_samples = int(SAMPLE_RATE * 0.160)
        first_bit_start = lead_samples + sync_samples + gap_samples
        t = np.arange(tone_samples, dtype=np.float64) / SAMPLE_RATE
        # Bit 0 of 'O' (0x4F = 01001111) is '0' (1000 Hz); flip it to '1' (2000 Hz)
        corrupted[first_bit_start : first_bit_start + tone_samples] = (
            np.sin(2.0 * np.pi * 2000.0 * t) * 0.75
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
                json={"message": "DEMO", "mode": "audible", "tone_ms": 80},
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
                self.assertIn("state", frame)
                self.assertIn("peak_freq", frame)
                self.assertIn("signal_level", frame)
                self.assertIn("detected_symbol", frame)
                self.assertIn("live_bits", frame)


if __name__ == "__main__":
    unittest.main()
