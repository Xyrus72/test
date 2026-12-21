"""Local speech-to-text using Faster-Whisper with graceful fallback on missing mic/deps."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from typing import Callable


@dataclass
class VoiceResult:
    ok: bool
    text: str = ""
    error: str | None = None


class VoiceInput:
    """Captures microphone audio and transcribes locally with Faster-Whisper."""

    def __init__(
        self,
        model_size: str = "base",
        sample_rate: int = 16000,
        duration_seconds: int = 6,
    ) -> None:
        self.model_size = model_size
        self.sample_rate = sample_rate
        self.duration_seconds = duration_seconds
        self._model = None

    def is_available(self) -> tuple[bool, str]:
        try:
            import sounddevice as sd  # type: ignore
        except ImportError:
            return False, "sounddevice is not installed. Install it for microphone capture."

        try:
            devices = sd.query_devices()
            has_input = any(d.get("max_input_channels", 0) > 0 for d in devices)
            if not has_input:
                return False, "No microphone input device detected."
        except Exception as exc:
            return False, f"Microphone check failed: {exc}"

        try:
            import faster_whisper  # type: ignore  # noqa: F401
        except ImportError:
            return False, "faster-whisper is not installed. Install it for local STT."

        return True, "Voice input is ready."

    def record_and_transcribe(self, duration_seconds: int | None = None) -> VoiceResult:
        available, reason = self.is_available()
        if not available:
            return VoiceResult(ok=False, error=reason)

        seconds = duration_seconds or self.duration_seconds
        tmp_wav = None
        try:
            import sounddevice as sd  # type: ignore
            from scipy.io.wavfile import write as wav_write  # type: ignore
            from faster_whisper import WhisperModel  # type: ignore

            recording = sd.rec(
                int(seconds * self.sample_rate),
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
            )
            sd.wait()

            fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            wav_write(tmp_wav, self.sample_rate, recording)

            if self._model is None:
                self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")

            segments, _ = self._model.transcribe(tmp_wav, beam_size=1)
            text = " ".join(seg.text.strip() for seg in segments).strip()
            if not text:
                return VoiceResult(ok=False, error="No speech detected in the recording.")
            return VoiceResult(ok=True, text=text)
        except Exception as exc:
            return VoiceResult(ok=False, error=f"Voice transcription failed: {exc}")
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.unlink(tmp_wav)
                except OSError:
                    pass


def review_transcription(
    transcript: str,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> str | None:
    """Show transcription to the user and allow editing before running."""
    print_fn(f"\n[Voice Transcript]: {transcript}")
    edited = input_fn("Press Enter to run as-is, type edited text, or 'c' to cancel: ").strip()
    if edited.lower() == "c":
        return None
    return edited if edited else transcript
