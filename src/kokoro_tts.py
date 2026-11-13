"""Local Kokoro-82M text-to-speech for the JARVIS voice.

Kokoro runs on the CPU, so it does not compete with the 2B voice model for the
4 GB GPU. The model is loaded lazily and guarded by a lock; callers can cancel
before or after a short synthesis request.
"""
import os
import sys
import threading
import time

import numpy as np


class KokoroTTS:
    def __init__(self, model_path, voices_path, voice=None, speed=None,
                 lang='en-gb', site_packages=None):
        self.model_path = str(model_path)
        self.voices_path = str(voices_path)
        self.voice = (voice or os.getenv('LOCALVOICE_KOKORO_VOICE', 'bm_george')).strip()
        self.speed = float(speed if speed is not None
                           else os.getenv('LOCALVOICE_KOKORO_SPEED', '1.0'))
        self.lang = (lang or os.getenv('LOCALVOICE_KOKORO_LANG', 'en-gb')).strip()
        self.site_packages = str(site_packages or
                                 os.getenv('LOCALVOICE_TTS_SITE', '').strip() or
                                 os.getenv('LOCALVOICE_KOKORO_SITE', '').strip())
        self._engine = None
        self._lock = threading.Lock()
        self.last_synth_s = None
        self.last_audio_s = None
        self.last_error = None
        self.warmed = False

    def _load(self):
        if self._engine is not None:
            return self._engine
        try:
            from kokoro_onnx import Kokoro
        except ImportError:
            # The dedicated Kokoro environment is appended, never prepended:
            # the main runtime's numpy/onnxruntime versions stay authoritative.
            if self.site_packages and self.site_packages not in sys.path:
                sys.path.append(self.site_packages)
            from kokoro_onnx import Kokoro
        self._engine = Kokoro(self.model_path, self.voices_path)
        return self._engine

    def available(self):
        return (os.path.isfile(self.model_path)
                and os.path.isfile(self.voices_path))

    def warmup(self):
        try:
            self.synth('Ready, sir.')
            self.warmed = True
            self.last_error = None
            return True
        except Exception as exc:
            self.last_error = str(exc)
            return False

    def synth(self, text, cancel=None):
        text = str(text or '').strip()
        if not text:
            return np.zeros(0, dtype=np.float32)
        if cancel is not None and cancel.is_set():
            return np.zeros(0, dtype=np.float32)
        started = time.perf_counter()
        with self._lock:
            engine = self._load()
            samples, rate = engine.create(text, voice=self.voice,
                                          speed=self.speed, lang=self.lang)
        samples = np.asarray(samples, dtype=np.float32).ravel()
        if rate != 24000 and len(samples):
            positions = np.arange(round(len(samples) * 24000 / rate)) * rate / 24000
            samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
        samples = np.clip(samples, -1.0, 1.0)
        self.last_synth_s = round(time.perf_counter() - started, 3)
        self.last_audio_s = round(len(samples) / 24000, 3)
        if cancel is not None and cancel.is_set():
            return np.zeros(0, dtype=np.float32)
        return samples
