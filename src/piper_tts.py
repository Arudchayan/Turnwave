"""Local Piper text-to-speech for the fast JARVIS voice.

Piper is a small ONNX VITS model. On this laptop it synthesizes a sentence in
roughly a tenth of its spoken duration after warmup, which keeps the pause
before an answer in "thought" territory instead of "lag" territory. Kokoro
remains available as the slower, more cinematic voice.
"""
import os
import sys
import threading
import time

import numpy as np


class PiperTTS:
    def __init__(self, model_path, config_path=None, length_scale=None,
                 site_packages=None):
        self.model_path = str(model_path)
        self.config_path = (str(config_path) if config_path else
                            self.model_path + '.json')
        self.length_scale = float(
            length_scale if length_scale is not None
            else os.getenv('LOCALVOICE_PIPER_LENGTH_SCALE', '1.0'))
        self.site_packages = str(site_packages or
                                 os.getenv('LOCALVOICE_TTS_SITE', '').strip() or
                                 os.getenv('LOCALVOICE_KOKORO_SITE', '').strip())
        self._engine = None
        self._syn_config = None
        self._lock = threading.Lock()
        self.last_synth_s = None
        self.last_audio_s = None
        self.last_error = None
        self.warmed = False

    def _load(self):
        if self._engine is not None:
            return self._engine
        try:
            from piper import PiperVoice, SynthesisConfig
        except ImportError:
            if self.site_packages and self.site_packages not in sys.path:
                sys.path.append(self.site_packages)
            from piper import PiperVoice, SynthesisConfig
        self._engine = PiperVoice.load(self.model_path,
                                       config_path=self.config_path)
        self._syn_config = SynthesisConfig(length_scale=self.length_scale)
        return self._engine

    def available(self):
        return (os.path.isfile(self.model_path) and
                os.path.isfile(self.config_path))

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
            chunks = list(engine.synthesize(text, syn_config=self._syn_config))
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate([np.asarray(chunk.audio_float_array,
                                           dtype=np.float32).ravel()
                                for chunk in chunks])
        rate = int(chunks[0].sample_rate)
        if rate != 24000 and len(audio):
            positions = np.arange(round(len(audio) * 24000 / rate)) * rate / 24000
            audio = np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)
        audio = np.clip(audio, -1.0, 1.0)
        self.last_synth_s = round(time.perf_counter() - started, 3)
        self.last_audio_s = round(len(audio) / 24000, 3)
        if cancel is not None and cancel.is_set():
            return np.zeros(0, dtype=np.float32)
        return audio
