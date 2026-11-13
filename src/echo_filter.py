"""Reference-conditioned frequency-domain (STFT/FFT) residual echo filter."""
import numpy as np


class ReferenceEchoFilter:
    """A deterministic, reference-conditioned frequency-domain residual echo suppressor.

    Designed to sit immediately downstream of WebRTC linear AEC at 16 kHz.
    """

    def __init__(
        self,
        frame_size: int = 512,
        coherence_thresh: float = 0.55,
        min_gain: float = 0.12,
        smoothing: float = 0.6,
    ):
        if frame_size <= 0:
            raise ValueError(f"frame_size must be positive, got {frame_size}")
        if not (0.0 < min_gain <= 1.0):
            raise ValueError(f"min_gain must be in (0.0, 1.0], got {min_gain}")
        if not (0.0 <= smoothing < 1.0):
            raise ValueError(f"smoothing must be in [0.0, 1.0), got {smoothing}")
        if not (0.0 <= coherence_thresh <= 1.0):
            raise ValueError(f"coherence_thresh must be in [0.0, 1.0], got {coherence_thresh}")

        self.frame_size = int(frame_size)
        self.coherence_thresh = float(coherence_thresh)
        self.min_gain = float(min_gain)
        self.smoothing = float(smoothing)

        num_bins = self.frame_size // 2 + 1
        self._p_nn = np.zeros(num_bins, dtype=np.float64)
        self._p_ff = np.zeros(num_bins, dtype=np.float64)
        self._p_nf = np.zeros(num_bins, dtype=np.complex128)
        self._initialized = False

        self.last_coherence = 0.0
        self.last_suppression_db = 0.0
        self.frames_processed = 0

    def reset(self) -> None:
        """Clear smoothed power spectra and reset metrics."""
        num_bins = self.frame_size // 2 + 1
        self._p_nn = np.zeros(num_bins, dtype=np.float64)
        self._p_ff = np.zeros(num_bins, dtype=np.float64)
        self._p_nf = np.zeros(num_bins, dtype=np.complex128)
        self._initialized = False

        self.last_coherence = 0.0
        self.last_suppression_db = 0.0
        self.frames_processed = 0

    def process(self, near_clean: np.ndarray, far_ref: np.ndarray) -> np.ndarray:
        """Filter near_clean using far_ref reference spectra.

        Accepts 1D float32 arrays near_clean and far_ref of equal length N.
        """
        near_clean = np.asarray(near_clean, dtype=np.float32).ravel()
        far_ref = np.asarray(far_ref, dtype=np.float32).ravel()

        if len(near_clean) == 0:
            return near_clean

        if len(near_clean) != len(far_ref):
            raise ValueError(
                f"near_clean and far_ref must have equal length ({len(near_clean)} != {len(far_ref)})"
            )

        far_rms = float(np.sqrt(np.mean(far_ref ** 2)))
        if far_rms < 1e-4:
            self.last_coherence = 0.0
            self.last_suppression_db = 0.0
            self.frames_processed += 1
            return near_clean.copy()

        N_f = np.fft.rfft(near_clean)
        F_f = np.fft.rfft(far_ref)

        p_nn_inst = (np.abs(N_f) ** 2).astype(np.float64)
        p_ff_inst = (np.abs(F_f) ** 2).astype(np.float64)
        p_nf_inst = (N_f * np.conj(F_f)).astype(np.complex128)

        if not self._initialized or self._p_nn is None or len(self._p_nn) != len(N_f):
            self._p_nn = p_nn_inst.copy()
            self._p_ff = p_ff_inst.copy()
            self._p_nf = p_nf_inst.copy()
            self._initialized = True
        else:
            alpha = self.smoothing
            self._p_nn = alpha * self._p_nn + (1.0 - alpha) * p_nn_inst
            self._p_ff = alpha * self._p_ff + (1.0 - alpha) * p_ff_inst
            self._p_nf = alpha * self._p_nf + (1.0 - alpha) * p_nf_inst

        denom = np.maximum(self._p_nn * self._p_ff, 1e-12)
        coh = np.clip(np.abs(self._p_nf) ** 2 / denom, 0.0, 1.0)

        # Instantaneous bin-wise spectral echo ratio where |F_f| is strong relative to |N_f|
        echo_ratio = np.abs(F_f) / np.maximum(np.abs(N_f), 1e-6)

        # Smooth Wiener-like suppression gain per bin
        gain = np.where(coh > self.coherence_thresh, np.maximum(self.min_gain, 1.0 - coh), 1.0)

        filtered = np.fft.irfft(N_f * gain, n=len(near_clean)).astype(np.float32)

        in_rms = float(np.sqrt(np.mean(near_clean ** 2)))
        out_rms = float(np.sqrt(np.mean(filtered ** 2)))

        self.last_coherence = float(np.mean(coh))
        self.last_suppression_db = float(
            max(0.0, 20.0 * np.log10(max(in_rms, 1e-9) / max(out_rms, 1e-9)))
        )
        self.frames_processed += 1

        return filtered

    def metrics(self) -> dict:
        """Return diagnostic metrics snapshot."""
        return {
            "coherence": round(self.last_coherence, 4),
            "suppression_db": round(self.last_suppression_db, 2),
            "frames": self.frames_processed,
        }
