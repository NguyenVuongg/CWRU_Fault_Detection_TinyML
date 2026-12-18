"""Hybrid envelope demodulation for a stream of vibration samples."""

from __future__ import annotations

from operator import index
from typing import cast

import numpy as np
from scipy.signal import butter, sosfilt

from .config import ENV_DECIM, LP_CUTOFF_HZ
from .dsp import ALPHA_MAX_MINMAX, BETA_MIN_MINMAX, hybrid_sin_wc, resolve_envelope_band


class HybridDemodulator:
    """Filter and demodulate successive blocks from one recording.

    Uses the default band for the input sample rate unless band_hz is supplied.
    The I branch is scaled by the minimax factor c, and the Q branch uses
    the central difference / 2.
    For identical filters, this gives c times the envelope of dsp.hybrid_envelope
    with DC removal disabled.
    """

    def __init__(
        self,
        fs: float,
        lp_cutoff_hz: float = LP_CUTOFF_HZ,
        decimation: int = ENV_DECIM,
        *,
        band_hz: tuple[float, float] | None = None,
        bandpass_order: int = 2,
        lowpass_order: int = 2,
    ) -> None:
        self.fs = float(fs)
        if not np.isfinite(self.fs) or self.fs <= 0.0:
            raise ValueError("fs must be positive and finite.")

        self.decimation = index(decimation)
        if self.decimation < 1:
            raise ValueError("decimation must be a positive integer.")
        self.fs_out = self.fs / self.decimation
        lp_cutoff_hz = float(lp_cutoff_hz)
        if not np.isfinite(lp_cutoff_hz) or not 0.0 < lp_cutoff_hz < self.fs_out / 2.0:
            raise ValueError("lp_cutoff_hz must be between zero and the output Nyquist frequency.")

        bandpass_order = index(bandpass_order)
        lowpass_order = index(lowpass_order)
        if bandpass_order < 1 or lowpass_order < 1:
            raise ValueError("Filter orders must be positive integers.")

        self.band_hz = resolve_envelope_band("hybrid", self.fs, band_hz)
        self.iq_scale = hybrid_sin_wc(self.fs, band=self.band_hz, q_mode="minimax")
        self._bpf_sos = cast(
            np.ndarray,
            butter(bandpass_order, self.band_hz, btype="bandpass", fs=self.fs, output="sos"),
        )
        self._lpf_sos = cast(
            np.ndarray,
            butter(lowpass_order, lp_cutoff_hz, btype="lowpass", fs=self.fs, output="sos"),
        )
        self.reset()

    def reset(self) -> None:
        """Clear the streaming state before starting an independent recording."""
        self._bpf_state = np.zeros((self._bpf_sos.shape[0], 2))
        self._lpf_state = np.zeros((self._lpf_sos.shape[0], 2))
        self._iq_history = np.zeros(2)
        self._history_length = 0
        self._decimation_tail = np.empty(0)

    def process_block(self, x: np.ndarray) -> np.ndarray:
        """Return available envelope samples for the next real, 1-D block.

        For D > 1, emit the first sample of each completed group of D.
        A partial group is held until the next block, matching the batch
        decimator even when a recording or block has an odd length.
        """
        x = np.asarray(x)
        if x.ndim != 1 or np.iscomplexobj(x):
            raise ValueError("x must be a one-dimensional real signal.")
        x = x.astype(np.float64, copy=False)
        if not np.all(np.isfinite(x)):
            raise ValueError("x must contain only finite samples.")
        if x.size == 0:
            return x

        x_bp, self._bpf_state = sosfilt(self._bpf_sos, x, zi=self._bpf_state)
        delayed = np.concatenate((self._iq_history, x_bp))
        abs_i = self.iq_scale * np.abs(delayed[1:-1])
        q = 0.5 * (delayed[2:] - delayed[:-2])
        # Wait for two actual delayed samples at the start of a recording.
        q[: 2 - self._history_length] = 0.0
        self._iq_history = delayed[-2:].copy()
        self._history_length = min(2, self._history_length + x.size)

        abs_q = np.abs(q)
        envelope_raw = (
            ALPHA_MAX_MINMAX * np.maximum(abs_i, abs_q)
            + BETA_MIN_MINMAX * np.minimum(abs_i, abs_q)
        )
        envelope, self._lpf_state = sosfilt(self._lpf_sos, envelope_raw, zi=self._lpf_state)
        if self.decimation == 1:
            return envelope

        if self._decimation_tail.size:
            envelope = np.concatenate((self._decimation_tail, envelope))
        stop = envelope.size - envelope.size % self.decimation
        self._decimation_tail = envelope[stop:].copy()
        return envelope[:stop:self.decimation].copy()
