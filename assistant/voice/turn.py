"""Закончил ли человек мысль — по звуку, а не по словарю.

Smart Turn v3 (Pipecat, BSD-2): Whisper Tiny + классификатор, слушает интонацию и затухание голоса.
Признаки Whisper считаем сами на numpy, чтобы не тащить на Pi пакет transformers.
"""
from __future__ import annotations

import threading

import numpy as np

from ..config import resolve_path

RATE = 16000
N_FFT, HOP, N_MELS = 400, 160, 80
SECONDS = 8


def _mel_filters() -> np.ndarray:
    """Треугольные мел-фильтры Slaney, как у Whisper."""
    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        mel = 3.0 * f / 200.0
        log = f >= 1000.0
        return np.where(log, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), mel)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        f = 200.0 * m / 3.0
        log = m >= 15.0
        return np.where(log, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), f)

    fft_freqs = np.linspace(0, RATE / 2, N_FFT // 2 + 1)
    mel_pts = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(8000.0), N_MELS + 2))
    fdiff = np.diff(mel_pts)
    ramps = mel_pts[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_pts[2:N_MELS + 2] - mel_pts[:N_MELS]))[:, None]
    return weights


_MEL = _mel_filters().astype(np.float32)
_WINDOW = np.hanning(N_FFT + 1)[:-1].astype(np.float32)


def features(audio: np.ndarray) -> np.ndarray:
    """Лог-мел спектрограмма 80×800 для последних 8 секунд (короткий звук дополняется тишиной в начале)."""
    audio = np.asarray(audio, dtype=np.float32)
    n = SECONDS * RATE
    audio = audio[-n:]
    audio = (audio - audio.mean()) / np.sqrt(audio.var() + np.float32(1e-7))  # do_normalize у Whisper
    if len(audio) < n:
        audio = np.concatenate([np.zeros(n - len(audio), dtype=np.float32), audio])
    padded = np.pad(audio, N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
    power = (np.abs(np.fft.rfft(frames * _WINDOW, axis=1)) ** 2).astype(np.float32, copy=False)
    mel = _MEL @ power[:-1].T
    log = np.log10(np.maximum(mel, np.float32(1e-10)))
    log = np.maximum(log, log.max() - np.float32(8.0))
    return ((log + np.float32(4.0)) / np.float32(4.0)).astype(np.float32, copy=False)


class TurnDetector:
    """probability(audio) → насколько вероятно, что реплика закончена (0..1)."""

    def __init__(self, model_path: str, threads: int = 1):
        import onnxruntime as ort

        path = resolve_path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Нет модели Smart Turn: {path}. Запустите scripts/download_models.sh")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(path), sess_options=so)
        self._lock = threading.Lock()

    def probability(self, pcm16: bytes | np.ndarray) -> float:
        audio = np.frombuffer(pcm16, dtype=np.int16) if isinstance(pcm16, (bytes, bytearray)) else pcm16
        x = features(audio.astype(np.float32) / np.float32(32768.0))[None]
        with self._lock:
            return float(self._session.run(None, {"input_features": x})[0][0][0])
