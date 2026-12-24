"""HearForMe — Ses yükleme ve özellik çıkarımı (gerçek dünya kayıtları ve canlı demo için)."""
import os
import subprocess
import tempfile

import librosa
import numpy as np
import soundfile as sf

ESC50_MEDIAN_PEAK = 0.731  # ESC-50 kayıtlarının medyan tepe genliği (16 kHz)


def load_audio_any(path, sr=16000):
    """Her formattaki sesi (m4a, mp3, wav, ogg...) ffmpeg ile mono ve hedef örnekleme hızında yükler."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = os.path.join(tmp_dir, "ses.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path,
                        "-ac", "1", "-ar", str(sr), wav_path], check=True)
        y, _ = sf.read(wav_path, dtype="float32")
    return y


def normalize_peak(y, target=ESC50_MEDIAN_PEAK):
    """Sesi, tepe genliği ESC-50'nin tipik seviyesine eşit olacak şekilde ölçekler."""
    peak = float(np.abs(y).max())
    return y.astype(np.float32) if peak < 1e-6 else (y * (target / peak)).astype(np.float32)


def pick_loudest_window(y, sr=16000, duration=5.0, step=0.25):
    """Kayıttan en yüksek enerjili `duration` saniyelik pencereyi seçer. Kısa kayıtları sessizlikle tamamlar.
    Döndürür: (pencere, pencerenin başlangıç saniyesi)"""
    n = int(sr * duration)
    if len(y) <= n:
        return librosa.util.fix_length(y, size=n).astype(np.float32), 0.0
    hop = int(sr * step)
    starts = list(range(0, len(y) - n + 1, hop))
    energies = [np.mean(y[s:s + n] ** 2) for s in starts]
    best = starts[int(np.argmax(energies))]
    return y[best:best + n].astype(np.float32), best / sr


def log_mel(y, cfg):
    """Dalga formundan log-mel spektrogram (dB) üretir. ESC-50 ön işlemesiyle birebir aynıdır."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=cfg["sr"], n_fft=cfg["n_fft"], hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"], fmin=cfg["fmin"], fmax=cfg["fmax"], power=2.0)
    return librosa.power_to_db(mel, ref=1.0).astype(np.float32)


def preprocess_for_model(y, cfg):
    """Ham sesi modele hazır hale getirir: en yüksek enerjili 5 sn → tepe normalizasyonu → log-mel.
    Gerçek dünya testi ve canlı demo bu fonksiyonu kullanmalıdır."""
    window, _ = pick_loudest_window(y, sr=cfg["sr"], duration=cfg["duration"])
    window = normalize_peak(window)
    return window, log_mel(window, cfg)
