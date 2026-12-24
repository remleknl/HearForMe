"""HearForMe — Ortak veri yükleme, bölme ve augmentation modülü.

Tüm modeller (baseline CNN, önceden eğitilmiş CNN, AST) bu modülü kullanır.
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

TRAIN_FOLDS = [1, 2, 3]
VAL_FOLDS = [4]
TEST_FOLDS = [5]
SILENCE_DB = -100.0  # log-mel spektrogramdaki sessizlik tabanı


def load_processed(processed_dir, load_waveforms=False):
    """İşlenmiş veriyi yükler: meta tablosu, log-mel spektrogramlar, (isteğe bağlı) 16 kHz dalgalar, ayarlar."""
    meta = pd.read_csv(os.path.join(processed_dir, "meta.csv"))
    logmel = np.load(os.path.join(processed_dir, "logmel.npy"))
    waves = np.load(os.path.join(processed_dir, "waveforms_16k.npy")) if load_waveforms else None
    with open(os.path.join(processed_dir, "config.json")) as f:
        cfg = json.load(f)
    return meta, logmel, waves, cfg


def split_indices(meta):
    """Resmi fold yapısına göre eğitim/doğrulama/test indekslerini döndürür."""
    return {
        "train": np.where(meta["fold"].isin(TRAIN_FOLDS))[0],
        "val": np.where(meta["fold"].isin(VAL_FOLDS))[0],
        "test": np.where(meta["fold"].isin(TEST_FOLDS))[0],
    }


def compute_norm_stats(logmel, train_idx):
    """Normalizasyon istatistiklerini YALNIZCA eğitim kümesinden hesaplar."""
    x = logmel[train_idx].astype(np.float32)
    return float(x.mean()), float(x.std())


class LogMelDataset(Dataset):
    """Log-mel spektrogram veri seti (CNN modelleri için). Çıktı: (1, n_mels, n_frames)."""

    def __init__(self, logmel, labels, mean, std, augment=False, gain_db=0.0,
                 n_freq_masks=2, freq_mask_width=15, n_time_masks=2, time_mask_width=25):
        self.x, self.y = logmel, labels
        self.mean, self.std = mean, std
        self.augment = augment
        self.gain_db = gain_db
        self.n_freq_masks, self.freq_mask_width = n_freq_masks, freq_mask_width
        self.n_time_masks, self.time_mask_width = n_time_masks, time_mask_width

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i].astype(np.float32)
        if self.augment and self.gain_db > 0:
            # Rastgele ses seviyesi değişimi: dB uzayında sabit ekleme (sessizlik tabanı korunur)
            g = float(torch.empty(1).uniform_(-self.gain_db, self.gain_db))
            x = np.maximum(x + g, SILENCE_DB)
        x = (x - self.mean) / self.std
        if self.augment:
            x = self._augment(x)
        return torch.from_numpy(x).unsqueeze(0), int(self.y[i])

    def _augment(self, x):
        n_mels, n_frames = x.shape
        fill = float(x.min())  # maskeler sessizlik seviyesiyle doldurulur
        # 1) Zaman kaydırma (dairesel)
        x = np.roll(x, int(torch.randint(0, n_frames, (1,))), axis=1)
        # 2) SpecAugment — frekans maskeleri
        for _ in range(self.n_freq_masks):
            w = int(torch.randint(0, self.freq_mask_width + 1, (1,)))
            f0 = int(torch.randint(0, n_mels - w + 1, (1,)))
            x[f0:f0 + w, :] = fill
        # 3) SpecAugment — zaman maskeleri
        for _ in range(self.n_time_masks):
            w = int(torch.randint(0, self.time_mask_width + 1, (1,)))
            t0 = int(torch.randint(0, n_frames - w + 1, (1,)))
            x[:, t0:t0 + w] = fill
        return x


class WaveformDataset(Dataset):
    """16 kHz ham ses veri seti (AST gibi kendi özellik çıkarıcısını kullanan modeller için)."""

    def __init__(self, waves, labels, augment=False, noise_std=0.005, gain_db=10.0):
        self.w, self.y = waves, labels
        self.augment, self.noise_std, self.gain_db = augment, noise_std, gain_db

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        y = self.w[i].astype(np.float32)
        if self.augment:
            y = np.roll(y, int(torch.randint(0, len(y), (1,))))
            if self.gain_db > 0:
                g = float(torch.empty(1).uniform_(-self.gain_db, self.gain_db))
                y = np.clip(y * 10 ** (g / 20), -1.0, 1.0)
            if torch.rand(1) < 0.5:
                y = y + np.random.randn(len(y)).astype(np.float32) * self.noise_std * float(torch.rand(1))
        return torch.from_numpy(y), int(self.y[i])


def make_logmel_loaders(meta, logmel, mean, std, batch_size=32, num_workers=0, gain_db=0.0):
    """Eğitim (augmentation'lı), doğrulama ve test DataLoader'larını oluşturur."""
    idx = split_indices(meta)
    labels = meta["target"].values
    loaders = {}
    for name in ["train", "val", "test"]:
        is_train = name == "train"
        ds = LogMelDataset(logmel[idx[name]], labels[idx[name]], mean, std,
                           augment=is_train, gain_db=gain_db if is_train else 0.0)
        loaders[name] = DataLoader(ds, batch_size=batch_size, shuffle=is_train,
                                   num_workers=num_workers, pin_memory=False)
    return loaders
