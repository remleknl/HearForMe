"""HearForMe — Model yükleme, tahmin ve bildirim kararı (notebook bölüm 15.1-15.2'nin yerel sürümü).

models/beats_partial_finetuned.pt varsa BEATs, yoksa yerelde eğitilmiş baseline CNN kullanılır.
"""
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR / "src"), str(PROJECT_DIR / "src" / "beats")]

import features
import models

BEATS_WEIGHTS = PROJECT_DIR / "models" / "beats_partial_finetuned.pt"
CNN_WEIGHTS = PROJECT_DIR / "models" / "baseline_cnn.pt"
SR = 16000

# BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2 yapılandırması
BEATS_CFG = {
    "input_patch_size": 16, "embed_dim": 512, "conv_bias": False,
    "encoder_layers": 12, "encoder_embed_dim": 768, "encoder_ffn_embed_dim": 3072,
    "encoder_attention_heads": 12, "activation_fn": "gelu",
    "layer_norm_first": False, "deep_norm": True,
    "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0,
    "encoder_layerdrop": 0.0, "dropout_input": 0.0,
    "conv_pos": 128, "conv_pos_groups": 16,
    "relative_position_embedding": True, "num_buckets": 320, "max_distance": 800,
    "gru_rel_pos": True, "finetuned_model": False,
}


class BEATsClassifier(nn.Module):
    def __init__(self, num_classes=50):
        super().__init__()
        from BEATs import BEATs, BEATsConfig
        cfg = BEATsConfig(BEATS_CFG)
        self.backbone = BEATs(cfg)
        self.classifier = nn.Linear(cfg.encoder_embed_dim, num_classes)

    def forward(self, waveforms):
        x, _ = self.backbone.extract_features(waveforms, padding_mask=None)
        return self.classifier(x.mean(dim=1))


def _load_model():
    if BEATS_WEIGHTS.is_file():
        name, path, model = "BEATs", BEATS_WEIGHTS, BEATsClassifier()
    else:
        name, path, model = "Baseline CNN", CNN_WEIGHTS, models.BaselineCNN(n_classes=50)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return name, model.eval()


def _read_json(rel):
    return json.loads((PROJECT_DIR / rel).read_text(encoding="utf-8"))


SOUND_CONFIG = _read_json("app/sound_config.json")
THRESHOLDS = _read_json("app/notification_config.json")["thresholds"]
AUDIO_CFG = _read_json("data/processed/config.json")
NORM = _read_json("data/processed/norm_stats.json")
ID2LABEL = {c["class_id"]: name for name, c in SOUND_CONFIG.items()}
MODEL_NAME, MODEL = _load_model()
_lock = threading.Lock()


def load_audio(path):
    """Sesi 16 kHz mono yükler. soundfile'ın açamadığı biçimler (m4a vb.) macOS afconvert ile çevrilir."""
    try:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "ses.wav"
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", str(path), str(wav)],
                           check=True, capture_output=True)
            y, sr = sf.read(wav, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    return y if sr == SR else librosa.resample(y, orig_sr=sr, target_sr=SR)


def _model_input(waveform):
    if MODEL_NAME == "BEATs":
        return torch.from_numpy(waveform).unsqueeze(0)
    mel = (features.log_mel(waveform, AUDIO_CFG) - NORM["mean"]) / NORM["std"]
    return torch.from_numpy(mel.astype(np.float32))[None, None]


def create_notification(class_name, confidence):
    config = SOUND_CONFIG[class_name]
    priority = config["priority"]
    result = {"class_name": class_name, "label_tr": config["label_tr"], "priority": priority,
              "confidence": confidence, "message": config["message"]}
    if confidence >= THRESHOLDS[priority]:
        result["status"] = {"P1": "critical_alert", "P2": "attention_alert", "P3": "information"}[priority]
    elif priority == "P1":
        result["status"] = "possible_critical"
        result["message"] = f"Olası kritik ses: {config['label_tr']}. Tahminin güven skoru düşük."
    else:
        result["status"] = "uncertain"
        result["message"] = "Ses güvenilir biçimde sınıflandırılamadı."
    return result


@torch.inference_mode()
def analyze(audio_path):
    t0 = time.perf_counter()
    waveform = load_audio(audio_path)
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("Geçersiz veya boş ses kaydı.")
    waveform, window_start = features.pick_loudest_window(waveform, sr=SR, duration=5.0)
    if np.abs(waveform).max() < 1e-6:
        return {"silent": True}
    waveform = features.normalize_peak(waveform)
    with _lock:
        probs = torch.softmax(MODEL(_model_input(waveform)), dim=1)[0].numpy()
    top3 = np.argsort(probs)[::-1][:3]
    return {
        "silent": False,
        "notification": create_notification(ID2LABEL[int(top3[0])], float(probs[top3[0]])),
        "top3": [{"label": SOUND_CONFIG[ID2LABEL[int(i)]]["label_tr"], "confidence": float(probs[i])} for i in top3],
        "elapsed_ms": (time.perf_counter() - t0) * 1000,
        "window_start": float(window_start),
    }
