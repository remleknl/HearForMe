"""HearForMe — Ortak değerlendirme modülü."""
import copy
import glob
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


@torch.no_grad()
def predict(model, loader, device):
    """Gerçek etiketleri, tahminleri ve sınıf olasılıklarını döndürür."""
    model.eval()
    y_true, probs = [], []
    for x, y in loader:
        out = model(x.to(device))
        probs.append(torch.softmax(out, dim=1).cpu().numpy())
        y_true.append(y.numpy())
    probs = np.concatenate(probs)
    return np.concatenate(y_true), probs.argmax(1), probs


@torch.no_grad()
def measure_inference_time(model, example_input, device, n_runs=100, n_warmup=10):
    """Tek bir örnek (batch=1) için ortalama çıkarım süresini milisaniye olarak ölçer."""
    model.eval()
    x = example_input.to(device)
    is_cuda = str(device).startswith("cuda")
    for _ in range(n_warmup):
        model(x)
    if is_cuda:
        torch.cuda.synchronize()
    elif str(device).startswith("mps"):
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model(x)
    if is_cuda:
        torch.cuda.synchronize()
    elif str(device).startswith("mps"):
        torch.mps.synchronize()
    return (time.perf_counter() - t0) / n_runs * 1000


def plot_confusion_matrix(cm, class_names, title="", save_path=None):
    """Satır bazında normalize edilmiş karmaşıklık matrisini çizer."""
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(18, 16))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    ax.set_title(f"{title} — Karmaşıklık Matrisi (test, satır normalize)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def top_confusions(cm, class_names, k=10):
    """En sık karıştırılan (gerçek → tahmin) sınıf çiftlerini döndürür."""
    pairs = [(class_names[i], class_names[j], int(cm[i, j]))
             for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
    return pd.DataFrame(sorted(pairs, key=lambda p: -p[2])[:k], columns=["gerçek", "tahmin", "adet"])


def evaluate_model(model, loader, device, class_names, model_name, results_dir,
                   example_input, n_params, extra_info=None):
    """Modeli test kümesinde değerlendirir, sonuçları kaydeder ve döndürür."""
    y_true, y_pred, probs = predict(model, loader, device)
    n = len(class_names)
    report = classification_report(y_true, y_pred, labels=list(range(n)), target_names=class_names,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n)))

    gpu_ms = measure_inference_time(model, example_input, device) if str(device).startswith(("cuda", "mps")) else None
    cpu_ms = measure_inference_time(copy.deepcopy(model).cpu(), example_input, "cpu", n_runs=30)

    results = {
        "model": model_name,
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "n_params": int(n_params),
        "inference_ms_gpu": gpu_ms,
        "inference_ms_cpu": cpu_ms,
        "per_class_f1": {c: report[c]["f1-score"] for c in class_names},
        **(extra_info or {}),
    }

    out_dir = os.path.join(results_dir, model_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    np.savez(os.path.join(out_dir, "predictions.npz"), y_true=y_true, y_pred=y_pred, probs=probs, cm=cm)
    return results, cm


def compare_results(results_dir):
    """Kaydedilmiş tüm modellerin sonuçlarını tek bir tabloda toplar."""
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "results.json"))):
        with open(path) as f:
            r = json.load(f)
        rows.append({
            "Model": r["model"],
            "Test doğruluk": r["test_accuracy"],
            "Makro F1": r["test_macro_f1"],
            "Parametre (M)": r["n_params"] / 1e6,
            "GPU çıkarım (ms)": r.get("inference_ms_gpu"),
            "CPU çıkarım (ms)": r.get("inference_ms_cpu"),
        })
    return pd.DataFrame(rows).sort_values("Test doğruluk", ascending=False).reset_index(drop=True)
