"""HearForMe — Ortak eğitim döngüsü."""
import copy
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn


def run_epoch(model, loader, device, criterion, optimizer=None):
    """Bir epoch çalıştırır. optimizer verilirse eğitim, verilmezse değerlendirme modundadır."""
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=False), y.to(device, non_blocking=False)
            out = model(x)
            loss = criterion(out, y)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def fit(model, loaders, device, epochs=60, lr=1e-3, weight_decay=1e-3,
        label_smoothing=0.1, patience=15, save_path=None):
    """Modeli eğitir; en iyi doğrulama doğruluğuna ait ağırlıkları geri yükler ve kaydeder."""
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_acc, best_epoch, best_state, wait = -1.0, 0, None, 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], device, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], device, criterion)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        scheduler.step()

        for k, v in zip(["train_loss", "train_acc", "val_loss", "val_acc"], [tr_loss, tr_acc, va_loss, va_acc]):
            history[k].append(v)

        isaret = ""
        if va_acc > best_acc:
            best_acc, best_epoch, wait = va_acc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            if save_path:
                torch.save(best_state, save_path)
            isaret = "  ← en iyi"
        else:
            wait += 1

        print(f"Epoch {epoch:3d} | eğitim kayıp {tr_loss:.3f} doğr {tr_acc:.1%} | "
              f"doğrulama kayıp {va_loss:.3f} doğr {va_acc:.1%} | {time.time() - t0:.1f}s{isaret}")

        if wait >= patience:
            print(f"\nErken durdurma: {patience} epoch boyunca iyileşme olmadı.")
            break

    model.load_state_dict(best_state)
    print(f"\nEn iyi doğrulama doğruluğu: {best_acc:.1%} (epoch {best_epoch}) | "
          f"toplam süre: {(time.time() - t_start) / 60:.1f} dk")
    return history, best_epoch, best_acc


def plot_history(history, best_epoch=None, title="", save_path=None):
    """Kayıp ve doğruluk eğrilerini çizer."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), constrained_layout=True)
    for ax, metrik, baslik in [(axes[0], "loss", "Kayıp"), (axes[1], "acc", "Doğruluk")]:
        ax.plot(epochs, history[f"train_{metrik}"], label="Eğitim")
        ax.plot(epochs, history[f"val_{metrik}"], label="Doğrulama")
        if best_epoch:
            ax.axvline(best_epoch, color="gray", linestyle="--", label=f"En iyi (epoch {best_epoch})")
        ax.set_xlabel("Epoch")
        ax.set_title(f"{title} — {baslik}")
        ax.grid(alpha=0.3)
        ax.legend()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
