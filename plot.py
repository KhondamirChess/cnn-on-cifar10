"""
plot.py: визуализация результатов обучения.

Запуск (после python train.py):
    python plot.py

Что рисует (сохраняет в папку plots/):
    curves.png            - loss и accuracy по эпохам для train и val, плюс learning rate
    confusion_matrix.png  - матрица ошибок на test: какие классы сеть путает между собой
    mistakes.png          - примеры картинок, на которых сеть ошиблась
"""

import json
import os

import matplotlib
matplotlib.use("Agg")   # рисуем в файлы, без открытия окон (работает и без GUI)
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch

from data import CIFAR_MEAN, CIFAR_STD, CLASSES, get_dataloaders
from model import SimpleCNN

PLOTS_DIR = "plots"


def plot_curves(history_path="history.json"):
    """
    Кривые обучения. Как их читать:
      - train и val loss оба падают             -> всё хорошо, сеть учится
      - train loss падает, а val loss растёт    -> переобучение (нужно больше регуляризации/аугментаций)
      - оба loss высокие и почти не падают      -> недообучение (сеть слишком простая или lr неудачный)
    """
    with open(history_path) as f:
        h = json.load(f)
    epochs = range(1, len(h["train_loss"]) + 1)

    # Три графика в один ряд
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # 1. Loss
    axes[0].plot(epochs, h["train_loss"], label="train")
    axes[0].plot(epochs, h["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("эпоха")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # 2. Accuracy (переводим в проценты)
    axes[1].plot(epochs, [a * 100 for a in h["train_acc"]], label="train")
    axes[1].plot(epochs, [a * 100 for a in h["val_acc"]], label="val")
    best = int(np.argmax(h["val_acc"]))
    axes[1].scatter(best + 1, h["val_acc"][best] * 100, color="red", zorder=3,
                    label=f"best val {h['val_acc'][best]:.2%}")
    axes[1].set_title("Accuracy, %")
    axes[1].set_xlabel("эпоха")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # 3. Learning rate: видно, как OneCycleLR сначала поднимает lr, потом опускает
    axes[2].plot(epochs, h["lr"], color="tab:green")
    axes[2].set_title("Learning rate (в конце эпохи)")
    axes[2].set_xlabel("эпоха")
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # эпохи - целые числа

    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "curves.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Сохранено: {path}")


@torch.no_grad()
def get_predictions(model, loader, device):
    """Прогоняет весь loader через модель и возвращает (картинки, настоящие метки, предсказания)."""
    model.eval()
    all_images, all_labels, all_preds = [], [], []
    for images, labels in loader:
        outputs = model(images.to(device))
        all_preds.append(outputs.argmax(dim=1).cpu())
        all_labels.append(labels)
        all_images.append(images)
    return torch.cat(all_images), torch.cat(all_labels), torch.cat(all_preds)


def plot_confusion_matrix(labels, preds):
    """
    Матрица ошибок 10x10: строка = настоящий класс, столбец = предсказанный.
    По диагонали - правильные ответы, всё остальное - ошибки.
    Нормализуем по строкам: в клетке доля картинок класса i, которые сеть назвала классом j.
    """
    n = len(CLASSES)
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(labels.numpy(), preds.numpy()):
        cm[t, p] += 1
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Настоящий класс")
    acc = np.trace(cm) / cm.sum()
    ax.set_title(f"Матрица ошибок на test (accuracy {acc:.2%})")

    # Подписываем числа в клетках (белым на тёмном фоне, чёрным на светлом)
    for i in range(n):
        for j in range(n):
            v = cm_norm[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.5 else "black")

    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Сохранено: {path}")

    # Текстом: точность по каждому классу (диагональ матрицы)
    print("\nТочность по классам:")
    for i, name in enumerate(CLASSES):
        print(f"  {name:<11} {cm_norm[i, i]:.2%}")


def denormalize(img):
    """
    Обратная операция к Normalize из data.py, чтобы картинку можно было показать.
    [3, 32, 32] нормализованный тензор -> [32, 32, 3] numpy в диапазоне [0, 1].
    """
    mean = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(3, 1, 1)
    img = img * std + mean
    return img.clamp(0, 1).permute(1, 2, 0).numpy()   # matplotlib ждёт каналы последними


def plot_mistakes(images, labels, preds, n=16):
    """Сетка из n картинок, на которых модель ошиблась: подпись 'настоящий -> предсказанный'."""
    wrong = (labels != preds).nonzero().flatten()[:n]

    cols = 8
    rows = (len(wrong) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 2.4))
    for ax in np.array(axes).flatten():
        ax.axis("off")

    for ax, idx in zip(np.array(axes).flatten(), wrong):
        ax.imshow(denormalize(images[idx]))
        ax.set_title(f"{CLASSES[labels[idx]]}\n-> {CLASSES[preds[idx]]}", fontsize=8, color="red")

    fig.suptitle("Ошибки модели (настоящий -> предсказанный)")
    fig.tight_layout(h_pad=1.5)   # отступ между рядами, чтобы подписи не налезали на картинки
    path = os.path.join(PLOTS_DIR, "mistakes.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Сохранено: {path}")


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # 1. Кривые обучения из history.json
    plot_curves()

    # 2. Загружаем лучшую модель и считаем предсказания на test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load("best.pth", map_location=device))

    _, _, test_loader = get_dataloaders()   # нужен только test
    images, labels, preds = get_predictions(model, test_loader, device)

    # 3. Матрица ошибок и примеры ошибок
    plot_confusion_matrix(labels, preds)
    plot_mistakes(images, labels, preds)


if __name__ == "__main__":
    main()
