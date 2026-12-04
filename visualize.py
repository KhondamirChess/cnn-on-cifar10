"""
visualize.py: смотрим, что выучила CNN.

Запуск (нужен best.pth):
    python visualize.py                         # первая картинка из my_images/
    python visualize.py my_images/image.jpeg    # конкретная картинка

Что сохраняет в plots/:
    filters.png        - 32 фильтра первого свёрточного слоя (каждый 3x3, RGB)
    feature_maps.png   - карты признаков картинки на разной глубине сети

Как это читать:
  - Фильтры первого слоя смотрят прямо на пиксели. Обычно это детекторы
    краёв (переход светлое/тёмное в каком-то направлении) и цветовых пятен.
  - Карта признаков - это выход одного канала (фильтра) слоя. Светлые места =
    фильтр "сработал" здесь. Чем глубже слой, тем меньше карта по размеру и тем
    абстрактнее признаки: от краёв и цветов к частям объектов (уши, колёса).
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from model import SimpleCNN
from plot import PLOTS_DIR, denormalize
from predict import DEFAULT_DIR, collect_images, get_predict_transform, load_model
from data import CLASSES


def plot_filters(model, path):
    """
    Веса первого свёрточного слоя: тензор [32, 3, 3, 3] = 32 фильтра, у каждого 3 канала (RGB) и размер 3x3.
    Каждый фильтр рисуем как крошечную цветную картинку 3x3.
    """
    first_conv = model.features[0].block[0]               # самый первый nn.Conv2d
    w = first_conv.weight.detach().cpu()                  # [32, 3, 3, 3]

    fig, axes = plt.subplots(4, 8, figsize=(10, 5.5))
    for i, ax in enumerate(axes.flatten()):
        f = w[i]
        # Веса бывают отрицательные, а картинка должна быть в [0, 1]:
        # растягиваем каждый фильтр отдельно в этот диапазон
        f = (f - f.min()) / (f.max() - f.min() + 1e-8)
        ax.imshow(f.permute(1, 2, 0).numpy(), interpolation="nearest")   # nearest: без размытия, видны 9 пикселей
        ax.set_title(str(i), fontsize=8)
        ax.axis("off")

    fig.suptitle("Фильтры первого слоя Conv(3 -> 32), 3x3 RGB")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Сохранено: {path}")


def get_feature_maps(model, x):
    """
    Прогоняет картинку через модель и "подслушивает" выходы промежуточных слоёв.

    Для этого используются forward hooks: функция, которую PyTorch вызывает
    каждый раз, когда слой посчитал свой выход. Модель при этом не меняется.
    """
    # Какие слои смотрим: (подпись, слой)
    layers = [
        ("после 1-й свёртки + ReLU", model.features[0].block[2]),   # [32, 32, 32]
        ("после блока 1",            model.features[0]),            # [32, 16, 16]
        ("после блока 2",            model.features[1]),            # [64, 8, 8]
        ("после блока 3",            model.features[2]),            # [128, 4, 4]
    ]

    maps = {}
    handles = []
    for name, layer in layers:
        # name=name: фиксируем текущее значение name внутри lambda (иначе все хуки получат последнее)
        hook = lambda module, inp, out, name=name: maps.__setitem__(name, out.detach().cpu()[0].clone())
        handles.append(layer.register_forward_hook(hook))

    with torch.no_grad():
        logits = model(x)

    for h in handles:   # хуки обязательно снимаем, иначе они останутся на модели
        h.remove()

    pred = logits.softmax(1)[0]
    return maps, CLASSES[pred.argmax()], pred.max().item()


def plot_feature_maps(original, x, maps, pred_name, pred_prob, path, n_channels=8):
    """
    Рисует: слева исходную картинку и то, что реально видит сеть (32x32),
    справа по ряду на каждый слой - n_channels самых активных каналов.
    """
    rows = len(maps)
    fig = plt.figure(figsize=(2 + n_channels * 1.4, rows * 1.7 + 0.6))
    grid = fig.add_gridspec(rows, n_channels + 2, width_ratios=[2.2, 0.3] + [1] * n_channels)

    # Слева: оригинал и вход сети
    ax = fig.add_subplot(grid[: rows // 2, 0])
    ax.imshow(original)
    ax.set_title("оригинал", fontsize=9)
    ax.axis("off")
    ax = fig.add_subplot(grid[rows // 2:, 0])
    ax.imshow(denormalize(x[0].cpu()), interpolation="nearest")
    ax.set_title(f"вход сети 32x32\nпредсказание: {pred_name} ({pred_prob:.0%})", fontsize=9)
    ax.axis("off")

    for r, (name, fmap) in enumerate(maps.items()):
        c, h, w = fmap.shape
        # Из всех каналов показываем самые "активные" (с наибольшим средним значением),
        # иначе часто попадаются почти пустые карты
        top = fmap.mean(dim=(1, 2)).argsort(descending=True)[:n_channels]
        for j, ch in enumerate(top):
            ax = fig.add_subplot(grid[r, j + 2])
            ax.imshow(fmap[ch].numpy(), cmap="viridis", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"#{ch.item()}", fontsize=7)
            if j == 0:
                ax.set_ylabel(f"{name}\n{c} кан., {h}x{w}", fontsize=8)

    fig.suptitle("Карты признаков (самые активные каналы каждого слоя)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Сохранено: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", default=DEFAULT_DIR, help="картинка (по умолчанию первая из my_images/)")
    parser.add_argument("--weights", default="best.pth")
    args = parser.parse_args()

    files = collect_images([args.image])
    if not files:
        print(f"Картинок не найдено. Положи их в {DEFAULT_DIR}/")
        return
    image_path = files[0]
    print(f"Картинка: {image_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device)

    # 1. Фильтры (от картинки не зависят)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_filters(model, os.path.join(PLOTS_DIR, "filters.png"))

    # 2. Карты признаков для выбранной картинки
    original = Image.open(image_path).convert("RGB")
    x = get_predict_transform()(original).unsqueeze(0).to(device)   # [1, 3, 32, 32]
    maps, pred_name, pred_prob = get_feature_maps(model, x)
    plot_feature_maps(original, x, maps, pred_name, pred_prob,
                      os.path.join(PLOTS_DIR, "feature_maps.png"))


if __name__ == "__main__":
    main()
