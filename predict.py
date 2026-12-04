"""
predict.py: распознать класс на своей картинке с помощью обученной модели.

Запуск (после python train.py, нужен файл best.pth):
    python predict.py путь/к/картинке.jpg
    python predict.py cat.jpg dog.png plane.webp      # можно сразу несколько
    python predict.py my_images                       # все картинки из папки
    python predict.py                                 # без аргументов = папка my_images

Важно понимать ограничения:
  - модель знает только 10 классов CIFAR-10: airplane, automobile, bird, cat, deer,
    dog, frog, horse, ship, truck. Любую другую картинку (человека, стол, банан)
    она всё равно отнесёт к одному из этих 10 классов;
  - модель обучалась на крошечных картинках 32x32, поэтому лучше всего работают
    фото, где объект один, крупный и по центру;
  - на "настоящих" фото из интернета точность обычно ниже, чем на тесте CIFAR-10.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from data import CIFAR_MEAN, CIFAR_STD, CLASSES
from model import SimpleCNN

# Папка по умолчанию для своих картинок
DEFAULT_DIR = "my_images"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_images(paths):
    """Разворачивает список путей: файлы берём как есть, из папок берём все картинки."""
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        else:
            files.append(p)
    return files


def get_predict_transform():
    """
    Превращает любую картинку в такой же вход, на каком обучалась модель.
    Resize(32) делает меньшую сторону равной 32 (пропорции сохраняются),
    CenterCrop(32) вырезает квадрат 32x32 из центра.
    Normalize - точно такой же, как в data.py, иначе модель увидит "другие" данные.
    """
    return transforms.Compose([
        transforms.Resize(32),
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


def load_model(weights_path, device):
    """Создаёт модель и загружает в неё обученные веса."""
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()   # обязательно: выключает Dropout, BatchNorm использует накопленные статистики
    return model


@torch.no_grad()
def predict(model, image_path, transform, device, top_k=3):
    """Возвращает top_k самых вероятных классов: список пар (имя класса, вероятность)."""
    # convert("RGB"): PNG бывают с прозрачностью (4 канала) или чёрно-белые (1 канал), а модель ждёт 3
    image = Image.open(image_path).convert("RGB")

    x = transform(image)          # [3, 32, 32]
    x = x.unsqueeze(0)            # [1, 3, 32, 32]: модель ждёт батч, делаем батч из одной картинки
    x = x.to(device)

    logits = model(x)                       # [1, 10] сырые оценки
    probs = F.softmax(logits, dim=1)[0]     # [10] вероятности, в сумме дают 1

    top_probs, top_idx = probs.topk(top_k)
    return [(CLASSES[i], p.item()) for i, p in zip(top_idx, top_probs)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="*", default=[DEFAULT_DIR],
                        help="картинки или папки с картинками (по умолчанию my_images/)")
    parser.add_argument("--weights", default="best.pth", help="файл с весами модели")
    parser.add_argument("--top-k", type=int, default=3, help="сколько вариантов показать")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device)
    transform = get_predict_transform()

    files = collect_images(args.images)
    if not files:
        print(f"Картинок не найдено. Положи их в папку {DEFAULT_DIR}/ (jpg, png, webp, bmp)")
        return

    for path in files:
        results = predict(model, path, transform, device, top_k=args.top_k)
        best_class, best_prob = results[0]
        print(f"\n{path}: {best_class} ({best_prob:.1%})")
        for name, prob in results:
            bar = "#" * int(prob * 30)   # простая "полоска" для наглядности
            print(f"   {name:<11} {prob:6.1%}  {bar}")


if __name__ == "__main__":
    main()
