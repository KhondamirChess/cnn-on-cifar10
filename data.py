"""
data.py: загрузка CIFAR-10 и подготовка DataLoader'ов.

CIFAR-10: 60 000 цветных картинок 32x32, 10 классов.
  - 50 000 train (из них отрежем 5 000 под валидацию)
  - 10 000 test (трогаем только в самом конце)
"""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Папка, где лежит cifar-10-batches-py
DATA_DIR = "data"

# Названия классов (индекс = номер метки)
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

# Среднее и стандартное отклонение по каналам (R, G, B), посчитаны по train-части CIFAR-10.
# Normalize делает (x - mean) / std, и данные становятся примерно с центром в 0 и разбросом 1.
# С такими данными сеть обучается быстрее и стабильнее.
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def get_transforms():
    """Возвращает трансформации для train и для val/test."""

    # Для обучения добавляем аугментации: каждую эпоху сеть видит
    # немного другие версии картинок, поэтому меньше переобучается.
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),   # дополняем края на 4 px и вырезаем случайный кусок 32x32 (сдвиг)
        transforms.RandomHorizontalFlip(),      # с вероятностью 50% отражаем по горизонтали
        transforms.ToTensor(),                  # PIL-картинка [0..255] -> тензор [3, 32, 32] в диапазоне [0..1]
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    # Для валидации и теста аугментаций нет: оцениваем на "чистых" картинках.
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    return train_tf, test_tf


def get_dataloaders(batch_size=128, val_size=5000, num_workers=4, seed=42):
    """
    Создаёт три DataLoader'а: train, val, test.

    batch_size  - сколько картинок подаётся в сеть за один шаг
    val_size    - сколько картинок из train отложить под валидацию
    num_workers - сколько процессов параллельно готовят батчи
    seed        - чтобы разбиение train/val было одинаковым при каждом запуске
    """
    train_tf, test_tf = get_transforms()

    # Один и тот же train-набор загружаем дважды с разными трансформациями:
    #   - train_full_aug  -> для обучения (с аугментациями)
    #   - train_full_noaug -> для валидации (без аугментаций)
    # Если просто сделать random_split, валидация тоже получит аугментации, а это неправильно.
    train_full_aug = datasets.CIFAR10(DATA_DIR, train=True, download=False, transform=train_tf)
    train_full_noaug = datasets.CIFAR10(DATA_DIR, train=True, download=False, transform=test_tf)
    test_set = datasets.CIFAR10(DATA_DIR, train=False, download=False, transform=test_tf)

    # Перемешиваем индексы 0..49999 с фиксированным seed и делим на train / val
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_full_aug), generator=generator).tolist()
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    train_set = Subset(train_full_aug, train_idx)   # 45 000 картинок
    val_set = Subset(train_full_noaug, val_idx)     # 5 000 картинок

    # pin_memory ускоряет копирование батчей на GPU
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_set, batch_size=batch_size,
        shuffle=True,          # перемешиваем каждую эпоху, это важно для обучения
        num_workers=num_workers, pin_memory=pin,
        drop_last=True,        # выкидываем последний неполный батч
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size * 2,   # без градиентов памяти нужно меньше, поэтому батч можно больше
        shuffle=False, num_workers=num_workers, pin_memory=pin,
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size * 2,
        shuffle=False, num_workers=num_workers, pin_memory=pin,
    )

    return train_loader, val_loader, test_loader


# Быстрая проверка: запусти `python data.py`
if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()

    print(f"train: {len(train_loader.dataset)} картинок, {len(train_loader)} батчей")
    print(f"val:   {len(val_loader.dataset)} картинок, {len(val_loader)} батчей")
    print(f"test:  {len(test_loader.dataset)} картинок, {len(test_loader)} батчей")

    # Берём один батч и смотрим на формы тензоров
    images, labels = next(iter(train_loader))
    print("images:", images.shape)   # ожидаем [128, 3, 32, 32]
    print("labels:", labels.shape)   # ожидаем [128]
    print("пример меток:", [CLASSES[i] for i in labels[:8]])
    print(f"после Normalize: mean={images.mean():.3f}, std={images.std():.3f}")  # около 0 и 1; mean чуть < 0 из-за чёрных полей от RandomCrop(padding=4)
