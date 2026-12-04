"""
model.py: свёрточная нейросеть (CNN) для CIFAR-10.

Вход:  батч картинок [B, 3, 32, 32]  (B = batch size, 3 канала RGB, 32x32 пикселя)
Выход: логиты [B, 10], то есть "сырые" оценки для каждого из 10 классов.
       Softmax здесь не нужен: nn.CrossEntropyLoss применяет его сам.

Архитектура (в стиле VGG):
    блок 1: [Conv -> BN -> ReLU] x2 -> MaxPool    3  -> 32 канала,  32x32 -> 16x16
    блок 2: [Conv -> BN -> ReLU] x2 -> MaxPool    32 -> 64 канала,  16x16 -> 8x8
    блок 3: [Conv -> BN -> ReLU] x2 -> MaxPool    64 -> 128 каналов, 8x8  -> 4x4
    голова: Flatten -> Dropout -> Linear(128*4*4 -> 10)

Идея: с каждым блоком картинка становится меньше по размеру, но "глубже" по каналам.
Первые слои находят простые вещи (края, цвета), последние - сложные (колёса, морды, крылья).
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Один свёрточный блок: две свёртки 3x3 и уменьшение размера в 2 раза.

    Conv2d(kernel_size=3, padding=1) сохраняет размер картинки (32x32 -> 32x32).
    BatchNorm2d нормализует выходы свёртки, и обучение идёт быстрее и стабильнее.
    ReLU - нелинейность: без неё вся сеть была бы просто одной линейной функцией.
    MaxPool2d(2) берёт максимум из каждого окна 2x2, и размер уменьшается вдвое (32x32 -> 16x16).
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            # bias=False: сразу после свёртки идёт BatchNorm, у него свой сдвиг (beta), так что bias лишний
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),   # inplace=True экономит память

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x):
        return self.block(x)


class SimpleCNN(nn.Module):
    """
    Базовая CNN для CIFAR-10. Ожидаемая точность около 85-88% (с аугментациями из data.py).

    num_classes - число классов на выходе (у CIFAR-10 их 10)
    dropout     - доля нейронов, которые случайно "выключаются" при обучении (против переобучения)
    """

    def __init__(self, num_classes=10, dropout=0.3):
        super().__init__()

        # "Тело" сети: выделяет признаки из картинки
        self.features = nn.Sequential(
            ConvBlock(3, 32),     # [B, 3, 32, 32]  -> [B, 32, 16, 16]
            ConvBlock(32, 64),    # [B, 32, 16, 16] -> [B, 64, 8, 8]
            ConvBlock(64, 128),   # [B, 64, 8, 8]   -> [B, 128, 4, 4]
        )

        # "Голова" сети: по признакам решает, какой это класс
        self.classifier = nn.Sequential(
            nn.Flatten(),                         # [B, 128, 4, 4] -> [B, 2048]
            nn.Dropout(dropout),                  # работает только в model.train(), в model.eval() отключается
            nn.Linear(128 * 4 * 4, num_classes),  # [B, 2048] -> [B, 10]
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def count_parameters(model):
    """Сколько обучаемых параметров (весов) в модели."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Быстрая проверка: запусти `python model.py`
if __name__ == "__main__":
    model = SimpleCNN()
    print(model)
    print(f"Обучаемых параметров: {count_parameters(model):,}")   # около 310 тысяч

    # Прогоняем случайный "батч" из 4 картинок и проверяем форму выхода
    dummy = torch.randn(4, 3, 32, 32)
    out = model(dummy)
    print("вход: ", dummy.shape)   # [4, 3, 32, 32]
    print("выход:", out.shape)     # ожидаем [4, 10]
