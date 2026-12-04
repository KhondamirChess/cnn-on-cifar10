# CNN on CIFAR-10

Простая свёрточная нейросеть (VGG-подобная, ~308K параметров) на PyTorch для классификации изображений CIFAR-10.
Проект показывает полный цикл: загрузка данных, обучение, оценка, анализ ошибок, визуализация того, что выучила сеть, и предсказание на своих картинках.

**Результат: 89.7% на test** (30 эпох, ~2 минуты на RTX 4050 Laptop).

## Архитектура

```
вход [3, 32, 32]
  -> [Conv3x3 -> BN -> ReLU] x2 -> MaxPool    32 канала,  16x16
  -> [Conv3x3 -> BN -> ReLU] x2 -> MaxPool    64 канала,  8x8
  -> [Conv3x3 -> BN -> ReLU] x2 -> MaxPool    128 каналов, 4x4
  -> Flatten -> Dropout(0.3) -> Linear(2048 -> 10)
```

Обучение: SGD (momentum 0.9, nesterov, weight decay 5e-4) + OneCycleLR (max lr 0.1), batch 128,
mixed precision, аугментации RandomCrop(32, padding=4) + RandomHorizontalFlip.
Из 50 000 train-картинок 5 000 отложены под валидацию, лучшая модель выбирается по val accuracy.

## Структура

| Файл | Что делает |
|---|---|
| `data.py` | загрузка CIFAR-10, аугментации, разбиение train/val/test, DataLoader'ы |
| `model.py` | архитектура `SimpleCNN` |
| `train.py` | цикл обучения, сохраняет `best.pth` и `history.json` |
| `plot.py` | кривые обучения, матрица ошибок, примеры ошибок -> `plots/` |
| `predict.py` | предсказание класса для своих картинок |
| `visualize.py` | фильтры первого слоя и карты признаков -> `plots/` |
| `my_images/` | свои картинки для теста |

## Запуск

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python train.py              # обучение (датасет скачается в data/ при первом запуске)
python plot.py               # графики
python predict.py            # предсказать все картинки из my_images/
python visualize.py          # фильтры и карты признаков
```

Полезные флаги `train.py`:

```bash
python train.py --epochs 100 --lr 0.05 --batch-size 256
python train.py --overfit    # sanity check: модель должна выучить один батч до loss ~0
```

## Результаты

### Кривые обучения
![curves](plots/curves.png)

### Матрица ошибок на test
![confusion matrix](plots/confusion_matrix.png)

| Класс | Accuracy | Класс | Accuracy |
|---|---|---|---|
| airplane | 90.5% | dog | 85.6% |
| automobile | 95.6% | frog | 92.5% |
| bird | 86.6% | horse | 90.8% |
| cat | 78.0% | ship | 93.8% |
| deer | 90.1% | truck | 93.4% |

Самая трудная пара классов, как обычно для CIFAR-10, это **cat / dog**.

### Примеры ошибок
![mistakes](plots/mistakes.png)

### Что выучила сеть

Фильтры первого слоя: детекторы краёв разных направлений и цветовых пятен.

![filters](plots/filters.png)

Карты признаков: с глубиной картинка превращается из контуров в абстрактные признаки 4x4.

![feature maps](plots/feature_maps.png)

## Ограничения

- Модель знает только 10 классов CIFAR-10 и любую картинку отнесёт к одному из них.
- Вход 32x32: на реальных фото лучше всего работают изображения с одним крупным объектом по центру,
  точность на фото из интернета ниже, чем на тесте CIFAR-10.
