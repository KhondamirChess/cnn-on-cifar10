"""
train.py: обучение SimpleCNN на CIFAR-10.

Запуск:
    python train.py                  # обучение с настройками по умолчанию (30 эпох)
    python train.py --epochs 1       # быстрая проверка, что всё работает
    python train.py --overfit        # sanity check: переобучаемся на одном батче

Что получается в результате:
    best.pth      - веса модели с лучшей точностью на валидации
    history.json  - loss и accuracy по эпохам (для графиков в plot.py)
"""

import argparse
import json
import time

import torch
import torch.nn as nn

from data import get_dataloaders
from model import SimpleCNN, count_parameters


def parse_args():
    """Гиперпараметры из командной строки, чтобы не править код при каждом эксперименте."""
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1, help="максимальный learning rate для OneCycleLR")
    p.add_argument("--weight-decay", type=float, default=5e-4, help="L2-регуляризация, против переобучения")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overfit", action="store_true", help="обучаться на одном батче (проверка на баги)")
    return p.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device):
    """
    Одна эпоха обучения: проходим по всем батчам train и обновляем веса.
    Возвращает средний loss и accuracy за эпоху.
    """
    model.train()   # включает Dropout и режим обучения BatchNorm
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        # non_blocking=True вместе с pin_memory позволяет копировать данные на GPU асинхронно
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # 1. Обнуляем градиенты с прошлого шага (иначе PyTorch их накапливает)
        optimizer.zero_grad(set_to_none=True)

        # 2. Прямой проход. autocast включает mixed precision (float16): на GPU быстрее и экономнее по памяти
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            outputs = model(images)             # [B, 10] логиты
            loss = criterion(outputs, labels)   # одно число, ошибка на батче

        # 3. Обратный проход: считаем градиенты. scaler нужен, чтобы маленькие градиенты не обнулились во float16
        scaler.scale(loss).backward()

        # 4. Шаг оптимизатора: обновляем веса
        scaler.step(optimizer)
        scaler.update()

        # 5. OneCycleLR меняет learning rate после каждого батча, а не каждой эпохи
        scheduler.step()

        # Статистика
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()   # argmax = предсказанный класс
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()   # градиенты при оценке не нужны: быстрее и меньше памяти
def evaluate(model, loader, criterion, device):
    """Оценка модели на val или test. Веса не меняются."""
    model.eval()    # выключает Dropout, BatchNorm использует накопленные статистики
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def overfit_one_batch(model, loader, criterion, device, steps=200):
    """
    Sanity check: если сеть не может выучить ОДИН батч наизусть, значит в коде баг
    (не те метки, забыли zero_grad, неправильный loss и т.п.).
    Loss должен упасть почти до 0, accuracy подняться до 100%.
    """
    images, labels = next(iter(loader))
    images, labels = images.to(device), labels.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    for step in range(1, steps + 1):
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            acc = (outputs.argmax(1) == labels).float().mean().item()
            print(f"step {step:3d} | loss {loss.item():.4f} | acc {acc:.2%}")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)   # воспроизводимость: одинаковая инициализация весов

    # Выбираем устройство: GPU, если есть
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}" + (f" ({torch.cuda.get_device_name()})" if device.type == "cuda" else ""))

    # cuDNN сам подберёт самый быстрый алгоритм свёртки (размер входа у нас всегда одинаковый)
    torch.backends.cudnn.benchmark = True

    # --- Данные ---
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed,
    )

    # --- Модель ---
    model = SimpleCNN().to(device)
    print(f"Параметров: {count_parameters(model):,}")

    # --- Функция потерь ---
    # CrossEntropyLoss = Softmax + отрицательный логарифм вероятности правильного класса
    criterion = nn.CrossEntropyLoss()

    if args.overfit:
        overfit_one_batch(model, train_loader, criterion, device)
        return

    # --- Оптимизатор ---
    # SGD с моментумом - классика для CNN, на CIFAR часто обобщает лучше Adam.
    # nesterov=True - чуть улучшенная версия моментума.
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9,
        weight_decay=args.weight_decay, nesterov=True,
    )

    # --- Планировщик learning rate ---
    # OneCycleLR: сначала lr растёт от маленького до max_lr (разогрев),
    # потом плавно падает почти до нуля. Обычно даёт хорошую точность за меньшее число эпох.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr,
        epochs=args.epochs, steps_per_epoch=len(train_loader),
    )

    # GradScaler для mixed precision (на CPU просто ничего не делает)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    # --- Цикл обучения ---
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device,
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # Сохраняем историю для графиков
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        # Сохраняем модель, только если она лучше всех предыдущих на валидации
        mark = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best.pth")
            mark = "  <- best, сохранено"

        print(
            f"Эпоха {epoch:2d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.2%} | "
            f"val loss {val_loss:.4f} acc {val_acc:.2%} | "
            f"{time.time() - start:.1f}s{mark}"
        )

    with open("history.json", "w") as f:
        json.dump(history, f, indent=2)

    # --- Финальная проверка на тесте ---
    # Загружаем ЛУЧШУЮ модель (а не последнюю) и один раз оцениваем на test
    model.load_state_dict(torch.load("best.pth", map_location=device))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nЛучшая val acc: {best_val_acc:.2%}")
    print(f"Test loss {test_loss:.4f} | Test acc {test_acc:.2%}")


if __name__ == "__main__":
    main()
