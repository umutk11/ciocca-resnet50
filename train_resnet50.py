from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import ImageFile
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
os.environ.setdefault("TORCH_HOME", str(Path.cwd() / ".torch"))


def load_label_metadata(data_dir: Path) -> dict:
    metadata_path = data_dir / "labels.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing {metadata_path}. Run prepare_masked_dataset.py first.")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def build_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10, fill=0),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return train_transform, eval_transform


def class_weights(dataset: datasets.ImageFolder, num_classes: int) -> torch.Tensor:
    counts = Counter(target for _, target in dataset.samples)
    total = sum(counts.values())
    weights = []
    for class_index in range(num_classes):
        count = counts.get(class_index, 0)
        weights.append(0.0 if count == 0 else total / (num_classes * count))
    return torch.tensor(weights, dtype=torch.float32)


def build_model(num_classes: int) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def topk_correct(logits: torch.Tensor, targets: torch.Tensor, k: int) -> int:
    k = min(k, logits.shape[1])
    _, pred = logits.topk(k, dim=1)
    return pred.eq(targets.view(-1, 1)).any(dim=1).sum().item()


def macro_f1_from_confusion(confusion: torch.Tensor) -> float:
    scores = []
    for index in range(confusion.shape[0]):
        tp = confusion[index, index].item()
        fp = confusion[:, index].sum().item() - tp
        fn = confusion[index, :].sum().item() - tp
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        scores.append(f1)
    return float(sum(scores) / len(scores))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> dict:
    model.eval()
    total_loss = 0.0
    total = 0
    top1 = 0
    top5 = 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        batch_size = targets.shape[0]

        total_loss += loss.item() * batch_size
        total += batch_size
        top1 += topk_correct(logits, targets, 1)
        top5 += topk_correct(logits, targets, 5)
        predictions = logits.argmax(dim=1).cpu()
        for truth, pred in zip(targets.cpu(), predictions):
            confusion[int(truth), int(pred)] += 1

    return {
        "loss": total_loss / max(1, total),
        "top1": top1 / max(1, total),
        "top5": top5 / max(1, total),
        "macro_f1": macro_f1_from_confusion(confusion),
        "confusion": confusion,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total = 0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.shape[0]
        total_loss += loss.item() * batch_size
        total += batch_size

    return total_loss / max(1, total)


def save_confusion_matrix(path: Path, confusion: torch.Tensor, labels: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["truth/pred", *labels])
        for label, row in zip(labels, confusion.tolist()):
            writer.writerow([label, *row])


def main(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_label_metadata(data_dir)
    labels = metadata["labels"]
    class_dirs = metadata["class_dirs"]
    class_dir_to_label_id = {directory: metadata["label_to_id"][label] for label, directory in class_dirs.items()}

    train_transform, eval_transform = build_transforms(args.image_size)
    train_dataset = datasets.ImageFolder(data_dir / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(data_dir / "val", transform=eval_transform)
    test_dataset = datasets.ImageFolder(data_dir / "test", transform=eval_transform)

    def remap_targets(dataset: datasets.ImageFolder) -> None:
        remap = {old_index: class_dir_to_label_id[class_name] for class_name, old_index in dataset.class_to_idx.items()}
        dataset.samples = [(path, remap[target]) for path, target in dataset.samples]
        dataset.targets = [target for _path, target in dataset.samples]
        dataset.class_to_idx = {label: index for index, label in enumerate(labels)}
        dataset.classes = labels

    remap_targets(train_dataset)
    remap_targets(val_dataset)
    remap_targets(test_dataset)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(len(labels)).to(device)
    weights = class_weights(train_dataset, len(labels)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    best_macro_f1 = -1.0
    best_path = output_dir / "best_resnet50.pt"
    epochs_without_improvement = 0

    print(f"Device: {device}")
    print(f"Train/val/test examples: {len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}")

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device, len(labels))
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_top1": val_metrics["top1"],
            "val_top5": val_metrics["top5"],
            "val_macro_f1": val_metrics["macro_f1"],
            "lr": scheduler.get_last_lr()[0],
            "seconds": round(time.time() - start, 2),
        }
        history.append(row)
        print(
            "epoch {epoch:03d} train_loss={train_loss:.4f} "
            "val_loss={val_loss:.4f} val_top1={val_top1:.4f} "
            "val_top5={val_top5:.4f} val_macro_f1={val_macro_f1:.4f}".format(**row)
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "labels": labels,
                    "args": vars(args),
                    "val_metrics": {key: value for key, value in val_metrics.items() if key != "confusion"},
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping after {args.patience} epochs without validation macro F1 improvement.")
            break

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, criterion, device, len(labels))

    metrics = {
        "best_val_macro_f1": best_macro_f1,
        "test_loss": test_metrics["loss"],
        "test_top1": test_metrics["top1"],
        "test_top5": test_metrics["top5"],
        "test_macro_f1": test_metrics["macro_f1"],
        "history": history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    save_confusion_matrix(output_dir / "test_confusion_matrix.csv", test_metrics["confusion"], labels)
    print(f"Saved best checkpoint: {best_path}")
    print(f"Test top1={test_metrics['top1']:.4f} top5={test_metrics['top5']:.4f} macro_f1={test_metrics['macro_f1']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet50 on masked food crops.")
    parser.add_argument("--data-dir", default="processed_masked_resnet50", help="Prepared dataset directory.")
    parser.add_argument("--output-dir", default="runs/resnet50_masked", help="Training output directory.")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training.")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
