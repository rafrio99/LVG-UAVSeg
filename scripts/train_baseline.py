import argparse
import csv
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation

from dataset import SemanticDroneDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def update_confusion_matrix(confusion, predictions, targets, num_classes, ignore_index):
    valid = targets != ignore_index
    predictions = predictions[valid]
    targets = targets[valid]

    indices = targets * num_classes + predictions
    batch_confusion = torch.bincount(
        indices,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)

    confusion += batch_confusion.cpu()


def calculate_metrics(confusion):
    confusion = confusion.float()

    true_positive = torch.diag(confusion)
    ground_truth = confusion.sum(dim=1)
    predicted = confusion.sum(dim=0)

    union = ground_truth + predicted - true_positive
    iou = torch.where(union > 0, true_positive / union, torch.nan)

    accuracy_per_class = torch.where(
        ground_truth > 0,
        true_positive / ground_truth,
        torch.nan,
    )

    f1_denominator = ground_truth + predicted
    f1_per_class = torch.where(
        f1_denominator > 0,
        2.0 * true_positive / f1_denominator,
        torch.nan,
    )

    total_pixels = confusion.sum()
    pixel_accuracy = (
        true_positive.sum() / total_pixels
        if total_pixels > 0
        else torch.tensor(0.0)
    )

    return {
        "miou": torch.nanmean(iou).item(),
        "pixel_accuracy": pixel_accuracy.item(),
        "mean_accuracy": torch.nanmean(accuracy_per_class).item(),
        "macro_f1": torch.nanmean(f1_per_class).item(),
        "class_iou": iou.tolist(),
    }


@torch.no_grad()
def validate(model, loader, device, num_classes, ignore_index, amp_enabled):
    model.eval()

    total_loss = 0.0
    total_samples = 0
    confusion = torch.zeros(
        (num_classes, num_classes),
        dtype=torch.int64,
    )

    for batch in loader:
        images = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=amp_enabled,
        ):
            outputs = model(
                pixel_values=images,
                labels=labels,
            )

        batch_size = images.size(0)
        total_loss += outputs.loss.detach().item() * batch_size
        total_samples += batch_size

        logits = F.interpolate(
            outputs.logits,
            size=labels.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        predictions = logits.argmax(dim=1)

        update_confusion_matrix(
            confusion,
            predictions,
            labels,
            num_classes,
            ignore_index,
        )

    metrics = calculate_metrics(confusion)
    metrics["loss"] = total_loss / max(total_samples, 1)

    return metrics


def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    scheduler,
    scaler,
    best_miou,
    config,
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_miou": best_miou,
        "config": config,
    }

    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/segformer_b0_baseline.yaml",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume automatically from latest.pt if available.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Temporarily override the number of epochs.",
    )
    args = parser.parse_args()

    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    seed = int(config["seed"])
    set_seed(seed)

    dataset_config = config["dataset"]
    training_config = config["training"]
    output_config = config["output"]

    num_classes = int(dataset_config["num_classes"])
    image_size = int(dataset_config["image_size"])
    ignore_index = int(dataset_config["ignore_index"])

    epochs = (
        int(args.epochs)
        if args.epochs is not None
        else int(training_config["epochs"])
    )

    batch_size = int(training_config["batch_size"])
    num_workers = int(training_config["num_workers"])
    learning_rate = float(training_config["learning_rate"])
    weight_decay = float(training_config["weight_decay"])

    checkpoint_dir = Path(output_config["checkpoint_dir"])
    log_dir = Path(output_config["log_dir"])
    result_dir = Path(output_config["result_dir"])

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        args.config,
        result_dir / "experiment_config.yaml",
    )

    train_dataset = SemanticDroneDataset(
        dataset_root=dataset_config["root"],
        split_file=dataset_config["train_split"],
        image_size=image_size,
        augment=True,
        ignore_index=ignore_index,
    )

    val_dataset = SemanticDroneDataset(
        dataset_root=dataset_config["root"],
        split_file=dataset_config["val_split"],
        image_size=image_size,
        augment=False,
        ignore_index=ignore_index,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        drop_last=False,
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        drop_last=False,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    device = torch.device("cuda")

    model = SegformerForSemanticSegmentation.from_pretrained(
        config["model"]["name"],
        local_files_only=True,
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    total_steps = max(len(train_loader) * epochs, 1)

    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: max(
            0.0,
            (1.0 - min(step, total_steps) / total_steps) ** 0.9,
        ),
    )

    amp_enabled = bool(training_config["mixed_precision"])
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
    )

    start_epoch = 1
    best_miou = -1.0

    latest_checkpoint = checkpoint_dir / "latest.pt"
    best_checkpoint = checkpoint_dir / "best.pt"

    if args.resume and latest_checkpoint.exists():
        checkpoint = torch.load(
            latest_checkpoint,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

        start_epoch = int(checkpoint["epoch"]) + 1
        best_miou = float(checkpoint["best_miou"])

        print(
            f"Resuming from epoch {start_epoch} "
            f"with best mIoU {best_miou:.4f}"
        )

    log_file = log_dir / "training_history.csv"

    if start_epoch == 1 or not log_file.exists():
        with log_file.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "val_miou",
                    "val_pixel_accuracy",
                    "val_mean_accuracy",
                    "val_macro_f1",
                    "learning_rate",
                    "epoch_seconds",
                ]
            )

    print("=" * 70)
    print("Project:", config["project_name"])
    print("Experiment:", config["experiment_name"])
    print("GPU:", torch.cuda.get_device_name(0))
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Classes:", num_classes)
    print("Image size:", image_size)
    print("Batch size:", batch_size)
    print("Epochs:", epochs)
    print("Start epoch:", start_epoch)
    print("Mixed precision:", amp_enabled)
    print("=" * 70)

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()
        model.train()

        train_loss_sum = 0.0
        train_samples = 0

        for step, batch in enumerate(train_loader, start=1):
            images = batch["pixel_values"].to(
                device,
                non_blocking=True,
            )
            labels = batch["labels"].to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type="cuda",
                enabled=amp_enabled,
            ):
                outputs = model(
                    pixel_values=images,
                    labels=labels,
                )
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            batch_size_actual = images.size(0)
            train_loss_sum += loss.detach().item() * batch_size_actual
            train_samples += batch_size_actual

            if step == 1 or step % 10 == 0 or step == len(train_loader):
                print(
                    f"Epoch {epoch:03d}/{epochs:03d} | "
                    f"Step {step:03d}/{len(train_loader):03d} | "
                    f"Loss {loss.detach().item():.4f}"
                )

        train_loss = train_loss_sum / max(train_samples, 1)

        validation = validate(
            model=model,
            loader=val_loader,
            device=device,
            num_classes=num_classes,
            ignore_index=ignore_index,
            amp_enabled=amp_enabled,
        )

        epoch_seconds = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        save_checkpoint(
            latest_checkpoint,
            epoch,
            model,
            optimizer,
            scheduler,
            scaler,
            best_miou,
            config,
        )

        if validation["miou"] > best_miou:
            best_miou = validation["miou"]

            save_checkpoint(
                best_checkpoint,
                epoch,
                model,
                optimizer,
                scheduler,
                scaler,
                best_miou,
                config,
            )

            with (result_dir / "best_validation_metrics.json").open("w") as file:
                json.dump(
                    {
                        "epoch": epoch,
                        **validation,
                    },
                    file,
                    indent=2,
                )

            print(
                f"New best checkpoint saved: "
                f"mIoU={best_miou:.4f}"
            )

        with log_file.open("a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    epoch,
                    train_loss,
                    validation["loss"],
                    validation["miou"],
                    validation["pixel_accuracy"],
                    validation["mean_accuracy"],
                    validation["macro_f1"],
                    current_lr,
                    epoch_seconds,
                ]
            )

        print(
            f"Epoch {epoch:03d} completed | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {validation['loss']:.4f} | "
            f"mIoU: {validation['miou']:.4f} | "
            f"Pixel Acc: {validation['pixel_accuracy']:.4f} | "
            f"Mean Acc: {validation['mean_accuracy']:.4f} | "
            f"Macro F1: {validation['macro_f1']:.4f} | "
            f"Time: {epoch_seconds:.1f}s"
        )

    print("=" * 70)
    print("Baseline training completed successfully.")
    print("Best validation mIoU:", f"{best_miou:.4f}")
    print("Best checkpoint:", best_checkpoint)
    print("=" * 70)


if __name__ == "__main__":
    main()
