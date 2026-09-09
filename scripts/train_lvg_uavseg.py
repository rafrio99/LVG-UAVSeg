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
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from dataset import SemanticDroneDataset
from model_lvg_uavseg import LVGUAVSeg, load_class_names


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def update_confusion_matrix(
    confusion,
    predictions,
    targets,
    num_classes,
    ignore_index,
):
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

    iou = torch.where(
        union > 0,
        true_positive / union,
        torch.nan,
    )

    class_accuracy = torch.where(
        ground_truth > 0,
        true_positive / ground_truth,
        torch.nan,
    )

    precision = torch.where(
        predicted > 0,
        true_positive / predicted,
        torch.nan,
    )

    f1_denominator = ground_truth + predicted

    f1 = torch.where(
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
        "mean_accuracy": torch.nanmean(class_accuracy).item(),
        "macro_precision": torch.nanmean(precision).item(),
        "macro_f1": torch.nanmean(f1).item(),
        "class_iou": iou.tolist(),
    }


@torch.no_grad()
def validate(
    model,
    loader,
    device,
    num_classes,
    ignore_index,
    amp_enabled,
):
    model.eval()

    total_loss = 0.0
    total_samples = 0
    gate_sum = 0.0
    gate_elements = 0

    confusion = torch.zeros(
        (num_classes, num_classes),
        dtype=torch.int64,
    )

    for batch in loader:
        images = batch["pixel_values"].to(
            device,
            non_blocking=True,
        )

        labels = batch["labels"].to(
            device,
            non_blocking=True,
        )

        with torch.amp.autocast(
            device_type="cuda",
            enabled=amp_enabled,
        ):
            outputs = model(
                pixel_values=images,
                labels=labels,
            )

        batch_size = images.size(0)

        total_loss += (
            outputs["loss"].detach().item() * batch_size
        )
        total_samples += batch_size

        gate = outputs["fusion_gate"].detach().float()
        gate_sum += gate.sum().item()
        gate_elements += gate.numel()

        logits = F.interpolate(
            outputs["logits"],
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
    metrics["mean_fusion_gate"] = (
        gate_sum / max(gate_elements, 1)
    )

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
        default="configs/lvg_uavseg.yaml",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from latest.pt when available.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Temporarily override the configured epochs.",
    )

    args = parser.parse_args()

    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    seed = int(config["seed"])
    set_seed(seed)

    dataset_config = config["dataset"]
    model_config = config["model"]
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

    visual_learning_rate = float(
        training_config["visual_learning_rate"]
    )

    fusion_learning_rate = float(
        training_config["fusion_learning_rate"]
    )

    weight_decay = float(
        training_config["weight_decay"]
    )

    gradient_clip_norm = float(
        training_config["gradient_clip_norm"]
    )

    amp_enabled = bool(
        training_config["mixed_precision"]
    )

    checkpoint_dir = Path(
        output_config["checkpoint_dir"]
    )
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

    class_names = load_class_names(
        dataset_config["class_csv"]
    )

    if len(class_names) != num_classes:
        raise ValueError(
            f"Expected {num_classes} classes, "
            f"but found {len(class_names)}."
        )

    model = LVGUAVSeg(
        visual_model_path=model_config[
            "visual_model_path"
        ],
        text_model_path=model_config[
            "text_model_path"
        ],
        class_names=class_names,
        ignore_index=ignore_index,
        local_files_only=bool(
            model_config["local_files_only"]
        ),
        fusion_dropout=float(
            model_config["fusion_dropout"]
        ),
        initial_similarity_weight=float(
            model_config.get(
                "initial_similarity_weight",
                0.10,
            )
        ),
        initial_gate_bias=float(
            model_config.get(
                "initial_gate_bias",
                -1.0,
            )
        ),
    ).to(device)

    visual_warm_start_checkpoint = model_config.get(
        "visual_warm_start_checkpoint"
    )

    if visual_warm_start_checkpoint:
        warm_start = torch.load(
            visual_warm_start_checkpoint,
            map_location=device,
            weights_only=False,
        )

        visual_state_dict = warm_start.get(
            "model_state_dict",
            warm_start,
        )

        model.visual_model.load_state_dict(
            visual_state_dict,
            strict=True,
        )

        print(
            "Visual model warm-started from:",
            visual_warm_start_checkpoint,
        )

        if "epoch" in warm_start:
            print(
                "Warm-start checkpoint epoch:",
                warm_start["epoch"],
            )

    visual_parameters = [
        parameter
        for parameter in model.visual_model.parameters()
        if parameter.requires_grad
    ]

    fusion_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and not name.startswith("visual_model.")
    ]

    optimizer = AdamW(
        [
            {
                "params": visual_parameters,
                "lr": visual_learning_rate,
            },
            {
                "params": fusion_parameters,
                "lr": fusion_learning_rate,
            },
        ],
        weight_decay=weight_decay,
    )

    total_steps = max(
        len(train_loader) * epochs,
        1,
    )

    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: max(
            0.0,
            (
                1.0
                - min(step, total_steps)
                / total_steps
            )
            ** 0.9,
        ),
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
    )

    start_epoch = 1
    best_miou = -1.0

    latest_checkpoint = (
        checkpoint_dir / "latest.pt"
    )
    best_checkpoint = (
        checkpoint_dir / "best.pt"
    )

    if args.resume and latest_checkpoint.exists():
        checkpoint = torch.load(
            latest_checkpoint,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        start_epoch = int(checkpoint["epoch"]) + 1
        best_miou = float(checkpoint["best_miou"])

        print(
            f"Resuming from epoch {start_epoch} "
            f"with best mIoU {best_miou:.4f}"
        )

    parameter_report = model.parameter_report()

    with (
        result_dir / "architecture_report.json"
    ).open("w") as file:
        json.dump(
            parameter_report,
            file,
            indent=2,
        )

    log_file = log_dir / "training_history.csv"

    if start_epoch == 1 or not log_file.exists():
        with log_file.open(
            "w",
            newline="",
        ) as file:
            writer = csv.writer(file)

            writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "val_miou",
                    "val_pixel_accuracy",
                    "val_mean_accuracy",
                    "val_macro_precision",
                    "val_macro_f1",
                    "mean_fusion_gate",
                    "similarity_weight",
                    "visual_learning_rate",
                    "fusion_learning_rate",
                    "epoch_seconds",
                ]
            )

    print("=" * 72)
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
    print(
        "Total parameters:",
        parameter_report["total_parameters"],
    )
    print(
        "Trainable parameters:",
        parameter_report["trainable_parameters"],
    )
    print("=" * 72)

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()
        model.train()

        train_loss_sum = 0.0
        train_samples = 0

        for step, batch in enumerate(
            train_loader,
            start=1,
        ):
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

                loss = outputs["loss"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            clip_grad_norm_(
                model.parameters(),
                max_norm=gradient_clip_norm,
            )

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            current_batch_size = images.size(0)

            train_loss_sum += (
                loss.detach().item()
                * current_batch_size
            )

            train_samples += current_batch_size

            if (
                step == 1
                or step % 10 == 0
                or step == len(train_loader)
            ):
                print(
                    f"Epoch {epoch:03d}/{epochs:03d} | "
                    f"Step {step:03d}/{len(train_loader):03d} | "
                    f"Loss {loss.detach().item():.4f}"
                )

        train_loss = (
            train_loss_sum
            / max(train_samples, 1)
        )

        validation = validate(
            model=model,
            loader=val_loader,
            device=device,
            num_classes=num_classes,
            ignore_index=ignore_index,
            amp_enabled=amp_enabled,
        )

        epoch_seconds = time.time() - epoch_start

        is_best = (
            validation["miou"] > best_miou
        )

        if is_best:
            best_miou = validation["miou"]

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

        if is_best:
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

            with (
                result_dir
                / "best_validation_metrics.json"
            ).open("w") as file:
                json.dump(
                    {
                        "epoch": epoch,
                        **validation,
                    },
                    file,
                    indent=2,
                )

            print(
                "New best checkpoint saved: "
                f"mIoU={best_miou:.4f}"
            )

        visual_lr = optimizer.param_groups[0]["lr"]
        fusion_lr = optimizer.param_groups[1]["lr"]

        similarity_weight = (
            model.similarity_weight
            .detach()
            .cpu()
            .item()
        )

        with log_file.open(
            "a",
            newline="",
        ) as file:
            writer = csv.writer(file)

            writer.writerow(
                [
                    epoch,
                    train_loss,
                    validation["loss"],
                    validation["miou"],
                    validation["pixel_accuracy"],
                    validation["mean_accuracy"],
                    validation["macro_precision"],
                    validation["macro_f1"],
                    validation["mean_fusion_gate"],
                    similarity_weight,
                    visual_lr,
                    fusion_lr,
                    epoch_seconds,
                ]
            )

        print(
            f"Epoch {epoch:03d} completed | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {validation['loss']:.4f} | "
            f"mIoU: {validation['miou']:.4f} | "
            f"Pixel Acc: "
            f"{validation['pixel_accuracy']:.4f} | "
            f"Mean Acc: "
            f"{validation['mean_accuracy']:.4f} | "
            f"Macro F1: "
            f"{validation['macro_f1']:.4f} | "
            f"Gate: "
            f"{validation['mean_fusion_gate']:.4f} | "
            f"Time: {epoch_seconds:.1f}s"
        )

    print("=" * 72)
    print("LVG-UAVSeg training completed successfully.")
    print(
        "Best validation mIoU:",
        f"{best_miou:.4f}",
    )
    print("Best checkpoint:", best_checkpoint)
    print("=" * 72)


if __name__ == "__main__":
    main()
