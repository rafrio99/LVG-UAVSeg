import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation

from dataset import SemanticDroneDataset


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
        "class_accuracy": class_accuracy.tolist(),
        "class_precision": precision.tolist(),
        "class_f1": f1.tolist(),
        "class_support_pixels": ground_truth.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/segformer_b0_baseline.yaml",
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/segformer_b0_baseline/best.pt",
    )

    args = parser.parse_args()

    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    dataset_config = config["dataset"]
    training_config = config["training"]
    output_config = config["output"]

    num_classes = int(dataset_config["num_classes"])
    image_size = int(dataset_config["image_size"])
    ignore_index = int(dataset_config["ignore_index"])
    batch_size = int(training_config["batch_size"])
    num_workers = int(training_config["num_workers"])

    result_dir = Path(output_config["result_dir"])
    result_dir.mkdir(parents=True, exist_ok=True)

    test_dataset = SemanticDroneDataset(
        dataset_root=dataset_config["root"],
        split_file=dataset_config["test_split"],
        image_size=image_size,
        augment=False,
        ignore_index=ignore_index,
    )

    test_loader = DataLoader(
        test_dataset,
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

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    confusion = torch.zeros(
        (num_classes, num_classes),
        dtype=torch.int64,
    )

    total_loss = 0.0
    total_samples = 0
    total_inference_seconds = 0.0
    processed_images = 0

    amp_enabled = bool(training_config["mixed_precision"])

    with torch.no_grad():
        for batch in test_loader:
            images = batch["pixel_values"].to(
                device,
                non_blocking=True,
            )

            labels = batch["labels"].to(
                device,
                non_blocking=True,
            )

            torch.cuda.synchronize()
            inference_start = time.perf_counter()

            with torch.amp.autocast(
                device_type="cuda",
                enabled=amp_enabled,
            ):
                outputs = model(
                    pixel_values=images,
                    labels=labels,
                )

            torch.cuda.synchronize()
            total_inference_seconds += (
                time.perf_counter() - inference_start
            )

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

            current_batch_size = images.size(0)

            total_loss += (
                outputs.loss.detach().item()
                * current_batch_size
            )

            total_samples += current_batch_size
            processed_images += current_batch_size

    metrics = calculate_metrics(confusion)

    metrics["test_loss"] = (
        total_loss / max(total_samples, 1)
    )

    metrics["checkpoint_epoch"] = int(checkpoint["epoch"])

    metrics["parameter_count"] = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    metrics["average_inference_ms_per_image"] = (
        1000.0
        * total_inference_seconds
        / max(processed_images, 1)
    )

    metrics["images_per_second"] = (
        processed_images
        / max(total_inference_seconds, 1e-12)
    )

    metrics["test_samples"] = len(test_dataset)
    metrics["image_size"] = image_size
    metrics["num_classes"] = num_classes

    metrics_path = result_dir / "test_metrics.json"

    with metrics_path.open("w") as file:
        json.dump(metrics, file, indent=2)

    class_metrics_path = (
        result_dir / "test_per_class_metrics.csv"
    )

    with class_metrics_path.open(
        "w",
        newline="",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "class_id",
                "class_name",
                "iou",
                "accuracy",
                "precision",
                "f1",
                "support_pixels",
            ]
        )

        for class_id, class_name in enumerate(
            test_dataset.class_names
        ):
            writer.writerow(
                [
                    class_id,
                    class_name,
                    metrics["class_iou"][class_id],
                    metrics["class_accuracy"][class_id],
                    metrics["class_precision"][class_id],
                    metrics["class_f1"][class_id],
                    metrics["class_support_pixels"][class_id],
                ]
            )

    print("=" * 70)
    print("SegFormer-B0 baseline test evaluation completed")
    print("Checkpoint epoch:", metrics["checkpoint_epoch"])
    print("Test samples:", metrics["test_samples"])
    print("Test loss:", f"{metrics['test_loss']:.4f}")
    print("Test mIoU:", f"{metrics['miou']:.4f}")
    print(
        "Test pixel accuracy:",
        f"{metrics['pixel_accuracy']:.4f}",
    )
    print(
        "Test mean accuracy:",
        f"{metrics['mean_accuracy']:.4f}",
    )
    print(
        "Test macro precision:",
        f"{metrics['macro_precision']:.4f}",
    )
    print(
        "Test macro F1:",
        f"{metrics['macro_f1']:.4f}",
    )
    print(
        "Average inference time:",
        f"{metrics['average_inference_ms_per_image']:.2f} ms/image",
    )
    print(
        "Inference throughput:",
        f"{metrics['images_per_second']:.2f} images/second",
    )
    print("Parameters:", metrics["parameter_count"])
    print("Saved metrics:", metrics_path)
    print("Saved class metrics:", class_metrics_path)
    print("=" * 70)


if __name__ == "__main__":
    main()
