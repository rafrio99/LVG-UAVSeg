import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from dataset import SemanticDroneDataset
from model_lvg_uavseg import LVGUAVSeg, load_class_names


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

    confusion += torch.bincount(
        indices,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes).cpu()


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
        default="configs/lvg_uavseg.yaml",
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/lvg_uavseg/best.pt",
    )

    parser.add_argument(
        "--fixed-fusion-gate",
        type=float,
        default=None,
        help=(
            "Use a fixed fusion-gate value instead of the "
            "learned spatially adaptive gate."
        ),
    )

    args = parser.parse_args()

    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    dataset_config = config["dataset"]
    model_config = config["model"]
    training_config = config["training"]
    output_config = config["output"]

    num_classes = int(dataset_config["num_classes"])
    image_size = int(dataset_config["image_size"])
    ignore_index = int(dataset_config["ignore_index"])
    batch_size = int(training_config["batch_size"])
    num_workers = int(training_config["num_workers"])
    amp_enabled = bool(training_config["mixed_precision"])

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

    class_names = load_class_names(
        dataset_config["class_csv"]
    )

    model = LVGUAVSeg(
        visual_model_path=model_config["visual_model_path"],
        text_model_path=model_config["text_model_path"],
        class_names=class_names,
        ignore_index=ignore_index,
        local_files_only=bool(
            model_config["local_files_only"]
        ),
        fusion_dropout=float(
            model_config["fusion_dropout"]
        ),
    ).to(device)

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    confusion = torch.zeros(
        (num_classes, num_classes),
        dtype=torch.int64,
    )

    total_loss = 0.0
    total_samples = 0
    total_inference_seconds = 0.0
    processed_images = 0

    gate_sum = 0.0
    gate_elements = 0
    gate_minimum = float("inf")
    gate_maximum = float("-inf")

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

                if args.fixed_fusion_gate is None:
                    evaluation_logits = outputs["logits"]
                else:
                    evaluation_logits = (
                        outputs["visual_logits"]
                        + float(args.fixed_fusion_gate)
                        * outputs["guided_logits"]
                        + model.similarity_weight
                        * outputs["similarity_logits"]
                    )

            torch.cuda.synchronize()

            total_inference_seconds += (
                time.perf_counter() - inference_start
            )

            logits = F.interpolate(
                evaluation_logits,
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
                outputs["loss"].detach().item()
                * current_batch_size
            )

            total_samples += current_batch_size
            processed_images += current_batch_size

            if args.fixed_fusion_gate is None:
                gate = (
                    outputs["fusion_gate"]
                    .detach()
                    .float()
                )
            else:
                gate = torch.full_like(
                    outputs["fusion_gate"],
                    float(args.fixed_fusion_gate),
                ).detach().float()

            gate_sum += gate.sum().item()
            gate_elements += gate.numel()

            gate_minimum = min(
                gate_minimum,
                gate.min().item(),
            )

            gate_maximum = max(
                gate_maximum,
                gate.max().item(),
            )

    metrics = calculate_metrics(confusion)

    metrics["test_loss"] = (
        total_loss / max(total_samples, 1)
    )

    metrics["checkpoint_epoch"] = int(
        checkpoint["epoch"]
    )

    parameter_report = model.parameter_report()

    metrics.update(parameter_report)

    metrics["average_inference_ms_per_image"] = (
        1000.0
        * total_inference_seconds
        / max(processed_images, 1)
    )

    metrics["images_per_second"] = (
        processed_images
        / max(total_inference_seconds, 1e-12)
    )

    metrics["mean_fusion_gate"] = (
        gate_sum / max(gate_elements, 1)
    )

    metrics["minimum_fusion_gate"] = gate_minimum
    metrics["maximum_fusion_gate"] = gate_maximum

    metrics["similarity_weight"] = (
        model.similarity_weight
        .detach()
        .float()
        .item()
    )

    metrics["test_samples"] = len(test_dataset)
    metrics["image_size"] = image_size
    metrics["num_classes"] = num_classes
    metrics["fusion_mode"] = (
        "adaptive"
        if args.fixed_fusion_gate is None
        else "fixed"
    )
    metrics["fixed_fusion_gate"] = (
        None
        if args.fixed_fusion_gate is None
        else float(args.fixed_fusion_gate)
    )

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

    print("=" * 72)
    print("LVG-UAVSeg test evaluation completed")
    print("Fusion mode:", metrics["fusion_mode"])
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
    print(
        "Mean fusion gate:",
        f"{metrics['mean_fusion_gate']:.4f}",
    )
    print(
        "Fusion-gate range:",
        f"{metrics['minimum_fusion_gate']:.4f} - "
        f"{metrics['maximum_fusion_gate']:.4f}",
    )
    print(
        "Similarity weight:",
        f"{metrics['similarity_weight']:.4f}",
    )
    print(
        "Total parameters:",
        metrics["total_parameters"],
    )
    print("Saved metrics:", metrics_path)
    print("Saved class metrics:", class_metrics_path)
    print("=" * 72)


if __name__ == "__main__":
    main()
