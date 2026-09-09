import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from dataset import SemanticDroneDataset
from model_lvg_uavseg import LVGUAVSeg, load_class_names


def update_confusion_matrix(
    confusion,
    predictions,
    labels,
    num_classes,
    ignore_index,
):
    valid = labels != ignore_index

    targets = labels[valid]
    predictions = predictions[valid]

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

    accuracy = torch.where(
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
        "mean_accuracy": torch.nanmean(accuracy).item(),
        "macro_precision": torch.nanmean(precision).item(),
        "macro_f1": torch.nanmean(f1).item(),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/lvg_uavseg_v2.yaml",
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/lvg_uavseg_v2/best.pt",
    )

    args = parser.parse_args()

    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    dataset_config = config["dataset"]
    model_config = config["model"]
    training_config = config["training"]

    num_classes = int(dataset_config["num_classes"])
    ignore_index = int(dataset_config["ignore_index"])

    dataset = SemanticDroneDataset(
        dataset_root=dataset_config["root"],
        split_file=dataset_config["test_split"],
        image_size=int(dataset_config["image_size"]),
        augment=False,
        ignore_index=ignore_index,
    )

    loader = DataLoader(
        dataset,
        batch_size=int(training_config["batch_size"]),
        shuffle=False,
        num_workers=int(training_config["num_workers"]),
        pin_memory=True,
        persistent_workers=int(training_config["num_workers"]) > 0,
    )

    class_names = load_class_names(
        dataset_config["class_csv"]
    )

    device = torch.device("cuda")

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
        initial_similarity_weight=float(
            model_config["initial_similarity_weight"]
        ),
        initial_gate_bias=float(
            model_config["initial_gate_bias"]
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

    mode_names = [
        "Full LVG-UAVSeg V2",
        "Visual branch only",
        "Without similarity residual",
        "Without guided branch",
        "Fixed fusion gate = 0.5",
    ]

    confusions = {
        mode: torch.zeros(
            (num_classes, num_classes),
            dtype=torch.int64,
        )
        for mode in mode_names
    }

    with torch.no_grad():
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
                enabled=bool(
                    training_config["mixed_precision"]
                ),
            ):
                outputs = model(
                    pixel_values=images
                )

            visual_logits = outputs["visual_logits"]
            guided_logits = outputs["guided_logits"]
            similarity_logits = outputs["similarity_logits"]
            fusion_gate = outputs["fusion_gate"]

            similarity_weight = (
                model.similarity_weight
            )

            mode_logits = {
                "Full LVG-UAVSeg V2": outputs["logits"],

                "Visual branch only": visual_logits,

                "Without similarity residual": (
                    visual_logits
                    + fusion_gate * guided_logits
                ),

                "Without guided branch": (
                    visual_logits
                    + similarity_weight
                    * similarity_logits
                ),

                "Fixed fusion gate = 0.5": (
                    visual_logits
                    + 0.5 * guided_logits
                    + similarity_weight
                    * similarity_logits
                ),
            }

            for mode, logits in mode_logits.items():
                resized_logits = F.interpolate(
                    logits,
                    size=labels.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

                predictions = resized_logits.argmax(
                    dim=1
                )

                update_confusion_matrix(
                    confusions[mode],
                    predictions,
                    labels,
                    num_classes,
                    ignore_index,
                )

    records = []

    for mode in mode_names:
        metrics = calculate_metrics(
            confusions[mode]
        )

        records.append(
            {
                "ablation_variant": mode,
                **metrics,
            }
        )

    results = pd.DataFrame(records)

    full_miou = results.loc[
        results["ablation_variant"]
        == "Full LVG-UAVSeg V2",
        "miou",
    ].iloc[0]

    full_f1 = results.loc[
        results["ablation_variant"]
        == "Full LVG-UAVSeg V2",
        "macro_f1",
    ].iloc[0]

    results["miou_change_vs_full"] = (
        results["miou"] - full_miou
    )

    results["macro_f1_change_vs_full"] = (
        results["macro_f1"] - full_f1
    )

    output_dir = Path(
        "results/lvg_uavseg_v2/ablation"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        output_dir
        / "checkpoint_component_ablation.csv"
    )

    json_path = (
        output_dir
        / "checkpoint_component_ablation.json"
    )

    txt_path = (
        output_dir
        / "checkpoint_component_ablation.txt"
    )

    results.to_csv(
        csv_path,
        index=False,
    )

    json_path.write_text(
        json.dumps(
            results.to_dict(
                orient="records"
            ),
            indent=2,
        )
        + "\n"
    )

    txt_path.write_text(
        results.to_string(index=False)
        + "\n"
    )

    print(
        "LVG-UAVSeg V2 checkpoint-level component ablation"
    )
    print("=" * 72)
    print(results.to_string(index=False))
    print()
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Test samples:", len(dataset))
    print(
        "Learned similarity weight:",
        round(
            model.similarity_weight
            .detach()
            .float()
            .item(),
            6,
        ),
    )
    print("Saved:", csv_path)
    print("Saved:", json_path)
    print("Saved:", txt_path)


if __name__ == "__main__":
    main()
