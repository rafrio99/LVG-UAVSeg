import csv
import math
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    CLIPTextModelWithProjection,
    SegformerForSemanticSegmentation,
)


def load_class_names(class_csv: str) -> List[str]:
    with open(class_csv, "r", newline="") as file:
        reader = csv.DictReader(file, skipinitialspace=True)
        return [row["name"].strip() for row in reader]


class LightweightFusionBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                channels * 3,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LVGUAVSeg(nn.Module):
    """
    Lightweight Vision-Language Guided UAV Segmentation Network.

    Main components:
    1. Pretrained SegFormer-B0 visual encoder.
    2. Frozen CLIP-derived semantic prompt bank.
    3. Pixel-to-text similarity guidance.
    4. Lightweight cross-modal gated fusion.
    5. Residual visual segmentation prediction.
    """

    def __init__(
        self,
        visual_model_path: str,
        text_model_path: str,
        class_names: List[str],
        ignore_index: int = 255,
        local_files_only: bool = True,
        freeze_text_encoder: bool = True,
        fusion_dropout: float = 0.1,
        initial_similarity_weight: float = 0.10,
        initial_gate_bias: float = -1.0,
    ):
        super().__init__()

        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.ignore_index = int(ignore_index)

        self.visual_model = (
            SegformerForSemanticSegmentation.from_pretrained(
                visual_model_path,
                local_files_only=local_files_only,
            )
        )

        if self.visual_model.config.num_labels != self.num_classes:
            raise ValueError(
                "Visual model output classes "
                f"({self.visual_model.config.num_labels}) do not match "
                f"dataset classes ({self.num_classes})."
            )

        self.decoder_channels = int(
            self.visual_model.config.decoder_hidden_size
        )

        prompt_embeddings = self._build_prompt_bank(
            text_model_path=text_model_path,
            class_names=self.class_names,
            local_files_only=local_files_only,
            freeze_text_encoder=freeze_text_encoder,
        )

        self.register_buffer(
            "prompt_embeddings",
            prompt_embeddings,
            persistent=True,
        )

        text_dimension = int(prompt_embeddings.shape[-1])

        self.text_projection = nn.Sequential(
            nn.Linear(text_dimension, self.decoder_channels),
            nn.LayerNorm(self.decoder_channels),
        )

        self.visual_projection = nn.Sequential(
            nn.Conv2d(
                self.decoder_channels,
                self.decoder_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(self.decoder_channels),
            nn.GELU(),
        )

        self.fusion_block = LightweightFusionBlock(
            channels=self.decoder_channels,
            dropout=fusion_dropout,
        )

        self.guided_classifier = nn.Conv2d(
            self.decoder_channels,
            self.num_classes,
            kernel_size=1,
        )

        self.fusion_gate = nn.Conv2d(
            self.decoder_channels * 2,
            1,
            kernel_size=1,
        )

        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / 0.07))
        )

        self.similarity_weight = nn.Parameter(
            torch.tensor(float(initial_similarity_weight))
        )

        nn.init.normal_(
            self.guided_classifier.weight,
            mean=0.0,
            std=0.01,
        )
        nn.init.zeros_(self.guided_classifier.bias)

        nn.init.zeros_(self.fusion_gate.weight)
        nn.init.constant_(
            self.fusion_gate.bias,
            float(initial_gate_bias),
        )

    @staticmethod
    def _prompt_templates() -> List[str]:
        return [
            "an aerial drone image of {}",
            "a UAV environmental scene containing {}",
            "an overhead semantic region showing {}",
        ]

    def _build_prompt_bank(
        self,
        text_model_path: str,
        class_names: List[str],
        local_files_only: bool,
        freeze_text_encoder: bool,
    ) -> torch.Tensor:
        tokenizer = AutoTokenizer.from_pretrained(
            text_model_path,
            local_files_only=local_files_only,
        )

        text_encoder = (
            CLIPTextModelWithProjection.from_pretrained(
                text_model_path,
                local_files_only=local_files_only,
            )
        )

        if freeze_text_encoder:
            text_encoder.requires_grad_(False)

        text_encoder.eval()

        templates = self._prompt_templates()
        prompts = []

        for class_name in class_names:
            readable_name = class_name.replace("-", " ")

            for template in templates:
                prompts.append(template.format(readable_name))

        tokenised = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            outputs = text_encoder(**tokenised)
            text_embeddings = outputs.text_embeds

        text_embeddings = F.normalize(
            text_embeddings.float(),
            dim=-1,
        )

        text_embeddings = text_embeddings.reshape(
            len(class_names),
            len(templates),
            -1,
        )

        text_embeddings = text_embeddings.mean(dim=1)

        text_embeddings = F.normalize(
            text_embeddings,
            dim=-1,
        )

        del text_encoder
        del tokenizer

        return text_embeddings

    def _decode_visual_features(
        self,
        encoder_hidden_states,
    ) -> torch.Tensor:
        decode_head = self.visual_model.decode_head
        batch_size = encoder_hidden_states[-1].shape[0]

        projected_states = []

        for hidden_state, mlp in zip(
            encoder_hidden_states,
            decode_head.linear_projections,
        ):
            if hidden_state.ndim == 3:
                sequence_length = hidden_state.shape[1]
                height = int(math.sqrt(sequence_length))
                width = sequence_length // height

                hidden_state = hidden_state.permute(
                    0,
                    2,
                    1,
                ).reshape(
                    batch_size,
                    -1,
                    height,
                    width,
                )

            height, width = hidden_state.shape[-2:]

            projected = mlp(hidden_state)
            projected = projected.permute(0, 2, 1)
            projected = projected.reshape(
                batch_size,
                -1,
                height,
                width,
            )

            projected = F.interpolate(
                projected,
                size=encoder_hidden_states[0].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            projected_states.append(projected)

        visual_features = torch.cat(
            projected_states[::-1],
            dim=1,
        )

        visual_features = decode_head.linear_fuse(
            visual_features
        )
        visual_features = decode_head.batch_norm(
            visual_features
        )
        visual_features = decode_head.activation(
            visual_features
        )
        visual_features = decode_head.dropout(
            visual_features
        )

        return visual_features

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        encoder_outputs = self.visual_model.segformer(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )

        visual_features = self._decode_visual_features(
            encoder_outputs.hidden_states
        )

        visual_logits = (
            self.visual_model.decode_head.classifier(
                visual_features
            )
        )

        projected_visual = self.visual_projection(
            visual_features
        )

        projected_visual = F.normalize(
            projected_visual,
            dim=1,
        )

        projected_text = self.text_projection(
            self.prompt_embeddings
        )

        projected_text = F.normalize(
            projected_text,
            dim=-1,
        )

        scale = self.logit_scale.exp().clamp(
            min=1.0,
            max=100.0,
        )

        similarity_logits = scale * torch.einsum(
            "bchw,kc->bkhw",
            projected_visual,
            projected_text,
        )

        semantic_attention = torch.softmax(
            similarity_logits,
            dim=1,
        )

        text_context = torch.einsum(
            "bkhw,kc->bchw",
            semantic_attention,
            projected_text,
        )

        fusion_input = torch.cat(
            [
                visual_features,
                text_context,
                visual_features * text_context,
            ],
            dim=1,
        )

        guided_features = self.fusion_block(
            fusion_input
        )

        guided_logits = self.guided_classifier(
            guided_features
        )

        fusion_gate = torch.sigmoid(
            self.fusion_gate(
                torch.cat(
                    [visual_features, text_context],
                    dim=1,
                )
            )
        )

        logits = (
            visual_logits
            + fusion_gate * guided_logits
            + self.similarity_weight * similarity_logits
        )

        output = {
            "logits": logits,
            "visual_logits": visual_logits,
            "guided_logits": guided_logits,
            "similarity_logits": similarity_logits,
            "fusion_gate": fusion_gate,
        }

        if labels is not None:
            resized_logits = F.interpolate(
                logits,
                size=labels.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            loss = F.cross_entropy(
                resized_logits,
                labels,
                ignore_index=self.ignore_index,
            )

            output["loss"] = loss

        return output

    def parameter_report(self) -> Dict[str, int]:
        total_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
        )

        trainable_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        prompt_bank_parameters = (
            self.prompt_embeddings.numel()
        )

        return {
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "prompt_bank_values": prompt_bank_parameters,
        }


if __name__ == "__main__":
    class_csv = (
        "dataset/raw/semantic_drone_dataset/"
        "training_set/gt/semantic/class_dict.csv"
    )

    classes = load_class_names(class_csv)

    print("LVG-UAVSeg architecture file loaded successfully")
    print("Semantic classes:", len(classes))
    print("First five classes:", classes[:5])
