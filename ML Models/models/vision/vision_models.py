"""Computer vision architectures: Keras ConvNeXt/EfficientNet/CNN and optional DINOv2/YOLO."""

from __future__ import annotations

import os
from typing import Any, Literal


def build_keras_vision_model(
    backbone: Literal["convnext_tiny", "efficientnet_b0", "lightweight_cnn"] = "efficientnet_b0",
    *,
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 2,
    weights: str | None = "imagenet",
    trainable_backbone: bool = False,
    dropout: float = 0.2,
    learning_rate: float = 3e-4,
) -> Any:
    """Build a Keras 3 image classifier using modern ConvNet backbones or a fast CNN."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras
    from keras import layers

    inputs = keras.Input(shape=input_shape)

    if backbone == "lightweight_cnn":
        x = layers.Rescaling(1.0 / 255.0)(inputs)
        for filters in (32, 64, 128):
            x = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("swish")(x)
            x = layers.MaxPooling2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
    else:
        backbone_builders = {
            "convnext_tiny": keras.applications.ConvNeXtTiny,
            "efficientnet_b0": keras.applications.EfficientNetB0,
        }
        if backbone not in backbone_builders:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose from {list(backbone_builders)} or 'lightweight_cnn'.")

        base = backbone_builders[backbone](
            include_top=False,
            weights=weights,
            input_tensor=inputs,
            pooling="avg",
        )
        base.trainable = trainable_backbone
        x = base.output

    x = layers.Dropout(dropout)(x)
    if num_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid")(x)
        loss = "binary_crossentropy"
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        loss = "sparse_categorical_crossentropy"

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def build_optional_vision_backbone_or_raise(
    family: Literal["dinov2", "yolo", "timm"] = "dinov2",
    model_name: str = "vit_base_patch14_dinov2.lvd142m",
) -> Any:
    """Load PyTorch vision backbones (DINOv2 via timm, or YOLO via ultralytics) when installed."""
    if family == "yolo":
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "YOLO requires ultralytics: pip install ultralytics torch"
            ) from exc
        return YOLO(model_name)

    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "DINOv2 / timm backbones require optional dependencies: pip install timm torch"
        ) from exc

    return timm.create_model(model_name, pretrained=True, num_classes=0)
