"""Text and sequence models: TF-IDF ensembles, Keras Transformer Encoder, and optional DeBERTa."""

from __future__ import annotations

import os
from typing import Any

from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_tfidf_text_suite(
    *,
    max_features: int = 20000,
    ngram_range: tuple[int, int] = (1, 2),
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """Build fast, high-precision TF-IDF text classification baselines."""
    vec_kwargs = {
        "max_features": max_features,
        "ngram_range": ngram_range,
        "sublinear_tf": True,
        "strip_accents": "unicode",
    }
    return {
        "tfidf_logistic": Pipeline([
            ("tfidf", TfidfVectorizer(**vec_kwargs)),
            ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=random_state)),
        ]),
        "tfidf_lightgbm": Pipeline([
            ("tfidf", TfidfVectorizer(**vec_kwargs)),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=250,
                    learning_rate=0.05,
                    num_leaves=31,
                    verbose=-1,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]),
    }


def build_keras_text_transformer(
    vocab_size: int,
    *,
    seq_len: int = 128,
    num_classes: int = 2,
    embed_dim: int = 64,
    num_heads: int = 4,
    ff_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.15,
    learning_rate: float = 1e-3,
) -> Any:
    """Build a Keras 3 Transformer Encoder classifier for integer token sequences."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras
    from keras import layers, ops

    token_inputs = keras.Input(shape=(seq_len,), dtype="int32")
    positions = ops.arange(start=0, stop=seq_len, step=1)
    x = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)(token_inputs)
    pos_emb = layers.Embedding(input_dim=seq_len, output_dim=embed_dim)(positions)
    x = x + pos_emb

    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)(
            x, x
        )
        attn_out = layers.Dropout(dropout)(attn_out)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)

        ff_out = layers.Dense(ff_dim, activation="gelu")(x)
        ff_out = layers.Dropout(dropout)(ff_out)
        ff_out = layers.Dense(embed_dim)(ff_out)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ff_out)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(dropout)(x)

    if num_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid")(x)
        loss = "binary_crossentropy"
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        loss = "sparse_categorical_crossentropy"

    model = keras.Model(inputs=token_inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def build_hf_sequence_classifier_or_raise(
    model_name: str = "microsoft/deberta-v3-base",
    *,
    num_labels: int = 2,
) -> tuple[Any, Any]:
    """Load a HuggingFace Transformer (e.g., DeBERTa-v3 / ModernBERT) if installed."""
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "HuggingFace Transformers requires optional dependencies: pip install transformers torch"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    return tokenizer, model
