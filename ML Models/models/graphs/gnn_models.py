"""Graph Neural Networks via Keras message passing and optional PyTorch Geometric."""

from __future__ import annotations

import os
from typing import Any

import numpy as np


def normalize_adjacency(adj: np.ndarray, *, add_self_loops: bool = True) -> np.ndarray:
    """Compute symmetric normalized adjacency matrix D^(-1/2) A D^(-1/2)."""
    a = np.asarray(adj, dtype=np.float32).copy()
    if add_self_loops:
        np.fill_diagonal(a, 1.0)
    deg = a.sum(axis=1)
    deg_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0)
    d_mat = np.diag(deg_inv_sqrt)
    return (d_mat @ a @ d_mat).astype(np.float32)


def build_keras_graph_classifier(
    num_nodes: int,
    node_feat_dim: int,
    *,
    num_classes: int = 2,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
) -> Any:
    """Build a GraphSAGE-style residual message-passing node classifier in Keras 3.

    Inputs:
      - node_features: shape (batch, num_nodes, node_feat_dim)
      - normalized_adj: shape (batch, num_nodes, num_nodes)
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras
    from keras import layers, ops

    node_inputs = keras.Input(shape=(num_nodes, node_feat_dim), name="node_features")
    adj_inputs = keras.Input(shape=(num_nodes, num_nodes), name="normalized_adj")

    h = layers.Dense(hidden_dim, activation="gelu")(node_inputs)
    h = layers.LayerNormalization()(h)

    for _ in range(num_layers):
        # Aggregate neighbor embeddings via normalized adjacency matrix multiplication
        neigh = ops.matmul(adj_inputs, h)
        combined = layers.Concatenate(axis=-1)([h, neigh])
        update = layers.Dense(hidden_dim, activation="gelu")(combined)
        update = layers.Dropout(dropout)(update)
        h = layers.LayerNormalization()(h + update)

    if num_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid")(h)
        loss = "binary_crossentropy"
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(h)
        loss = "sparse_categorical_crossentropy"

    model = keras.Model(inputs=[node_inputs, adj_inputs], outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def build_pyg_gat_or_raise(in_channels: int, hidden_channels: int, out_channels: int) -> Any:
    """Build a PyTorch Geometric Graph Attention Network (GAT) if torch_geometric is installed."""
    try:
        import torch
        import torch.nn.functional as F
        from torch_geometric.nn import GATv2Conv
    except ImportError as exc:
        raise ImportError(
            "PyTorch Geometric GAT requires: pip install torch torch-geometric"
        ) from exc

    class GATClassifier(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = GATv2Conv(in_channels, hidden_channels, heads=4, concat=True)
            self.conv2 = GATv2Conv(hidden_channels * 4, out_channels, heads=1, concat=False)

        def forward(self, x: Any, edge_index: Any) -> Any:
            x = F.elu(self.conv1(x, edge_index))
            return self.conv2(x, edge_index)

    return GATClassifier()
