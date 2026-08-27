"""Small masked CNNs used for residual context and sequence baselines."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

from .physics import local_interaction_channels, sequence_channels


torch.set_num_threads(1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pad_sequences(sequences: list[str] | np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = [sequence_channels(sequence) for sequence in sequences]
    max_length = max(item.shape[1] for item in encoded)
    batch = np.zeros((len(encoded), 7, max_length), dtype=np.float32)
    mask = np.zeros((len(encoded), max_length), dtype=bool)
    for index, item in enumerate(encoded):
        length = item.shape[1]
        batch[index, :, :length] = item
        mask[index, :length] = True
    return torch.from_numpy(batch), torch.from_numpy(mask)


def pad_interaction_sequences(
    sequences: list[str] | np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = [local_interaction_channels(sequence) for sequence in sequences]
    max_length = max(item.shape[1] for item in encoded)
    batch = np.zeros((len(encoded), 3, max_length), dtype=np.float32)
    mask = np.zeros((len(encoded), max_length), dtype=bool)
    for index, item in enumerate(encoded):
        length = item.shape[1]
        batch[index, :, :length] = item
        mask[index, :length] = True
    return torch.from_numpy(batch), torch.from_numpy(mask)


class SequenceEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(7, 8, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(0.2)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.dropout(F.relu(self.conv(values)))
        expanded_mask = mask.unsqueeze(1)
        masked_sum = (hidden * expanded_mask).sum(dim=2)
        denominator = expanded_mask.sum(dim=2).clamp_min(1)
        mean_pool = masked_sum / denominator
        max_input = hidden.masked_fill(~expanded_mask, torch.finfo(hidden.dtype).min)
        max_pool = max_input.max(dim=2).values
        return torch.cat([mean_pool, max_pool], dim=1)


class ResidualContextCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = SequenceEncoder()
        self.output = nn.Linear(16, 1)

    def forward(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encoder(values, mask)
        correction = 2.0 * torch.tanh(self.output(embedding).squeeze(1))
        return correction, embedding


class PhysicsSpacingContext(nn.Module):
    """Learn local physical stickers and their contour-distance correlations."""

    def __init__(
        self,
        channels: int = 4,
        minimum_lag: int = 3,
        maximum_lag: int = 12,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.lags = tuple(range(minimum_lag, maximum_lag + 1))
        self.local = nn.Conv1d(3, channels, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(0.2)
        descriptor_size = channels * (3 + len(self.lags))
        self.output = nn.Linear(descriptor_size, 1)

    def descriptors(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        local = F.softplus(self.local(values))
        local = self.dropout(local)
        expanded_mask = mask.unsqueeze(1)
        masked_local = local * expanded_mask
        length = expanded_mask.sum(dim=2).clamp_min(1)
        activation_sum = masked_local.sum(dim=2)
        activation_mean = activation_sum / length
        max_input = local.masked_fill(
            ~expanded_mask, torch.finfo(local.dtype).min
        )
        activation_max = max_input.max(dim=2).values

        correlations = []
        for lag in self.lags:
            if values.shape[2] <= lag:
                correlations.append(
                    torch.zeros(
                        (values.shape[0], self.channels),
                        dtype=values.dtype,
                        device=values.device,
                    )
                )
                continue
            pair_mask = mask[:, :-lag] & mask[:, lag:]
            pair_count = pair_mask.sum(dim=1, keepdim=True).clamp_min(1)
            pair_product = local[:, :, :-lag] * local[:, :, lag:]
            correlations.append(
                (pair_product * pair_mask.unsqueeze(1)).sum(dim=2) / pair_count
            )
        correlation_tensor = torch.stack(correlations, dim=2)
        descriptor = torch.cat(
            [
                activation_sum,
                activation_mean,
                activation_max,
                correlation_tensor.flatten(start_dim=1),
            ],
            dim=1,
        )
        return descriptor, local, correlation_tensor

    def forward(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        descriptor, _, _ = self.descriptors(values, mask)
        correction = 2.0 * torch.tanh(self.output(descriptor).squeeze(1))
        return correction, descriptor


class SequenceClassifierCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = SequenceEncoder()
        self.output = nn.Linear(16, 1)

    def forward(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encoder(values, mask)
        return self.output(embedding).squeeze(1), embedding


@dataclass
class TrainingConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    max_epochs: int = 200
    patience: int = 20
    validation_fraction: float = 0.20


def _validation_indices(labels: np.ndarray, seed: int, fraction: float) -> tuple[np.ndarray, np.ndarray]:
    all_indices = np.arange(len(labels))
    train_indices, validation_indices = train_test_split(
        all_indices,
        test_size=fraction,
        stratify=labels,
        random_state=seed,
    )
    return train_indices, validation_indices


def train_residual_context(
    sequences: list[str] | np.ndarray,
    labels: np.ndarray,
    physics_probabilities: np.ndarray,
    seed: int,
    config: TrainingConfig | None = None,
) -> ResidualContextCNN:
    config = config or TrainingConfig()
    set_seed(seed)
    model = ResidualContextCNN()
    values, mask = pad_sequences(sequences)
    targets = torch.as_tensor(labels, dtype=torch.float32)
    clipped = np.clip(physics_probabilities, 1e-5, 1 - 1e-5)
    offsets = torch.as_tensor(np.log(clipped / (1 - clipped)), dtype=torch.float32)
    train_indices, validation_indices = _validation_indices(
        labels, seed, config.validation_fraction
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    epochs_without_improvement = 0
    for _ in range(config.max_epochs):
        model.train()
        optimizer.zero_grad()
        correction, _ = model(values[train_indices], mask[train_indices])
        loss = F.binary_cross_entropy_with_logits(
            offsets[train_indices] + correction, targets[train_indices]
        )
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_correction, _ = model(
                values[validation_indices], mask[validation_indices]
            )
            validation_loss = F.binary_cross_entropy_with_logits(
                offsets[validation_indices] + validation_correction,
                targets[validation_indices],
            ).item()
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def train_physics_spacing_context(
    sequences: list[str] | np.ndarray,
    labels: np.ndarray,
    physics_probabilities: np.ndarray,
    seed: int,
    config: TrainingConfig | None = None,
) -> PhysicsSpacingContext:
    config = config or TrainingConfig()
    set_seed(seed)
    model = PhysicsSpacingContext()
    values, mask = pad_interaction_sequences(sequences)
    targets = torch.as_tensor(labels, dtype=torch.float32)
    clipped = np.clip(physics_probabilities, 1e-5, 1 - 1e-5)
    offsets = torch.as_tensor(np.log(clipped / (1 - clipped)), dtype=torch.float32)
    train_indices, validation_indices = _validation_indices(
        labels, seed, config.validation_fraction
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    epochs_without_improvement = 0
    for _ in range(config.max_epochs):
        model.train()
        optimizer.zero_grad()
        correction, _ = model(values[train_indices], mask[train_indices])
        loss = F.binary_cross_entropy_with_logits(
            offsets[train_indices] + correction, targets[train_indices]
        )
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_correction, _ = model(
                values[validation_indices], mask[validation_indices]
            )
            validation_loss = F.binary_cross_entropy_with_logits(
                offsets[validation_indices] + validation_correction,
                targets[validation_indices],
            ).item()
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def train_sequence_classifier(
    sequences: list[str] | np.ndarray,
    labels: np.ndarray,
    seed: int,
    config: TrainingConfig | None = None,
) -> SequenceClassifierCNN:
    config = config or TrainingConfig()
    set_seed(seed)
    model = SequenceClassifierCNN()
    values, mask = pad_sequences(sequences)
    targets = torch.as_tensor(labels, dtype=torch.float32)
    train_indices, validation_indices = _validation_indices(
        labels, seed, config.validation_fraction
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    epochs_without_improvement = 0
    for _ in range(config.max_epochs):
        model.train()
        optimizer.zero_grad()
        logits, _ = model(values[train_indices], mask[train_indices])
        loss = F.binary_cross_entropy_with_logits(logits, targets[train_indices])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_logits, _ = model(
                values[validation_indices], mask[validation_indices]
            )
            validation_loss = F.binary_cross_entropy_with_logits(
                validation_logits, targets[validation_indices]
            ).item()
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def context_scores(
    model: ResidualContextCNN, sequences: list[str] | np.ndarray
) -> np.ndarray:
    values, mask = pad_sequences(sequences)
    with torch.no_grad():
        correction, _ = model(values, mask)
    return correction.numpy()


def spacing_context_scores(
    model: PhysicsSpacingContext,
    sequences: list[str] | np.ndarray,
) -> np.ndarray:
    values, mask = pad_interaction_sequences(sequences)
    with torch.no_grad():
        correction, _ = model(values, mask)
    return correction.numpy()


def spacing_context_details(
    model: PhysicsSpacingContext,
    sequences: list[str] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values, mask = pad_interaction_sequences(sequences)
    with torch.no_grad():
        descriptor, local, correlations = model.descriptors(values, mask)
    return descriptor.numpy(), local.numpy(), correlations.numpy()


def sequence_outputs(
    model: SequenceClassifierCNN, sequences: list[str] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    values, mask = pad_sequences(sequences)
    with torch.no_grad():
        logits, embedding = model(values, mask)
    return torch.sigmoid(logits).numpy(), embedding.numpy()
