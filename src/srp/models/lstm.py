"""Train/validation LSTM with train-only scaling.

Concept: docs/learn/05_models.md#long-short-term-memory-network
"""

from __future__ import annotations

import copy
import random
import threading
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from srp.config import ModelConfig
from srp.events.bus import EventEmitter
from srp.models.base import BaseModel

try:
    import torch
    from torch import nn
except ImportError:  # The LSTM extra is optional for non-neural workflows.
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


if nn is not None:

    class _LSTMNetwork(nn.Module):  # type: ignore[misc, valid-type]
        def __init__(self, input_size: int, hidden_size: int, layers: int, dropout: float) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=layers,
                batch_first=True,
                dropout=dropout if layers > 1 else 0.0,
            )
            self.head = nn.Linear(hidden_size, 1)

        def forward(self, x: Any) -> Any:
            sequence, _ = self.lstm(x)
            return self.head(sequence[:, -1, :]).squeeze(-1)


class LSTMModel(BaseModel):
    """Sequence regressor/classifier with chronological early stopping and deterministic seeding."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        events: EventEmitter | None = None,
        ticker: str = "",
        cancel_event: threading.Event | None = None,
    ) -> None:
        super().__init__(config.task)
        if torch is None or nn is None:
            raise RuntimeError(
                "PyTorch is required for the LSTM; install stock-return-predictor[lstm]"
            )
        self.config = config
        self.events = events
        self.ticker = ticker
        self.cancel_event = cancel_event
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = StandardScaler()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network: Any = None
        self.best_epoch = 0
        self.validation_losses: list[float] = []

    def _seed(self) -> None:
        seed = self.config.random_seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def _network(self, features: int) -> Any:
        network = _LSTMNetwork(
            features,
            self.config.lstm_hidden_size,
            self.config.lstm_layers,
            self.config.lstm_dropout,
        )
        return network.to(self.device)

    @staticmethod
    def _sequences(
        values: np.ndarray, labels: np.ndarray, window: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(values) < window:
            return np.empty((0, window, values.shape[1]), dtype=np.float32), np.empty(
                (0,), dtype=np.float32
            )
        samples = np.stack(
            [values[end - window + 1 : end + 1] for end in range(window - 1, len(values))]
        )
        return samples.astype(np.float32), labels[window - 1 :].astype(np.float32)

    def fit(self, x: pd.DataFrame, y: pd.Series | np.ndarray) -> LSTMModel:
        if len(x) < max(self.config.lstm_window * 2, 20):
            raise ValueError("LSTM training data are shorter than two complete sequence windows")
        self._seed()
        self.feature_names = list(x.columns)
        labels = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1]) if self.task == "classification" else None
        raw = self.imputer.fit_transform(x)
        values = self.scaler.fit_transform(raw).astype(np.float32)
        sequences, sequence_labels = self._sequences(values, labels, self.config.lstm_window)
        split = min(max(int(len(sequences) * 0.8), 1), len(sequences) - 1)
        train_x, val_x = sequences[:split], sequences[split:]
        train_y, val_y = sequence_labels[:split], sequence_labels[split:]
        if not len(val_x):
            raise ValueError("LSTM requires at least one chronological validation sequence")
        train_tensor = torch.tensor(train_x, dtype=torch.float32, device=self.device)
        train_targets = torch.tensor(train_y, dtype=torch.float32, device=self.device)
        val_tensor = torch.tensor(val_x, dtype=torch.float32, device=self.device)
        val_targets = torch.tensor(val_y, dtype=torch.float32, device=self.device)
        self.network = self._network(values.shape[1])
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.config.lstm_learning_rate,
            weight_decay=self.config.lstm_weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=2, factor=0.5
        )
        criterion = nn.HuberLoss() if self.task == "regression" else nn.BCEWithLogitsLoss()
        if self.task == "classification" and not np.isin(labels, [0, 1]).all():
            raise ValueError("classification labels must be binary 0/1")
        best_loss = float("inf")
        best_state: dict[str, Any] | None = None
        stale_epochs = 0
        best_epoch = 1
        batch_size = self.config.lstm_batch_size
        for epoch in range(1, self.config.lstm_epochs + 1):
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise InterruptedError("run cancellation requested between LSTM epochs")
            self.network.train()
            epoch_losses: list[float] = []
            gradient_norms: list[float] = []
            permutation = torch.randperm(len(train_tensor), device=self.device)
            for start in range(0, len(train_tensor), batch_size):
                batch_indices = permutation[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                prediction = self.network(train_tensor[batch_indices])
                loss = criterion(prediction, train_targets[batch_indices])
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu()))
                gradient_norms.append(float(norm.detach().cpu()))
            self.network.eval()
            with torch.no_grad():
                val_loss = float(criterion(self.network(val_tensor), val_targets).cpu())
            train_loss = float(np.mean(epoch_losses))
            learning_rate = float(optimizer.param_groups[0]["lr"])
            scheduler.step(val_loss)
            self.validation_losses.append(val_loss)
            if self.events is not None and self.events.bus.subscriber_count:
                self.events.emit(
                    "epoch_end",
                    {
                        "ticker": self.ticker,
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "validation_loss": val_loss,
                        "learning_rate": learning_rate,
                        "gradient_norm": float(np.mean(gradient_norms)),
                    },
                    stage="training",
                )
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.network.state_dict())
                best_epoch = epoch
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= 5:
                    if self.events is not None and self.events.bus.subscriber_count:
                        self.events.emit(
                            "early_stop_triggered",
                            {"ticker": self.ticker, "epoch": epoch, "best_epoch": best_epoch},
                            stage="training",
                            critical=True,
                        )
                    break
        if best_state is None:
            raise RuntimeError("LSTM failed to produce a valid validation checkpoint")
        self.network.load_state_dict(best_state)
        self.network.eval()
        self.best_epoch = best_epoch
        return self

    def _transform_prediction(self, x: pd.DataFrame, context: pd.DataFrame | None) -> np.ndarray:
        if self.network is None:
            raise RuntimeError("model must be fitted before prediction")
        if context is not None and len(context):
            history = context.loc[:, self.feature_names].tail(self.config.lstm_window - 1)
            joined = (
                pd.concat([history, x.loc[:, self.feature_names]])
                .loc[lambda frame: ~frame.index.duplicated(keep="last")]
                .sort_index()
            )
            context_count = len(history)
        else:
            joined = x.loc[:, self.feature_names]
            context_count = 0
        raw = self.imputer.transform(joined)
        values = self.scaler.transform(raw).astype(np.float32)
        result: list[np.ndarray] = []
        for offset in range(context_count, len(values)):
            start = max(0, offset - self.config.lstm_window + 1)
            sample = values[start : offset + 1]
            if len(sample) < self.config.lstm_window:
                sample = np.concatenate(
                    [np.repeat(sample[:1], self.config.lstm_window - len(sample), axis=0), sample]
                )
            result.append(sample)
        return (
            np.stack(result)
            if result
            else np.empty((0, self.config.lstm_window, len(self.feature_names)), dtype=np.float32)
        )

    def _logits(self, x: pd.DataFrame, context: pd.DataFrame | None) -> np.ndarray:
        sequences = self._transform_prediction(x, context)
        if not len(sequences):
            return np.empty(0, dtype=float)
        self.network.eval()
        with torch.no_grad():
            values = torch.tensor(sequences, dtype=torch.float32, device=self.device)
            return self.network(values).detach().cpu().numpy()

    def predict_proba(self, x: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        if self.task != "classification":
            return super().predict_proba(x, context)
        logits = self._logits(x, context)
        up = 1 / (1 + np.exp(-logits))
        return np.column_stack([1 - up, up])

    def predict(self, x: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        logits = self._logits(x, context)
        if self.task == "classification":
            return (logits >= 0).astype(int)
        return logits

    def feature_importance(self) -> pd.Series:
        if self.network is None:
            return pd.Series(0.0, index=self.feature_names, dtype=float)
        weights = self.network.lstm.weight_ih_l0.detach().abs().sum(dim=0).cpu().numpy()
        return pd.Series(weights, index=self.feature_names, dtype=float).sort_values(
            ascending=False
        )
