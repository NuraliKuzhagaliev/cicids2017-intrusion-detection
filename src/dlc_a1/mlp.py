"""Residual bottleneck MLP and its training loop."""

import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class MLPConfig:
    """Everything that defines one training run except the seed."""

    width: int = 256
    bottleneck: int = 64
    blocks: int = 3
    dropout: float = 0.1
    residual: bool = True
    lr: float = 1e-3
    weight_decay: float = 1e-2
    loss: str = "weighted_bce"  # or "focal"
    focal_gamma: float = 2.0
    cosine: bool = True
    batch_size: int = 8192
    max_epochs: int = 25
    patience: int = 8


class BottleneckBlock(nn.Module):
    """Pre-norm block: BatchNorm, narrow GELU layer, dropout, optional skip."""

    def __init__(self, width: int, bottleneck: int, dropout: float, residual: bool):
        super().__init__()
        self.residual = residual
        self.body = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.Linear(width, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.body(x)
        return x + out if self.residual else F.gelu(out)


class FlowMLP(nn.Module):
    """Input projection, a stack of bottleneck blocks and one logit."""

    def __init__(self, n_features: int, config: MLPConfig):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(n_features, config.width), nn.GELU())
        self.blocks = nn.Sequential(
            *[
                BottleneckBlock(config.width, config.bottleneck, config.dropout, config.residual)
                for _ in range(config.blocks)
            ]
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(config.width), nn.Dropout(config.dropout), nn.Linear(config.width, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.stem(x))).squeeze(-1)


class FocalLoss(nn.Module):
    """Binary focal loss (Lin et al., 2017) with class weight alpha."""

    def __init__(self, alpha: float, gamma: float):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p_correct = torch.exp(-ce)
        weight = self.alpha * target + (1 - self.alpha) * (1 - target)
        return (weight * (1 - p_correct) ** self.gamma * ce).mean()


def make_loss(config: MLPConfig, y_train: np.ndarray) -> nn.Module:
    """Class weights come from Train: every class gets the same total weight."""
    positive_share = float(y_train.mean())
    if config.loss == "focal":
        return FocalLoss(alpha=1 - positive_share, gamma=config.focal_gamma)
    ratio = (1 - positive_share) / positive_share
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio))


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_logits(model: nn.Module, x: np.ndarray, batch_size: int = 65536) -> torch.Tensor:
    """Raw scores for every row, computed on the device of the model."""
    model.eval()
    device = next(model.parameters()).device
    batches = (x[i : i + batch_size] for i in range(0, len(x), batch_size))
    return torch.cat([model(torch.from_numpy(batch).to(device)).cpu() for batch in batches])


def predict_proba(model: nn.Module, x: np.ndarray) -> np.ndarray:
    """Attack probability; float64 keeps the ranking of very confident scores."""
    return torch.sigmoid(predict_logits(model, x).double()).numpy()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: MLPConfig,
    seed: int,
    device: torch.device = DEVICE,
) -> tuple[FlowMLP, dict]:
    """Train with early stopping on validation PR-AUC; restore the best epoch."""
    seed_everything(seed)
    model = FlowMLP(x_train.shape[1], config).to(device)
    criterion = make_loss(config, y_train).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay, fused=True
    )
    steps = math.ceil(len(x_train) / config.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_epochs * steps)

    inputs = torch.from_numpy(x_train).to(device)
    target = torch.from_numpy(y_train.astype(np.float32)).to(device)
    val_target = torch.from_numpy(y_val.astype(np.float32))
    best_score, best_epoch, best_state, history = -1.0, 0, None, []
    start = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for index in torch.randperm(len(inputs), device=device).split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs[index]), target[index])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if config.cosine:
                scheduler.step()
            total += loss.detach() * len(index)
        logits = predict_logits(model, x_val)
        score = float(average_precision_score(y_val, logits.numpy()))
        val_loss = float(criterion.cpu()(logits, val_target))
        criterion.to(device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(total) / len(inputs),
                "val_loss": val_loss,
                "val_pr_auc": score,
            }
        )
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            break
    seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    return model, {
        "config": asdict(config),
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "val_pr_auc": best_score,
        "train_seconds": seconds,
        "parameters": count_parameters(model),
        "history": history,
    }
