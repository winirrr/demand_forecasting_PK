from __future__ import annotations

import copy
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


def train(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: Optional[DataLoader] = None,
    epochs: int = 10,
    lr: float = 1e-3,
    device: Optional[str] = None,
    checkpoint_every: int = 10,
    checkpoint_prefix: str = "lstm_checkpoint",
    checkpoint_dir: str = "checkpoints",
    use_scheduler: bool = True,
    scheduler_patience: int = 3,
    scheduler_factor: float = 0.5,
    early_stopping: bool = True,
    early_stopping_patience: int = 8,
    early_stopping_min_delta: float = 1e-4,
    restore_best_weights: bool = True,
    use_tqdm: bool = True,
):
    """
    Train a PyTorch model and optionally evaluate on a validation loader.

    Returns a history dict with per-epoch MSE loss and MAE metrics.
    Saves checkpoint every `checkpoint_every` epochs as:
    `{checkpoint_prefix}_epoch{epoch_num}.pt`.
    """
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be >= 1")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = None
    if use_scheduler and valid_loader is not None:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=scheduler_factor,
            patience=scheduler_patience,
        )

    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "train_mae": [],
        "valid_loss": [],
        "valid_mae": [],
        "checkpoint_paths": [],
        "lr": [],
    }

    best_valid_loss = float("inf")
    best_state_dict = None
    no_improve_count = 0

    epoch_iter = range(epochs)
    if use_tqdm and tqdm is not None:
        epoch_iter = tqdm(range(epochs), desc="Training", leave=True)

    for epoch in epoch_iter:
        epoch_num = epoch + 1
        model.train()
        total_train_loss = 0.0
        total_train_abs_error = 0.0
        train_count = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()

            # Count prediction elements (batch for 1-step, batch*horizon for multi-step).
            num_targets = y_batch.numel()
            total_train_loss += loss.item() * num_targets
            total_train_abs_error += torch.abs(y_pred - y_batch).sum().item()
            train_count += num_targets

        train_loss = total_train_loss / max(train_count, 1)
        train_mae = total_train_abs_error / max(train_count, 1)
        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(train_loss)
        history["train_mae"].append(train_mae)
        history["lr"].append(current_lr)

        if valid_loader is None:
            print(
                f"Epoch [{epoch_num}/{epochs}] "
                f"train_loss: {train_loss:.6f} train_mae: {train_mae:.6f} "
                f"lr: {current_lr:.6e}"
            )
            if use_tqdm and tqdm is not None:
                epoch_iter.set_postfix(
                    train_loss=f"{train_loss:.4f}",
                    train_mae=f"{train_mae:.4f}",
                    lr=f"{current_lr:.2e}",
                )
        else:
            model.eval()
            total_valid_loss = 0.0
            total_valid_abs_error = 0.0
            valid_count = 0
            with torch.no_grad():
                for X_batch, y_batch in valid_loader:
                    X_batch = X_batch.to(device)
                    y_batch = y_batch.to(device)
                    y_pred = model(X_batch)
                    loss = criterion(y_pred, y_batch)

                    num_targets = y_batch.numel()
                    total_valid_loss += loss.item() * num_targets
                    total_valid_abs_error += torch.abs(y_pred - y_batch).sum().item()
                    valid_count += num_targets

            valid_loss = total_valid_loss / max(valid_count, 1)
            valid_mae = total_valid_abs_error / max(valid_count, 1)
            history["valid_loss"].append(valid_loss)
            history["valid_mae"].append(valid_mae)
            print(
                f"Epoch [{epoch_num}/{epochs}] "
                f"train_loss: {train_loss:.6f} train_mae: {train_mae:.6f} "
                f"valid_loss: {valid_loss:.6f} valid_mae: {valid_mae:.6f} "
                f"lr: {current_lr:.6e}"
            )
            if use_tqdm and tqdm is not None:
                epoch_iter.set_postfix(
                    train_loss=f"{train_loss:.4f}",
                    train_mae=f"{train_mae:.4f}",
                    valid_loss=f"{valid_loss:.4f}",
                    valid_mae=f"{valid_mae:.4f}",
                    lr=f"{current_lr:.2e}",
                )

            if scheduler is not None:
                scheduler.step(valid_loss)

            improved = valid_loss < (best_valid_loss - early_stopping_min_delta)
            if improved:
                best_valid_loss = valid_loss
                no_improve_count = 0
                if restore_best_weights:
                    best_state_dict = copy.deepcopy(model.state_dict())
            else:
                no_improve_count += 1

            if early_stopping and no_improve_count >= early_stopping_patience:
                print(
                    f"Early stopping at epoch {epoch_num}. "
                    f"Best valid_loss: {best_valid_loss:.6f}"
                )
                break

        if epoch_num % checkpoint_every == 0:
            ckpt_file = checkpoint_path / f"{checkpoint_prefix}_epoch{epoch_num}.pt"
            torch.save(
                {
                    "epoch": epoch_num,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": history["train_loss"][-1],
                    "train_mae": history["train_mae"][-1],
                    "valid_loss": history["valid_loss"][-1]
                    if history["valid_loss"]
                    else None,
                    "valid_mae": history["valid_mae"][-1]
                    if history["valid_mae"]
                    else None,
                },
                ckpt_file,
            )
            history["checkpoint_paths"].append(str(ckpt_file))
            print(f"Saved checkpoint: {ckpt_file}")

    if valid_loader is not None and restore_best_weights and best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"Restored best model weights with valid_loss: {best_valid_loss:.6f}")

    return history
