from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import DataLoader


def test(
    model,
    test_loader: DataLoader,
    device: Optional[str] = None,
):
    """
    Run inference on test data and return predictions on CPU.
    - 1-step model  -> shape (N,)
    - multi-horizon -> shape (N, horizon)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.eval()

    preds = []
    with torch.no_grad():
        for batch in test_loader:
            if isinstance(batch, (list, tuple)):
                X_batch = batch[0]
            else:
                X_batch = batch

            X_batch = X_batch.to(device)
            y_pred = model(X_batch)
            preds.append(y_pred.detach().cpu())

    if not preds:
        return torch.empty(0, dtype=torch.float32)
    out = torch.cat(preds, dim=0)
    # OLD (1-step only): return torch.cat(preds, dim=0).reshape(-1)
    if out.dim() == 2 and out.size(-1) == 1:
        return out.squeeze(-1)
    return out
