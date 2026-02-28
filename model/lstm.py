import torch
import torch.nn as nn


class LSTMforecaster(nn.Module):
    """
    Sequence-to-horizon LSTM forecaster for daily sales.

    Improvements over the baseline:
    - Input projection + normalization for more stable optimization.
    - Deeper prediction head with GELU.
    - Attention pooling over all time steps instead of only the last state.
    """

    def __init__(
        self,
        input_size,
        hidden_size=128,
        num_layers=2,
        dropout=0.2,
        output_size=1,
    ):
        super().__init__()

        proj_size = max(32, hidden_size // 2)
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, proj_size),
            nn.LayerNorm(proj_size),
            nn.GELU(),
        )

        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=proj_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

        # Attention weights over sequence length.
        self.attn_score = nn.Linear(hidden_size, 1)

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            # OLD: nn.Linear(hidden_size // 2, 1)
            nn.Linear(hidden_size // 2, output_size),
        )

        self._init_weights()

    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, x):
        if x.dim() != 3:
            raise ValueError(
                f"Expected input shape (batch, seq_len, features), got {tuple(x.shape)}"
            )

        x = self.input_proj(x)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden)
        lstm_out = self.dropout(lstm_out)

        attn_logits = self.attn_score(lstm_out).squeeze(-1)  # (batch, seq_len)
        attn_weights = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
        context = (lstm_out * attn_weights).sum(dim=1)  # (batch, hidden)

        out = self.head(context)
        #OLD: return out.squeeze(-1)
        if out.size(-1) == 1:
            return out.squeeze(-1)
        return out
