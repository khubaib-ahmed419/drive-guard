import math
import torch
import torch.nn as nn


class DriverGRU(nn.Module):
    def __init__(self, input_dim: int = 16, hidden_dim: int = 32, num_layers: int = 2, num_classes: int = 4, dropout: float = 0.45):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out.mean(dim=1))

    
class DriverLSTM(nn.Module):
    def __init__(self, input_dim: int = 6, hidden_dim: int = 64, num_layers: int = 2, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out.mean(dim=1))


class DriverCNN1D(nn.Module):
    def __init__(self, input_dim: int = 6, hidden_dim: int = 64, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.transpose(1, 2))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class DriverTransformer(nn.Module):
    def __init__(self, input_dim: int = 6, d_model: int = 64, nhead: int = 4, num_layers: int = 2, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pos_enc(self.input_proj(x))
        h = self.encoder(h)
        return self.head(h.mean(dim=1))


def build_model(arch: str, input_dim: int = 6, num_classes: int = 4, hidden_dim: int = 64, dropout: float = 0.3) -> nn.Module:
    arch = arch.lower()
    if arch == "gru":
        return DriverGRU(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout)
    if arch == "lstm":
        return DriverLSTM(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout)
    if arch in ("cnn", "1d-cnn", "cnn1d"):
        return DriverCNN1D(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout)
    if arch == "transformer":
        return DriverTransformer(input_dim=input_dim, d_model=hidden_dim, num_classes=num_classes, dropout=dropout)
    raise ValueError(f"Unsupported architecture: {arch}")