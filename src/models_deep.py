import torch
from torch import nn


def conv(in_channels, out_channels, kernel):
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
    )


class ECGMLP(nn.Module):
    def __init__(self, width=256, dropout=0.3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(), nn.Linear(187, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 5),
        )

    def forward(self, x):
        return self.network(x)


class ECG1DCNN(nn.Module):
    def __init__(self, channels=32, kernel=7, bins=1):
        super().__init__()
        self.network = nn.Sequential(
            conv(1, channels, kernel), conv(channels, channels, 5), nn.MaxPool1d(2), nn.Dropout(0.2),
            conv(channels, 64, 5), conv(64, 64, 3), nn.MaxPool1d(2), nn.Dropout(0.25),
            conv(64, 128, 3), nn.AdaptiveAvgPool1d(bins), nn.Flatten(),
            nn.Linear(128 * bins, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 5),
        )

    def forward(self, x):
        return self.network(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel):
        super().__init__()
        self.features = nn.Sequential(
            conv(in_channels, out_channels, kernel),
            nn.Conv1d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        self.skip = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        return self.pool(torch.relu(self.features(x) + self.skip(x)))


class ECGHybridCNNBiLSTM(nn.Module):
    def __init__(self, n_classes=5):
        super().__init__()
        self.cnn = nn.Sequential(ResidualBlock(1, 32, 7), ResidualBlock(32, 64, 5))
        self.encoder = nn.LSTM(64, 64, num_layers=2, dropout=0.25, bidirectional=True, batch_first=True)
        self.attention = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = nn.Sequential(
            nn.LayerNorm(128), nn.Dropout(0.3), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_classes),
        )

    def encode(self, x):
        sequence, _ = self.encoder(self.cnn(x).transpose(1, 2))
        attention = torch.softmax(self.attention(sequence), dim=1)
        return (sequence * attention).sum(dim=1), attention

    def forward(self, x):
        context, _ = self.encode(x)
        return self.head(context)


DEEP_MODELS = {"mlp": ECGMLP, "cnn": ECG1DCNN, "hybrid": ECGHybridCNNBiLSTM}


def load_deep(name, path):
    model = DEEP_MODELS[name]()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
