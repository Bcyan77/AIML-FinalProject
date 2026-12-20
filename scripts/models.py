import torch.nn as nn


class ActionMLP(nn.Module):
    # same as p3 baseline, input size and dropout made configurable
    def __init__(self, in_dim, seq_len, num_classes, dropout=0.0):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * in_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionCNN(nn.Module):
    # 1d conv over time, joints/features as channels, then average over time
    def __init__(self, in_dim, seq_len, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):
        # x: (B, T, D) -> (B, D, T)
        return self.head(self.conv(x.transpose(1, 2)))


class ActionGRU(nn.Module):
    # gru over frames, last hidden state to classifier
    def __init__(self, in_dim, seq_len, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1])


MODELS = {"mlp": ActionMLP, "cnn": ActionCNN, "gru": ActionGRU}
