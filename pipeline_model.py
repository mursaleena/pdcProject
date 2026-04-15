import torch
import torch.nn as nn

# -------- Pipeline Stages --------

class Stage1(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 512)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.fc1(x))


class Stage2(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc2 = nn.Linear(512, 256)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.fc2(x))


class Stage3(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        return self.fc3(x)
