import torch
from torch import nn

class Qnetwork(nn.Module):
    def __init__(self, legit_actions: int):
        super().__init__()
        self.loss_fn = nn.MSELoss()
        self._model = nn.Sequential(
                     nn.Conv2d(4, 16, 8, stride=4), nn.ReLU(), # Layer 1
                     nn.Conv2d(16, 32, 4, stride=2), nn.ReLU(), # Layer 2
                     nn.Flatten(),
                     nn.Linear(in_features=2592, out_features=256), nn.ReLU(), # Layer 3
                     nn.Linear(in_features=256, out_features=legit_actions))

    def forward(self, frames):
        return self._model(frames.float() / 255.0)

    def frozen_forward(self, frames):
        with torch.no_grad():
            return self.forward(frames)

    def backward(self, predicted_q, targeted_q, optimizer):
        loss = self.loss_fn(predicted_q, targeted_q)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()
