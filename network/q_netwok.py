from torch import nn

class Qnetwork:

    def __init__(self, legit_actions: int):
        self.model = nn.Sequential(
                     nn.Conv2d(16, 8, 8, stride=4), nn.ReLU(), # Layer 1
                     nn.Conv2d(32, 4, 4, stride=2), nn.ReLU(), # Layer 2
                     nn.Linear(in_features=2592, out_features=256), # Layer 3
                     nn.Linear(in_features=256, out_features=legit_actions)
        )