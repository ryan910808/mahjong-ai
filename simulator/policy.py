"""神經網路玩家：輸入 obs 向量，輸出「打哪張」與「吃/碰/過」。"""
import numpy as np
import torch
import torch.nn as nn

from engine import OBS_DIM


class Net(nn.Module):
    def __init__(self, hid=512):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(OBS_DIM, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
        )
        self.discard_head = nn.Linear(hid, 34)
        self.call_head = nn.Linear(hid, 6)      # 過 / 碰 / 吃x3 / 槓

    def forward(self, x):
        h = self.trunk(x)
        return self.discard_head(h), self.call_head(h)


def masked(logits, mask):
    return logits.masked_fill(~mask, -1e9)


class PolicyAgent:
    def __init__(self, net, sample=True, record=False, device="cpu"):
        self.net, self.sample, self.record, self.device = net, sample, record, device
        self.traj = []          # (obs, mask, kind, action)

    @torch.no_grad()
    def _decide(self, obs, mask, kind):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        m = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        d, c = self.net(x)
        logits = masked(d if kind == "discard" else c, m)
        if self.sample:
            a = int(torch.distributions.Categorical(logits=logits).sample().item())
        else:
            a = int(logits.argmax(-1).item())
        if self.record:
            self.traj.append((np.array(obs, copy=True), np.array(mask, copy=True), kind, a))
        return a

    def discard(self, obs, mask):
        return self._decide(obs, mask, "discard")

    def call(self, obs, mask):
        return self._decide(obs, mask, "call")
