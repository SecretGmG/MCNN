"""In-process exact model adapter; imported only when a model bot is requested."""

from pathlib import Path

import torch

from .bots import Bot
from .models import load


class NeuralBot(Bot):
    def __init__(self, name, path):
        super().__init__(name)
        torch.set_num_threads(1)
        self.model, self.artifact = load(Path(path))
        self.metadata = {
            "architecture": self.model.architecture,
            "inference": "exact-quantized",
            "timing": self.model.timing(),
            "checkpoint": str(Path(path)),
        }

    @torch.no_grad()
    def choose(self, board, rng):
        x = torch.tensor([board.observation()], dtype=torch.float32)
        scores = self.model(x, mode="exact")[0].tolist()
        legal = board.legal_moves()
        best = max(scores[c] for c in legal)
        self.last_info = {"scores": scores}
        return rng.choice([c for c in legal if scores[c] == best])
