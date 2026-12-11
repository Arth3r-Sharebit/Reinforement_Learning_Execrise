from typing import Any

import torch
from torch import nn

class QNetworkBlackJeck(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, num_actions: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions)
        )
        self._init_weights()


    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # 输出层使用较小初始化，使初始 Q 值贴近 0，避免早期预测尺度过大
        output_layer = self.net[-1]
        assert isinstance(output_layer, nn.Linear)
        nn.init.uniform_(output_layer.weight, -1e-3, 1e-3)
        if output_layer.bias is not None:
            nn.init.zeros_(output_layer.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)