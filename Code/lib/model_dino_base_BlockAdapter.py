
import torch
from torch import nn



class BottleneckAdapter(nn.Module):
    def __init__(self, dim, bottleneck_dim=64, scale=1.0, dropout=0.0):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.up = nn.Linear(bottleneck_dim, dim)
        self.scale = nn.Parameter(torch.tensor(float(scale)))

        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        residual = self.up(self.dropout(self.act(self.down(x))))
        return x + self.scale * residual


class AdapterBlockWrapper(nn.Module):
    def __init__(self, block, dim, bottleneck_dim=64, scale=1.0, dropout=0.0):
        super().__init__()
        self.block = block
        self.adapter = BottleneckAdapter(
            dim=dim,
            bottleneck_dim=bottleneck_dim,
            scale=scale,
            dropout=dropout,
        )

    def forward(self, *args, **kwargs):
        out = self.block(*args, **kwargs)

        if torch.is_tensor(out):
            return self.adapter(out)

        if isinstance(out, tuple) and out and torch.is_tensor(out[0]):
            return (self.adapter(out[0]),) + out[1:]

        if isinstance(out, list) and all(torch.is_tensor(item) for item in out):
            return [self.adapter(item) for item in out]

        raise TypeError(
            "Unsupported DINO block output type for AdapterBlockWrapper: {}".format(
                type(out)
            )
        )


