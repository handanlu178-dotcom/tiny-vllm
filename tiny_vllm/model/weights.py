import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open


####### 只读取文本配置和本 rank 用到的 safetensors 权重
def text_config(model_dir):
    raw = json.loads((Path(model_dir) / "config.json").read_text())
    return SimpleNamespace(**raw["text_config"])


class Weights:
    def __init__(self, model_dir, rank, tp_size, device):
        self.directory = Path(model_dir)
        index = self.directory / "model.safetensors.index.json"
        self.files = json.loads(index.read_text())["weight_map"]
        self.rank = rank
        self.tp_size = tp_size
        self.device = device

    def load(self, name, dim=None, groups=None):
        with safe_open(self.directory / self.files[name], framework="pt") as file:
            tensor = file.get_slice(name)
            if dim is None or self.tp_size == 1:
                return tensor[:].to(self.device)
            parts = []
            offset = 0
            # 合并存储的 Q、K、V 必须各切一份，再按原顺序拼起来。
            for size in groups or [tensor.get_shape()[dim]]:
                if size % self.tp_size:
                    raise ValueError(f"{name} 的分片维度不能均分")
                width = size // self.tp_size
                start = offset + self.rank * width
                span = slice(start, start + width)
                part = tensor[span] if dim == 0 else tensor[:, span]
                parts.append(part.contiguous().to(self.device))
                offset += size
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=dim)
