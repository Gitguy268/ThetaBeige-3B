"""Use the published Theta-3B autoencoder and its exact layer embeddings."""
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from theta import WeightSpacePipeline

src = Path("quantized")
index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
names = [f"model.layers.{i}.{kind}_layernorm.weight" for i in range(22)
         for kind in ("input", "post_attention")] + ["model.norm.weight"]
norms = torch.nn.Module()
for name in names:
    with safe_open(src / index[name], framework="pt") as f:
        tensor = f.get_tensor(name).float()
    module = norms
    for part in name.split(".")[:-1]:
        if not hasattr(module, part):
            module.add_module(part, torch.nn.Module())
        module = getattr(module, part)
    module.register_buffer("weight", tensor)

torch.manual_seed(42)
pipe = WeightSpacePipeline.from_pretrained("theta", dtype=torch.bfloat16)
pipe.model.to("mps")
latent = pipe.encode(norms, batch_size=1)
decoded = pipe.decode(latent, batch_size=1).state_dict
assert list(decoded) == names
for name, w in norms.state_dict().items():
    r = decoded[name]
    assert r.shape == w.shape and torch.isfinite(r).all() and (r - w).norm() > 0
    print(name, "relative error", ((r - w).norm() / w.norm()).item())
save_file(decoded, "reconstructed.safetensors")
