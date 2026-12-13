"""Write the frozen MLX tensors and trained scales as separate shards."""
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx
from mlx_lm.utils import make_shards

src, dst = Path("quantized"), Path("release")
dst.mkdir(exist_ok=True)
index_file = "model.safetensors.index.json"
index = json.loads((src / index_file).read_text())
norm_keys = {k for k in index["weight_map"] if k.endswith("norm.weight")}
assert len(norm_keys) == 45

if sys.argv[1] == "frozen":
    weights = mx.load(str(src / "model.safetensors"))
    shards = make_shards({k: w for k, w in weights.items() if k not in norm_keys}, 1)
    count = len(shards) + 1
    for i, shard in enumerate(shards, 1):
        name = f"model-{i:05d}-of-{count:05d}.safetensors"
        mx.save_safetensors(str(dst / name), shard, metadata={"format": "mlx"})
        for k in shard:
            index["weight_map"][k] = name
    for k in norm_keys:
        index["weight_map"][k] = f"model-{count:05d}-of-{count:05d}.safetensors"
    (dst / index_file).write_text(json.dumps(index, indent=2) + "\n")
    for path in src.iterdir():
        if path.suffix in (".json", ".model") and path.name != index_file and not path.name.startswith("."):
            shutil.copyfile(path, dst / path.name)
elif sys.argv[1] == "trained":
    final = json.loads((dst / index_file).read_text())
    norms = mx.load("theta-norms.safetensors")
    assert set(norms) == norm_keys
    assert all(w.shape == (3072,) and mx.all(mx.isfinite(w)).item() for w in norms.values())
    output = dst / final["weight_map"]["model.norm.weight"]
    mx.save_safetensors(str(output), norms, metadata={"format": "mlx"})
    for run in ("control", "theta"):
        name = run + "-metrics.json"
        shutil.copyfile(name, dst / name)
else:
    raise SystemExit("Expected frozen or trained")
