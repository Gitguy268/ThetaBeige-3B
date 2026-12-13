"""Convert the official Nanbeige checkpoint using native MLX layers."""
import shutil
from pathlib import Path

from mlx_lm.convert import mixed_quant_predicate_builder
from mlx_lm.utils import load_model, quantize_model, save_config, save_model

src, dst = Path("base"), Path("quantized")
model, config = load_model(src, lazy=True)
assert model.model.num_loops == 2 and len(model.layers) == 22
predicate = mixed_quant_predicate_builder("mixed_4_6", model, 64)
model, config = quantize_model(model, config, 64, 4, quant_predicate=predicate)
config.pop("auto_map", None)
save_model(dst, model, donate_model=True)
save_config(config, dst / "config.json")
for file in ["tokenizer.json", "tokenizer.model", "tokenizer_config.json",
             "special_tokens_map.json", "added_tokens.json", "generation_config.json"]:
    shutil.copyfile(src / file, dst / file)
