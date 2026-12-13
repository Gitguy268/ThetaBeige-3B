---
license: apache-2.0
base_model: Nanbeige/Nanbeige4.3-3B
library_name: mlx
pipeline_tag: text-generation
language:
- en
- nl
- zh
tags:
- mlx
- nanbeige
- weight-space-learning
- structured-output
---

# ThetaBeige-3B

An independent Apple Silicon experiment in compact structured replies. [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) supplies the language model. [Theta-3B](https://huggingface.co/weightspacelabs/theta-3B) reconstructs the model’s normalization weights and supplies an extra direction for fine-tuning each layer. Inference uses a single MLX model.

[Model on Hugging Face](https://huggingface.co/Lucasgitguy-co/ThetaBeige-3B) · [Code on GitHub](https://github.com/Gitguy268/ThetaBeige-3B) · [GitHub downloads](https://github.com/Gitguy268/ThetaBeige-3B/releases)

## Run on Apple Silicon

Use Python 3.12 and `pip install mlx-lm==0.32.2 transformers==5.27.1 sentencepiece protobuf`.

```python
from mlx_lm import generate, load

model, tokenizer = load("Lucasgitguy-co/ThetaBeige-3B")
messages = [{"role": "user", "content": "Output only JSON with keys city and count. We sent seven boxes to Lisbon."}]
ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
print(generate(model, tokenizer, prompt=ids, max_tokens=48))
```

For offline use, download the [GitHub release](https://github.com/Gitguy268/ThetaBeige-3B/releases/tag/v1.0) with `gh release download v1.0 -R Gitguy268/ThetaBeige-3B -D model`. Run `(cd model && shasum -a 256 -c SHA256SUMS)`, then pass `"model"` to `load`. All four shards are required. The last shard holds the trained normalization scales.

## How the models work together

Nanbeige has 22 blocks applied twice with shared weights, about 3.15 billion non-embedding parameters and 4,169,800,704 parameters in total. The checkpoint uses the MLX mixed 4/6-bit recipe with group size 64. Its weights occupy 2.56 GB on disk. Allow additional memory for inference.

Theta is a weight autoencoder. It processes all 45 original RMSNorm vectors in one padded window using the matching layer embeddings from its own checkpoint. For each vector, we compute the difference between Theta’s reconstruction and the original, divide by the RMS of that difference, and clip to ±4. During training a learned scalar per vector weights this direction alongside a learned per-channel offset. The sum is scaled by the original vector’s RMS and added to that vector. These updates are folded into the saved BF16 scales. There is no second network to load at inference.

Training ran locally on an Apple M4 with 16 GB of unified memory. Only the 138,240 offsets and 45 scalar coefficients were optimized. The comparison run used offsets alone. Both used the same deterministic example order, Adam with cosine decay from 0.0007 toward 0.0001, batches of three, and one pass of 78 steps. The loss covers only the reply and the end token. Checkpoints were compared every 26 steps using validation loss.

## Evaluation

The synthetic generator produces 234 training, 36 validation and 54 test prompts in English, Dutch and Chinese. It covers JSON extraction, CSV formatting, arithmetic, sorting, inventory decisions and missing prices. Prompts are distinct across splits but share templates and may share target values. These tests measure narrow formatting and instruction-following behavior.

| Model | Validation exact | Test exact | Test loss | Separate generation checks |
| --- | ---: | ---: | ---: | ---: |
| Quantized Nanbeige | 4/36 | 5/54 | 2.0364 | 5/9 |
| Same training without Theta | 32/36 | 51/54 | 0.0148 | 8/9 |
| **ThetaBeige-3B** | **33/36** | **47/54** | **0.0280** | **8/9** |

The trained models both improved on this task relative to the quantized base. The control had four more exact test matches than ThetaBeige. This experiment provides no clear evidence of a benefit from Theta over ordinary normalization tuning. We release the Theta-guided checkpoint to make the combination reproducible. Both runs selected step 78 by validation loss.

Exact match requires the top token at every reference answer position to match under teacher forcing, including whitespace and the end token. Loss is mean negative log likelihood per answer token in nats. The base often added Markdown fences to JSON. This strict score can penalize a correct value presented in the wrong format.

The separate checks use actual greedy generation with thinking disabled and a 48-token cap. They compare parsed JSON or stripped text on nine hand-written prompts. Both trained models returned `{"Noor":8}` where a Dutch request required `{"naam":"Noor","aantal":8}`. Validate schema and values before using responses in automation. General reasoning, long context and tool use were not benchmarked.

The [GitHub repository](https://github.com/Gitguy268/ThetaBeige-3B) includes the control scales for comparison. After loading ThetaBeige, run `model.load_weights("control-norms.safetensors", strict=False)` from the cloned repository to switch to the control in memory. Reload the model to restore the released scales.

## Reproduce the training

Start from a fresh clone of the [GitHub repository](https://github.com/Gitguy268/ThetaBeige-3B) on Apple Silicon. Use an isolated Python 3.12 environment. The two upstream checkpoints plus intermediate and final weights require roughly 30 GB of working space. The scripts use native MLX layers and the installed Theta package.

```sh
pip install -r requirements.txt
hf download Nanbeige/Nanbeige4.3-3B --revision 2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12 --include '*.safetensors' --include '*.json' --include 'tokenizer.model' --local-dir base
hf download weightspacelabs/theta-3B --revision c77103ee498173e4edc96278fc4fcf2957be4cb4 --include '*.safetensors' --include '*.json' --local-dir theta
python prepare.py
python export.py frozen
python train.py control
python check.py quantized
python check.py quantized control
python reconstruct.py
python train.py theta
python export.py trained
python check.py release
```

The released files include both training histories and the generated sample replies. Hardware and library differences may affect numerical results.

## Attribution

The derivative is distributed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for modifications and [Theta’s MIT license](THETA-LICENSE.txt) for WeightSpace Labs attribution. The original model and tokenizer are from the Nanbeige Team. This independent experiment is unaffiliated with either upstream team.
