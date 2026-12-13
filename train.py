"""One pass of completion-only RMSNorm tuning, with or without Theta."""
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load

from data import examples


def batches(tokenizer, split):
    rows = []
    for group, prompt, answer in examples():
        if group != split:
            continue
        text = tokenizer.apply_chat_template([dict(role="user", content=prompt)],
                                             enable_thinking=False, tokenize=False,
                                             add_generation_prompt=True)
        prefix = tokenizer.encode(text, add_special_tokens=False)
        ids = tokenizer.encode(text + answer + tokenizer.eos_token, add_special_tokens=False)
        assert ids[:len(prefix)] == prefix and ids[-1] == tokenizer.eos_token_id
        rows.append((ids, len(prefix)))
    for i in range(0, len(rows), 3):
        batch = rows[i:i+3]
        width = max(len(ids) for ids, _ in batch)
        tokens = [ids + [0] * (width - len(ids)) for ids, _ in batch]
        positions = [(j, k) for j, (ids, start) in enumerate(batch) for k in range(start, len(ids))]
        row, col = map(mx.array, zip(*positions))
        yield mx.array(tokens), row, col


def scores(model, batch):
    tokens, row, col = batch
    h = model.model(tokens[:, :-1])
    logits = model.lm_head(h[row, col-1]).astype(mx.float32)
    y = tokens[row, col]
    return nn.losses.cross_entropy(logits, y), mx.argmax(logits, axis=-1) == y


def evaluate(model, batches):
    total, n, exact, count = 0., 0, 0, 0
    for batch in batches:
        loss, hits = scores(model, batch)
        total += mx.sum(loss).item()
        n += loss.size
        for i in range(batch[0].shape[0]):
            exact += mx.all(hits | (batch[1] != i)).item()
            count += 1
    return dict(nll=total/n, tokens=n, exact=exact, examples=count)


def rms(x):
    return mx.sqrt(mx.mean(x*x, axis=1, keepdims=True))


def train(mode):
    assert mode in ("control", "theta")
    mx.random.seed(42)
    mx.set_cache_limit(512 * 1024**2)
    model, tokenizer = load("quantized")
    norms = {k: v for k, v in tree_flatten(model.parameters()) if k.endswith("norm.weight")}
    names = list(norms)
    original = mx.stack(list(norms.values())).astype(mx.float32)
    assert original.shape == (45, 3072)
    scale = rms(original)
    params = {"offset": mx.zeros_like(original)}
    if mode == "theta":
        decoded = mx.load("reconstructed.safetensors")
        residual = mx.stack([decoded[k] for k in names]) - original
        direction = mx.clip(residual / rms(residual), -4, 4)
        params["gate"] = mx.zeros((len(names), 1))

    def apply(p):
        shift = p["offset"]
        if mode == "theta":
            shift = shift + p["gate"] * direction
        weights = (original + scale * shift).astype(mx.bfloat16)
        model.load_weights([(k, weights[i]) for i, k in enumerate(names)], strict=False)
        return weights

    def objective(p, batch):
        apply(p)
        return mx.mean(scores(model, batch)[0])

    train_batches = list(batches(tokenizer, "train"))
    dev = list(batches(tokenizer, "dev"))
    result = {}
    if mode == "control":
        result["base_dev"] = evaluate(model, dev)
        result["base_test"] = evaluate(model, batches(tokenizer, "test"))
        print(result)
    opt = optim.Adam(learning_rate=optim.cosine_decay(0.0007, len(train_batches), end=0.0001))
    step = mx.value_and_grad(objective)
    best = math.inf
    start = time.monotonic()
    history = []
    for i, batch in enumerate(train_batches, 1):
        loss, grads = step(params, batch)
        params = opt.apply_gradients(grads, params)
        mx.eval(params, opt.state, loss)
        assert math.isfinite(loss.item())
        history.append(loss.item())
        if i == 1 or i % 5 == 0:
            print(i, "loss", loss.item(), "seconds", round(time.monotonic()-start, 1),
                  "peak GB", round(mx.get_peak_memory()/1e9, 2))
        if i % 26 == 0 or i == len(train_batches):
            weights = apply(params)
            metrics = evaluate(model, dev)
            print(i, "dev", metrics)
            if metrics["nll"] < best:
                best = metrics["nll"]
                result.update(step=i, dev=metrics)
                saved = {k: weights[j] for j, k in enumerate(names)}
                mx.save_safetensors(mode + "-norms.safetensors", saved)
                if mode == "theta":
                    result["gate_rms"] = mx.sqrt(mx.mean(params["gate"]**2)).item()
                    assert result["gate_rms"] > 0
    model.load_weights(mode + "-norms.safetensors", strict=False)
    result["test"] = evaluate(model, batches(tokenizer, "test"))
    result["loss"] = history
    result["supervised_tokens"] = sum(b[1].size for b in train_batches)
    print(mode, result["test"])
    Path(mode + "-metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    train(sys.argv[1])
