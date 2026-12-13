"""Reload the standalone checkpoint and test prompts outside the training templates."""
import json
import sys
from pathlib import Path

from mlx_lm import generate, load

cases = [
    ("Output only JSON with keys city and count. We sent seven boxes to Lisbon.", {"city": "Lisbon", "count": 7}),
    ("Zet dit om naar JSON met de velden naam en aantal. Noor heeft 8 boeken. Alleen JSON.", {"naam": "Noor", "aantal": 8}),
    ("只返回JSON，包含name和age两个字段。小明今年12岁。", {"name": "小明", "age": 12}),
    ("Extract the SKU and quantity as a JSON object with keys sku and qty. Order: 4 units of AJ-27. No markdown.", {"sku": "AJ-27", "qty": 4}),
    ("Give only a sorted JSON array of these numbers, smallest first: 37, 8, 29.", [8, 29, 37]),
    ("Only the integer. A shelf has 12 books. I add 6 more. How many now?", 18),
    ("What is the capital of Italy? Reply with just the city name.", "Rome"),
    ("Hoeveel dagen heeft een week? Geef alleen het cijfer.", 7),
    ("中国的首都是哪里？只写城市名，不要标点。", "北京"),
]

if __name__ == "__main__":
    path = Path(sys.argv[1])
    model, tokenizer = load(str(path))
    assert len(model.layers) == 22 and model.model.num_loops == 2
    for name in sys.argv[2:] or [path.name]:
        if name != path.name:
            model.load_weights(name + "-norms.safetensors", strict=False)
        results = []
        for prompt, expected in cases:
            ids = tokenizer.apply_chat_template([dict(role="user", content=prompt)],
                                                 add_generation_prompt=True, enable_thinking=False)
            reply = generate(model, tokenizer, prompt=ids, max_tokens=48, verbose=False).strip()
            try:
                value = json.loads(reply) if not isinstance(expected, str) else reply
            except ValueError:
                value = None
            results.append(dict(prompt=prompt, expected=expected, reply=reply, correct=value == expected))
            print(name, value == expected, repr(reply))
        print(sum(row["correct"] for row in results), "of", len(results))
        Path(name + "-samples.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
