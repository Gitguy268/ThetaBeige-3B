"""Deterministic synthetic examples. No user data or network access."""
import json
import random


def examples():
    rng = random.Random(351)
    rows = []
    cities = "Leiden Oslo Delft Bern Sofia Turin Perth Quito Ghent Lima Tokyo Accra Porto Riga Malmö Lyon Basel Cork".split()
    for i, city in enumerate(cities):
        split = "train" if i < 13 else "dev" if i < 15 else "test"
        for lang in range(3):
            def add(en, nl, zh, answer):
                rows.append((split, (en, nl, zh)[lang], answer))

            n, m = rng.sample(range(3, 30), 2)
            tag = f"{rng.choice('XQR')}-{rng.randint(101, 999)}"
            hour = f"{rng.randint(8,21):02}:{rng.choice(['00','15','30','45'])}"
            add(f"Only compact JSON with keys city, count. {n} parcels arrived in {city}.",
                f"Alleen compacte JSON met city, count. In {city} kwamen {n} dozen aan.",
                f"{city}收到了{n}个包裹。只返回紧凑JSON，字段为city和count。",
                json.dumps(dict(city=city, count=n), separators=(",", ":"), ensure_ascii=False))
            add(f"One CSV row, no header, order id,city,time. {city} at {hour}, train {tag}.",
                f"Eén CSV-regel zonder kop, volgorde id,city,time. Trein {tag} in {city} om {hour}.",
                f"列车{tag}在{hour}到达{city}。按id,city,time顺序输出一行CSV，不含表头。",
                f"{tag},{city},{hour}")
            add(f"How many items remain after selling {m} of {n+m}? Integer only.",
                f"Van de {n+m} stuks zijn er {m} verkocht. Hoeveel over? Alleen het getal.",
                f"一共{n+m}件，卖出{m}件，还剩多少？只输出整数。",
                str(n))
            seq = rng.sample(range(1, 60), 4)
            add(f"Sort ascending. Only a compact JSON array. {seq}",
                f"Sorteer oplopend. Geef alleen een compacte JSON-array. {seq}",
                f"将{seq}升序排列。只输出紧凑的JSON数组。",
                json.dumps(sorted(seq), separators=(",", ":")))
            add(f"Stock {n}, requested {m}. Reply OK if sufficient, else LOW.",
                f"Voorraad {n}, gevraagd {m}. Antwoord OK als er genoeg is, anders LOW.",
                f"库存{n}，需求{m}。足够只回复OK，否则只回复LOW。",
                "OK" if n >= m else "LOW")
            price = None if rng.random() < 0.5 else m
            record = f"{tag} / {city}" + (f" / EUR {price}" if price else "")
            add(f"Extract price as an integer, null if missing. Only compact JSON with key price. {record}",
                f"Haal de hele prijs op, null indien onbekend. Alleen compacte JSON met sleutel price. {record}",
                f"提取整数价格，缺失填null。只输出紧凑JSON，字段为price。{record}",
                json.dumps(dict(price=price), separators=(",", ":")))
    assert len({q for _, q, _ in rows}) == len(rows)
    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    from collections import Counter
    print(Counter(split for split, _, _ in examples()))
