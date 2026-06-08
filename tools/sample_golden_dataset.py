"""
Échantillonnage stratifié du golden dataset RAG.

Réduit `tests/rag/golden_dataset.jsonl` à N questions tout en préservant la
diversité :
  - garde 100% des catégories rares (comparaison, agregation, hors_scope, ambigu)
  - plafonne chaque template factuel_simple à PER_TEMPLATE_CAP occurrences
  - équilibre factures / devis dans le reste

Usage :
    python tools/sample_golden_dataset.py --target 250
    python tools/sample_golden_dataset.py --target 250 --seed 7 --out tests/rag/golden_dataset_250.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

RARE_CATEGORIES = {"comparaison", "agregation", "hors_scope", "ambigu"}
DEFAULT_SRC = Path("tests/rag/golden_dataset.jsonl")


def normalize_template(question: str) -> str:
    q = re.sub(r"FA-\d{4}-\d{4}", "FACTURE", question)
    q = re.sub(r"AV-\d{4}-\d{4}", "AVOIR", q)
    q = re.sub(r"EDC-\d+-\d+", "DEVIS", q)
    q = re.sub(r"DE-\d{4}-\d{4}", "DEVIS", q)
    q = re.sub(r"\d{2}/\d{2}/\d{4}", "DATE", q)
    q = re.sub(r"\b\d+\b", "N", q)
    return q.strip()


def doc_kind(row: dict) -> str:
    if row.get("facture_id"):
        return "facture"
    if row.get("devis_id"):
        return "devis"
    return "autre"


def stratified_sample(rows: list[dict], target: int, per_template_cap: int, seed: int) -> list[dict]:
    rng = random.Random(seed)

    rare = [r for r in rows if r.get("category") in RARE_CATEGORIES]
    factuel = [r for r in rows if r.get("category") == "factuel_simple"]
    other = [r for r in rows if r.get("category") not in RARE_CATEGORIES
             and r.get("category") != "factuel_simple"]

    selected = list(rare) + list(other)
    remaining_slots = target - len(selected)
    if remaining_slots <= 0:
        rng.shuffle(selected)
        return selected[:target]

    by_template: dict[str, list[dict]] = defaultdict(list)
    for r in factuel:
        by_template[normalize_template(r["question"])].append(r)

    capped: list[dict] = []
    for tmpl, items in by_template.items():
        rng.shuffle(items)
        capped.extend(items[:per_template_cap])

    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in capped:
        by_kind[doc_kind(r)].append(r)
    for bucket in by_kind.values():
        rng.shuffle(bucket)

    kinds = [k for k in ("facture", "devis", "autre") if by_kind[k]]
    picked: list[dict] = []
    idx = 0
    while len(picked) < remaining_slots and any(by_kind[k] for k in kinds):
        k = kinds[idx % len(kinds)]
        if by_kind[k]:
            picked.append(by_kind[k].pop())
        idx += 1

    if len(picked) < remaining_slots:
        leftover = [r for r in factuel if r not in capped]
        rng.shuffle(leftover)
        picked.extend(leftover[: remaining_slots - len(picked)])

    selected.extend(picked[:remaining_slots])
    rng.shuffle(selected)
    return selected


def summarize(rows: list[dict], label: str) -> None:
    from collections import Counter
    cats = Counter(r.get("category") for r in rows)
    diffs = Counter(r.get("difficulty") for r in rows)
    kinds = Counter(doc_kind(r) for r in rows)
    templates = len({normalize_template(r["question"]) for r in rows})
    print(f"\n=== {label} ({len(rows)}) ===")
    print(f"  Templates uniques : {templates}")
    print(f"  Catégories        : {dict(cats)}")
    print(f"  Difficulté        : {dict(diffs)}")
    print(f"  Type de document  : {dict(kinds)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--out", type=Path, default=None,
                        help="Défaut : <src_stem>_<target>.jsonl à côté de la source")
    parser.add_argument("--target", type=int, default=250)
    parser.add_argument("--per-template-cap", type=int, default=3,
                        help="Max d'occurrences par template factuel_simple")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.src.read_text().splitlines() if line.strip()]
    summarize(rows, f"Source : {args.src}")

    sampled = stratified_sample(rows, args.target, args.per_template_cap, args.seed)
    summarize(sampled, "Échantillon")

    out = args.out or args.src.with_name(f"{args.src.stem}_{args.target}.jsonl")
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sampled) + "\n")
    print(f"\n✅ Écrit : {out}")


if __name__ == "__main__":
    main()
