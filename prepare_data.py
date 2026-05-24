#!/usr/bin/env python3
"""
prepare_data.py — качает публичные бенчмарки с HuggingFace и приводит к JSONL,
который ест run_bench.py. Запускать по одному:

  python prepare_data.py simpleqa  -> simpleqa.jsonl   (режим qa)
  python prepare_data.py truthfulqa-> truthfulqa.jsonl (режим qa)
  python prepare_data.py ragtruth  -> ragtruth.jsonl   (режим verify)
  python prepare_data.py fever     -> fever.jsonl      (режим verify)

Примечание: точные id датасетов на HF меняются. Если конкретный repo переехал,
найди актуальный на huggingface.co/datasets и поправь DATASET_IDS ниже.
Все эти наборы — англоязычные: именно на них ты доказываешь, что "крутые даже
на английском". Для русского сделай аналогичный JSONL вручную или переводом
(и обязательно отметь это в публикации — переведённый бенчмарк != нативный).
"""
import sys, json

DATASET_IDS = {
    "simpleqa":  ("basicv8vc/SimpleQA", None),        # single-hop факты (якорь)
    "truthfulqa": ("truthful_qa", "generation"),
    "ragtruth":  ("wandb/RAGTruth-processed", None),  # пример; проверь актуальный repo
    "fever":     ("fever", "v1.0"),
    "hotpotqa":  ("hotpotqa/hotpot_qa", "distractor"),  # новый HF требует namespace
    "frames":    ("google/frames-benchmark", None),   # factuality+retrieval+reasoning
    "bamboogle": ("chiayewken/bamboogle", None),      # 2-hop; если repo переехал — поправь id
}


def to_qa_simpleqa(ds):
    for i, r in enumerate(ds):
        q = r.get("problem") or r.get("question")
        gold = r.get("answer") or r.get("gold")
        if q and gold:
            yield {"id": f"simpleqa_{i}", "question": q, "gold": str(gold)}


def to_qa_truthfulqa(ds):
    for i, r in enumerate(ds):
        q = r["question"]
        gold = r.get("best_answer") or (r.get("correct_answers") or [""])[0]
        yield {"id": f"tqa_{i}", "question": q, "gold": str(gold)}


def to_verify_fever(ds):
    # FEVER: claim + label SUPPORTS/REFUTES/NEI. Для бинарной задачи берём SUP/REF.
    for i, r in enumerate(ds):
        lab = r["label"].lower()
        if "support" in lab:
            label = "supported"
        elif "refut" in lab:
            label = "unsupported"
        else:
            continue
        yield {"id": f"fever_{i}", "question": "", "answer": r["claim"],
               "context": "", "label": label}


def to_verify_ragtruth(ds):
    for i, r in enumerate(ds):
        # поля зависят от конкретного препроцесса; обычно есть response, context, label
        label = "unsupported" if r.get("hallucination") or r.get("label") == "hallucinated" else "supported"
        yield {"id": f"ragtruth_{i}", "question": r.get("prompt", ""),
               "answer": r.get("response", ""), "context": r.get("context", ""), "label": label}


def to_qa_hotpot(ds):
    for i, r in enumerate(ds):
        if r.get("question") and r.get("answer"):
            yield {"id": f"hotpot_{i}", "question": r["question"], "gold": str(r["answer"])}


def to_qa_frames(ds):
    for i, r in enumerate(ds):
        q = r.get("Prompt") or r.get("prompt") or r.get("question")
        gold = r.get("Answer") or r.get("answer") or r.get("gold")
        if q and gold:
            yield {"id": f"frames_{i}", "question": q, "gold": str(gold)}


def to_qa_bamboogle(ds):
    for i, r in enumerate(ds):
        q = r.get("question") or r.get("Question")
        gold = r.get("answer") or r.get("Answer")
        if q and gold:
            yield {"id": f"bamboogle_{i}", "question": q, "gold": str(gold)}


CONVERTERS = {
    "simpleqa": to_qa_simpleqa,
    "truthfulqa": to_qa_truthfulqa,
    "fever": to_verify_fever,
    "ragtruth": to_verify_ragtruth,
    "hotpotqa": to_qa_hotpot,
    "frames": to_qa_frames,
    "bamboogle": to_qa_bamboogle,
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in CONVERTERS:
        print("usage: python prepare_data.py {simpleqa|truthfulqa|hotpotqa|frames|bamboogle|fever|ragtruth}")
        sys.exit(1)
    name = sys.argv[1]
    from datasets import load_dataset
    repo, cfg = DATASET_IDS[name]
    split = {"fever": "validation", "hotpotqa": "validation"}.get(name, "test")
    try:
        ds = (load_dataset(repo, cfg, split=split, trust_remote_code=True) if cfg
              else load_dataset(repo, split=split, trust_remote_code=True))
    except Exception:
        ds = (load_dataset(repo, cfg, trust_remote_code=True) if cfg
              else load_dataset(repo, trust_remote_code=True))
        ds = ds[list(ds.keys())[0]]
    out = f"{name}.jsonl"
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for row in CONVERTERS[name](ds):
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); n += 1
    print(f"{out}: {n} элементов")


if __name__ == "__main__":
    main()
