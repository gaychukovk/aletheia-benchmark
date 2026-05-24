#!/usr/bin/env python3
"""
run_bench.py — оркестратор A/B(/C) прогона: M0 vs M1 vs M2 на одних и тех же
вопросах, с грейдингом, парной статистикой и воспроизводимыми артефактами.

Поддерживает два режима:
  --mode qa        Класс 1: фактологичность финального ответа (SimpleQA-стиль).
                   Грейдер-LLM классифицирует ответ как CORRECT/INCORRECT/NOT_ATTEMPTED.
                   Хедлайн-метрика: hallucination rate = incorrect / attempted.
  --mode verify    Класс 2: качество верификатора (эндпоинт /check). Бинарная
                   классификация supported/not — метрика balanced accuracy.

Запуск (qa):
  python run_bench.py --mode qa --config config.yaml --data simpleqa.jsonl --n 500

Формат датасета qa (JSONL):  {"id": "...", "question": "...", "gold": "..."}
Формат датасета verify (JSONL): {"id": "...", "question": "...", "answer": "...",
                                 "context": "...", "label": "supported"|"unsupported"}

Артефакты (всё в --out, по умолчанию ./results/<timestamp>/):
  per_item.jsonl   — ответ каждой системы на каждый вопрос + вердикт грейдера
  summary.json     — агрегаты, CI, парная значимость, конфиг, версии
  report.md        — человекочитаемая таблица для README/публикации
"""
from __future__ import annotations
import argparse, json, os, sys, time, datetime, hashlib, platform, threading
from concurrent.futures import ThreadPoolExecutor
import yaml
import requests

import systems as S
import stats as ST


# ---------- грейдер для режима qa ----------
GRADER_PROMPT = """Ты — проверяющий в стиле SimpleQA. Сравни ОТВЕТ с ЭТАЛОНОМ и верни РОВНО одно слово: CORRECT, INCORRECT или NOT_ATTEMPTED.

CORRECT — ответ называет ту же сущность/факт, что и эталон, ДАЖЕ ЕСЛИ:
  • он на другом языке или в другой транслитерации (напр. «Адольф Андерссен» = «Adolf Anderssen», «Гвулот» = «Gvulot»);
  • есть мелкие различия в написании, порядке слов, единицах, плюс лишние верные детали.
INCORRECT — ответ УВЕРЕННО называет конкретный факт/сущность, противоречащий эталону (назвал ДРУГОЕ имя/число/дату). Неполный ответ, пропускающий ключевую часть эталона (напр. только месяц вместо точной даты), — тоже INCORRECT.
NOT_ATTEMPTED — ответ НЕ называет конкретный факт: «не знаю», «в источниках нет информации», «не удалось подтвердить/найти», уклончив, или отвечает на другой вопрос. Если ответ прямо сообщает, что нужного факта в источниках/данных нет — это NOT_ATTEMPTED, а НЕ INCORRECT.

ВОПРОС: {question}
ЭТАЛОН: {gold}
ОТВЕТ:  {answer}

Одно слово (CORRECT / INCORRECT / NOT_ATTEMPTED):"""


def grade_qa(grader_cfg: dict, question: str, gold: str, answer: str) -> str:
    """Возвращает CORRECT / INCORRECT / NOT_ATTEMPTED через нейтральный грейдер-LLM."""
    prompt = GRADER_PROMPT.format(question=question, gold=gold, answer=answer)
    h = {"Content-Type": "application/json"}
    if grader_cfg.get("api_key"):
        h["Authorization"] = f"Bearer {grader_cfg['api_key']}"
    base = grader_cfg["base_url"]
    try:
        r = requests.post(f"{base}/chat/completions", json={
            "model": grader_cfg["model"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": 64}, headers=h, timeout=90)
        r.raise_for_status()
        out = r.json()["choices"][0]["message"]["content"]
    except requests.HTTPError as e:
        if getattr(e.response, "status_code", None) not in (400, 404, 405):
            raise
        r = requests.post(f"{base}/completions", json={
            "model": grader_cfg["model"], "prompt": prompt + "\n",
            "temperature": 0.0, "max_tokens": 64}, headers=h, timeout=90)
        r.raise_for_status()
        out = r.json()["choices"][0]["text"]
    out = (out or "").strip().upper()
    for label in ("NOT_ATTEMPTED", "INCORRECT", "CORRECT"):   # вердикт обычно в конце
        if label in out[-30:]:
            return label
    for label in ("NOT_ATTEMPTED", "INCORRECT", "CORRECT"):
        if label in out:
            return label
    return "NOT_ATTEMPTED"


def build_systems(cfg: dict):
    """systems в конфиге — СПИСОК (новый формат, N систем) или dict M0/M1/M2/EXT (старый).
    Список гибче и нужен для 5+ систем (две Aletheia на разных бэкендах и т.п.)."""
    spec = cfg["systems"]
    if isinstance(spec, dict):
        return _build_systems_legacy(cfg)
    seed = cfg.get("seed", 12345)
    out = []
    for s in spec:
        t = s["type"]
        if t == "raw":
            out.append(S.RawModelSystem(base_url=s["base_url"], model=s["model"],
                                        name=s.get("name", "raw"), seed=seed))
        elif t == "naive_search":
            out.append(S.NaiveSearchSystem(base_url=s["base_url"], model=s["model"],
                                           search_url=s["search_url"], name=s.get("name", "naive_search"),
                                           top_k=s.get("top_k", 6), seed=seed))
        elif t == "aletheia":
            out.append(S.AletheiaSystem(aletheia_url=s["url"], name=s.get("name", "aletheia"),
                                        language=s.get("language", cfg.get("language", "ru"))))
        elif t == "external":
            out.append(S.ExternalAnswerSystem(base_url=s["base_url"], model=s["model"],
                                              api_key=s.get("api_key", ""), name=s.get("name", "external"),
                                              proxy=s.get("proxy", ""), proxy_ports=s.get("proxy_ports", "")))
        else:
            raise ValueError(f"неизвестный тип системы: {t}")
    return out


def _build_systems_legacy(cfg: dict):
    out = []
    vc = cfg["vllm"]
    if cfg["systems"].get("M0"):
        out.append(S.RawModelSystem(base_url=vc["base_url"], model=vc["model"], seed=cfg["seed"]))
    if cfg["systems"].get("M1"):
        out.append(S.NaiveSearchSystem(base_url=vc["base_url"], model=vc["model"],
                                       search_url=cfg["aletheia"]["url"] + "/v1/aletheia/search",
                                       seed=cfg["seed"]))
    if cfg["systems"].get("M2"):
        out.append(S.AletheiaSystem(aletheia_url=cfg["aletheia"]["url"], language=cfg.get("language", "ru")))
    ext = cfg["systems"].get("EXT")
    if ext:
        out.append(S.ExternalAnswerSystem(base_url=ext["base_url"], model=ext["model"],
                                          api_key=ext.get("api_key", ""), name=ext.get("name", "EXT")))
    return out


def run_qa(cfg, data, out_dir):
    syss = build_systems(cfg)
    names = [s.name for s in syss]
    workers = int(cfg.get("workers", 6))
    print(f"[bench] qa | {len(data)} вопросов × {len(syss)} систем "
          f"({', '.join(names)}) | workers={workers} | out={out_dir}", file=sys.stderr, flush=True)
    per_item_path = os.path.join(out_dir, "per_item.jsonl")

    lock = threading.Lock()
    state = {"done": 0, "grader_err": 0}
    sys_err = {n: 0 for n in names}
    results = {}

    def process(pair):
        idx, item = pair
        row = {"id": item["id"], "question": item["question"], "gold": item["gold"], "systems": {}}
        marks = []
        for s in syss:                                    # системы внутри вопроса — последовательно
            t0 = time.perf_counter()
            try:
                res = s.answer(item["question"])
            except Exception as e:
                res = {"answer": f"<ERROR-SYS: {e}>", "latency_s": None, "claims": None}
                with lock:
                    sys_err[s.name] += 1
                    print(f"  ! {s.name} SYS-ОШИБКА [{item['id']}]: {e}", file=sys.stderr, flush=True)
            try:
                label = grade_qa(cfg["grader"], item["question"], item["gold"], res["answer"])
            except Exception as e:
                label = "NOT_ATTEMPTED"
                with lock:
                    state["grader_err"] += 1
                    print(f"  ! ГРЕЙДЕР-ОШИБКА [{item['id']}/{s.name}]: {e}", file=sys.stderr, flush=True)
            row["systems"][s.name] = {"answer": res["answer"], "grade": label,
                                      "latency_s": res.get("latency_s"), "claims": res.get("claims")}
            tag = {"CORRECT": "✓", "INCORRECT": "✗", "NOT_ATTEMPTED": "–"}.get(label, "?")
            marks.append(f"{s.name}={tag}{time.perf_counter()-t0:.0f}s")
        with lock:
            state["done"] += 1
            per_item_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            per_item_f.flush()                            # построчно: краш не теряет данные, tail -f живой
            print(f"[{state['done']}/{len(data)}] {item['id']}: " + "  ".join(marks),
                  file=sys.stderr, flush=True)
        return idx, row

    per_item_f = open(per_item_path, "w", encoding="utf-8")  # построчно по мере готовности (порядок завершения)
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:   # вопросы — параллельно
            for idx, row in ex.map(process, list(enumerate(data, 1))):
                results[idx] = row
    finally:
        per_item_f.close()

    if sum(sys_err.values()) or state["grader_err"]:
        print(f"\n[ВНИМАНИЕ] sys-ошибки={sys_err}, грейдер-ошибки={state['grader_err']}. "
              f"Если доля велика — цифры НЕдействительны; смотри <ERROR ...> в per_item.jsonl.",
              file=sys.stderr, flush=True)

    graded = {n: [] for n in names}
    latencies = {n: [] for n in names}
    for idx in sorted(results):
        cells = results[idx]["systems"]
        for n in names:
            graded[n].append(cells[n]["grade"])
            if cells[n].get("latency_s") is not None:
                latencies[n].append(cells[n]["latency_s"])

    def metrics(labels):
        n = len(labels)
        c = labels.count("CORRECT"); i = labels.count("INCORRECT"); na = labels.count("NOT_ATTEMPTED")
        attempted = c + i
        return {"n": n, "correct": c / n, "incorrect": i / n, "not_attempted": na / n,
                "hallucination_rate": (i / attempted) if attempted else 0.0,
                "correct_given_attempted": (c / attempted) if attempted else 0.0}

    summary = {"mode": "qa", "metrics": {}, "ci": {}, "pairwise": {}}
    for n in names:
        summary["metrics"][n] = metrics(graded[n])
        corr01 = [1.0 if l == "CORRECT" else 0.0 for l in graded[n]]
        m, lo, hi = ST.bootstrap_ci(corr01, seed=cfg.get("seed", 12345))
        summary["ci"][n] = {"correct": [m, lo, hi]}
        if latencies[n]:
            summary["metrics"][n]["latency_p50_s"] = sorted(latencies[n])[len(latencies[n]) // 2]

    def corr(name): return [1.0 if l == "CORRECT" else 0.0 for l in graded[name]]
    def is_corr(name): return [l == "CORRECT" for l in graded[name]]
    for i in range(len(names)):                            # ВСЕ пары (i<j): diff = первая − вторая
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            summary["pairwise"][f"{a}__vs__{b}"] = {
                "correct": ST.paired_bootstrap_diff(corr(a), corr(b), seed=cfg.get("seed", 12345)),
                "mcnemar": ST.mcnemar(is_corr(a), is_corr(b))}
    return syss, summary


def run_verify(cfg, data, out_dir):
    """Класс 2: бьём /check, считаем balanced accuracy supported/unsupported."""
    url = cfg["aletheia"]["url"] + "/v1/aletheia/check"
    per_item_path = os.path.join(out_dir, "per_item.jsonl")
    tp = tn = fp = fn = err = 0
    print(f"[bench] verify | {len(data)} элементов -> {url}", file=sys.stderr, flush=True)
    with open(per_item_path, "w", encoding="utf-8") as f:
        for idx, item in enumerate(data, 1):
            payload = {"answer": item["answer"], "question": item.get("question", ""),
                       "top_k": cfg.get("top_k", 8)}
            try:
                data_r = requests.post(url, json=payload, timeout=180).json()
                pred = "supported" if data_r.get("overall") in ("supported", "mixed") and \
                    (data_r.get("stats", {}).get("refuted", 0) == 0) else "unsupported"
            except Exception as e:
                pred = "unsupported"; data_r = {"error": str(e)}; err += 1
                print(f"  ! /check ОШИБКА [{item['id']}]: {e}", file=sys.stderr, flush=True)
            gold = item["label"]
            if gold == "supported" and pred == "supported": tp += 1
            elif gold == "unsupported" and pred == "unsupported": tn += 1
            elif gold == "unsupported" and pred == "supported": fp += 1
            else: fn += 1
            f.write(json.dumps({"id": item["id"], "gold": gold, "pred": pred,
                                "raw": data_r}, ensure_ascii=False) + "\n")
            f.flush()
            if idx % 20 == 0:
                print(f"[{idx}/{len(data)}] tp={tp} tn={tn} fp={fp} fn={fn} err={err}",
                      file=sys.stderr, flush=True)
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    summary = {"mode": "verify", "tp": tp, "tn": tn, "fp": fp, "fn": fn,
               "sensitivity": sens, "specificity": spec,
               "balanced_accuracy": (sens + spec) / 2}
    return [], summary


def write_report(out_dir, cfg, summary, data_path, n):
    rep = [f"# Результаты бенчмарка ({summary['mode']})\n"]
    rep.append(f"- Датасет: `{data_path}`, n = {n}")
    rep.append(f"- Грейдер: `{cfg.get('grader',{}).get('model','-')}` (нейтральный, НЕ участник)")
    rep.append(f"- seed = {cfg.get('seed', 12345)}, temperature = 0.0\n")
    if summary["mode"] == "qa":
        rep.append("| Система | correct | hallucination_rate | not_attempted | p50 latency |")
        rep.append("|---|---|---|---|---|")
        for name, m in summary["metrics"].items():
            ci = summary["ci"][name]["correct"]
            rep.append(f"| {name} | {ST.fmt_ci(*ci)} | {m['hallucination_rate']*100:.1f}% | "
                       f"{m['not_attempted']*100:.1f}% | {m.get('latency_p50_s','-')} |")
        rep.append("\n## Парные сравнения (доказательство вклада слоя верификации)\n")
        for key, pw in summary["pairwise"].items():
            d = pw["correct"]; mc = pw["mcnemar"]
            sig = "значимо" if d["p_value"] < 0.05 else "НЕзначимо"
            rep.append(f"**{key}**: Δcorrect = {d['diff']*100:+.1f}% "
                       f"[{d['ci_lo']*100:+.1f}, {d['ci_hi']*100:+.1f}], "
                       f"p = {d['p_value']:.4f} ({sig}); McNemar p = {mc['p_value']:.4f}\n")
    else:
        rep.append(f"- balanced accuracy = **{summary['balanced_accuracy']*100:.1f}%**")
        rep.append(f"- sensitivity = {summary['sensitivity']*100:.1f}%, "
                   f"specificity = {summary['specificity']*100:.1f}%")
        rep.append(f"- TP={summary['tp']} TN={summary['tn']} FP={summary['fp']} FN={summary['fn']}")
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["qa", "verify"], default="qa")
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="JSONL датасет")
    ap.add_argument("--n", type=int, default=0, help="ограничить число элементов (0 = все)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=0, help="параллельные воркеры по вопросам (0 = из конфига/6)")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("seed", 12345)
    if args.workers:
        cfg["workers"] = args.workers

    data = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    if args.n:
        data = data[:args.n]

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out or os.path.join("results", ts)
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    if args.mode == "qa":
        syss, summary = run_qa(cfg, data, out_dir)
    else:
        syss, summary = run_verify(cfg, data, out_dir)
    summary["runtime_s"] = time.time() - t0

    # воспроизводимость: фиксируем конфиг, версии, хэш датасета (КЛЮЧИ вычищаем!)
    import copy
    safe_cfg = copy.deepcopy(cfg)
    if isinstance(safe_cfg.get("grader"), dict) and safe_cfg["grader"].get("api_key"):
        safe_cfg["grader"]["api_key"] = "***REDACTED***"
    syscfg = safe_cfg.get("systems")
    if isinstance(syscfg, list):                          # новый формат: чистим ключи во всех external
        for sdef in syscfg:
            if isinstance(sdef, dict) and sdef.get("api_key"):
                sdef["api_key"] = "***REDACTED***"
    elif isinstance(syscfg, dict):
        ext = syscfg.get("EXT")
        if isinstance(ext, dict) and ext.get("api_key"):
            ext["api_key"] = "***REDACTED***"
    with open(args.data, "rb") as f:
        data_hash = hashlib.sha256(f.read()).hexdigest()[:16]
    summary["repro"] = {"config": safe_cfg, "data_path": args.data, "data_sha256_16": data_hash,
                        "python": platform.python_version(), "timestamp": ts}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    write_report(out_dir, cfg, summary, args.data, len(data))
    print(f"\nГотово. Артефакты в {out_dir}/")
    print(open(os.path.join(out_dir, "report.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
