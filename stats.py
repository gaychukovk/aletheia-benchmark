"""
stats.py — парная статистика. Без неё цифры "85% vs 78%" ничего не стоят:
рецензент сразу спросит "а это значимо? а доверительный интервал? а n?".

Здесь:
  - bootstrap_ci: доверительный интервал метрики (бутстрэп по элементам).
  - paired_bootstrap_diff: значимость РАЗНИЦЫ двух систем на одних и тех же
    вопросах (paired), с p-value и CI разницы.
  - mcnemar: точный парный тест для бинарных исходов (правильно/нет).

Парность критична: M0/M1/M2 отвечают на ОДНИ И ТЕ ЖЕ вопросы, поэтому
сравнивать надо парно (это мощнее и честнее, чем два независимых средних).
"""
from __future__ import annotations
import random
import math
from typing import List, Callable, Tuple, Dict


def bootstrap_ci(values: List[float], n_boot: int = 10000, alpha: float = 0.05,
                 seed: int = 0) -> Tuple[float, float, float]:
    """Возвращает (mean, lo, hi) для 95% CI (по умолчанию)."""
    rng = random.Random(seed)
    n = len(values)
    if n == 0:
        return (float("nan"),) * 3
    mean = sum(values) / n
    boots = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[int((1 - alpha / 2) * n_boot)]
    return mean, lo, hi


def paired_bootstrap_diff(a: List[float], b: List[float], n_boot: int = 10000,
                          seed: int = 0) -> Dict[str, float]:
    """
    Разница (a - b) на парных данных. a[i] и b[i] — метрики систем A и B на
    одном и том же вопросе i (напр. 1.0/0.0 за correct).
    p_value — двусторонний, доля бутстрэп-выборок, где знак разницы меняется.
    """
    assert len(a) == len(b), "системы должны отвечать на одни и те же вопросы"
    rng = random.Random(seed)
    n = len(a)
    diffs = [a[i] - b[i] for i in range(n)]
    obs = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    # двусторонний p: как часто бутстрэп пересекает ноль с противоположной стороны
    if obs >= 0:
        p = 2 * (sum(1 for x in boots if x <= 0) / n_boot)
    else:
        p = 2 * (sum(1 for x in boots if x >= 0) / n_boot)
    return {"diff": obs, "ci_lo": lo, "ci_hi": hi, "p_value": min(1.0, p), "n": n}


def mcnemar(a_correct: List[bool], b_correct: List[bool]) -> Dict[str, float]:
    """
    Точный тест McNemar для парных бинарных исходов.
    b01 = A неверно, B верно ; b10 = A верно, B неверно.
    Используем точную биномиальную версию (надёжно при малых n).
    """
    assert len(a_correct) == len(b_correct)
    b10 = sum(1 for i in range(len(a_correct)) if a_correct[i] and not b_correct[i])
    b01 = sum(1 for i in range(len(a_correct)) if not a_correct[i] and b_correct[i])
    n = b10 + b01
    if n == 0:
        return {"b10": 0, "b01": 0, "p_value": 1.0}
    k = min(b10, b01)
    # двусторонний точный биномиальный p при вероятности 0.5
    p = 0.0
    for i in range(0, k + 1):
        p += math.comb(n, i) * (0.5 ** n)
    p = min(1.0, 2 * p)
    return {"b10": b10, "b01": b01, "p_value": p}


def fmt_ci(mean: float, lo: float, hi: float, pct: bool = True) -> str:
    m = 100 if pct else 1
    u = "%" if pct else ""
    return f"{mean*m:.1f}{u} [{lo*m:.1f}, {hi*m:.1f}]"
