"""
systems.py — адаптеры "систем под тестом".

Идея: бенчмарк сравнивает не модели, а СИСТЕМЫ. Все системы используют
одну и ту же базовую модель (35B на vLLM) и одни и те же decoding-параметры.
Единственная разница между ними — наличие/глубина слоя проверки. Это и есть
корректная абляция, доказывающая вклад именно Aletheia, а не "интернета".

  M0  RawModel        голая модель, без инструментов  (нижняя граница)
  M1  NaiveSearch     модель + поиск + RAG-промпт     (baseline "просто погуглить")
  M2  Aletheia        полный движок                   (то, что доказываем)
  EXT ExternalAnswer  Perplexity/любой OpenAI-совместимый answer-endpoint

Каждая система возвращает нормализованный результат:
  {
    "answer": str,
    "latency_s": float,
    "tokens": int | None,
    "claims": list | None,      # только Aletheia (для анализа вердиктов)
    "raw": dict,                # сырой ответ, на всякий
  }
"""
from __future__ import annotations
import time
import json
import random
import requests
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


def _post(url: str, payload: dict, timeout: int, headers: Optional[dict] = None,
          proxies: Optional[dict] = None) -> dict:
    h = {"Content-Type": "application/json"}
    if headers:
        h.update(headers)
    r = requests.post(url, json=payload, headers=h, timeout=timeout, proxies=proxies)
    r.raise_for_status()
    return r.json()


def _chat(base_url, model, messages, temperature, max_tokens, seed, timeout):
    """
    Пробуем /v1/chat/completions. Если модель отдаётся vLLM без chat-шаблона
    (частый случай для кастомных/базовых моделей -> 400/404/405), падаем в
    /v1/completions с плоским промптом. Возвращаем (text, raw_json).
    """
    payload = {"model": model, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    if seed is not None:
        payload["seed"] = seed
    try:
        data = _post(f"{base_url}/v1/chat/completions", payload, timeout)
        return data["choices"][0]["message"]["content"], data
    except requests.HTTPError as e:
        code = getattr(e.response, "status_code", None)
        if code not in (400, 404, 405):
            raise
        prompt = "".join(f"{m['role'].upper()}: {m['content']}\n" for m in messages) + "ASSISTANT:"
        payload2 = {"model": model, "prompt": prompt,
                    "temperature": temperature, "max_tokens": max_tokens}
        if seed is not None:
            payload2["seed"] = seed
        data = _post(f"{base_url}/v1/completions", payload2, timeout)
        return data["choices"][0]["text"], data


class System:
    """Базовый интерфейс. name — короткая метка для таблиц/файлов."""
    name: str = "system"

    def answer(self, question: str, context: Optional[str] = None) -> Dict[str, Any]:
        raise NotImplementedError


@dataclass
class RawModelSystem(System):
    """M0: vLLM /v1/chat/completions, без поиска, без проверки."""
    base_url: str                       # напр. https://api.your-provider.com
    model: str                          # имя модели в vLLM
    name: str = "M0_raw"
    temperature: float = 0.0            # детерминизм -> воспроизводимость
    max_tokens: int = 1024
    seed: int = 12345
    timeout: int = 120
    system_prompt: str = (
        "Ты — точный ассистент. Отвечай кратко и по делу. "
        "Если не уверен в факте — прямо скажи, что не знаешь."
    )

    def answer(self, question: str, context: Optional[str] = None) -> Dict[str, Any]:
        msgs = [{"role": "system", "content": self.system_prompt}]
        if context:
            msgs.append({"role": "system", "content": f"Контекст:\n{context}"})
        msgs.append({"role": "user", "content": question})
        t0 = time.perf_counter()
        ans, data = _chat(self.base_url, self.model, msgs,
                          self.temperature, self.max_tokens, self.seed, self.timeout)
        dt = time.perf_counter() - t0
        toks = (data.get("usage") or {}).get("total_tokens")
        return {"answer": ans, "latency_s": dt, "tokens": toks, "claims": None, "raw": data}


@dataclass
class NaiveSearchSystem(System):
    """
    M1: baseline "просто погуглить + промпт зафактчекать".
    Это ровно та гипотеза, которую мы хотим опровергнуть/подтвердить.
    Использует ТУ ЖЕ базовую модель, что и M0, + сырой поиск (можно через
    /v1/aletheia/search, чтобы поисковый бэкенд был идентичен Aletheia —
    тогда разница между M1 и M2 = ИМЕННО слой проверки, а не качество поиска).
    """
    base_url: str                       # vLLM
    model: str
    search_url: str                     # напр. https://your-aletheia-endpoint/v1/aletheia/search
    name: str = "M1_naive_search"
    top_k: int = 6
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int = 12345
    timeout: int = 120

    def _search(self, query: str) -> List[dict]:
        data = _post(self.search_url, {"query": query, "top_k": self.top_k}, self.timeout)
        return data.get("evidence", [])

    def answer(self, question: str, context: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ev = self._search(question)
        blocks = []
        for i, e in enumerate(ev, 1):
            snip = e.get("snippet") or e.get("title") or ""
            blocks.append(f"[{i}] {e.get('domain','')} — {snip}")
        sources = "\n".join(blocks) if blocks else "(источников не найдено)"
        sys = (
            "Ответь на вопрос, опираясь ТОЛЬКО на источники ниже. "
            "Ставь ссылки [n]. Если источники не подтверждают факт — не выдумывай, "
            "честно скажи, что данных нет."
        )
        msgs = [
            {"role": "system", "content": sys},
            {"role": "system", "content": f"Источники:\n{sources}"},
            {"role": "user", "content": question},
        ]
        ans, data = _chat(self.base_url, self.model, msgs,
                          self.temperature, self.max_tokens, self.seed, self.timeout)
        dt = time.perf_counter() - t0
        toks = (data.get("usage") or {}).get("total_tokens")
        return {"answer": ans, "latency_s": dt, "tokens": toks, "claims": None,
                "raw": {"search": ev, "completion": data}}


@dataclass
class AletheiaSystem(System):
    """M2: полный движок. Используем НЕстриминговый /answer для батч-прогона."""
    aletheia_url: str = "https://your-aletheia-endpoint"
    name: str = "M2_aletheia"
    language: str = "ru"
    timeout: int = 180

    def answer(self, question: str, context: Optional[str] = None) -> Dict[str, Any]:
        payload = {"question": question, "language": self.language}
        if context:
            payload["context"] = context
        t0 = time.perf_counter()
        try:
            data = _post(f"{self.aletheia_url}/v1/aletheia/answer", payload, self.timeout)
        except requests.HTTPError as e:
            code = getattr(e.response, "status_code", None)
            if code not in (400, 404, 405):
                raise
            return self._answer_stream(payload, t0)   # gateway без нестримового /answer
        ans = (data.get("answer") or data.get("text") or data.get("response")
               or data.get("output") or "")
        if not ans.strip():                            # /answer вернул 200, но пусто -> добираем стримом
            return self._answer_stream(payload, t0)
        dt = time.perf_counter() - t0
        return {
            "answer": ans,
            "latency_s": dt,            # wall-clock; серверный latency_ms (на кэше = 0) лежит в raw
            "tokens": None,
            "claims": data.get("claims"),
            "grounded": data.get("grounded"),
            "confidence": data.get("confidence"),
            "raw": data,
        }

    def _answer_stream(self, payload: dict, t0: float) -> Dict[str, Any]:
        """Фолбэк: собираем ответ из SSE /answer/stream (его точно гоняет pipeline_test)."""
        parts, claims, grounded, confidence = [], None, None, None
        with requests.post(f"{self.aletheia_url}/v1/aletheia/answer/stream",
                           json=payload, stream=True, timeout=self.timeout) as r:
            r.raise_for_status()
            event = None
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    try:
                        d = json.loads(line[5:].lstrip())
                    except Exception:
                        continue
                    if event == "delta":
                        parts.append(d.get("text", ""))
                    elif event == "done":
                        claims = d.get("claims"); grounded = d.get("grounded")
                        confidence = d.get("confidence")
        return {"answer": "".join(parts), "latency_s": time.perf_counter() - t0,
                "tokens": None, "claims": claims, "grounded": grounded,
                "confidence": confidence, "raw": {"stream": True}}


@dataclass
class ExternalAnswerSystem(System):
    """
    EXT: любой OpenAI-совместимый answer-endpoint (Perplexity Sonar и т.п.).
    Для system-level сравнения "Aletheia vs рынок".
    """
    base_url: str                       # напр. https://api.perplexity.ai
    model: str                          # напр. "sonar"
    api_key: str
    name: str = "EXT"
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: int = 120
    proxy: str = ""                     # база прокси, напр. http://user:pass@host (можно с :портом)
    proxy_ports: str = ""               # "10000-10099" -> случайный порт (ротация IP) на каждый запрос

    def _pick_proxy(self):
        if not self.proxy:
            return None
        url = self.proxy
        if self.proxy_ports:            # ротация: подставляем случайный порт из диапазона
            lo, hi = (int(x) for x in self.proxy_ports.split("-"))
            url = f"{self.proxy}:{random.randint(lo, hi)}"
        return {"http": url, "https": url}

    def answer(self, question: str, context: Optional[str] = None) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": question}],
            "temperature": self.temperature, "max_tokens": self.max_tokens,
        }
        last = None
        for attempt in range(4):                 # дохлый прокси-узел -> повтор на новом порту/IP
            proxies = self._pick_proxy()          # ротация: новый случайный порт каждую попытку
            try:
                t0 = time.perf_counter()
                data = _post(f"{self.base_url}/chat/completions", payload, self.timeout,
                             headers={"Authorization": f"Bearer {self.api_key}"}, proxies=proxies)
                dt = time.perf_counter() - t0
                ans = data["choices"][0]["message"]["content"]
                toks = (data.get("usage") or {}).get("total_tokens")
                return {"answer": ans, "latency_s": dt, "tokens": toks, "claims": None, "raw": data}
            except Exception as e:
                last = e
                time.sleep(0.4 * (attempt + 1))
        raise last
