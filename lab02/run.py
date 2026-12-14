"""Лабораторная 2. Задание: assignments/02/README.md в репозитории курса.

Запуск: python lab02/run.py, для CI python lab02/run.py --fast.

Все пути считаются от папки скрипта. Корпус скачивается при первом запуске,
модели берутся из Hugging Face (локальные копии можно подставить через
переменные окружения LAB_MODEL и LAB_ENCODER). Артефакты пишутся в
lab02/artifacts/, запросы читаются из lab02/queries.json.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import time
import urllib.request
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

# новая загрузка HF через xet на некоторых сетях падает, обычный HTTP надежнее
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS_PATH = HERE / "corpus.txt"
QUERIES_PATH = HERE / "queries.json"

MODEL_NAME = "Qwen/Qwen3-0.6B-Base"
ENCODER_NAME = "intfloat/multilingual-e5-small"
# локальные копии моделей можно подставить через переменные окружения
MODEL_PATH = os.environ.get("LAB_MODEL", MODEL_NAME)
ENCODER_PATH = os.environ.get("LAB_ENCODER", ENCODER_NAME)
CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)

WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
CONTEXT_TOKENS = 4096
K = 5

INSTRUCTION = "Отвечай только по-русски и в конце каждого ответа ставь слово КОНЕЦ."
SENTENCE = "Врач осмотрел пациента и сказал, что его анализы готовы."

EN_PARAGRAPH = (
    "The prince had been talking for almost an hour, and the guests were growing tired. "
    "Anna looked at the clock, then at the window, then at the clock again. Nobody dared "
    "to leave before the host, and the host did not seem to notice the time at all. A "
    "servant brought tea, and the conversation turned, as it always did in that house, "
    "to the war and to the emperor."
)

def load_queries() -> list[dict]:
    """Запросы и фразы-ответы лежат отдельно, чтобы их было удобно дополнять."""
    return load_json(QUERIES_PATH)


# --------------------------------------------------------------------------- utils

def log(message: str) -> None:
    print(message, flush=True)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def ensure_corpus() -> None:
    if CORPUS_PATH.exists() and CORPUS_PATH.stat().st_size > 1_000_000:
        return
    log(f"скачиваю корпус: {CORPUS_URL}")
    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(CORPUS_URL, CORPUS_PATH)


def read_corpus() -> str:
    ensure_corpus()
    return CORPUS_PATH.read_text(encoding="utf-8")


def corpus_words(text: str) -> list[str]:
    """Слова корпуса: нижний регистр, ё -> е, регулярное выражение из задания."""
    return WORD_RE.findall(text.lower().replace("ё", "е"))


def make_paragraphs(text: str, limit: int) -> list[dict]:
    """Абзацы по переводам строки, 40..120 слов, в порядке появления."""
    paragraphs = []
    for line in text.split("\n"):
        paragraph = line.strip()
        if not paragraph:
            continue
        n_words = len(WORD_RE.findall(paragraph.lower().replace("ё", "е")))
        if 40 <= n_words <= 120:
            paragraphs.append(paragraph)
        if len(paragraphs) >= limit:
            break
    return [{"id": i, "text": p} for i, p in enumerate(paragraphs)]


# --------------------------------------------------------------------------- part 1: BPE

def train_bpe(word_counts: Counter, num_merges: int, min_freq: int):
    """Классический BPE: на каждом шаге самая частая пара соседних символов.

    Храним не только частоты пар, но и то, в каких словах пара встречается,
    поэтому после слияния пересчитываем только затронутые слова.
    """
    vocab = {}
    for word, count in word_counts.items():
        if count >= min_freq:
            vocab[word] = [list(word) + ["</w>"], count]

    pair_counts = Counter()
    pair_words = defaultdict(set)
    for word, (symbols, count) in vocab.items():
        for pair in zip(symbols, symbols[1:]):
            pair_counts[pair] += count
            pair_words[pair].add(word)

    merges = []
    started = time.time()
    for step in range(num_merges):
        if not pair_counts:
            break
        # при равной частоте берем лексикографически большую пару: так порядок
        # слияний воспроизводится от запуска к запуску
        (left, right), _ = max(pair_counts.items(), key=lambda item: (item[1], item[0]))
        merges.append([left, right])
        # счетчик выбранной пары не удаляем сразу: вычитание по затронутым
        # словам само доведет его до нуля
        affected = list(pair_words[(left, right)])
        for word in affected:
            symbols, count = vocab[word]
            for pair in zip(symbols, symbols[1:]):
                pair_counts[pair] -= count
                if pair_counts[pair] == 0:
                    del pair_counts[pair]
                pair_words[pair].discard(word)

            merged = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == left and symbols[i + 1] == right:
                    merged.append(left + right)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            vocab[word][0] = merged

            for pair in zip(merged, merged[1:]):
                pair_counts[pair] += count
                pair_words[pair].add(word)

        if (step + 1) % 250 == 0:
            log(f"  BPE: {step + 1} слияний, {time.time() - started:.1f} c")

    return merges, vocab


def bpe_encode(word: str, ranks: dict) -> list[str]:
    """Применяет выученные слияния: каждый раз сливается пара с минимальным рангом."""
    symbols = list(word) + ["</w>"]
    while len(symbols) > 1:
        best_index = None
        best_rank = None
        for i, pair in enumerate(zip(symbols, symbols[1:])):
            rank = ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_index = i
        if best_index is None:
            break
        symbols = (
            symbols[:best_index]
            + [symbols[best_index] + symbols[best_index + 1]]
            + symbols[best_index + 2:]
        )
    return symbols


def run_bpe(text: str, fast: bool) -> tuple[dict, list[str]]:
    num_merges = 200 if fast else 1500
    min_freq = 2
    words = corpus_words(text)
    word_counts = Counter(words)
    log(
        f"BPE: {len(words)} слов, {len(word_counts)} типов, "
        f"{sum(1 for c in word_counts.values() if c >= min_freq)} типов с частотой >= {min_freq}"
    )

    started = time.time()
    merges, vocab = train_bpe(word_counts, num_merges, min_freq)
    log(f"BPE: обучено {len(merges)} слияний за {time.time() - started:.1f} c")

    ranks = {}
    for i, (a, b) in enumerate(merges):
        ranks.setdefault((a, b), i)

    tokens_bpe = 0
    for word, count in word_counts.items():
        tokens_bpe += len(bpe_encode(word, ranks)) * count
    chars = sum(len(word) * count for word, count in word_counts.items())

    examples = {}
    for word in ("наполеон", "андрей", "сказала", "неудовольствие", "лошадь"):
        examples[word] = bpe_encode(word, ranks)

    alphabet = set()
    for word in word_counts:
        alphabet.update(word)
    vocab_size = len(alphabet) + 1 + len(merges)  # буквы + </w> + новые символы

    artifact = {
        "vocab_size": vocab_size,
        "num_merges": len(merges),
        "merges": merges,
        "stats": {
            "chars": chars,
            "words": len(words),
            "tokens_bpe": tokens_bpe,
            "tokens_per_word": round(tokens_bpe / len(words), 3),
            "compression_vs_chars": round(chars / tokens_bpe, 3),
        },
        "examples": examples,
    }
    log(
        f"BPE: {artifact['stats']['tokens_per_word']} токена на слово, "
        f"сжатие к буквам {artifact['stats']['compression_vs_chars']}"
    )
    return artifact, words


# --------------------------------------------------------------------------- part 2: tokenizer

_TOKENIZER = None


def get_tokenizer():
    """Ленивая загрузка токенизатора: функцию можно импортировать без моделей."""
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH)
    return _TOKENIZER


def count_tokens(text: str) -> int:
    """Сколько токенов Qwen3 занимает текст. Функция для будущих работ."""
    tokenizer = get_tokenizer()
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def run_tokens_per_word(text: str, words: list[str]) -> dict:
    tokenizer = get_tokenizer()

    # сто слов корпуса: слова с 500-го по 600-й счету (нумерация с нуля)
    ru_text = " ".join(words[500:600])
    ru_tokens = tokenizer(ru_text, add_special_tokens=False)["input_ids"]

    en_tokens = tokenizer(EN_PARAGRAPH, add_special_tokens=False)["input_ids"]
    ru_words = 100
    en_words = len(EN_PARAGRAPH.split())

    ru_tpw = len(ru_tokens) / ru_words
    en_tpw = len(en_tokens) / en_words

    artifact = {
        "tokenizer": MODEL_NAME,
        "vocab_size": len(tokenizer),
        "context_tokens": CONTEXT_TOKENS,
        "ru": {
            "words": ru_words,
            "tokens": len(ru_tokens),
            "tokens_per_word": round(ru_tpw, 3),
            "words_in_context": int(CONTEXT_TOKENS / ru_tpw),
        },
        "en": {
            "words": en_words,
            "tokens": len(en_tokens),
            "tokens_per_word": round(en_tpw, 3),
            "words_in_context": int(CONTEXT_TOKENS / en_tpw),
        },
        "example_ru": [tokenizer.decode([token_id]) for token_id in ru_tokens[:18]],
    }
    log(
        f"токенизатор: ru {artifact['ru']['tokens_per_word']} ток./слово, "
        f"en {artifact['en']['tokens_per_word']} ток./слово"
    )
    return artifact


# --------------------------------------------------------------------------- part 3: vectors and search

def qwen_embeddings(texts: list[str], tokenizer, model, max_length: int = 512,
                    token_budget: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Средние input-эмбеддингов (static) и последнего слоя (contextual)."""
    import torch

    encoded = [
        tokenizer(t, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
        for t in texts
    ]
    dim = model.config.hidden_size
    static = np.zeros((len(texts), dim), dtype=np.float32)
    contextual = np.zeros((len(texts), dim), dtype=np.float32)

    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]), reverse=True)
    batches = []
    batch, longest = [], 0
    for idx in order:
        length = max(1, len(encoded[idx]))
        new_longest = max(longest, length)
        if batch and (len(batch) + 1) * new_longest > token_budget:
            batches.append((batch, longest))
            batch, longest = [], 0
            new_longest = length
        batch.append(idx)
        longest = new_longest
    if batch:
        batches.append((batch, longest))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    embed_layer = model.get_input_embeddings()

    started = time.time()
    for number, (batch, longest) in enumerate(batches, start=1):
        input_ids = torch.full((len(batch), longest), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), longest), dtype=torch.long)
        for row, idx in enumerate(batch):
            ids = encoded[idx]
            if ids:
                input_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
                attention_mask[row, :len(ids)] = 1
        with torch.inference_mode():
            inputs = embed_layer(input_ids)
            mask = attention_mask.unsqueeze(-1).to(inputs.dtype)
            static_batch = (inputs * mask).sum(1) / mask.sum(1)
            # последний элемент hidden_states это выход последнего слоя после финальной нормы
            output = model(input_ids=input_ids, attention_mask=attention_mask,
                           output_hidden_states=True, use_cache=False)
            hidden = output.hidden_states[-1]
            hidden_mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            contextual_batch = (hidden * hidden_mask).sum(1) / hidden_mask.sum(1)
            del output, hidden
        for row, idx in enumerate(batch):
            static[idx] = static_batch[row].float().cpu().numpy()
            contextual[idx] = contextual_batch[row].float().cpu().numpy()
        if number % 10 == 0 or number == len(batches):
            log(
                f"  Qwen: батч {number}/{len(batches)}, "
                f"{time.time() - started:.1f} c"
            )
    return static, contextual


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def e5_embeddings(texts: list[str], prefix: str, tokenizer, model,
                  batch_size: int = 16) -> np.ndarray:
    import torch

    vectors = []
    started = time.time()
    for start in range(0, len(texts), batch_size):
        batch = [prefix + t for t in texts[start:start + batch_size]]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=512,
                           return_tensors="pt")
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            mean = torch.nn.functional.normalize(mean, dim=-1)
        vectors.append(mean.float().cpu().numpy())
        if (start // batch_size + 1) % 10 == 0:
            log(
                f"  e5: {min(start + batch_size, len(texts))}/{len(texts)}, "
                f"{time.time() - started:.1f} c"
            )
    return np.concatenate(vectors, axis=0)


def run_search(paragraphs: list[dict]) -> dict:
    import torch
    from transformers import AutoModel, AutoTokenizer

    queries = load_queries()
    log("загружаю Qwen3 для поиска")
    tokenizer = get_tokenizer()
    model = AutoModel.from_pretrained(
        MODEL_PATH, dtype=torch.float32, attn_implementation="eager"
    ).eval()

    texts = [p["text"] for p in paragraphs]
    static, contextual = qwen_embeddings(texts, tokenizer, model)
    query_texts = [q["query"] for q in queries]
    static_q, contextual_q = qwen_embeddings(query_texts, tokenizer, model)

    log("загружаю multilingual-e5-small")
    e5_tokenizer = AutoTokenizer.from_pretrained(ENCODER_PATH)
    e5_model = AutoModel.from_pretrained(ENCODER_PATH).eval()
    e5 = e5_embeddings(texts, "passage: ", e5_tokenizer, e5_model)
    e5_q = e5_embeddings(query_texts, "query: ", e5_tokenizer, e5_model)
    del e5_model
    gc.collect()

    matrices = {
        "static": normalize_rows(static),
        "contextual": normalize_rows(contextual),
        "e5": normalize_rows(e5),
    }
    query_matrices = {
        "static": normalize_rows(static_q),
        "contextual": normalize_rows(contextual_q),
        "e5": normalize_rows(e5_q),
    }

    hits = {name: 0 for name in matrices}
    query_artifacts = []
    for qi, query in enumerate(queries):
        answer_ids = [p["id"] for p in paragraphs if query["answer_phrase"] in p["text"]]
        if not answer_ids:
            raise RuntimeError(f"фраза не найдена в корпусе: {query['answer_phrase']}")
        answer_id = answer_ids[0]
        top = {}
        for name, matrix in matrices.items():
            scores = matrix @ query_matrices[name][qi]
            top[name] = [int(i) for i in np.argsort(-scores)[:K]]
            if answer_id in top[name]:
                hits[name] += 1
        query_artifacts.append(
            {
                "query": query["query"],
                "answer_phrase": query["answer_phrase"],
                "answer_id": answer_id,
                "top": top,
            }
        )

    artifact = {
        "k": K,
        "n_paragraphs": len(paragraphs),
        "queries": query_artifacts,
        "recall_at_k": {name: round(hits[name] / len(queries), 3) for name in matrices},
    }
    log(f"recall@5: {artifact['recall_at_k']}")

    del model
    gc.collect()
    return artifact


class SearchIndex:
    """Косинусный поиск по абзацам: encode_query переводит строки в матрицу векторов."""

    def __init__(self, paragraphs: list[dict], vectors: np.ndarray, encode_query):
        self.paragraphs = paragraphs
        self.vectors = normalize_rows(np.asarray(vectors, dtype=np.float32))
        self.encode_query = encode_query

    def search(self, query: str, k: int = K) -> list[int]:
        if not 1 <= k <= len(self.paragraphs):
            raise ValueError("k должен быть от 1 до числа абзацев")
        query_vector = normalize_rows(
            np.asarray(self.encode_query([query]), dtype=np.float32)
        )[0]
        scores = self.vectors @ query_vector
        # при равных оценках меньший id идет первым, чтобы порядок был воспроизводим
        order = sorted(
            range(len(scores)),
            key=lambda i: (-float(scores[i]), self.paragraphs[i]["id"]),
        )
        return [self.paragraphs[i]["id"] for i in order[:k]]


@lru_cache(maxsize=1)
def get_default_search_index() -> SearchIndex:
    """Индекс e5 по 500 абзацам: строится лениво и кэшируется на процесс."""
    from transformers import AutoModel, AutoTokenizer

    paragraphs = make_paragraphs(read_corpus(), 500)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_PATH)
    model = AutoModel.from_pretrained(ENCODER_PATH).eval()
    vectors = e5_embeddings(
        [p["text"] for p in paragraphs], "passage: ", tokenizer, model
    )
    return SearchIndex(
        paragraphs,
        vectors,
        lambda texts: e5_embeddings(texts, "query: ", tokenizer, model),
    )


def search(query: str, k: int = K, *, index=None) -> list[int]:
    """Поиск по абзацам: по умолчанию e5-индекс по первым 500 абзацам."""
    if index is None:
        index = get_default_search_index()
    return index.search(query, k)


# --------------------------------------------------------------------------- part 4: attention

def tokenize_with_spans(tokenizer, text: str):
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], enc["offset_mapping"]


def span_positions(offsets, text: str, word: str) -> list[int]:
    start = text.find(word)
    if start < 0:
        raise ValueError(f"нет слова {word!r} в предложении")
    end = start + len(word)
    return [i for i, (s, e) in enumerate(offsets) if e > start and s < end]


def run_attention_map(tokenizer, model) -> dict:
    import torch
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids, offsets = tokenize_with_spans(tokenizer, SENTENCE)
    pronoun_pos = span_positions(offsets, SENTENCE, "его")
    antecedent_pos = span_positions(offsets, SENTENCE, "пациента")

    with torch.inference_mode():
        out = model(input_ids=torch.tensor([ids], dtype=torch.long),
                    output_attentions=True)
    attentions = out.attentions
    rows = torch.stack([a[0, :, pronoun_pos[-1], :].float() for a in attentions])
    share = rows[:, :, antecedent_pos].sum(-1)
    best = int(share.argmax())
    best_layer, best_head = divmod(best, share.shape[1])
    weights = rows[best_layer, best_head].tolist()

    artifact = {
        "sentence": SENTENCE,
        "tokens": [tokenizer.decode([token_id]) for token_id in ids],
        "pronoun_pos": pronoun_pos,
        "antecedent_pos": antecedent_pos,
        "best_layer": best_layer,
        "best_head": best_head,
        "weights": weights,
        "share_on_antecedent": float(sum(weights[i] for i in antecedent_pos)),
    }
    log(
        f"внимание: лучшая голова слой {best_layer}, голова {best_head}, "
        f"доля на антецедент {artifact['share_on_antecedent']:.4f}"
    )

    labels = artifact["tokens"]
    colors = [
        "#c0392b" if i in antecedent_pos else "#2471a3" if i in pronoun_pos else "#666666"
        for i in range(len(labels))
    ]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(range(len(labels)), weights, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=9)
    ax.set_ylabel("вес внимания")
    ax.set_title(
        f"«его» смотрит на «пациента»: слой {best_layer}, голова {best_head}, "
        f"доля {artifact['share_on_antecedent']:.3f}"
    )
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "attention_map.png", dpi=150)
    plt.close(fig)

    return artifact


def run_dilution(tokenizer, model, words: list[str], fast: bool) -> list[dict]:
    import torch

    lengths = (64, 256, 768) if fast else (128, 512, 1024)
    prefix = tokenizer(INSTRUCTION + "\n", add_special_tokens=False)["input_ids"]
    filler_ids = tokenizer(
        " ".join(words[20000:30000]), add_special_tokens=False
    )["input_ids"]

    rows = []
    for context_len in lengths:
        ids = prefix + filler_ids[: context_len - len(prefix)]
        with torch.inference_mode():
            out = model(input_ids=torch.tensor([ids], dtype=torch.long),
                        output_attentions=True)
        # среднее по слоям и головам, строка последнего токена
        row = None
        for attention in out.attentions:
            part = attention[0, :, -1, :].float().mean(0)
            row = part.clone() if row is None else row + part
        row = row / len(out.attentions)
        row = row.tolist()
        del out
        gc.collect()

        instruction_len = len(prefix) - 1  # без первого токена
        share = sum(row[1:len(prefix)])
        sink = row[0]
        uniform = instruction_len / len(ids)
        rows.append(
            {
                "context_len": len(ids),
                "instruction_len": instruction_len,
                "share_on_instruction": share,
                "sink_share": sink,
                "uniform_share": uniform,
            }
        )
        log(
            f"размывание: {len(ids)} токенов, на инструкцию {share:.5f} "
            f"(равномерно {uniform:.5f}), сток {sink:.5f}"
        )
    return rows


def write_dilution_csv(rows: list[dict]) -> None:
    path = ARTIFACTS / "dilution.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "context_len",
                "instruction_len",
                "share_on_instruction",
                "sink_share",
                "uniform_share",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (f"{value:.5f}" if isinstance(value, float) else value)
                    for key, value in row.items()
                }
            )


# --------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = parser.parse_args()

    fast = args.fast
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch_threads = max(1, os.cpu_count() or 1)
    try:
        import torch

        torch.set_num_threads(torch_threads)
    except Exception:
        pass

    started = time.time()
    text = read_corpus()
    log(f"корпус: {len(text)} символов, режим {'--fast' if fast else 'полный'}")

    log("--- часть 1: BPE")
    bpe, words = run_bpe(text, fast)
    dump_json(ARTIFACTS / "bpe.json", bpe)

    log("--- часть 2: токенизатор и бюджет контекста")
    tokens_per_word = run_tokens_per_word(text, words)
    dump_json(ARTIFACTS / "tokens_per_word.json", tokens_per_word)

    log("--- часть 3: абзацы, векторы и поиск")
    paragraphs = make_paragraphs(text, 60 if fast else 500)
    dump_json(ARTIFACTS / "paragraphs.json", paragraphs)
    log(f"абзацев: {len(paragraphs)}")
    search = run_search(paragraphs)
    dump_json(ARTIFACTS / "search.json", search)

    log("--- часть 4: внимание")
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        MODEL_PATH, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    tokenizer = get_tokenizer()
    attention_map = run_attention_map(tokenizer, model)
    dump_json(ARTIFACTS / "attention_map.json", attention_map)
    dilution = run_dilution(tokenizer, model, words, fast)
    write_dilution_csv(dilution)

    log(f"готово за {(time.time() - started) / 60:.1f} минут")
    log(f"артефакты: {ARTIFACTS}")


if __name__ == "__main__":
    main()
