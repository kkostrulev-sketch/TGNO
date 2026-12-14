"""Лабораторная 3. Обучение языковой модели руками.

Запуск: python lab03/run.py, для CI python lab03/run.py --fast.

Скрипт разбивает «Войну и мир» на обучающую и отложенную части 90/10,
кодирует слова BPE-слияниями из лабораторной 2, обучает маленький декодер
с причинной маской и пишет артефакты в lab03/artifacts/.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
BPE = HERE.parent / "lab02" / "artifacts" / "bpe.json"
CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
END_WORD = "</w>"

D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
D_FF = 4 * D_MODEL
CONTEXT = 128
SEED = 0
LR = 1e-3

PROMPT = "князь андрей"
SAMPLE_TEMPERATURE = 0.8
EVAL_WINDOWS = 20


def words(text):
    return WORD_RE.findall(text.lower().replace("ё", "е"))


def load_corpus():
    for path in (HERE / "corpus.txt", HERE.parent / "lab02" / "corpus.txt"):
        if path.is_file():
            return path.read_text(encoding="utf-8-sig")
    with urlopen(CORPUS_URL, timeout=120) as response:
        text = response.read().decode("utf-8-sig")
    (HERE / "corpus.txt").write_text(text, encoding="utf-8")
    return text


def resolve_bpe_path(path):
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    return HERE / path


class BPETokenizer:
    """Применяет слияния из lab02/artifacts/bpe.json по их рангам."""

    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [tuple(pair) for pair in data["merges"]]
        self.ranks = {}
        for rank, pair in enumerate(merges):
            self.ranks.setdefault(pair, rank)

        symbols = {END_WORD, "-"}
        symbols.update(chr(code) for code in range(ord("а"), ord("я") + 1))
        for left, right in self.ranks:
            symbols.update((left, right, left + right))
        self.tokens = sorted(symbols)
        self.ids = {token: index for index, token in enumerate(self.tokens)}

    @lru_cache(maxsize=65536)
    def encode_word(self, word):
        tokens = [*word, END_WORD]
        while len(tokens) > 1:
            pairs = zip(tokens, tokens[1:])
            candidates = [
                (self.ranks[pair], i)
                for i, pair in enumerate(pairs)
                if pair in self.ranks
            ]
            if not candidates:
                break
            _, i = min(candidates)
            tokens[i:i + 2] = [tokens[i] + tokens[i + 1]]
        return tuple(self.ids[token] for token in tokens)

    def encode_words(self, sequence):
        return [index for word in sequence for index in self.encode_word(word)]

    def decode(self, ids):
        return "".join(self.tokens[index] for index in ids).replace(END_WORD, " ").strip()


def prepare_data(tokenizer):
    corpus_words = words(load_corpus())
    split = len(corpus_words) * 9 // 10
    train = torch.tensor(tokenizer.encode_words(corpus_words[:split]), dtype=torch.long)
    val = torch.tensor(tokenizer.encode_words(corpus_words[split:]), dtype=torch.long)
    if min(train.numel(), val.numel()) <= CONTEXT:
        raise ValueError(f"В каждой части корпуса нужно больше {CONTEXT} токенов")
    return train, val


class CausalAttention(nn.Module):
    """Многоголовое внимание с причинной маской, написанное по формуле."""

    def __init__(self, width, n_heads, context):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = width // n_heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.register_buffer(
            "future",
            torch.ones(context, context, dtype=torch.bool).triu(1),
            persistent=False,
        )

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        scores = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5
        scores = scores.masked_fill(self.future[:length, :length], float("-inf"))
        context = F.softmax(scores, dim=-1) @ v
        return self.proj(context.transpose(1, 2).reshape(batch, length, width))


class DecoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.LayerNorm(D_MODEL)
        self.attn = CausalAttention(D_MODEL, N_HEADS, CONTEXT)
        self.ff_norm = nn.LayerNorm(D_MODEL)
        self.ff = nn.Sequential(
            nn.Linear(D_MODEL, D_FF), nn.GELU(), nn.Linear(D_FF, D_MODEL)
        )

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.ff(self.ff_norm(x))


class TinyDecoder(nn.Module):
    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        vocab_size = len(tokenizer.tokens)
        self.token_embedding = nn.Embedding(vocab_size, D_MODEL)
        self.position_embedding = nn.Embedding(CONTEXT, D_MODEL)
        self.blocks = nn.Sequential(*(DecoderBlock() for _ in range(N_LAYERS)))
        self.norm = nn.LayerNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, vocab_size, bias=False)

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        return self.lm_head(self.norm(self.blocks(x)))

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens, temperature=1.0, top_p=None):
        if max_new_tokens < 0 or not temperature >= 0:
            raise ValueError("Число токенов и температура должны быть неотрицательными")
        if top_p is not None and not 0 < top_p <= 1:
            raise ValueError("top_p должно быть в интервале (0, 1]")

        ids = self.tokenizer.encode_words(words(prompt))
        if not ids:
            raise ValueError("В затравке должно быть хотя бы одно русское слово")
        prompt_length = len(ids)
        device = self.token_embedding.weight.device

        for _ in range(max_new_tokens):
            context = torch.tensor([ids[-CONTEXT:]], device=device)
            logits = self(context)[0, -1].cpu()
            if temperature == 0:
                token = logits.argmax().item()
            elif top_p is not None and top_p < 1:
                values, indices = (logits / temperature).sort(descending=True)
                cumulative = values.softmax(dim=0).cumsum(dim=0)
                keep = torch.searchsorted(cumulative, top_p).item() + 1
                choice = torch.multinomial(values[:keep].softmax(dim=0), 1)
                token = indices[choice].item()
            else:
                token = torch.multinomial((logits / temperature).softmax(dim=0), 1).item()
            ids.append(token)

        new_ids = ids[prompt_length:]
        return self.tokenizer.decode(new_ids), new_ids


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def window_loss(model, tokens, starts, offsets):
    windows = tokens[starts[:, None] + offsets].to(model.token_embedding.weight.device)
    logits = model(windows[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), windows[:, 1:].reshape(-1))


@torch.inference_mode()
def evaluate(model, tokens, offsets):
    starts = torch.linspace(
        0, len(tokens) - CONTEXT - 1, EVAL_WINDOWS, dtype=torch.long
    )
    was_training = model.training
    model.eval()
    loss = window_loss(model, tokens, starts, offsets).item()
    model.train(was_training)
    return loss


def train_model(model, train, val, steps, batch, log_every, sample_steps):
    offsets = torch.arange(CONTEXT + 1)
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    rows = []
    samples = []

    def record(step, train_loss):
        val_loss = evaluate(model, val, offsets)
        rows.append((step, train_loss, val_loss))
        print(f"{step:4d}/{steps}: train={train_loss:.4f} val={val_loss:.4f}", flush=True)
        if step in sample_steps:
            model.eval()
            text, _ = model.generate(PROMPT, 60, temperature=SAMPLE_TEMPERATURE)
            samples.append({"step": step, "text": f"{PROMPT} {text}".rstrip()})
            model.train()

    record(0, evaluate(model, train, offsets))
    running_loss = 0.0
    for step in range(1, steps + 1):
        starts = torch.randint(len(train) - CONTEXT, (batch,), generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss = window_loss(model, train, starts, offsets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if step % log_every == 0:
            record(step, running_loss / log_every)
            running_loss = 0.0
    return rows, samples


def first_repeated_four(ids):
    seen = set()
    for start in range(len(ids) - 3):
        four = tuple(ids[start:start + 4])
        if four in seen:
            return start
        seen.add(four)
    return None


def generation_runs(model, max_new_tokens):
    modes = [
        ("greedy", 0.0, None),
        ("t0.7", 0.7, None),
        ("t1.5", 1.5, None),
        ("top_p0.9", 1.0, 0.9),
    ]
    model.eval()
    runs = []
    for name, temperature, top_p in modes:
        text, ids = model.generate(PROMPT, max_new_tokens, temperature, top_p)
        run = {
            "name": name,
            "temperature": temperature,
            "top_p": top_p,
            "text": text,
            "ids": ids,
            "n_tokens": len(ids),
        }
        if name == "greedy":
            run["loop_start"] = first_repeated_four(ids)
        runs.append(run)
    return runs


def save_json(name, data):
    (ARTIFACTS / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description="Лабораторная 3: обучение TinyDecoder")
    parser.add_argument("--fast", action="store_true", help="200 шагов вместо 2000")
    parser.add_argument("--bpe", type=Path, default=BPE, help="путь к слияниям BPE")
    args = parser.parse_args()

    device = select_device()
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.manual_seed(SEED)

    tokenizer = BPETokenizer(resolve_bpe_path(args.bpe))
    train, val = prepare_data(tokenizer)
    model = TinyDecoder(tokenizer).to(device)
    steps, batch, log_every = (200, 16, 25) if args.fast else (2000, 32, 100)
    sample_steps = {0, 50, 100, steps} if args.fast else {0, 100, 500, steps}
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"{device}: {n_params:,} параметров, "
        f"{len(train):,}/{len(val):,} токенов, словарь {len(tokenizer.tokens)}",
        flush=True,
    )

    started = perf_counter()
    rows, samples = train_model(model, train, val, steps, batch, log_every, sample_steps)
    train_minutes = (perf_counter() - started) / 60

    max_new_tokens = 40 if args.fast else 80
    runs = generation_runs(model, max_new_tokens)

    ARTIFACTS.mkdir(exist_ok=True)
    save_json(
        "tiny_config.json",
        {
            "vocab_size": len(tokenizer.tokens),
            "d_model": D_MODEL,
            "n_layers": N_LAYERS,
            "n_heads": N_HEADS,
            "d_ff": D_FF,
            "context": CONTEXT,
            "n_params": n_params,
            "steps": steps,
            "batch": batch,
            "lr": LR,
            "seed": SEED,
            "train_tokens": len(train),
            "val_tokens": len(val),
            "bpe_merges": len(tokenizer.ranks),
            "train_minutes": round(train_minutes, 3),
            "device": str(device),
        },
    )
    save_json(
        "samples.json",
        {"prompt": PROMPT, "temperature": SAMPLE_TEMPERATURE, "samples": samples},
    )
    save_json(
        "generation.json",
        {
            "model": "tiny",
            "prompt": PROMPT,
            "max_new_tokens": max_new_tokens,
            "runs": runs,
        },
    )
    with (ARTIFACTS / "train_curve.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("step", "train_loss", "val_loss"))
        writer.writerows(
            (step, f"{train_loss:.6f}", f"{val_loss:.6f}")
            for step, train_loss, val_loss in rows
        )


if __name__ == "__main__":
    main()
