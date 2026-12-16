"""Общие функции лабораторной 4: данные, промпты, генерация и обучение LoRA."""

from __future__ import annotations

import csv
import json
import os
import random
import re
import time
from pathlib import Path

import psutil
import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
ADAPTER_DIR = ARTIFACTS / "adapter"

MODEL_NAME = "Qwen/Qwen3-0.6B"
DATASET_NAME = "mteb/GeoreviewClassification"
HF_MODEL = "Qwen/Qwen3-0.6B"

CLASSES = [1, 2, 3, 4, 5]
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

SEED = 0
TRAIN_PER_CLASS = 1000
MAX_LEN = 256
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LR = 2e-4
BATCH = 8
EPOCHS = 1
MAX_NEW_TOKENS = 3

SYSTEM_PROMPT = (
    "Оцени отзыв об организации по шкале от 1 до 5: 1 — очень плохо, 2 — плохо, "
    "3 — нейтрально, 4 — хорошо, 5 — отлично. Ответь одной цифрой от 1 до 5."
)


def user_content(text: str) -> str:
    return f"Отзыв:\n{text.strip()}\n\nОценка (одна цифра от 1 до 5):"


def build_messages(text: str, few_shot_examples=None):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example in few_shot_examples or []:
        messages.append({"role": "user", "content": user_content(example["text"])})
        messages.append({"role": "assistant", "content": str(example["label"])})
    messages.append({"role": "user", "content": user_content(text)})
    return messages


def render_prompt(tokenizer, text: str, few_shot_examples=None) -> str:
    return tokenizer.apply_chat_template(
        build_messages(text, few_shot_examples),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def parse_prediction(raw: str):
    """Возвращает первую цифру 1–5 из ответа или None, если её нет."""
    match = re.search(r"[1-5]", raw or "")
    return int(match.group(0)) if match else None


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def model_dtype(device: torch.device) -> torch.dtype:
    # На Turing (GTX 1660 Ti) cuBLAS FP16 в этом окружении в разы медленнее
    # FP32, поэтому там используем float32. На Ampere+ доступен bfloat16.
    if device.type == "cuda":
        major = torch.cuda.get_device_capability(device)[0]
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    return torch.float32


def resolve_model_name(name: str | None = None) -> str:
    return name or os.environ.get("LAB_MODEL") or MODEL_NAME


def resolve_data_path(path: str | Path | None = None):
    value = path or os.environ.get("LAB_DATA")
    return Path(value).expanduser() if value else None


def load_data(path: str | Path | None = None):
    data_path = resolve_data_path(path)
    if data_path is not None:
        return load_from_disk(str(data_path))
    return load_dataset(DATASET_NAME)


def select_data(dataset, fast: bool = False, seed: int = SEED):
    """Детерминированно выбирает train (по 1000 на класс), few-shot и test."""
    rng = random.Random(seed)
    train_labels = dataset["train"]["label"]
    train_texts = dataset["train"]["text"]

    by_class = {label: [] for label in range(5)}
    for index, label in enumerate(train_labels):
        by_class[int(label)].append(index)

    train_indices = []
    for label in range(5):
        indices = list(by_class[label])
        rng.shuffle(indices)
        train_indices.extend(indices[:TRAIN_PER_CLASS])
    rng.shuffle(train_indices)

    train_examples = [
        {"text": train_texts[i], "label": int(train_labels[i]) + 1}
        for i in train_indices
    ]

    val_labels = dataset["validation"]["label"]
    val_texts = dataset["validation"]["text"]
    few_shot_examples = []
    for label in range(5):
        candidates = [
            i
            for i, value in enumerate(val_labels)
            if int(value) == label and 60 <= len(val_texts[i].strip()) <= 400
        ]
        index = min(candidates, key=lambda i: (len(val_texts[i]), i))
        few_shot_examples.append(
            {"text": val_texts[index].strip(), "label": int(val_labels[index]) + 1}
        )

    n_test = 24 if fast else 1000
    test_examples = [
        {"text": dataset["test"]["text"][i], "label": int(dataset["test"]["label"][i]) + 1}
        for i in range(n_test)
    ]

    class_counts = {str(c): sum(1 for e in test_examples if e["label"] == c) for c in CLASSES}
    return {
        "train": train_examples,
        "few_shot": few_shot_examples,
        "test": test_examples,
        "class_counts": class_counts,
    }


def load_tokenizer(model_name: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_name(model_name))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(
    model_name: str | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
):
    device = device or select_device()
    name = resolve_model_name(model_name)
    dtype = dtype or model_dtype(device)
    kwargs = {"dtype": dtype}
    try:
        model = AutoModelForCausalLM.from_pretrained(name, use_kernels=False, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model = model.to(device)
    return model


def peak_process_memory_gb() -> float:
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", getattr(info, "rss", 0)) / 1e9


class DeviceMemoryTracker:
    """Пиковая память CUDA или процесса для одного участка работы."""

    def __init__(self, device: torch.device):
        self.device = device
        self.peak_gb = 0.0

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        return self

    def __exit__(self, *exc):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            self.peak_gb = torch.cuda.max_memory_allocated(self.device) / 1e9
        else:
            self.peak_gb = peak_process_memory_gb()
        return False


def prompts_for_examples(tokenizer, examples, few_shot_examples=None):
    return [render_prompt(tokenizer, example["text"], few_shot_examples) for example in examples]


def prompt_token_lengths(tokenizer, prompts):
    return [len(tokenizer.encode(prompt, add_special_tokens=False)) for prompt in prompts]


@torch.inference_mode()
def generate_raw_answers(
    model,
    tokenizer,
    examples,
    few_shot_examples=None,
    device: torch.device | None = None,
    batch_size: int | None = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
):
    """Жадная генерация до 3 токенов для списка примеров."""
    device = device or next(model.parameters()).device
    if batch_size is None:
        batch_size = 8 if device.type == "cuda" else 4

    prompts = prompts_for_examples(tokenizer, examples, few_shot_examples)
    lengths = prompt_token_lengths(tokenizer, prompts)
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    raws = []
    with DeviceMemoryTracker(device) as memory:
        started = time.perf_counter()
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(device)
            output = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )
            generated = output[:, encoded["input_ids"].shape[1]:]
            raws.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started

    predictions = [parse_prediction(raw) for raw in raws]
    sec_per_example = elapsed / max(1, len(examples))
    return {
        "raw": raws,
        "predictions": predictions,
        "prompt_tokens": sum(lengths) / max(1, len(lengths)),
        "sec_per_example": max(sec_per_example, 1e-6),
        "peak_memory_gb": memory.peak_gb,
    }


def classification_metrics(labels, predictions):
    n = len(labels)
    accuracy = sum(1 for y, p in zip(labels, predictions) if p == y) / n if n else 0.0
    f1_per_class = {}
    for cls in CLASSES:
        tp = sum(1 for y, p in zip(labels, predictions) if y == cls and p == cls)
        fp = sum(1 for y, p in zip(labels, predictions) if y != cls and p == cls)
        fn = sum(1 for y, p in zip(labels, predictions) if y == cls and p != cls)
        denominator = 2 * tp + fp + fn
        f1_per_class[str(cls)] = 2 * tp / denominator if denominator else 0.0
    f1_macro = sum(f1_per_class.values()) / len(CLASSES)
    valid = [(y, p) for y, p in zip(labels, predictions) if p is not None]
    mae = sum(abs(y - p) for y, p in valid) / len(valid) if valid else None
    invalid = n - len(valid)
    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_per_class": f1_per_class,
        "mae_stars": mae,
        "invalid": invalid,
    }


def evaluate_mode(
    model,
    tokenizer,
    examples,
    few_shot_examples=None,
    device: torch.device | None = None,
    batch_size: int | None = None,
):
    result = generate_raw_answers(
        model,
        tokenizer,
        examples,
        few_shot_examples=few_shot_examples,
        device=device,
        batch_size=batch_size,
    )
    labels = [example["label"] for example in examples]
    metrics = classification_metrics(labels, result["predictions"])
    metrics["invalid"] = int(metrics["invalid"])
    metrics["prompt_tokens"] = round(result["prompt_tokens"], 1)
    metrics["sec_per_example"] = round(result["sec_per_example"], 4)
    metrics["peak_memory_gb"] = round(result["peak_memory_gb"], 3)
    for key in ("accuracy", "f1_macro", "mae_stars"):
        if metrics[key] is not None:
            metrics[key] = round(metrics[key], 4)
    metrics["f1_per_class"] = {
        key: round(value, 4) for key, value in metrics["f1_per_class"].items()
    }
    return metrics, result


def _encode_training_example(tokenizer, text: str, label: int, max_len: int = MAX_LEN):
    """Токенизирует диалог; метки промпта заменены на -100."""
    answer_ids = tokenizer.encode(f"{int(label)}<|im_end|>\n", add_special_tokens=False)
    budget = max_len - len(answer_ids)
    if budget <= 0:
        raise ValueError("max_len слишком мал для ответа")

    review = str(text).strip()
    while True:
        prompt = render_prompt(tokenizer, review)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) <= budget:
            break
        overflow = len(prompt_ids) - budget
        cut = max(64, overflow * 4 + 32)
        if len(review) > cut + 40:
            keep_head = (len(review) - cut) * 2 // 3
            keep_tail = len(review) - cut - keep_head
            review = review[:keep_head].rstrip() + " … " + review[-keep_tail:].lstrip()
        else:
            new_length = len(review) // 2
            review = review[:new_length] if new_length else " "

    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + list(answer_ids)
    return input_ids, labels


def build_training_encodings(tokenizer, train_examples, max_len: int = MAX_LEN):
    encodings = []
    for example in train_examples:
        input_ids, labels = _encode_training_example(
            tokenizer, example["text"], example["label"], max_len=max_len
        )
        encodings.append({"input_ids": input_ids, "labels": labels})
    return encodings


TRAIN_LOGITS_TO_KEEP = 4  # последний токен промпта + digit + <|im_end|> + \n


def make_collate_fn(pad_token_id: int):
    """Левое дополнение: ответ всегда оказывается в конце последовательности."""

    def collate(batch):
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            padding = max_len - len(item["input_ids"])
            input_ids.append([pad_token_id] * padding + item["input_ids"])
            attention_mask.append([0] * padding + [1] * len(item["input_ids"]))
            labels.append([-100] * padding + item["labels"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def training_loss(model, batch):
    """Cross-entropy только по последним токенам ответа.

    logits_to_keep отсекает lm_head для всех токенов промпта: это экономит
    память и время, не меняя loss (проверено сравнением с обычным forward).
    """
    attention_mask = batch["attention_mask"]
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=attention_mask,
        position_ids=position_ids,
        labels=batch["labels"][:, -TRAIN_LOGITS_TO_KEEP:],
        logits_to_keep=TRAIN_LOGITS_TO_KEEP,
    )
    return outputs.loss


def build_lora_model(base_model):
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
    )
    return get_peft_model(base_model, config)


def load_adapter_model(base_model, adapter_dir: str | Path = ADAPTER_DIR):
    return PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)


def save_json(path: str | Path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_train_log(path: str | Path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["step", "loss"])
        for step, loss in rows:
            writer.writerow([step, f"{loss:.6f}"])


def save_predictions_csv(path: str | Path, examples, raw_by_mode, pred_by_mode, modes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["idx", "label"]
    for mode in ("zero_shot", "few_shot", "adapter"):
        fields.append(mode)
    for mode in ("zero_shot", "few_shot", "adapter"):
        fields.append(f"raw_{mode}")
    with open(path, "w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for index, example in enumerate(examples):
            row = {"idx": index, "label": example["label"]}
            for mode in ("zero_shot", "few_shot", "adapter"):
                if mode in modes:
                    prediction = pred_by_mode[mode][index]
                    row[mode] = "" if prediction is None else prediction
                    row[f"raw_{mode}"] = raw_by_mode[mode][index]
                else:
                    row[mode] = ""
                    row[f"raw_{mode}"] = ""
            writer.writerow(row)


def save_loss_plot(path: str | Path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [step for step, _ in rows]
    losses = [loss for _, loss in rows]
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(steps, losses, color="#2563eb", linewidth=1.8)
    axis.set_xlabel("Шаг")
    axis.set_ylabel("Cross-entropy loss")
    axis.set_title("Кривая обучения LoRA-адаптера")
    axis.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_adapter(
    tokenizer,
    prebuilt_model=None,
    micro_batch: int = 4,
    log_every: int = 25,
    max_len: int = MAX_LEN,
    device: torch.device | None = None,
    data=None,
    progress=print,
    max_steps: int | None = None,
):
    """Одна эпоха LoRA на 5000 примерах; возвращает модель, конфиг и лог лосса."""
    device = device or select_device()
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    if data is None:
        data = select_data(load_data(), fast=False, seed=SEED)
    train_examples = data["train"]
    few_shot_examples = data["few_shot"]
    test_examples = data["test"]
    class_counts = data["class_counts"]
    assert len(train_examples) == 5000, len(train_examples)

    progress("Токенизация 5000 обучающих примеров...")
    encodings = build_training_encodings(tokenizer, train_examples, max_len=max_len)
    input_lengths = [len(item["input_ids"]) for item in encodings]
    progress(
        f"Готово: средняя длина {sum(input_lengths) / len(input_lengths):.1f}, "
        f"максимум {max(input_lengths)} токенов (лимит {max_len})"
    )

    train_dtype = model_dtype(device)
    if prebuilt_model is None:
        base = load_base_model(device=device, dtype=train_dtype)
        model = build_lora_model(base)
    else:
        model = prebuilt_model

    model.config.use_cache = False
    use_gradient_checkpointing = device.type in ("cuda", "mps")
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    total_params = all_params - trainable_params
    trainable_pct = 100.0 * trainable_params / total_params
    progress(
        f"Обучаемых параметров: {trainable_params:,} из {total_params:,} "
        f"({trainable_pct:.4f}%)"
    )

    batch_size = BATCH
    if batch_size % micro_batch != 0:
        raise ValueError("BATCH должен делиться на micro_batch")
    grad_accum = batch_size // micro_batch
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=0.01,
    )
    collate = make_collate_fn(tokenizer.pad_token_id)
    generator = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(encodings), generator=generator).tolist()
    steps = len(encodings) // batch_size
    assert steps * batch_size == len(encodings), (steps, batch_size, len(encodings))
    if max_steps is not None:
        steps = min(steps, max_steps)

    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    log_rows = []
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    window_losses = []
    processed = 0

    for step in range(1, steps + 1):
        batch_indices = order[processed:processed + batch_size]
        processed += batch_size
        step_loss = 0.0

        for micro_start in range(0, batch_size, micro_batch):
            micro_indices = batch_indices[micro_start:micro_start + micro_batch]
            batch = collate([encodings[i] for i in micro_indices])
            batch = {key: value.to(device) for key, value in batch.items()}
            raw_loss = training_loss(model, batch)
            (raw_loss / grad_accum).backward()
            step_loss += float(raw_loss.detach().item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        window_losses.append(step_loss)

        if step == 1 or step % log_every == 0:
            logged_loss = window_losses[-1] if step == 1 else sum(window_losses) / len(window_losses)
            log_rows.append((step, logged_loss))
            if step == 1 or step % (log_every * 5) == 0 or step == steps:
                progress(f"шаг {step:3d}/{steps}: loss={logged_loss:.4f}")
            if step != 1 and step % log_every == 0:
                window_losses = []

        if device.type == "cuda" and step % 100 == 0:
            torch.cuda.synchronize(device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_memory_gb = torch.cuda.max_memory_allocated(device) / 1e9
    else:
        peak_memory_gb = peak_process_memory_gb()
    train_minutes = (time.perf_counter() - started) / 60.0

    dtype_name = str(train_dtype).replace("torch.", "")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR), safe_serialization=True)
    save_train_log(ARTIFACTS / "train_log.csv", log_rows)
    save_loss_plot(ARTIFACTS / "train_loss.png", log_rows)
    train_config = {
        "model": MODEL_NAME,
        "dataset": DATASET_NAME,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "target_modules": TARGET_MODULES,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": round(trainable_pct, 4),
        "train_examples": len(train_examples),
        "epochs": EPOCHS,
        "steps": steps,
        "batch": batch_size,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "lr": LR,
        "max_len": max_len,
        "gradient_checkpointing": use_gradient_checkpointing,
        "train_minutes": round(train_minutes, 3),
        "peak_memory_gb": round(peak_memory_gb, 3),
        "device": str(device),
        "dtype": dtype_name,
        "seed": SEED,
    }
    save_json(ARTIFACTS / "train_config.json", train_config)
    return {
        "model": model,
        "train_config": train_config,
        "log": log_rows,
        "train_examples": train_examples,
        "few_shot_examples": few_shot_examples,
        "test_examples": test_examples,
        "class_counts": class_counts,
    }
