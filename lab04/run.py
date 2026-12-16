"""Лабораторная 4. Оценка zero-shot, few-shot и LoRA-адаптера.

Запуск из любой папки:
    python lab04/run.py            # полный прогон, 1000 тестовых примеров
    python lab04/run.py --fast     # быстрый прогон для CI, 24 примера
    python lab04/run.py --data georeview   # локальный датасет (или LAB_DATA)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import common  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Лабораторная 4: три режима классификации отзывов")
    parser.add_argument("--fast", action="store_true", help="24 тестовых примера вместо 1000")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="папка с датасетом, сохранённым через save_to_disk (или переменная LAB_DATA)",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="размер батча генерации")
    args = parser.parse_args()

    torch.manual_seed(common.SEED)
    device = common.select_device()
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))

    dataset = common.load_data(args.data)
    selected = common.select_data(dataset, fast=args.fast, seed=common.SEED)
    examples = selected["test"]
    few_shot = selected["few_shot"]

    print(
        f"Устройство: {device}; тест: {len(examples)} примеров; "
        f"классы: {selected['class_counts']}",
        flush=True,
    )

    tokenizer = common.load_tokenizer()
    base_model = common.load_base_model(device=device)

    raw_by_mode = {}
    pred_by_mode = {}
    modes = {}

    for mode, shots in (("zero_shot", None), ("few_shot", few_shot)):
        print(f"Режим {mode}...", flush=True)
        metrics, result = common.evaluate_mode(
            base_model,
            tokenizer,
            examples,
            few_shot_examples=shots,
            device=device,
            batch_size=args.batch_size,
        )
        modes[mode] = metrics
        raw_by_mode[mode] = result["raw"]
        pred_by_mode[mode] = result["predictions"]
        print(
            f"  accuracy={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f} "
            f"mae={metrics['mae_stars']} invalid={metrics['invalid']}",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    adapter_dir = common.ADAPTER_DIR
    adapter_available = (adapter_dir / "adapter_config.json").is_file()
    note = None
    if adapter_available:
        print("Режим adapter...", flush=True)
        model = common.load_adapter_model(base_model, adapter_dir)
        model.eval()
        metrics, result = common.evaluate_mode(
            model,
            tokenizer,
            examples,
            few_shot_examples=None,
            device=device,
            batch_size=args.batch_size,
        )
        modes["adapter"] = metrics
        raw_by_mode["adapter"] = result["raw"]
        pred_by_mode["adapter"] = result["predictions"]
        print(
            f"  accuracy={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f} "
            f"mae={metrics['mae_stars']} invalid={metrics['invalid']}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        note = (
            "Адаптер не найден в lab04/artifacts/adapter/: выполнены только "
            "zero_shot и few_shot. Запустите train.ipynb, чтобы получить адаптер."
        )
        raw_by_mode["adapter"] = [""] * len(examples)
        pred_by_mode["adapter"] = [None] * len(examples)
        print(note, flush=True)

    del base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    common.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    common.save_predictions_csv(
        common.ARTIFACTS / "predictions.csv",
        examples,
        raw_by_mode,
        pred_by_mode,
        set(modes),
    )

    metrics_doc = {
        "model": common.MODEL_NAME,
        "dataset": common.DATASET_NAME,
        "n_test": len(examples),
        "fast": bool(args.fast),
        "device": str(device),
        "class_counts": selected["class_counts"],
        "few_shot_examples": few_shot,
        "modes": modes,
    }
    if note:
        metrics_doc["note"] = note
    common.save_json(common.ARTIFACTS / "metrics.json", metrics_doc)
    print(f"Готово: {common.ARTIFACTS / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
