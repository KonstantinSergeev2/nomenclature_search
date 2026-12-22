from pathlib import Path
from time import perf_counter
import argparse

import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer import losses
from sentence_transformers.sentence_transformer.training_args import BatchSamplers


project_dir = Path(__file__).resolve().parent.parent
base_model = "intfloat/multilingual-e5-small"
product_name = "Полное наименование МТР"
replacement_name = "Замены"


def main():
    parser = argparse.ArgumentParser(description="Дообучение модели поиска труб")
    parser.add_argument("--pairs", type=Path, default=project_dir / "data" / "finetuning_pairs.csv")
    parser.add_argument("--output", type=Path, default=project_dir / "models" / "e5-pipes-retrained")
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Модель не перезаписана: {args.output}")
    if not torch.cuda.is_available():
        raise RuntimeError("Для повторения этого обучения нужна NVIDIA GPU с CUDA")

    data = pd.read_csv(args.pairs, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if len(data) < 2:
        raise ValueError("Для обучения нужно не менее двух пар")

    dataset = Dataset.from_dict({
        "query": ["query: " + text for text in data[product_name]],
        "passage": ["passage: " + text for text in data[replacement_name]],
    })
    model = SentenceTransformer(base_model, device="cuda")
    arguments = SentenceTransformerTrainingArguments(
        output_dir=str(args.output),
        num_train_epochs=2,
        per_device_train_batch_size=8,
        learning_rate=2e-5,
        warmup_steps=0.1,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=arguments,
        train_dataset=dataset,
        loss=losses.MultipleNegativesRankingLoss(model),
    )

    print(f"Модель: {base_model}; пар: {len(data)}; устройство: {torch.cuda.get_device_name(0)}")
    start = perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    model.save_pretrained(str(args.output))
    print(f"Обучение: {perf_counter() - start:.1f} с; модель: {args.output}")


if __name__ == "__main__":
    main()
