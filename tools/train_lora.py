"""Train Qwen3 LoRA with assistant-only labels and export the merged HF checkpoint."""

import argparse
import json
from pathlib import Path

from tools.dataset import read_jsonl
from workbench.contract import TOOLS


def training_turns(rows, tokenizer, max_length):
    examples = []
    template_options = {"tokenize": False, "tools": TOOLS, "enable_thinking": False}
    for row in rows:
        messages = row["messages"]
        for index, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            prompt = tokenizer.apply_chat_template(
                messages[:index], add_generation_prompt=True, **template_options
            )
            full = tokenizer.apply_chat_template(
                messages[:index + 1], add_generation_prompt=False, **template_options
            ).removesuffix("\n")
            if not full.startswith(prompt):
                raise ValueError(f"{row['id']}: Qwen3 템플릿의 학습 경계가 일치하지 않습니다.")

            encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
            tokens = encoded["input_ids"]
            if len(tokens) > max_length:
                raise ValueError(f"{row['id']}: {len(tokens)}토큰이 --max-length {max_length}를 넘었습니다.")

            labels = [
                token if end > len(prompt) else -100
                for token, (_, end) in zip(tokens, encoded["offset_mapping"], strict=True)
            ]
            if not any(label != -100 for label in labels) or labels[-1] != tokenizer.eos_token_id:
                raise ValueError(f"{row['id']}: assistant 학습 토큰 또는 종료 토큰이 없습니다.")
            examples.append({"input_ids": tokens, "labels": labels})
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--train", type=Path, default=Path("data/generated/train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("runs/training"))
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.lr, args.rank, args.batch_size, args.accumulation, args.max_length) <= 0:
        parser.error("학습 매개변수는 양수여야 합니다.")
    rows = read_jsonl(args.train)
    if not rows:
        parser.error("학습 데이터가 비어 있습니다.")

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        parser.error("CUDA GPU를 사용할 수 없습니다. 데스크톱은 CUDA PyTorch를, Colab은 GPU 런타임을 확인하세요.")
    set_seed(args.seed)
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.base, use_fast=True)
    if not tokenizer.is_fast or tokenizer.pad_token_id is None:
        parser.error("공식 Qwen3 fast tokenizer 및 padding token이 필요합니다.")
    examples = training_turns(rows, tokenizer, args.max_length)

    def collate(items):
        max_length = max(len(item["input_ids"]) for item in items)
        padded_length = (max_length + 7) // 8 * 8
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for item in items:
            length = len(item["input_ids"])
            padding = padded_length - length
            batch["input_ids"].append(item["input_ids"] + [tokenizer.pad_token_id] * padding)
            batch["attention_mask"].append([1] * length + [0] * padding)
            batch["labels"].append(item["labels"] + [-100] * padding)
        return {key: torch.tensor(values, dtype=torch.long) for key, values in batch.items()}

    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype)
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        warmup_ratio=0.05,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=examples, data_collator=collate)
    torch.cuda.reset_peak_memory_stats()
    outcome = trainer.train()
    peak_allocated_bytes = torch.cuda.max_memory_allocated()
    adapter_dir = args.out / "adapter"
    merged_dir = args.out / "merged-hf"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    model.eval()
    merged = model.merge_and_unload(safe_merge=True)
    merged.config.use_cache = True
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "parameters": vars(args),
        "conversations": len(rows),
        "assistant_turns": len(examples),
        "max_input_tokens": max(len(row["input_ids"]) for row in examples),
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "training_peak_cuda_allocated_bytes": peak_allocated_bytes,
        "torch": torch.__version__,
        "dtype": str(dtype),
        "metrics": outcome.metrics,
        "loss_history": trainer.state.log_history,
    }
    (args.out / "training.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"LoRA: {adapter_dir} / merged: {merged_dir}")


if __name__ == "__main__":
    main()
