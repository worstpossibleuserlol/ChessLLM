"""Small, resumable next-token pretraining loop for JSONL text data."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from chessllm.model import ChessLLM, ModelConfig
from chessllm.tokenizer import load_tokenizer, train_tokenizer_from_jsonl


class TokenBlockDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer_path: str, seq_len: int) -> None:
        tokenizer = load_tokenizer(tokenizer_path)
        eos_id = tokenizer.token_to_id("<eos>")
        if eos_id is None:
            raise ValueError("Tokenizer must define <eos>")
        token_ids: list[int] = []
        with Path(jsonl_path).open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                text = record.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Line {line_number}: expected a non-empty 'text' string")
                token_ids.extend(tokenizer.encode(text).ids)
                token_ids.append(eos_id)
        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.seq_len = seq_len
        if len(self.tokens) < seq_len + 1:
            raise ValueError("Not enough tokenized data for one training sequence")

    def __len__(self) -> int:
        return (len(self.tokens) - 1) // self.seq_len

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = index * self.seq_len
        chunk = self.tokens[start : start + self.seq_len + 1]
        return chunk[:-1], chunk[:-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="JSONL file with one {'text': ...} record per line")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--config", default="configs/model.json")
    parser.add_argument("--output", default="checkpoints/chessllm")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    config = ModelConfig.from_json(args.config)
    if not Path(args.tokenizer).exists():
        train_tokenizer_from_jsonl(args.data, args.tokenizer, config.vocab_size)
    tokenizer = load_tokenizer(args.tokenizer)
    actual_vocab_size = tokenizer.get_vocab_size()
    if actual_vocab_size > config.vocab_size:
        raise ValueError(
            f"Tokenizer has {actual_vocab_size} tokens, exceeding the configured "
            f"vocabulary size of {config.vocab_size}."
        )
    # BPE vocab_size is a maximum; small corpora may produce fewer tokens.
    # Match the embedding table to the tokenizer actually saved on disk.
    config.vocab_size = actual_vocab_size
    if args.seq_len < 2 or args.seq_len > config.max_seq_len:
        raise ValueError(f"--seq-len must be between 2 and {config.max_seq_len}")
    if args.steps < 1 or args.batch_size < 1 or args.save_every < 1:
        raise ValueError("--steps, --batch-size, and --save-every must be positive")
    dataset = TokenBlockDataset(args.data, args.tokenizer, args.seq_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    if len(loader) == 0:
        raise ValueError("Dataset is smaller than one batch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChessLLM(config).to(device)
    print(f"Device: {device}")
    print(f"Trainable parameters: {model.parameter_count():,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    step = 0
    model.train()

    while step < args.steps:
        for input_ids, labels in tqdm(loader, desc=f"epoch at step {step}"):
            input_ids, labels = input_ids.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                _, loss = model(input_ids, labels)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("Training loss became non-finite")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            if step % 10 == 0:
                print(f"step={step} loss={loss.item():.4f}")
            if step % args.save_every == 0 or step == args.steps:
                torch.save(
                    {"step": step, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "config": config.__dict__},
                    output / f"step-{step}.pt",
                )
            if step >= args.steps:
                break


if __name__ == "__main__":
    main()
