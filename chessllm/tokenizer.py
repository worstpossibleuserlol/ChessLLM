"""Tokenizer training and loading helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


SPECIAL_TOKENS = [
    "<pad>", "<bos>", "<eos>", "<unk>",
    "<|user|>", "<|assistant|>", "<|system|>",
]


def _new_bpe_tokenizer(vocab_size: int) -> tuple[Tokenizer, trainers.BpeTrainer]:
    if vocab_size < 512:
        raise ValueError("vocab_size must be at least 512 for byte-level tokenization")
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    return tokenizer, trainer


def _pad_vocabulary(tokenizer: Tokenizer, vocab_size: int) -> None:
    """Reserve unused special-token IDs so model and tokenizer sizes stay aligned."""
    current_size = tokenizer.get_vocab_size()
    if current_size > vocab_size:
        raise ValueError(
            f"Tokenizer produced {current_size} tokens, more than the requested {vocab_size}."
        )
    unused_tokens = [
        f"<|unused_vocab_{index:05d}|>"
        for index in range(vocab_size - current_size)
    ]
    if unused_tokens:
        tokenizer.add_special_tokens(unused_tokens)
    if tokenizer.get_vocab_size() != vocab_size:
        raise RuntimeError("Could not align tokenizer vocabulary to the requested size.")


def _save(tokenizer: Tokenizer, output_path: str) -> Tokenizer:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))
    return tokenizer


def train_tokenizer(
    text_files: list[str], output_path: str, vocab_size: int = 16384
) -> Tokenizer:
    """Train a tokenizer from ordinary UTF-8 text files."""
    if not text_files:
        raise ValueError("Provide at least one training text file")
    tokenizer, trainer = _new_bpe_tokenizer(vocab_size)
    tokenizer.train(text_files, trainer)
    _pad_vocabulary(tokenizer, vocab_size)
    return _save(tokenizer, output_path)


def train_tokenizer_from_jsonl(
    jsonl_path: str, output_path: str, vocab_size: int = 16384
) -> Tokenizer:
    """Train directly from JSONL records with a non-empty 'text' field."""
    source_path = Path(jsonl_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Training data not found: {source_path}")

    def text_records() -> Iterator[str]:
        with source_path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Line {line_number}: invalid JSON: {exc.msg}"
                    ) from exc
                text = record.get("text") if isinstance(record, dict) else None
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"Line {line_number}: expected a non-empty 'text' string"
                    )
                yield text

    tokenizer, trainer = _new_bpe_tokenizer(vocab_size)
    tokenizer.train_from_iterator(text_records(), trainer=trainer)
    _pad_vocabulary(tokenizer, vocab_size)
    return _save(tokenizer, output_path)


def load_tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(str(path))
