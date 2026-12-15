# ChessLLM

ChessLLM is an open-source project to build a chess-focused **conversational language model**. Its first model is **ChessLLM-150M**, a decoder-only Transformer with approximately 150 million trainable parameters.

The goal is to make a chess companion that can hold natural dialogue during a game. For example:

> **You:** Pawn to e4!
>
> **ChessLLM:** Very interesting move! Moving the King's Pawn, are we? I'll go Knight to f3, developing my knight and putting pressure on the center!

ChessLLM should learn to discuss positions, recognize chess notation, follow game history, explain plans, and produce expressive move commentary. A separate chess rules/controller layer must validate positions and legal moves; the language model itself is not a chess engine and should not be trusted to guarantee legality or tactical strength.

## Current implementation

- Decoder-only causal Transformer in PyTorch.
- Configured architecture: 12 layers, 14 attention heads, 896 hidden dimensions, 3,712-dimensional feed-forward layers, 16,384-token vocabulary, and 2,048-token context.
- Byte-level BPE tokenizer training.
- JSONL text pretraining pipeline with checkpoint saving.
- Basic local conversational inference CLI.
- Initial model shape, loss, and generation tests.

The configured architecture contains **149,696,256 trainable parameters** (approximately 150M). The name ChessLLM-150M is the rounded model size.

## Repository status

This repository contains the initial model implementation and training scaffold. **No pretrained weights have been created yet.** The model must be trained on a properly licensed, curated dataset before it can provide useful chess dialogue. GGUF export/runtime support and the chess legality/game-controller integration are planned work, not implemented features yet.

## Setup

Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

Install the PyTorch build appropriate for your machine from the official PyTorch installation selector if the default package does not match your CPU/GPU setup.

## Prepare training data

Create a UTF-8 JSONL file with one conversation or training passage per line. Each record must contain a non-empty `text` field:

```json
{"text":"<|user|>I played e4.\n<|assistant|>Very interesting! The King's Pawn opening takes space in the center."}
{"text":"<|user|>Why develop knights early?\n<|assistant|>Knights usually become more active when developed toward the center, where they influence more squares."}
```

Use only data you have permission to use. Keep source and license records for every dataset. Remove duplicates and low-quality or contradictory examples, and split out held-out evaluation data before training. A tiny dataset is not enough to train a capable 150M model from random initialization.

## Train

The tokenizer is created automatically on the first run:

```bash
python -m chessllm.train --data data/processed/train.jsonl --steps 1000
```

Useful options:

- `--batch-size`: sequences per batch (default: 1).
- `--seq-len`: training sequence length (default: 512; maximum is the configured 2,048).
- `--learning-rate`: AdamW learning rate (default: 0.0003).
- `--save-every`: checkpoint interval (default: 250 steps).
- `--output`: checkpoint directory (default: `checkpoints/chessllm`).

Training from random initialization is compute- and data-intensive. The default settings are a smoke-test starting point, not a validated recipe for a production-quality model. A GPU is strongly recommended for meaningful training.

## Chat

After training, run:

```bash
python -m chessllm.chat --checkpoint checkpoints/chessllm/step-1000.pt
```

The current CLI is a basic text-generation demonstration. It does not yet connect to a live chessboard or select/validate moves.

## Tests

```bash
pytest
```

## Planned work

1. Curated chess-dialogue and chess-explanation dataset pipeline with provenance and evaluation splits.
2. Better training: validation loss, learning-rate schedule, gradient accumulation, resume support, and reproducible experiment configs.
3. Structured game-state input and a chess controller that validates every candidate move.
4. Dialogue evaluation for move commentary, continuity, notation, and factual accuracy.
5. GGUF conversion and local inference integration after selecting a compatible export/runtime path.

## License

A project license has not been selected yet. Do not assume the repository's code or datasets are licensed for reuse until a license is added.
