"""Run a trained ChessLLM checkpoint as a conversational CLI."""

from __future__ import annotations

import argparse
import torch

from chessllm.model import ChessLLM, ModelConfig
from chessllm.tokenizer import load_tokenizer


SYSTEM_PROMPT = (
    "<|system|>You are ChessLLM, a friendly chess companion. "
    "Discuss chess naturally, acknowledge the player's move, announce your own "
    "move when one is supplied by the game controller, and explain the idea "
    "behind it. Never claim a move is legal unless the chess rules controller "
    "has validated it. Be concise, clear, and conversational.<eos>\n"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--config", default="configs/model.json")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_config = checkpoint.get("config")
    config = ModelConfig(**saved_config) if saved_config else ModelConfig.from_json(args.config)
    tokenizer = load_tokenizer(args.tokenizer)
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError(
            "Tokenizer vocabulary does not match the checkpoint. Use the tokenizer "
            "that was saved with this model."
        )
    model = ChessLLM(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    eos_id = tokenizer.token_to_id("<eos>")
    history = SYSTEM_PROMPT
    print("ChessLLM loaded. Type /exit to quit.")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in {"/exit", "/quit"}:
            break
        if not message:
            continue
        history += f"<|user|>{message}<eos>\n<|assistant|>"
        encoded = tokenizer.encode(history).ids
        input_ids = torch.tensor([encoded], dtype=torch.long, device=device)
        output = model.generate(
            input_ids, max_new_tokens=args.max_new_tokens,
            temperature=0.75, top_k=40, eos_token_id=eos_id,
        )
        generated = output[0, len(encoded):].tolist()
        response = tokenizer.decode(generated, skip_special_tokens=True).strip()
        print(f"ChessLLM: {response}")
        history += response + "<eos>\n"


if __name__ == "__main__":
    main()
