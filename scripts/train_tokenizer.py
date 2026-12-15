import argparse
from chessllm.tokenizer import train_tokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--data", nargs="+", required=True)
parser.add_argument("--output", default="artifacts/tokenizer.json")
parser.add_argument("--vocab-size", type=int, default=16384)
args = parser.parse_args()
train_tokenizer(args.data, args.output, args.vocab_size)
print(f"Tokenizer saved to {args.output}")
