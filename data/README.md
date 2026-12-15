# Training data

Training records are JSON Lines. Each line must be a JSON object with a non-empty
`text` field:

```json
{"text":"<|user|>I played e4.\n<|assistant|>A classic king's pawn opening! It takes space in the center."}
```

Keep source, license, and collection notes for every dataset. Use only data you
have permission to use. Do not commit large raw datasets or trained weights to
Git; the repository ignores those directories and artifact formats.

The first training run should use a small, curated, high-quality conversational
dataset. A model trained from random initialization will not become a capable
chess assistant from a tiny sample. Evaluate on held-out conversations and
legal-move tasks before describing it as useful or accurate.
