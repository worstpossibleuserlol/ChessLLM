import torch

from chessllm.model import ChessLLM, ModelConfig


def tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=128, max_seq_len=32, d_model=64,
        n_layers=2, n_heads=4, ffn_dim=128, dropout=0.0,
    )


def test_forward_shapes_and_loss() -> None:
    model = ChessLLM(tiny_config())
    tokens = torch.randint(0, 128, (2, 12))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 12, 128)
    assert loss is not None and torch.isfinite(loss)


def test_parameter_count_is_positive() -> None:
    model = ChessLLM(tiny_config())
    assert model.parameter_count() > 0


def test_generate_appends_tokens() -> None:
    model = ChessLLM(tiny_config()).eval()
    prompt = torch.randint(0, 128, (1, 5))
    generated = model.generate(prompt, max_new_tokens=3, temperature=0)
    assert generated.shape == (1, 8)
