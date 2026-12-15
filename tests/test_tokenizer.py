import json

from chessllm.tokenizer import load_tokenizer, train_tokenizer_from_jsonl


def test_jsonl_tokenizer_reads_text_fields_and_pads_vocabulary(tmp_path) -> None:
    data_path = tmp_path / "dialogue.jsonl"
    tokenizer_path = tmp_path / "tokenizer.json"
    records = [
        {"text": "<|user|>Pawn to e4.<|assistant|>A central opening move."},
        {"text": "<|user|>Why develop knights?<|assistant|>They can influence central squares."},
    ]
    data_path.write_text(
        "\n".join(json.dumps(item) for item in records) + "\n",
        encoding="utf-8",
    )

    tokenizer = train_tokenizer_from_jsonl(
        str(data_path), str(tokenizer_path), vocab_size=512
    )
    loaded = load_tokenizer(str(tokenizer_path))

    assert tokenizer.get_vocab_size() == 512
    assert loaded.get_vocab_size() == 512
    assert loaded.token_to_id("<eos>") is not None
    assert len(loaded.encode(records[0]["text"]).ids) > 0


def test_jsonl_tokenizer_reports_bad_records(tmp_path) -> None:
    data_path = tmp_path / "bad.jsonl"
    data_path.write_text('{"not_text":"missing"}\n', encoding="utf-8")

    try:
        train_tokenizer_from_jsonl(str(data_path), str(tmp_path / "tokenizer.json"), 512)
    except ValueError as exc:
        assert "non-empty 'text'" in str(exc)
    else:
        raise AssertionError("Expected invalid training record to be rejected")
