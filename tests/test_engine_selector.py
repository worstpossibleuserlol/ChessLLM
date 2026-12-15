from types import SimpleNamespace

import chess

from chessllm.play import UciMoveSelector


class FakeOption:
    def __init__(self, minimum=None, maximum=None):
        self.min = minimum
        self.max = maximum


class FakeEngine:
    def __init__(self, options):
        self.options = options
        self.configured = {}
        self.return_move = None
        self.received_root_moves = None

    def configure(self, settings):
        self.configured.update(settings)

    def play(self, board, limit, root_moves):
        self.received_root_moves = list(root_moves)
        return SimpleNamespace(move=self.return_move)


def test_selector_requests_2800_only_when_engine_supports_it() -> None:
    engine = FakeEngine({
        "UCI_Elo": FakeOption(1320, 2850),
        "UCI_LimitStrength": FakeOption(),
        "Threads": FakeOption(1, 16),
        "Hash": FakeOption(1, 2048),
    })
    selector = UciMoveSelector(engine, 1.0, target_elo=2800, threads=4, hash_mb=256)

    assert engine.configured == {
        "UCI_LimitStrength": True,
        "UCI_Elo": 2800,
        "Threads": 4,
        "Hash": 256,
    }
    assert "not a measured Elo" in selector.strength_status


def test_selector_does_not_claim_elo_when_engine_has_no_elo_option() -> None:
    engine = FakeEngine({})
    selector = UciMoveSelector(engine, 1.0, target_elo=2800)

    assert not engine.configured
    assert "does not expose" in selector.strength_status


def test_selector_rejects_engine_move_not_in_legal_list() -> None:
    engine = FakeEngine({})
    selector = UciMoveSelector(engine, 1.0, target_elo=0)
    board = chess.Board()
    legal_moves = list(board.legal_moves)
    engine.return_move = chess.Move.from_uci("e2e5")

    try:
        selector(board, legal_moves)
    except RuntimeError as exc:
        assert "verified legal moves" in str(exc)
    else:
        raise AssertionError("Expected an invalid engine response to be rejected")


def test_selector_returns_only_a_verified_legal_move() -> None:
    engine = FakeEngine({})
    selector = UciMoveSelector(engine, 1.0, target_elo=0)
    board = chess.Board()
    legal_moves = list(board.legal_moves)
    engine.return_move = legal_moves[0]

    selected = selector(board, legal_moves)
    assert selected in legal_moves
    assert engine.received_root_moves == legal_moves
