import random

import chess

from chessllm.dialogue import ChessDialogue
from chessllm.game import GameSession, parse_move


def choose_first_legal(board, legal_moves):
    return legal_moves[0]


def session():
    return GameSession(
        choose_first_legal,
        dialogue=ChessDialogue(random.Random(7)),
    )


def test_natural_pawn_move_is_parsed_and_applied() -> None:
    game = session()
    answer = game.process_message("Pawn to e4")
    assert game.board.piece_at(chess.E4) == chess.Piece(chess.PAWN, chess.WHITE)
    assert game.board.turn == chess.WHITE  # The selector has also replied.
    assert "Pawn to" in answer or "Knight to" in answer or "Bishop to" in answer


def test_illegal_move_does_not_change_board() -> None:
    game = session()
    before = game.board.fen()
    answer = game.process_message("Pawn to e5")
    assert "illegal" in answer.lower() or "not legal" in answer.lower()
    assert game.board.fen() == before
    assert game.pending_illegal_attempt == "Pawn to e5"


def test_user_cannot_force_illegal_move() -> None:
    game = session()
    before = game.board.fen()
    game.process_message("Pawn to e5")
    answer = game.process_message("I don't care. Do it anyway.")
    assert "will not" in answer.lower() or "won't" in answer.lower() or "refuse" in answer.lower()
    assert game.board.fen() == before


def test_force_and_illegal_move_in_same_message_is_rejected() -> None:
    game = session()
    before = game.board.fen()
    answer = game.process_message("I don't care. Pawn to e5.")
    assert "will not" in answer.lower() or "won't" in answer.lower() or "refuse" in answer.lower()
    assert game.board.fen() == before


def test_legal_san_is_accepted() -> None:
    board = chess.Board()
    parsed = parse_move(board, "I play e4!")
    assert parsed.status == "legal"
    assert parsed.move == chess.Move.from_uci("e2e4")


def test_coordinate_notation_is_accepted() -> None:
    parsed = parse_move(chess.Board(), "e2e4")
    assert parsed.status == "legal"
    assert parsed.move == chess.Move.from_uci("e2e4")


def test_ambiguous_piece_destination_requests_disambiguation() -> None:
    board = chess.Board("4k3/8/8/8/8/8/4N3/1N3K2 w - - 0 1")
    parsed = parse_move(board, "Knight to c3")
    assert parsed.status == "ambiguous"


def test_engine_illegal_candidate_is_replaced_by_legal_fallback() -> None:
    def bad_selector(board, legal_moves):
        return chess.Move.from_uci("f7f4")  # Illegal: the black pawn cannot advance three squares.

    game = GameSession(
        bad_selector,
        dialogue=ChessDialogue(random.Random(2)),
    )
    answer = game.process_message("e4")
    assert "sorry" in answer.lower() or "mistake" in answer.lower() or "right" in answer.lower()
    assert len(game.board.move_stack) == 2
    assert game.board.peek() in game.board.root().legal_moves or game.board.is_valid()


def test_challenge_is_checked_against_last_ai_position() -> None:
    game = session()
    game.process_message("e4")
    answer = game.process_message("Hey! That move is illegal!")
    assert "revalidated" in answer.lower() or "legal" in answer.lower()


def test_reset_restores_start_position_and_pending_state() -> None:
    game = session()
    game.process_message("Pawn to e5")
    game.reset()
    assert game.board.fen() == chess.STARTING_FEN
    assert game.pending_illegal_attempt is None
    assert game.last_ai_move is None


def test_capture_commentary_names_the_captured_piece() -> None:
    board = chess.Board()
    board.set_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    game = GameSession(
        choose_first_legal,
        board=board,
        dialogue=ChessDialogue(random.Random(3)),
    )
    answer = game.process_message("exd5")
    assert "pawn" in answer.lower()


def test_illegal_san_is_not_misreported_as_missing_move() -> None:
    parsed = parse_move(chess.Board(), "e5")
    assert parsed.status == "illegal"
    assert parsed.move is None


def test_corrected_move_clears_rejection_and_continues() -> None:
    game = session()
    before = game.board.fen()
    game.process_message("Pawn to e5")
    assert game.board.fen() == before
    game.process_message("Pawn to e4")
    assert game.pending_illegal_attempt is None
    assert len(game.board.move_stack) == 2


def test_selector_string_is_parsed_as_uci_and_checked() -> None:
    def string_selector(board, legal_moves):
        return board.uci(legal_moves[0])

    game = GameSession(
        string_selector,
        dialogue=ChessDialogue(random.Random(4)),
    )
    game.process_message("e4")
    assert len(game.board.move_stack) == 2
    assert game.board.is_valid()


def test_selector_failure_uses_explicit_safe_fallback_dialogue() -> None:
    def broken_selector(board, legal_moves):
        raise RuntimeError("test engine failure")

    game = GameSession(
        broken_selector,
        dialogue=ChessDialogue(random.Random(9)),
    )
    answer = game.process_message("e4")
    assert "selector" in answer.lower() or "fallback" in answer.lower() or "verify" in answer.lower()
    assert len(game.board.move_stack) == 2
    assert game.board.is_valid()


def test_ai_capture_dialogue_names_opponent_piece() -> None:
    board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")

    def capture_selector(position, legal_moves):
        capture = next((m for m in legal_moves if position.is_capture(m)), None)
        return capture if capture else legal_moves[0]

    game = GameSession(
        capture_selector,
        board=board,
        dialogue=ChessDialogue(random.Random(8)),
    )
    answer = game.process_message("Kf2")
    assert "pawn" in answer.lower()


def test_challenge_to_specific_illegal_ai_candidate_gets_apology_and_correction() -> None:
    def bad_selector(board, legal_moves):
        return chess.Move.from_uci("e2e5")

    game = GameSession(
        bad_selector,
        dialogue=ChessDialogue(random.Random(12)),
    )
    game.process_message("e4")
    before = game.board.fen()
    answer = game.process_message("Hey! Pawn to f4 is illegal!")
    assert "sorry" in answer.lower() or "mistake" in answer.lower() or "right" in answer.lower()
    assert "pawn to" in answer.lower() or "knight to" in answer.lower() or "bishop to" in answer.lower()
    assert game.board.fen() == before


def test_wrong_challenge_does_not_make_controller_admit_a_false_error() -> None:
    game = session()
    game.process_message("e4")
    answer = game.process_message("Hey! Pawn to f5 is illegal!")
    assert "is legal in that position" in answer.lower()
    assert "sorry" not in answer.lower()


def test_invalid_ai_candidate_challenge_must_match_piece_and_destination() -> None:
    def bad_selector(board, legal_moves):
        return chess.Move.from_uci("f7f4")

    game = GameSession(
        bad_selector,
        dialogue=ChessDialogue(random.Random(21)),
    )
    game.process_message("e4")
    # The bad suggestion was a pawn move to f4. A different piece claim must not
    # trick the controller into admitting the wrong candidate.
    answer = game.process_message("Hey! Knight to f4 is illegal!")
    assert "did not play it" in answer.lower() or "actual move" in answer.lower()


def test_commentary_describes_a_factual_development_reason() -> None:
    from chessllm.dialogue import factual_move_reason

    board = chess.Board()
    move = chess.Move.from_uci("g1f3")
    assert factual_move_reason(board, move) == "I'm developing my knight away from its starting square."


def test_legal_moves_request_uses_current_board() -> None:
    game = session()
    answer = game.process_message("What moves can I play?")
    assert answer.startswith("Legal moves in this position:")
    assert "e4" in answer
    assert game.board.fen() == chess.STARTING_FEN


def test_move_history_is_derived_from_actual_moves() -> None:
    game = session()
    game.process_message("e4")
    history = game.move_history_text()
    assert history.startswith("Move history:")
    assert "1. e4" in history


def test_user_can_replace_invalid_move_with_legal_move_even_after_saying_i_dont_care() -> None:
    game = session()
    game.process_message("Pawn to e5")
    game.process_message("I don't care, I'll make a legal move: e4")
    assert game.pending_illegal_attempt is None
    assert len(game.board.move_stack) == 2
