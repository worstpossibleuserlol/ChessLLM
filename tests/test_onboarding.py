import chess

from chessllm.onboarding import classify_yes_no, parse_side, run_onboarding


class FirstChoice:
    def choice(self, values):
        return values[0]


def run_with_answers(answers):
    values = iter(answers)
    output = []
    result = run_onboarding(
        input_fn=lambda _prompt: next(values),
        output_fn=output.append,
        rng=FirstChoice(),
    )
    return result, output


def test_no_answer_ends_welcome_without_starting_a_game() -> None:
    result, output = run_with_answers(["No, thanks"])
    assert result is None
    assert "nice talking" in output[-1].lower()


def test_yes_then_white_starts_with_user_to_move() -> None:
    result, output = run_with_answers(["Yes", "White"])
    assert result is not None
    assert result.human_color == chess.WHITE
    assert result.first_move is None
    assert "white" in output[-1].lower()


def test_yes_then_black_starts_with_engine_to_move() -> None:
    result, output = run_with_answers(["Sure", "Black"])
    assert result is not None
    assert result.human_color == chess.BLACK
    assert not result.tried_to_move_before_white


def test_black_cannot_play_before_white_even_if_move_is_included() -> None:
    result, output = run_with_answers(["Yep", "Black, Pawn to e4"])
    assert result is not None
    assert result.human_color == chess.BLACK
    assert result.tried_to_move_before_white
    assert "white" in output[-1].lower()
    assert "multi-dimensional chess" in output[-1].lower()


def test_white_can_include_a_legal_first_move_in_side_selection() -> None:
    result, _ = run_with_answers(["Yeah", "White, Pawn to e4"])
    assert result is not None
    assert result.human_color == chess.WHITE
    assert result.first_move == "Pawn to e4"


def test_yes_no_synonyms_and_unclear_answers() -> None:
    assert classify_yes_no("yep!") == "yes"
    assert classify_yes_no("absolutely") == "yes"
    assert classify_yes_no("nah") == "no"
    assert classify_yes_no("maybe later") == "no"
    assert classify_yes_no("probably") is None


def test_side_parser_rejects_both_or_neither() -> None:
    assert parse_side("I want White") == chess.WHITE
    assert parse_side("Black please") == chess.BLACK
    assert parse_side("I can't decide between White and Black") is None
    assert parse_side("maybe later") is None
