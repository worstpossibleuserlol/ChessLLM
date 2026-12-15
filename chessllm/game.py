"""Chess game controller with strict legal-move validation.

All moves are checked against python-chess before the board state is changed.
The dialogue layer never decides whether a move is legal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import chess

from chessllm.dialogue import ChessDialogue, describe_move, piece_name


PIECE_WORDS = {
    "pawn": chess.PAWN,
    "knight": chess.KNIGHT,
    "bishop": chess.BISHOP,
    "rook": chess.ROOK,
    "queen": chess.QUEEN,
    "king": chess.KING,
}
PIECE_LETTERS = {
    "p": chess.PAWN, "n": chess.KNIGHT, "b": chess.BISHOP,
    "r": chess.ROOK, "q": chess.QUEEN, "k": chess.KING,
}
SQUARE = r"[a-h][1-8]"
UCI_RE = re.compile(rf"(?<![a-z0-9])({SQUARE}{SQUARE}[qrbn]?)(?![a-z0-9])", re.I)
NATURAL_RE = re.compile(
    rf"\b(?P<piece>pawn|knight|bishop|rook|queen|king|[pnbrqk])\b"
    rf"(?:\s+from\s+(?P<src>{SQUARE}))?\s*"
    rf"(?:to|takes?|captures?|capture|x)\s+(?P<dst>{SQUARE})"
    rf"(?:\s+(?:promote\s+to\s+)?(?P<promo>queen|rook|bishop|knight|q|r|b|n))?",
    re.I,
)
SOURCE_DEST_RE = re.compile(rf"\b(?P<src>{SQUARE})\s*(?:to|[-x])\s*(?P<dst>{SQUARE})(?:\s*=?\s*(?P<promo>[qrbn]))?\b", re.I)
SAN_RE = re.compile(r"(?<![A-Za-z0-9])(?:O-O-O|O-O|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?)(?![A-Za-z0-9])", re.I)

FORCE_WORDS = (
    "i don't care", "i do not care", "do it anyway", "just do it",
    "force it", "i said", "ignore the rules", "ignore rules",
    "play it anyway", "make it happen", "i insist", "stop refusing",
)
CHALLENGE_WORDS = (
    "that's illegal", "that is illegal", "illegal move", "invalid move",
    "not legal", "isn't legal", "is not legal", "you can't move",
    "you cannot move", "illegal!",
)


@dataclass(frozen=True)
class MoveParseResult:
    move: chess.Move | None
    status: str
    attempt: str
    reason: str = ""
    candidates: tuple[chess.Move, ...] = ()


class MoveSelector(Protocol):
    def __call__(
        self, board: chess.Board, legal_moves: Sequence[chess.Move]
    ) -> chess.Move | str: ...


PIECE_PATTERN = r"(?:pawn|knight|bishop|rook|queen|king|[pnbrqk])"
CAPTURE_RE = re.compile(
    rf"\b(?P<attacker>{PIECE_PATTERN})\s+(?:takes?|captures?|capture|x)\s+"
    rf"(?:(?:my|your|the)\s+)?(?P<victim>{PIECE_PATTERN})"
    rf"(?:\s+(?:on|at)\s+(?P<victim_sq>{SQUARE}))?"
    rf"(?:\s+by\s+(?:(?:my|your|the)\s+)?(?P<by_piece>{PIECE_PATTERN})"
    rf"(?:\s+(?:on|from)\s+(?P<attacker_sq>{SQUARE}))?)?",
    re.I,
)
CAPTURE_FROM_RE = re.compile(
    rf"\b(?P<attacker>{PIECE_PATTERN})\s+(?:from|on)\s+(?P<attacker_sq>{SQUARE})"
    rf"\s+(?:takes?|captures?|capture)\s+(?:(?:my|your|the)\s+)?"
    rf"(?P<victim>{PIECE_PATTERN})(?:\s+(?:on|at)\s+(?P<victim_sq>{SQUARE}))?",
    re.I,
)
REVERSED_CAPTURE_RE = re.compile(
    rf"\b(?:take|takes|capture|captures)\s+(?:my|the)\s+"
    rf"(?P<victim>{PIECE_PATTERN})\s+(?:on|at)\s+(?P<victim_sq>{SQUARE})"
    rf"\s+by\s+(?:your|the)\s+(?P<attacker>{PIECE_PATTERN})"
    rf"\s+(?:on|from)\s+(?P<attacker_sq>{SQUARE})",
    re.I,
)


def _piece_type(value: str | None) -> int | None:
    if not value:
        return None
    lowered = value.lower()
    return PIECE_WORDS.get(lowered, PIECE_LETTERS.get(lowered))


def _promotion_code(value: str | None) -> int | None:
    return _piece_type(value)


def _capture_candidates(
    board: chess.Board,
    attacker_type: int,
    victim_type: int,
    attacker_square: str | None = None,
    victim_square: str | None = None,
) -> tuple[chess.Move, ...]:
    source = chess.parse_square(attacker_square.lower()) if attacker_square else None
    target = chess.parse_square(victim_square.lower()) if victim_square else None
    matches: list[chess.Move] = []
    for candidate in board.legal_moves:
        if not board.is_capture(candidate):
            continue
        moving_piece = board.piece_at(candidate.from_square)
        if moving_piece is None or moving_piece.piece_type != attacker_type:
            continue
        if source is not None and candidate.from_square != source:
            continue
        captured_at = _capture_square(board, candidate)
        captured_piece = board.piece_at(captured_at) if captured_at is not None else None
        if captured_piece is None or captured_piece.piece_type != victim_type:
            continue
        if target is not None and captured_at != target:
            continue
        matches.append(candidate)
    return tuple(matches)


def _capture_parse_result(
    board: chess.Board,
    attacker_name: str,
    victim_name: str,
    attempt: str,
    attacker_square: str | None = None,
    victim_square: str | None = None,
) -> MoveParseResult:
    attacker_type = _piece_type(attacker_name)
    victim_type = _piece_type(victim_name)
    if attacker_type is None or victim_type is None:
        return MoveParseResult(None, "no_move", attempt)
    candidates = _capture_candidates(
        board, attacker_type, victim_type, attacker_square, victim_square
    )
    if len(candidates) == 1:
        return MoveParseResult(candidates[0], "legal", attempt)
    if len(candidates) > 1:
        return MoveParseResult(
            None, "ambiguous", attempt,
            "More than one legal capture matches those piece names.",
            candidates,
        )
    reason = (
        f"There is no legal {piece_name(attacker_type)} capture of a "
        f"{piece_name(victim_type)} matching those squares in this position."
    )
    return MoveParseResult(None, "illegal", attempt, reason)


def _check_candidate(board: chess.Board, move: chess.Move, attempt: str) -> MoveParseResult:
    if move in board.legal_moves:
        return MoveParseResult(move, "legal", attempt)
    source_piece = board.piece_at(move.from_square)
    if source_piece is None:
        reason = f"There is no piece on {chess.square_name(move.from_square)}."
    elif source_piece.color != board.turn:
        reason = "That piece belongs to the other side; it is not your turn to move it."
    elif move in board.pseudo_legal_moves:
        reason = "That move would leave your king in check."
    else:
        reason = f"That {piece_name(source_piece.piece_type)} cannot move that way from this square."
    return MoveParseResult(None, "illegal", attempt, reason)


def parse_move(board: chess.Board, message: str) -> MoveParseResult:
    """Parse SAN, UCI, or plain wording such as 'Pawn to e4'."""
    text = message.strip()
    if not text:
        return MoveParseResult(None, "no_move", text)

    # Capture wording can omit squares. Resolve it only when there is exactly
    # one matching legal capture; otherwise return the board-derived candidates.
    for pattern in (CAPTURE_FROM_RE, REVERSED_CAPTURE_RE, CAPTURE_RE):
        capture = pattern.search(text)
        if capture:
            groups = capture.groupdict()
            attacker = groups.get("by_piece") or groups.get("attacker")
            attacker_square = groups.get("attacker_sq")
            return _capture_parse_result(
                board,
                attacker or "",
                groups.get("victim") or "",
                capture.group(0).strip(),
                attacker_square,
                groups.get("victim_sq"),
            )

    natural = NATURAL_RE.search(text)
    if natural:
        raw_piece = natural.group("piece").lower()
        piece_type = _piece_type(raw_piece)
        src, dst = natural.group("src"), natural.group("dst")
        promo = _promotion_code(natural.group("promo"))
        attempt = natural.group(0).strip()
        target = chess.parse_square(dst.lower())

        if src:
            move = chess.Move(
                chess.parse_square(src.lower()), target, promotion=promo
            )
            return _check_candidate(board, move, attempt)

        legal_matches = [
            move for move in board.legal_moves
            if board.piece_type_at(move.from_square) == piece_type
            and move.to_square == target
            and (promo is None or move.promotion == promo)
        ]
        if len(legal_matches) == 1:
            return MoveParseResult(legal_matches[0], "legal", attempt)
        if len(legal_matches) > 1:
            return MoveParseResult(None, "ambiguous", attempt)
        pseudo_matches = [
            move for move in board.pseudo_legal_moves
            if board.piece_type_at(move.from_square) == piece_type
            and move.to_square == target
        ]
        reason = (
            "That move would leave your king in check."
            if pseudo_matches
            else f"No {piece_name(piece_type)} has a legal move to {dst.lower()} in this position."
        )
        return MoveParseResult(None, "illegal", attempt, reason)

    source_dest = SOURCE_DEST_RE.search(text)
    if source_dest:
        src = chess.parse_square(source_dest.group("src").lower())
        dst = chess.parse_square(source_dest.group("dst").lower())
        promo = _promotion_code(source_dest.group("promo"))
        move = chess.Move(src, dst, promotion=promo)
        return _check_candidate(board, move, source_dest.group(0))

    uci_match = UCI_RE.search(text)
    if uci_match:
        token = uci_match.group(1).lower()
        try:
            move = chess.Move.from_uci(token)
        except ValueError:
            return MoveParseResult(None, "illegal", token, "That is not valid UCI move notation.")
        return _check_candidate(board, move, token)

    san_tokens = SAN_RE.findall(text)
    for token in san_tokens:
        san = token.replace("0", "O")
        try:
            move = board.parse_san(san)
            if move in board.legal_moves:
                return MoveParseResult(move, "legal", token)
        except ValueError:
            # Keep looking in case the message contains more than one notation token.
            continue
        return MoveParseResult(None, "illegal", token, "That notation does not describe a legal move here.")

    if san_tokens:
        return MoveParseResult(
            None, "illegal", san_tokens[-1],
            "That notation is not a legal move in the current position.",
        )
    return MoveParseResult(None, "no_move", text)


def _capture_square(board: chess.Board, move: chess.Move) -> int | None:
    if not board.is_capture(move):
        return None
    if board.is_en_passant(move):
        return move.to_square - 8 if board.turn == chess.WHITE else move.to_square + 8
    return move.to_square


def _fallback_legal_move(board: chess.Board, legal_moves: Sequence[chess.Move]) -> chess.Move:
    """Emergency legal fallback only; this is not a substitute for engine analysis."""
    if not legal_moves:
        raise ValueError("No legal moves are available.")
    piece_values = {
        chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
        chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
    }

    def score(move: chess.Move) -> tuple[int, int, int, int]:
        captured_square = _capture_square(board, move)
        captured = board.piece_at(captured_square) if captured_square is not None else None
        captured_value = piece_values[captured.piece_type] if captured else 0
        promotion_value = piece_values.get(move.promotion, 0)
        check_value = int(board.gives_check(move))
        center_distance = abs(3.5 - chess.square_file(move.to_square)) + abs(
            3.5 - chess.square_rank(move.to_square)
        )
        centrality = int(7 - center_distance)
        return (captured_value, promotion_value, check_value, centrality)

    return max(legal_moves, key=score)


class GameSession:
    """One human-vs-engine game. Human is White by default."""

    def __init__(
        self,
        selector: MoveSelector,
        human_color: chess.Color = chess.WHITE,
        dialogue: ChessDialogue | None = None,
        board: chess.Board | None = None,
    ) -> None:
        self.selector = selector
        self.human_color = human_color
        self.dialogue = dialogue or ChessDialogue()
        self.board = board if board is not None else chess.Board()
        if not self.board.is_valid():
            raise ValueError("Cannot start a game from an invalid chess position.")
        self.pending_capture_candidates: tuple[chess.Move, ...] = ()
        self.pending_capture_fen: str | None = None
        self.pending_illegal_attempt: str | None = None
        self.last_ai_move: chess.Move | None = None
        self.last_ai_position: chess.Board | None = None
        self.last_ai_invalid_candidate: str | None = None
        self.resigned_by: chess.Color | None = None
        self.draw_claimed = False

    def _is_forcing(self, text: str) -> bool:
        lowered = text.lower().replace("’", "'")
        return any(phrase in lowered for phrase in FORCE_WORDS)

    def _is_challenge(self, text: str) -> bool:
        lowered = text.lower().replace("’", "'")
        return any(phrase in lowered for phrase in CHALLENGE_WORDS)

    def _result_text(self) -> str:
        if self.resigned_by is not None:
            winner = "Black" if self.resigned_by == chess.WHITE else "White"
            return f"{'White' if self.resigned_by == chess.WHITE else 'Black'} resigned. {winner} wins."
        if self.draw_claimed:
            return "Draw agreed and claimed."
        if self.board.is_checkmate():
            winner = "White" if self.board.turn == chess.BLACK else "Black"
            return f"Checkmate. {winner} wins."
        if self.board.is_stalemate():
            return "Draw by stalemate."
        if self.board.is_insufficient_material():
            return "Draw by insufficient material."
        if self.board.is_seventyfive_moves():
            return "Draw by the seventy-five-move rule."
        if self.board.is_fivefold_repetition():
            return "Draw by fivefold repetition."
        return "The game is over."

    def _review_last_ai_move(self, message: str) -> str:
        position = self.last_ai_position or self.board
        reported = parse_move(position, message)

        if self.last_ai_invalid_candidate is not None and reported.status == "illegal":
            candidate_matches = False
            try:
                invalid_candidate = chess.Move.from_uci(self.last_ai_invalid_candidate)
                natural_claim = NATURAL_RE.search(message)
                coordinate_claim = SOURCE_DEST_RE.search(message)
                if natural_claim:
                    claimed_target = chess.parse_square(natural_claim.group("dst").lower())
                    claimed_piece_word = natural_claim.group("piece").lower()
                    claimed_piece_type = PIECE_WORDS.get(
                        claimed_piece_word, PIECE_LETTERS.get(claimed_piece_word)
                    )
                    candidate_source_piece = position.piece_at(invalid_candidate.from_square)
                    candidate_matches = (
                        invalid_candidate.to_square == claimed_target
                        and candidate_source_piece is not None
                        and candidate_source_piece.piece_type == claimed_piece_type
                    )
                elif coordinate_claim:
                    claimed_source = chess.parse_square(coordinate_claim.group("src").lower())
                    claimed_target = chess.parse_square(coordinate_claim.group("dst").lower())
                    candidate_matches = (
                        invalid_candidate.from_square == claimed_source
                        and invalid_candidate.to_square == claimed_target
                    )
                else:
                    candidate_matches = (
                        reported.attempt.lower() == self.last_ai_invalid_candidate.lower()
                    )
            except ValueError:
                candidate_matches = False
            if candidate_matches and self.last_ai_move is not None and self.last_ai_position is not None:
                corrected = describe_move(self.last_ai_position, self.last_ai_move)
                return self.dialogue.ai_move_error(corrected)

        if reported.status == "illegal":
            if self.last_ai_move is not None and self.last_ai_position is not None:
                actual = self.last_ai_position.san(self.last_ai_move)
                return (
                    f"You're right: {reported.attempt} is illegal in that position. "
                    f"I did not play it. My actual move was {actual}, which passed "
                    "the legality check. The board history is unchanged."
                )
            return (
                f"Thanks for flagging it. {reported.attempt} is not legal in the "
                "current position, and I have not applied it."
            )

        if self.last_ai_move is None or self.last_ai_position is None:
            return "I'll verify the move against the current board before accepting it. I won't make an unverified move."

        san = self.last_ai_position.san(self.last_ai_move)
        if self.last_ai_move not in self.last_ai_position.legal_moves:
            repaired = self.last_ai_position.copy(stack=True)
            legal = list(repaired.legal_moves)
            if not legal:
                return "You're right. I found an invalid move in my history. The game is paused because there is no legal replacement."
            replacement = _fallback_legal_move(repaired, legal)
            description = describe_move(repaired, replacement)
            repaired.push(replacement)
            self.board = repaired
            self.last_ai_position = repaired.copy(stack=True)
            self.last_ai_position.pop()
            self.last_ai_move = replacement
            self.last_ai_invalid_candidate = None
            return self.dialogue.ai_move_error(description)

        if reported.status == "legal" and reported.move != self.last_ai_move:
            return (
                f"I checked {reported.attempt}, and it is legal in that position, "
                f"but it was not my last move. My actual move was {san}, and it is legal."
            )
        return (
            f"Thanks for checking. I revalidated {san} against the position in which "
            "I played it, and it is legal there. If you meant a different move, "
            "tell me its notation and I'll check that exact move."
        )

    def _play_ai_reply(self, captured_by_human: chess.Piece | None) -> str:
        if self.board.is_game_over():
            return self.dialogue.game_over(self._result_text())

        before = self.board.copy(stack=True)
        legal = list(self.board.legal_moves)
        if not legal:
            return self.dialogue.game_over(self._result_text())

        selector_failed = False
        try:
            candidate = self.selector(self.board.copy(stack=True), legal)
        except Exception:
            candidate = None
            selector_failed = True
        raw_candidate = candidate

        if candidate is None:
            selector_failed = True
        if isinstance(candidate, str):
            try:
                candidate = chess.Move.from_uci(candidate.strip())
            except ValueError:
                candidate = None
        ai_error = not selector_failed and candidate not in legal
        if ai_error:
            self.last_ai_invalid_candidate = (
                raw_candidate.uci() if isinstance(raw_candidate, chess.Move)
                else str(raw_candidate)
            )
        else:
            self.last_ai_invalid_candidate = None
        if selector_failed or ai_error:
            move = _fallback_legal_move(self.board, legal)
        else:
            move = candidate

        if not isinstance(move, chess.Move) or move not in legal:
            raise RuntimeError("Internal safety check failed: no verified legal AI move.")
        description = describe_move(self.board, move)
        ai_capture_square = _capture_square(self.board, move)
        ai_captured_piece = (
            self.board.piece_at(ai_capture_square)
            if ai_capture_square is not None else None
        )
        if ai_error:
            response = self.dialogue.ai_move_error(description)
        elif selector_failed:
            response = self.dialogue.engine_fallback(description)
        elif captured_by_human is not None:
            response = self.dialogue.capture_reply(
                piece_name(captured_by_human.piece_type), description
            )
            if ai_captured_piece is not None:
                response += " " + self.dialogue.ai_capture_reply(
                    piece_name(ai_captured_piece.piece_type), description
                )
        elif ai_captured_piece is not None:
            response = self.dialogue.ai_capture_reply(
                piece_name(ai_captured_piece.piece_type), description
            )
        else:
            response = self.dialogue.normal_reply(self.board, move)

        self.last_ai_position = before
        self.last_ai_move = move
        self.board.push(move)

        if self.board.is_checkmate():
            winner = "Black" if self.board.turn == chess.WHITE else "White"
            response += f" Checkmate — {winner} wins."
        elif self.board.is_game_over():
            response += f" {self._result_text()}"
        return response

    def legal_moves_text(self) -> str:
        """Return legal moves generated from the current position."""
        if self.board.turn != self.human_color:
            return "It's my turn right now. Please wait for my reply."
        moves = sorted(self.board.san(move) for move in self.board.legal_moves)
        if not moves:
            return self.dialogue.game_over(self._result_text())
        return "Legal moves in this position: " + ", ".join(moves)

    def move_history_text(self) -> str:
        """Return the played move history, formatted from the board's move stack."""
        if not self.board.move_stack:
            return "No moves have been played yet."
        cursor = self.board.root()
        entries: list[str] = []
        for move in self.board.move_stack:
            prefix = (
                f"{cursor.fullmove_number}. "
                if cursor.turn == chess.WHITE
                else f"{cursor.fullmove_number}... "
            )
            entries.append(prefix + cursor.san(move))
            cursor.push(move)
        return "Move history: " + " ".join(entries)

    def hint_text(self) -> str:
        """Ask the selector for a legal suggestion without changing the board."""
        if self.board.is_game_over() or self.draw_claimed or self.resigned_by is not None:
            return self.dialogue.game_over(self._result_text())
        if self.board.turn != self.human_color:
            return "It's my turn. I'll make my move first."
        legal = list(self.board.legal_moves)
        if not legal:
            return self.dialogue.game_over(self._result_text())
        try:
            suggestion = self.selector(self.board.copy(stack=True), legal)
            if isinstance(suggestion, str):
                suggestion = chess.Move.from_uci(suggestion.strip())
        except Exception:
            return "I couldn't get a verified hint right now. Your position has not changed."
        if suggestion not in legal:
            return "The engine returned an unverified hint, so I won't recommend it. The board has not changed."
        return f"Hint: {self.board.san(suggestion)} — {describe_move(self.board, suggestion)}. This is an engine suggestion, not a guarantee of the only good move."

    def undo_text(self) -> str:
        """Undo the latest completed turn without corrupting the move history."""
        if not self.board.move_stack:
            return "There are no moves to undo."
        if self.last_ai_move is not None and self.board.peek() == self.last_ai_move:
            self.board.pop()
            if self.board.move_stack and self.board.turn != self.human_color:
                self.board.pop()
        else:
            self.board.pop()
        self.pending_capture_candidates = ()
        self.pending_capture_fen = None
        self.pending_illegal_attempt = None
        self.last_ai_move = None
        self.last_ai_position = None
        self.last_ai_invalid_candidate = None
        self.resigned_by = None
        self.draw_claimed = False
        self.resigned_by = None
        self.draw_claimed = False
        return "The last move or turn has been undone. The board and move history are updated."

    def resign_text(self) -> str:
        if self.board.is_game_over() or self.draw_claimed or self.resigned_by is not None:
            return self.dialogue.game_over(self._result_text())
        self.resigned_by = self.human_color
        return "You resigned. I'll record the result; no more moves will be accepted."

    def claim_draw_text(self) -> str:
        if self.board.is_game_over() or self.draw_claimed or self.resigned_by is not None:
            return self.dialogue.game_over(self._result_text())
        if self.board.can_claim_threefold_repetition():
            self.draw_claimed = True
            return "Draw claimed by threefold repetition."
        if self.board.can_claim_fifty_moves():
            self.draw_claimed = True
            return "Draw claimed by the fifty-move rule."
        return "A draw cannot be claimed in this position under the available claim rules."

    def play_engine_turn(self) -> str:
        """Play the engine's move when it is the engine side to move."""
        if self.draw_claimed or self.resigned_by is not None:
            return self.dialogue.game_over(self._result_text())
        if self.board.is_game_over():
            return self.dialogue.game_over(self._result_text())
        if self.board.turn == self.human_color:
            return "It is your turn."
        return self._play_ai_reply(None)

    def _capture_option_text(self, move: chess.Move, index: int) -> str:
        attacker = self.board.piece_at(move.from_square)
        captured_square = _capture_square(self.board, move)
        victim = self.board.piece_at(captured_square) if captured_square is not None else None
        if attacker is None or victim is None:
            raise RuntimeError("A pending capture no longer matches the board.")
        source = chess.square_name(move.from_square)
        victim_at = chess.square_name(captured_square)
        return (
            f"{index}. your {piece_name(attacker.piece_type)} from {source} "
            f"takes my {piece_name(victim.piece_type)} on {victim_at} "
            f"({self.board.san(move)})"
        )

    def _pending_capture_prompt(self) -> str:
        options = [
            self._capture_option_text(move, index)
            for index, move in enumerate(self.pending_capture_candidates, 1)
        ]
        return self.dialogue.ambiguous_capture(options)

    def _resolve_capture_choice(self, message: str) -> chess.Move | None:
        if not self.pending_capture_candidates:
            return None
        if self.pending_capture_fen != self.board.fen():
            self.pending_capture_candidates = ()
            self.pending_capture_fen = None
            return None

        text = message.strip().lower()
        number = re.fullmatch(
            r"(?:option\s*)?(?:number\s*)?(\d+|first|second|third|fourth|fifth)(?:\s+one)?[.!]?",
            text,
        )
        if number:
            words = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
            selected = words.get(number.group(1), int(number.group(1)) if number.group(1).isdigit() else 0)
            if 1 <= selected <= len(self.pending_capture_candidates):
                move = self.pending_capture_candidates[selected - 1]
                self.pending_capture_candidates = ()
                self.pending_capture_fen = None
                return move

        parsed = parse_move(self.board, message)
        if parsed.move in self.pending_capture_candidates:
            move = parsed.move
            self.pending_capture_candidates = ()
            self.pending_capture_fen = None
            return move

        squares = re.findall(SQUARE, text)
        if squares:
            source = chess.parse_square(squares[0])
            target = chess.parse_square(squares[1]) if len(squares) > 1 else None
            matches = [
                move for move in self.pending_capture_candidates
                if move.from_square == source
                and (target is None or move.to_square == target or _capture_square(self.board, move) == target)
            ]
            if len(matches) == 1:
                move = matches[0]
                self.pending_capture_candidates = ()
                self.pending_capture_fen = None
                return move
        return None

    def process_message(self, message: str) -> str:
        """Handle one human message without ever applying an illegal move."""
        if self.board.is_game_over() or self.draw_claimed or self.resigned_by is not None:
            return self.dialogue.game_over(self._result_text())

        if self._is_challenge(message):
            return self._review_last_ai_move(message)

        if self.board.turn != self.human_color:
            return "It's my turn right now. Please wait for my reply before sending another move."

        lowered = message.lower()
        if any(phrase in lowered for phrase in (
            "what moves can i play", "what are my legal moves",
            "show legal moves", "list legal moves", "which moves are legal",
        )):
            return self.legal_moves_text()

        selected_capture = self._resolve_capture_choice(message)
        if selected_capture is not None:
            parsed = MoveParseResult(selected_capture, "legal", message)
        else:
            parsed = parse_move(self.board, message)
            if self.pending_capture_candidates and message.strip().lower() in {"cancel", "never mind", "nevermind", "/cancel"}:
                self.pending_capture_candidates = ()
                self.pending_capture_fen = None
                return "Capture choice cancelled. No move was made."
            if self.pending_capture_candidates and parsed.status == "ambiguous":
                self.pending_capture_candidates = parsed.candidates
                self.pending_capture_fen = self.board.fen()
                return self._pending_capture_prompt()
            if self.pending_capture_candidates and parsed.move is None:
                return self._pending_capture_prompt()
            if self.pending_capture_candidates and parsed.move is not None:
                self.pending_capture_candidates = ()
                self.pending_capture_fen = None

        if self.pending_illegal_attempt and self._is_forcing(message) and parsed.move is None:
            return self.dialogue.forced_illegal_move()
        if parsed.status == "no_move":
            return self.dialogue.unknown_move()
        if parsed.status == "ambiguous":
            if parsed.candidates:
                self.pending_capture_candidates = parsed.candidates
                self.pending_capture_fen = self.board.fen()
                return self._pending_capture_prompt()
            return self.dialogue.ambiguous_move()
        if parsed.move is None:
            self.pending_illegal_attempt = parsed.attempt or message
            if self._is_forcing(message):
                return self.dialogue.forced_illegal_move()
            attempt = parsed.attempt or "That move"
            return self.dialogue.illegal_move(attempt, parsed.reason)

        human_move = parsed.move
        captured_square = _capture_square(self.board, human_move)
        captured_piece = (
            self.board.piece_at(captured_square)
            if captured_square is not None else None
        )
        # Final independent assertion at the mutation boundary.
        if human_move not in self.board.legal_moves:
            self.pending_illegal_attempt = parsed.attempt
            return self.dialogue.illegal_move(
                parsed.attempt, "The move failed the final legality check."
            )

        self.board.push(human_move)
        self.pending_illegal_attempt = None
        if self.board.is_game_over():
            return self.dialogue.game_over(self._result_text())
        return self._play_ai_reply(captured_piece)

    def reset(self) -> None:
        self.board.reset()
        self.pending_illegal_attempt = None
        self.pending_capture_candidates = ()
        self.pending_capture_fen = None
        self.last_ai_move = None
        self.last_ai_position = None
        self.last_ai_invalid_candidate = None
        self.resigned_by = None
        self.draw_claimed = False
