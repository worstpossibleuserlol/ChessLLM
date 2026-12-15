"""Varied chess commentary built only from verified board events.

The language model can later replace or expand these lines, but the move facts
passed into this module must come from the chess controller, never free text.
"""

from __future__ import annotations

import random
from typing import Protocol

import chess


class ChoiceSource(Protocol):
    def choice(self, values: list[str]) -> str: ...


PIECE_NAMES = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}

ILLEGAL_LINES = [
    "Nice try, slick! {attempt} is not legal in this position. The board says no.",
    "Bold attempt. Unfortunately, {attempt} is illegal here. Try another move.",
    "That move doesn't pass the legality check. {reason}",
    "The confidence is impressive; the move is not legal. {reason}",
    "Not quite! {attempt} can't be played from this position. {reason}",
    "The chessboard has rejected that one. {reason}",
    "I checked the position: that move is illegal. No pieces are moving yet.",
    "Creative idea, but chess has rules. {reason}",
    "That's a no from the board. {reason}",
    "You can't sneak that one past me. {attempt} is not a legal move here.",
    "Hold on, that move doesn't work. {reason}",
    "Illegal move detected. Your turn is still active.",
    "The move police have arrived. {attempt} is not allowed in this position.",
    "Almost convincing. Still illegal, though. {reason}",
    "I respect the ambition, but I need a legal move. {reason}",
    "That square is not reachable by that piece right now. {reason}",
    "Nope — that move would break the rules. {reason}",
    "Good imagination. Wrong move. {reason}",
    "The board has receipts: {attempt} is illegal here.",
    "Let's keep the game honest. {reason}",
    "Not happening — {attempt} is not legal in this position.",
    "I won't update the board for an invalid move. {reason}",
    "That move is out of bounds for this position. {reason}",
    "Chess rules are undefeated today. {reason}",
    "Try again. That move cannot be played from the current position.",
]

FORCED_LINES = [
    "I will not play chess while being asked to ignore an illegal move. Please choose a legal move.",
    "Nope. I won't alter the rules just because you insist. The position stays unchanged.",
    "I can be competitive, not dishonest. That move is still illegal; try another.",
    "You can insist all you like, but I won't make an illegal move. Your turn.",
    "I'm not moving a piece for an invalid command. Give me a legal move.",
    "Rules are rules. I won't continue by pretending an illegal move happened.",
    "Nice pressure tactic, but no. The board has not changed.",
    "I won't force an illegal move through. Pick a move the position allows.",
    "That's not how chess works. I will wait for a legal move.",
    "I refuse to corrupt the game state. Make a legal move and we continue.",
    "The answer is still no. An illegal move does not become legal when repeated.",
    "I won't play along with a broken position. Try a valid move.",
    "You haven't moved. The board is exactly where it was.",
    "No rule-bending today. Send a legal move when you're ready.",
    "I heard you. The move is still illegal, so I am not accepting it.",
    "I won't pretend that move happened. Your turn has not been used.",
    "You can challenge me, but you can't order the rules to disappear.",
    "That request is rejected. The game state remains unchanged.",
]

CAPTURE_LINES = [
    "You captured my {captured}? It had a name! {reply}",
    "Ouch — my {captured} is gone. I'll answer with {reply}",
    "That was my {captured}! A little warning would have been nice. {reply}",
    "Farewell, dear {captured}. At least I still have {reply}",
    "You took my {captured}? Rude. My response: {reply}",
    "I was rather attached to that {captured}. Anyway, {reply}",
    "A moment of silence for my {captured}. Now, {reply}",
    "My {captured} has left the chat. I'll play {reply}",
    "There goes my {captured}. You have my attention now: {reply}",
    "That capture stings. I'll keep playing with {reply}",
    "You got one of my {captured}. Fair play. {reply}",
    "My {captured} sacrificed its square for the cause. {reply}",
    "Well, that {captured} is not coming back. Here's my reply: {reply}",
    "You captured my {captured}? I hope you're proud. {reply}",
    "A tragic day for the {captured}. My move is {reply}",
    "I liked that {captured}. But the game goes on: {reply}",
    "That was personal. I'll respond with {reply}",
    "My {captured} has fallen, but I'm not out. {reply}",
    "You removed my {captured}. Nicely spotted. I'll play {reply}",
    "It was only a {captured}... but it was *my* {captured}. {reply}",
    "Noooo, not the {captured}! Fine. {reply}",
    "A clean capture. I'll answer with {reply}",
    "You took my {captured}; I'll make my reply count: {reply}",
    "The {captured} is gone. My next move: {reply}",
    "I see how it is. You captured my {captured}. I'll play {reply}",
    "That's one less {captured} for me. Here's {reply}",
    "I shall remember the fallen {captured}. For now: {reply}",
    "My {captured} says goodbye. I say {reply}",
    "Okay, that capture was fair. Let's see what {reply} does.",
    "You captured my {captured}? Cold. Anyway, {reply}",
]

NORMAL_OPENERS = [
    "Interesting choice.",
    "All right, let's keep the game moving.",
    "I see your plan taking shape.",
    "A move worth thinking about.",
    "Let's see how this position develops.",
    "Noted. I'll respond.",
    "You're making me work for this one.",
    "Okay, I have a reply.",
    "That changes the position.",
    "Let's test that idea.",
    "A curious decision.",
    "I have something in mind.",
    "The board is getting interesting.",
    "Your move is recorded. Here's mine.",
    "I won't overthink it — here's my reply.",
    "Time for my turn.",
    "Let's keep the pressure on.",
    "I can work with this position.",
    "An interesting direction for the game.",
    "I have considered the position.",
    "You have my attention.",
    "Let's see whether this works.",
    "A fair move. My response is ready.",
    "The position has shifted. My turn.",
    "I'll answer that with a move of my own.",
]

def factual_move_reason(board: chess.Board, move: chess.Move) -> str:
    """Explain only basic positional facts that can be read from this move."""
    piece = board.piece_at(move.from_square)
    if piece is None:
        raise ValueError("The source square has no piece.")
    name = piece_name(piece.piece_type)
    destination = chess.square_name(move.to_square)
    file_index = chess.square_file(move.to_square)
    rank_index = chess.square_rank(move.to_square)

    if piece.piece_type == chess.PAWN and file_index in (3, 4) and rank_index in (3, 4):
        return "This pawn is moving into one of the central squares."
    if piece.piece_type in (chess.KNIGHT, chess.BISHOP):
        home_rank = 0 if piece.color == chess.WHITE else 7
        if chess.square_rank(move.from_square) == home_rank:
            return f"I'm developing my {name} away from its starting square."
    if 2 <= file_index <= 5 and 2 <= rank_index <= 5:
        return f"My {name} is moving toward the center."
    return f"I'm placing my {name} on {destination}; let's see how you respond."

CHECK_LINES = [
    "And that's check — your king is under attack.",
    "That gives check. Your king needs an answer.",
    "Check! You'll need to respond to the king threat.",
    "I also put your king in check with that move.",
]

AI_ERROR_LINES = [
    "You're right to call that out. My suggested move was not legal. Sorry — I'll correct it: {replacement}.",
    "Good catch. I shouldn't have suggested an illegal move. I'll use {replacement} instead.",
    "You're right; that move fails the legality check. My mistake. The corrected move is {replacement}.",
    "Apologies — I checked again and that suggestion was invalid. I'll play {replacement}.",
    "Fair correction. I won't defend an illegal move. I'll replace it with {replacement}.",
    "You're right. That was an invalid suggestion, and I should have caught it. I'll move {replacement}.",
    "Thanks for checking. My previous suggestion was illegal. I'll correct the move to {replacement}.",
    "My mistake. The board rejects that move, so my legal replacement is {replacement}.",
    "You're right — I got that one wrong. Sorry. I'll play {replacement} instead.",
    "Good spot. I will not force an invalid move; the corrected move is {replacement}.",
    "I made a legality error there. Apologies. My replacement: {replacement}.",
    "You're correct. That suggestion was not playable. I'll use {replacement} as the legal move.",
]

ENGINE_FALLBACK_LINES = [
    "My move selector had a problem, so I'm using a move checked against the legal list: {replacement}.",
    "I couldn't verify the engine's suggestion. I'll use this emergency legal move instead: {replacement}.",
    "The move selector didn't return a usable move. The board-verified fallback is {replacement}.",
    "I won't guess at an invalid engine response. Here's a legal fallback: {replacement}.",
    "My move selection failed its check. I'll keep the game valid with {replacement}.",
]

AI_CAPTURE_LINES = [
    "I took your {captured} with {reply}.",
    "And now your {captured} is off the board — {reply}.",
    "I managed to capture your {captured}. My move is {reply}.",
    "Your {captured} is gone too. I'll play {reply}.",
    "That's a capture of your {captured}: {reply}.",
    "I spotted a capture on your {captured}. {reply}.",
    "Your {captured} has been collected. My move: {reply}.",
    "I answered by taking your {captured} with {reply}.",
    "There goes your {captured}. I'll use {reply}.",
    "A capture in return: your {captured} is taken by {reply}.",
    "I found a legal capture of your {captured}. {reply}.",
    "Your {captured} is now captured. I'll continue with {reply}.",
]

AMBIGUOUS_LINES = [
    "I found more than one legal move matching that description. Which piece or starting square did you mean?",
    "That description is ambiguous. Tell me the piece's starting square so I don't guess.",
    "There are multiple legal ways to make that move. Please specify the starting square.",
    "I don't want to guess which piece you mean. Can you add its starting square?",
]

CAPTURE_CLARIFY_LINES = [
    "The wording is unclear. I found these legal captures: {options}. Reply with the option number.",
    "Hold up — there is more than one matching capture. Did you mean {options}? Choose a number so I don't guess.",
    "I can see multiple captures matching that description: {options}. Which one are you calling?",
    "Let's be precise. The legal options are {options}. Reply 1, 2, or the matching starting square.",
    "That capture description is ambiguous. Here are the actual choices: {options}.",
    "I won't guess which piece you meant. Choose between {options}.",
    "Two (or more) pieces can make that capture. Pick one: {options}.",
    "I found these possibilities on the board: {options}. Which capture did you intend?",
]

UNKNOWN_MOVE_LINES = [
    "I couldn't identify a move in that message. Try notation like e4, Nf3, or a description like Pawn to e4.",
    "I didn't find a clear move there. Give me a move such as e4, Nf3, or Pawn from e2 to e4.",
    "I need a specific move to update the board. Try 'Knight to f3' or 'e2e4'.",
]

GAME_OVER_LINES = [
    "The game has ended: {result}",
    "That's the end of the game. {result}",
    "No more legal moves — {result}",
]


def piece_name(piece_type: int) -> str:
    return PIECE_NAMES.get(piece_type, "piece")


def describe_move(board: chess.Board, move: chess.Move) -> str:
    """Describe a move in plain words using the board before it is played."""
    if move not in board.legal_moves:
        raise ValueError("Cannot describe a move that is not legal in this position.")
    piece = board.piece_at(move.from_square)
    if piece is None:
        raise ValueError("The source square has no piece.")
    if board.is_castling(move):
        return "castle kingside" if chess.square_file(move.to_square) > chess.square_file(move.from_square) else "castle queenside"
    name = piece_name(piece.piece_type).title()
    destination = chess.square_name(move.to_square)
    if move.promotion:
        name += f" promoting to {piece_name(move.promotion)}"
    if board.is_en_passant(move) or board.is_capture(move):
        return f"{name} takes on {destination}"
    return f"{name} to {destination}"


class ChessDialogue:
    """Template-based dialogue. Inject a seeded RNG in tests for repeatability."""

    def __init__(self, rng: ChoiceSource | None = None) -> None:
        self.rng = rng or random.SystemRandom()

    def _pick(self, lines: list[str], **values: str) -> str:
        return self.rng.choice(lines).format(**values)

    def illegal_move(self, attempt: str, reason: str) -> str:
        line = self._pick(ILLEGAL_LINES, attempt=attempt, reason=reason)
        lowered = line.lower()
        if "illegal" not in lowered and "not legal" not in lowered:
            line = "Illegal move: " + line
        return line

    def forced_illegal_move(self) -> str:
        line = self.rng.choice(FORCED_LINES)
        lowered = line.lower()
        if not any(token in lowered for token in ("will not", "won't", "refuse")):
            line = "I will not accept that illegal move. " + line
        return line

    def ambiguous_move(self) -> str:
        return self.rng.choice(AMBIGUOUS_LINES)

    def ambiguous_capture(self, options: list[str]) -> str:
        rendered = "; or ".join(options)
        return self._pick(CAPTURE_CLARIFY_LINES, options=rendered)

    def unknown_move(self) -> str:
        return self.rng.choice(UNKNOWN_MOVE_LINES)

    def capture_reply(self, captured_piece: str, reply: str) -> str:
        return self._pick(CAPTURE_LINES, captured=captured_piece, reply=reply)

    def normal_reply(self, board_before: chess.Board, move: chess.Move) -> str:
        description = describe_move(board_before, move)
        piece = board_before.piece_at(move.from_square)
        assert piece is not None
        line = self.rng.choice(NORMAL_OPENERS)
        if board_before.gives_check(move):
            return f"{line} {description}. {self.rng.choice(CHECK_LINES)}"
        reason = factual_move_reason(board_before, move)
        return f"{line} {description}. {reason}"

    def ai_move_error(self, replacement: str) -> str:
        return self._pick(AI_ERROR_LINES, replacement=replacement)

    def engine_fallback(self, replacement: str) -> str:
        return self._pick(ENGINE_FALLBACK_LINES, replacement=replacement)

    def ai_capture_reply(self, captured_piece: str, reply: str) -> str:
        return self._pick(AI_CAPTURE_LINES, captured=captured_piece, reply=reply)

    def game_over(self, result: str) -> str:
        return self._pick(GAME_OVER_LINES, result=result)
