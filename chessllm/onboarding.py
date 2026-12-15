"""Friendly yes/no and color-selection flow for ChessLLM."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable, Protocol

import chess

from chessllm.game import parse_move


class ChoiceSource(Protocol):
    def choice(self, values: list[str]) -> str: ...


@dataclass(frozen=True)
class OnboardingChoice:
    human_color: chess.Color
    first_move: str | None = None
    tried_to_move_before_white: bool = False


GREETINGS = [
    "Hello, User! Would you like to play chess with me? You can say yes or no.",
    "Hey there! Fancy a chess game? Just say yes or no.",
    "Hello! Ready for a game of chess together? Say yes or no.",
    "Welcome! Would you like to challenge me to a chess game?",
    "Hi, chess player! Shall we play a game?",
]

YES_RESPONSES = [
    "Great! Which side would you like: White or Black?",
    "Wonderful. Pick your side — White or Black?",
    "Let's do it! Would you like to play White or Black?",
    "Excellent. Choose your pieces: White or Black?",
]

NO_RESPONSES = [
    "That's alright! It was nice talking with you.",
    "No problem. Thanks for stopping by. Have a good one!",
    "All good! Maybe another time. It was nice talking with you.",
    "Fair enough. Thanks for chatting with me!",
    "No worries. I'll be here when you feel like a game.",
]

INVALID_YES_NO = [
    "I didn't catch that. Would you like to play? Please say yes or no.",
    "I'm not sure yet — is that a yes or a no?",
    "One tiny opening question first: yes or no?",
]

WHITE_SELECTED = [
    "White it is! White moves first, so I'll wait for your opening move.",
    "You've got White. You have the first move — the board is yours.",
    "White selected. I'll wait for your first move.",
]

BLACK_SELECTED = [
    "Black it is! I'll take White and make the opening move.",
    "You're playing Black. White moves first, so I'll open the game.",
    "Black pieces for you. I'll start as White.",
]

BLACK_TOO_EARLY = [
    "Hold on — White always moves first! This isn't multi-dimensional chess, slick. I'll open with a legal move.",
    "You're Black, so you can't make the first move. White starts; I'll make the opening move now.",
    "Not quite! White has the first turn. I'll make a legal opening move, then it's your turn.",
    "Black moves second. No alternate chess dimension today — I'll open as White.",
    "That's an early move from Black! White starts, so I'll make the first move.",
]

INVALID_SIDE = [
    "Choose White or Black so I know which pieces you want.",
    "I need a side first: White or Black?",
    "Which color are you playing — White or Black?",
]

YES_WORDS = {
    "yes", "y", "yeah", "yep", "yup", "sure", "okay", "ok",
    "of course", "absolutely", "lets play", "let's play",
    "i do", "i would", "why not", "go ahead", "start",
}
NO_WORDS = {
    "no", "n", "nope", "nah", "not now", "no thanks",
    "no thank you", "i don't", "i do not", "rather not",
    "maybe later", "not today", "stop",
}


def classify_yes_no(message: str) -> str | None:
    """Classify clear affirmative/negative answers; return None if uncertain."""
    cleaned = re.sub(r"[^a-z' ]", " ", message.lower().replace("’", "'"))
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None
    if cleaned in NO_WORDS or any(
        cleaned.startswith(word + " ") for word in NO_WORDS
    ):
        return "no"
    if cleaned in YES_WORDS or any(
        cleaned.startswith(word + " ") for word in YES_WORDS
    ):
        return "yes"
    return None


def parse_side(message: str) -> chess.Color | None:
    """Return the requested color only when exactly one side is named."""
    lowered = message.lower()
    white = bool(re.search(r"\bwhite\b", lowered))
    black = bool(re.search(r"\bblack\b", lowered))
    if white == black:
        return None
    return chess.WHITE if white else chess.BLACK


def _remove_side_word(message: str) -> str:
    return re.sub(r"\b(?:white|black)\b", " ", message, flags=re.I).strip(" ,.!?;:")


def _has_move_intent(text: str) -> bool:
    if not text.strip():
        return False
    return parse_move(chess.Board(), text).status != "no_move"


def run_onboarding(
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    rng: ChoiceSource | None = None,
) -> OnboardingChoice | None:
    """Run greeting, yes/no, and color selection. None means the user declined."""
    chooser = rng or random.SystemRandom()
    output_fn(chooser.choice(GREETINGS))

    while True:
        answer = input_fn("You: ")
        decision = classify_yes_no(answer)
        if decision == "no":
            output_fn(chooser.choice(NO_RESPONSES))
            return None
        if decision == "yes":
            output_fn(chooser.choice(YES_RESPONSES))
            break
        output_fn(chooser.choice(INVALID_YES_NO))

    while True:
        answer = input_fn("You (White or Black): ").strip()
        side = parse_side(answer)
        if side is None:
            output_fn(chooser.choice(INVALID_SIDE))
            continue

        remainder = _remove_side_word(answer)
        if side == chess.BLACK:
            early = _has_move_intent(remainder)
            output_fn(
                chooser.choice(BLACK_TOO_EARLY if early else BLACK_SELECTED)
            )
            return OnboardingChoice(
                human_color=chess.BLACK,
                first_move=None,
                tried_to_move_before_white=early,
            )

        first_move = remainder if _has_move_intent(remainder) else None
        output_fn(chooser.choice(WHITE_SELECTED))
        return OnboardingChoice(
            human_color=chess.WHITE,
            first_move=first_move,
            tried_to_move_before_white=False,
        )
