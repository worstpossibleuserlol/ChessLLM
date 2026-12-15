"""Play ChessLLM's conversational chess interface against a UCI chess engine."""

from __future__ import annotations

import argparse
from pathlib import Path

import chess
import chess.engine

from chessllm.game import GameSession
from chessllm.onboarding import run_onboarding


class UciMoveSelector:
    """UCI move selector that only returns moves in python-chess's legal list."""

    def __init__(
        self,
        engine: chess.engine.SimpleEngine,
        think_time: float,
        target_elo: int = 2800,
        threads: int | None = None,
        hash_mb: int | None = None,
    ) -> None:
        self.engine = engine
        self.limit = chess.engine.Limit(time=think_time)
        self.strength_status = self._configure_engine(
            target_elo=target_elo,
            threads=threads,
            hash_mb=hash_mb,
        )

    def _configure_engine(
        self,
        target_elo: int,
        threads: int | None,
        hash_mb: int | None,
    ) -> str:
        options = self.engine.options
        settings: dict[str, int | bool] = []
        notes: list[str] = []

        if target_elo > 0:
            if "UCI_Elo" in options and "UCI_LimitStrength" in options:
                elo_option = options["UCI_Elo"]
                minimum = getattr(elo_option, "min", None)
                maximum = getattr(elo_option, "max", None)
                if minimum is not None and maximum is not None and minimum <= target_elo <= maximum:
                    settings["UCI_LimitStrength"] = True
                    settings["UCI_Elo"] = target_elo
                    notes.append(
                        f"requested UCI rating limit: {target_elo} (engine setting; not a measured Elo)"
                    )
                else:
                    notes.append(
                        f"engine cannot set UCI_Elo={target_elo}; supported range is "
                        f"{minimum}–{maximum}. Its default strength is unchanged."
                    )
            else:
                notes.append(
                    "engine does not expose both UCI_LimitStrength and UCI_Elo; "
                    "its default strength is unchanged."
                )

        if threads is not None:
            option = options.get("Threads")
            if option is not None and (option.min is None or option.min <= threads) and (
                option.max is None or threads <= option.max
            ):
                settings["Threads"] = threads
            else:
                notes.append("the engine does not support the requested Threads setting.")

        if hash_mb is not None:
            option = options.get("Hash")
            if option is not None and (option.min is None or option.min <= hash_mb) and (
                option.max is None or hash_mb <= option.max
            ):
                settings["Hash"] = hash_mb
            else:
                notes.append("the engine does not support the requested Hash setting.")

        if settings:
            try:
                self.engine.configure(settings)
            except (chess.engine.EngineError, ValueError) as exc:
                notes.append(f"engine configuration failed: {exc}")
        return " ".join(notes) if notes else "Using the engine's default configuration."

    def __call__(
        self, board: chess.Board, legal_moves: list[chess.Move]
    ) -> chess.Move:
        if not legal_moves:
            raise RuntimeError("There are no legal moves in this position.")
        result = self.engine.play(
            board,
            self.limit,
            root_moves=list(legal_moves),
        )
        if result.move is None or result.move not in legal_moves:
            raise RuntimeError(
                "The UCI engine did not return one of the verified legal moves."
            )
        return result.move


def _start_game(
    selector: UciMoveSelector,
    human_color: chess.Color,
    tried_early_black_move: bool = False,
    first_move: str | None = None,
) -> None:
    session = GameSession(selector, human_color)
    print()
    if human_color == chess.BLACK:
        opening = session.play_engine_turn()
        if tried_early_black_move:
            print(
                "ChessLLM: White always moves first, slick. This isn't "
                "multi-dimensional chess. I'll open with a verified legal move."
            )
        print(f"ChessLLM: {opening}")
        print(session.board)
    elif first_move:
        response = session.process_message(first_move)
        print(f"ChessLLM: {response}")
        print(session.board)
    else:
        print("ChessLLM: The white pieces move first. I'll wait for your move.")
        print(session.board)

    print("Type /help to see game commands.")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        command = message.lower()
        if command in {"/quit", "/exit"}:
            break
        if command == "/help":
            print("Moves: e4, Nf3, e2e4, Pawn to e4, or Pawn takes pawn.")
            print("Commands: /board, /fen, /legal, /history, /hint, /undo, /new, /resign, /draw, /quit.")
            continue
        if command == "/board":
            print(session.board)
            continue
        if command == "/fen":
            print(session.board.fen())
            continue
        if command == "/legal":
            print(session.legal_moves_text())
            continue
        if command == "/history":
            print(session.move_history_text())
            continue
        if command == "/hint":
            print(session.hint_text())
            continue
        if command == "/undo":
            print(session.undo_text())
            print(session.board)
            continue
        if command == "/new":
            session.reset()
            if human_color == chess.BLACK:
                print(f"ChessLLM: {session.play_engine_turn()}")
            else:
                print("ChessLLM: New game! White moves first — your turn.")
            print(session.board)
            continue
        if command == "/resign":
            print(session.resign_text())
            print(session.board)
            continue
        if command == "/draw":
            print(session.claim_draw_text())
            continue
        if not message:
            continue

        response = session.process_message(message)
        print(f"ChessLLM: {response}")
        print(session.board)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Play conversational chess with verified legal move handling."
    )
    parser.add_argument(
        "--engine", required=True,
        help="Path to a UCI-compatible engine executable.",
    )
    parser.add_argument("--think-time", type=float, default=1.0)
    parser.add_argument(
        "--human", choices=("ask", "white", "black"), default="ask",
        help="Choose a side directly or use the welcome conversation (default: ask).",
    )
    parser.add_argument(
        "--target-elo", type=int, default=2800,
        help="Request this UCI_Elo setting when supported by the engine (default: 2800).",
    )
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--hash-mb", type=int, default=None)
    args = parser.parse_args()

    if args.think_time <= 0:
        parser.error("--think-time must be greater than zero.")
    if args.target_elo < 0:
        parser.error("--target-elo cannot be negative; use 0 to leave engine strength unchanged.")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be at least 1.")
    if args.hash_mb is not None and args.hash_mb < 1:
        parser.error("--hash-mb must be at least 1.")

    engine_path = Path(args.engine).expanduser()
    if not engine_path.is_file():
        parser.error(f"Engine executable was not found: {engine_path}")

    engine = chess.engine.SimpleEngine.popen_uci(str(engine_path))
    try:
        selector = UciMoveSelector(
            engine,
            think_time=args.think_time,
            target_elo=args.target_elo,
            threads=args.threads,
            hash_mb=args.hash_mb,
        )
        print(f"ChessLLM engine: {selector.strength_status}")

        if args.human == "ask":
            choice = run_onboarding()
            if choice is None:
                return
            _start_game(
                selector,
                choice.human_color,
                tried_early_black_move=choice.tried_to_move_before_white,
                first_move=choice.first_move,
            )
        else:
            human_color = chess.WHITE if args.human == "white" else chess.BLACK
            _start_game(selector, human_color)
    finally:
        engine.quit()


if __name__ == "__main__":
    main()
