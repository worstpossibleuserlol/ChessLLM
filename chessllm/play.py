"""Play ChessLLM's conversational chess interface against a UCI chess engine."""

from __future__ import annotations

import argparse
from pathlib import Path

import chess
import chess.engine

from chessllm.game import GameSession


class UciMoveSelector:
    def __init__(self, engine: chess.engine.SimpleEngine, think_time: float) -> None:
        self.engine = engine
        self.limit = chess.engine.Limit(time=think_time)

    def __call__(
        self, board: chess.Board, legal_moves: list[chess.Move]
    ) -> chess.Move:
        result = self.engine.play(board, self.limit, root_moves=list(legal_moves))
        if result.move is None or result.move not in legal_moves:
            raise RuntimeError("The UCI engine did not return one of the legal moves.")
        return result.move


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Play a legal chess game with varied ChessLLM dialogue."
    )
    parser.add_argument(
        "--engine", required=True,
        help="Path to a UCI-compatible chess engine executable (for example, Stockfish).",
    )
    parser.add_argument("--think-time", type=float, default=0.25)
    parser.add_argument(
        "--human", choices=("white", "black"), default="white",
        help="Choose which color you play (default: white).",
    )
    args = parser.parse_args()

    if args.think_time <= 0:
        parser.error("--think-time must be greater than zero.")
    engine_path = Path(args.engine).expanduser()
    if not engine_path.is_file():
        parser.error(f"Engine executable was not found: {engine_path}")

    engine = chess.engine.SimpleEngine.popen_uci(str(engine_path))
    try:
        human_color = chess.WHITE if args.human == "white" else chess.BLACK
        session = GameSession(UciMoveSelector(engine, args.think_time), human_color)
        print("ChessLLM chess mode. Type /help, /board, /fen, /reset, or /quit.")
        print(session.board)
        if human_color == chess.BLACK:
            opening = session.play_engine_turn()
            print(f"ChessLLM: {opening}")
            print(session.board)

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
                print("Send SAN (e4, Nf3), UCI (e2e4), or wording (Pawn to e4).")
                print("Other commands: /board, /fen, /legal, /history, /reset, /quit.")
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
            if command == "/reset":
                session.reset()
                if human_color == chess.BLACK:
                    opening = session.play_engine_turn()
                    print(f"ChessLLM: {opening}")
                print(session.board)
                continue
            if not message:
                continue

            if session.board.turn != human_color:
                print("ChessLLM: It's my turn. Please wait for my move.")
                continue
            response = session.process_message(message)
            print(f"ChessLLM: {response}")
            print(session.board)
    finally:
        engine.quit()


if __name__ == "__main__":
    main()
