"""Streamlit interface for the Tic-Tac-Toe AI.

Run with:  streamlit run app.py

The page lets a human play against the computer and shows, after every AI
move, which cell the search chose, how many game states it visited and how
long the search took.  Those numbers are the visible side of the evaluation.
"""

from __future__ import annotations

import streamlit as st

from agents import AlphaBetaAgent, MinimaxAgent, RandomAgent
from game import (
    DRAW,
    EMPTY,
    O,
    X,
    apply_move,
    is_terminal,
    new_board,
    other,
    result,
    winning_line,
)

DIFFICULTIES = {
    "Random (easy)": RandomAgent,
    "Minimax (unbeatable, no pruning)": MinimaxAgent,
    "Alpha-Beta (unbeatable, pruned)": AlphaBetaAgent,
}

CELL_NAMES = ["top-left", "top-centre", "top-right",
              "middle-left", "centre", "middle-right",
              "bottom-left", "bottom-centre", "bottom-right"]

st.set_page_config(page_title="Tic-Tac-Toe AI", page_icon="⭕", layout="wide")

st.markdown(
    """
    <style>
    /* The board is a 3x3 grid of square buttons with large marks. */
    .st-key-board [data-testid="stBaseButton-secondary"] {
        aspect-ratio: 1 / 1;
        height: auto;
        min-height: 104px;
        border-radius: 14px;
        border: 2px solid #cfd8dc;
        background: #ffffff;
    }
    .st-key-board [data-testid="stBaseButton-secondary"]:hover {
        border-color: #2e7d32;
        background: #f4fbf5;
    }
    .st-key-board [data-testid="stBaseButton-secondary"] p {
        font-size: 58px;
        line-height: 1;
        font-weight: 800;
        color: #1b1f23;
    }
    .st-key-board [data-testid="stBaseButton-secondary"]:disabled p {
        color: #1b1f23;
        opacity: 1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def make_agent(name: str):
    """Create a fresh agent for the chosen difficulty."""
    return DIFFICULTIES[name]()


def init_state() -> None:
    st.session_state.setdefault("board", new_board())
    st.session_state.setdefault("human", X)
    st.session_state.setdefault("ai", O)
    st.session_state.setdefault("turn", X)
    st.session_state.setdefault("log", [])
    st.session_state.setdefault("last_ai", None)
    st.session_state.setdefault("difficulty", list(DIFFICULTIES)[2])
    st.session_state.setdefault("human_first", True)


def new_game(human_symbol: str, human_first: bool, difficulty: str) -> None:
    """Clear the board and, if the computer starts, let it play once."""
    st.session_state.board = new_board()
    st.session_state.human = human_symbol
    st.session_state.ai = other(human_symbol)
    st.session_state.turn = X
    st.session_state.log = []
    st.session_state.last_ai = None
    st.session_state.difficulty = difficulty
    st.session_state.human_first = human_first
    if not human_first:
        ai_move()


def ai_move() -> None:
    """Let the computer play the current position and record what it explored."""
    board = st.session_state.board
    if is_terminal(board) or st.session_state.turn != st.session_state.ai:
        return

    agent = make_agent(st.session_state.difficulty)
    search = agent.choose_move(board, st.session_state.ai)
    st.session_state.board = apply_move(board, search.move, st.session_state.ai)
    st.session_state.turn = other(st.session_state.turn)
    st.session_state.last_ai = {
        "agent": agent.name,
        "move": search.move,
        "cell": CELL_NAMES[search.move],
        "score": search.score,
        "nodes": search.nodes,
        "pruned": search.pruned,
        "ms": search.time_ms,
        "plies": len(st.session_state.log) + 1,
    }
    st.session_state.log.append(
        {
            "AI move": len(st.session_state.log) + 1,
            "Cell": f"{search.move} ({CELL_NAMES[search.move]})",
            "Algorithm": agent.name,
            "Score": search.score,
            "Nodes explored": search.nodes,
            "Branches pruned": search.pruned,
            "Time (ms)": round(search.time_ms, 2),
        }
    )


def human_move(index: int) -> None:
    """Place the human's mark, then answer with the computer's move."""
    board = st.session_state.board
    if board[index] != EMPTY or is_terminal(board):
        return
    if st.session_state.turn != st.session_state.human:
        return
    st.session_state.board = apply_move(board, index, st.session_state.human)
    st.session_state.turn = other(st.session_state.turn)
    ai_move()


def status_line() -> tuple[str, str]:
    """Return (headline, detail) describing the current state of the game."""
    board = st.session_state.board
    outcome = result(board)

    if outcome == DRAW:
        return "It's a draw.", "Neither side can force a win from here."
    if outcome is not None:
        if outcome == st.session_state.ai:
            return "The AI wins.", "A perfect search does not miss a forced win."
        return "You win!", "The AI lost, which should not happen on minimax or alpha-beta."

    if st.session_state.turn == st.session_state.human:
        return (
            f"Your turn ({st.session_state.human}).",
            "Pick an empty square on the board.",
        )
    return "The AI is thinking...", ""


init_state()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Game settings")
    difficulty = st.radio(
        "AI difficulty",
        list(DIFFICULTIES),
        index=list(DIFFICULTIES).index(st.session_state.difficulty),
    )
    symbol = st.radio("Play as", [X, O], horizontal=True,
                      index=0 if st.session_state.human == X else 1)
    first = st.radio("Who starts?", ["You", "The AI"], horizontal=True,
                     index=0 if st.session_state.human_first else 1)

    if st.button("New game", type="primary", width="stretch"):
        new_game(symbol, first == "You", difficulty)
        st.rerun()

    if (difficulty != st.session_state.difficulty
            or symbol != st.session_state.human
            or (first == "You") != st.session_state.human_first):
        st.info("Press **New game** to apply these settings.")

    st.divider()
    st.subheader("What each level does")
    st.markdown(
        "- **Random** picks any legal square, so it is easy to beat.\n"
        "- **Minimax** scores every reachable position and assumes both sides "
        "play perfectly.\n"
        "- **Alpha-Beta** is the same search with pruning: it skips branches "
        "that cannot change the result, so it visits far fewer states."
    )

# ---------------------------------------------------------------- header
st.title("Tic-Tac-Toe AI")
st.caption(
    "Minimax search with alpha-beta pruning, built for the Artificial "
    "Intelligence Lab practical project."
)

board = st.session_state.board
headline, detail = status_line()
outcome = result(board)

left, right = st.columns([1.15, 1], gap="large")

# ---------------------------------------------------------------- board
with left:
    st.subheader(headline)
    if detail:
        st.caption(detail)

    win = winning_line(board, X) or winning_line(board, O)
    board_box = st.container(key="board")
    with board_box:
        for row in range(3):
            columns = st.columns(3, gap="small")
            for col in range(3):
                index = row * 3 + col
                cell = board[index]
                label = "·" if cell == EMPTY else cell
                is_winning_cell = win is not None and index in win
                disabled = (
                    cell != EMPTY
                    or is_terminal(board)
                    or st.session_state.turn != st.session_state.human
                )
                with columns[col]:
                    st.button(
                        f"**{label}**" if is_winning_cell else label,
                        key=f"cell_{index}",
                        disabled=disabled,
                        on_click=human_move,
                        args=(index,),
                        width="stretch",
                    )

    if win is not None:
        st.caption(
            f"{board[win[0]]} completes "
            + ", ".join(CELL_NAMES[i] for i in win)
            + "."
        )
    elif st.session_state.human_first is False and not st.session_state.log:
        st.caption("The AI opens the game; its first move appears on the right.")

# ---------------------------------------------------------------- AI panel
with right:
    st.subheader("AI move")
    last = st.session_state.last_ai
    if last is None:
        st.info("No AI move yet. Play a square, or press **New game** with the AI starting.")
    else:
        st.markdown(
            f"**{last['agent']}** played cell **{last['move']}** ({last['cell']})."
        )
        metric_a, metric_b = st.columns(2)
        metric_a.metric("Nodes explored", f"{last['nodes']:,}")
        metric_b.metric("Search time", f"{last['ms']:.1f} ms")
        metric_c, metric_d = st.columns(2)
        metric_c.metric("Position score", last["score"],
                        help="+10 is a forced win for the AI, 0 is a draw, "
                             "negative is a forced loss.")
        metric_d.metric("Branches pruned", f"{last['pruned']:,}")

    with st.expander("How the search works"):
        st.markdown(
            "**Board.** Nine cells in a tuple; a move returns a new board, so "
            "the search never has to undo anything.\n\n"
            "**Minimax.** The AI is the maximiser and the human is the "
            "minimiser. A finished game scores `10 - depth` for an AI win, "
            "`depth - 10` for a loss and `0` for a draw, so the search prefers "
            "to win sooner and lose later. Every node is counted.\n\n"
            "**Alpha-beta pruning.** The same recursion with two bounds, "
            "`alpha` (the best the maximiser can already guarantee) and `beta` "
            "(the best the minimiser can already guarantee). When `beta <= alpha` "
            "the opponent would never allow play to reach this branch, so the "
            "remaining moves are skipped and counted as pruned.\n\n"
            "**Move ordering.** Squares are tried centre, then corners, then "
            "edges. Ordering cannot change plain minimax's answer, but a strong "
            "move found early raises `alpha` sooner and makes pruning bite."
        )

st.divider()

st.subheader("This game")
if st.session_state.log:
    st.dataframe(
        st.session_state.log,
        hide_index=True,
        width="stretch",
        column_config={
            "AI move": st.column_config.NumberColumn("Move", width="small"),
            "Cell": st.column_config.TextColumn("Cell", width="medium"),
            "Algorithm": st.column_config.TextColumn("Algorithm", width="medium"),
            "Score": st.column_config.NumberColumn("Score", width="small"),
            "Nodes explored": st.column_config.NumberColumn("Nodes explored", width="medium"),
            "Branches pruned": st.column_config.NumberColumn("Branches pruned", width="medium"),
            "Time (ms)": st.column_config.NumberColumn("Time (ms)", width="small"),
        },
    )
    total_nodes = sum(row["Nodes explored"] for row in st.session_state.log)
    st.caption(f"Total nodes explored by the AI this game: {total_nodes:,}")
else:
    st.caption("The table fills in as the AI moves.")

st.caption(
    "Run `python benchmark.py` to regenerate the node-count comparison in "
    "`results/benchmark_chart.png`."
)
