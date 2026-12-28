"""CSE 445 Assignment 3, Problem 1(d): tabular Q-learning in a 2x2 GridWorld.

Coordinates follow the picture in the handout: the first number moves
left/right and the second moves down/up.

    (0,1)        (1,1) Goal, +1
    (0,0) Start  (1,0)
"""
import json
from pathlib import Path

import numpy as np

ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
MOVES = {"UP": (0, 1), "DOWN": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
STATES = [(0, 0), (0, 1), (1, 0), (1, 1)]
INDEX = {s: i for i, s in enumerate(STATES)}
START, GOAL = (0, 0), (1, 1)
ALPHA, GAMMA, EPSILON, EPISODES, SEED = 0.1, 0.9, 0.1, 500, 42


def step(state, action):
    """Return (next_state, reward, done). Moves off the grid change nothing."""
    dx, dy = MOVES[action]
    nxt = (state[0] + dx, state[1] + dy)
    if nxt not in INDEX:
        nxt = state
    return nxt, float(nxt == GOAL), nxt == GOAL


def choose_action(q_row, epsilon, rng):
    """Epsilon-greedy choice; ties between best actions are broken at random."""
    if rng.random() < epsilon:
        return int(rng.integers(len(ACTIONS)))
    return int(rng.choice(np.flatnonzero(q_row == q_row.max())))


def train(episodes=EPISODES, epsilon=EPSILON, seed=SEED):
    rng = np.random.default_rng(seed)
    q = np.zeros((len(STATES), len(ACTIONS)))
    steps_log, reward_log = [], []
    for _ in range(episodes):
        state, done, steps, total = START, False, 0, 0.0
        while not done:
            a = choose_action(q[INDEX[state]], epsilon, rng)
            nxt, reward, done = step(state, ACTIONS[a])
            # Nothing follows the terminal state, so its future value is 0.
            future = 0.0 if done else q[INDEX[nxt]].max()
            td_error = reward + GAMMA * future - q[INDEX[state], a]
            q[INDEX[state], a] += ALPHA * td_error
            state, steps, total = nxt, steps + 1, total + reward
        steps_log.append(steps)
        reward_log.append(total)
    return q, steps_log, reward_log


def theoretical_q(sweeps=200):
    """Exact Q* by repeatedly applying the Bellman optimality equation."""
    q = np.zeros((len(STATES), len(ACTIONS)))
    for _ in range(sweeps):
        for s in STATES[:-1]:
            for a, name in enumerate(ACTIONS):
                nxt, r, done = step(s, name)
                q[INDEX[s], a] = r + (0 if done else GAMMA * q[INDEX[nxt]].max())
    return q


def policy(q, tol=1e-6):
    return {str(s): [ACTIONS[a] for a in np.flatnonzero(q[INDEX[s]] >= q[INDEX[s]].max() - tol)]
            for s in STATES[:-1]}


def show(q, title):
    print(f"\n{title}")
    print(f"{'State':<10}" + "".join(f"{a:>10}" for a in ACTIONS))
    for s in STATES:
        label = str(s) + ("*" if s == GOAL else "")
        print(f"{label:<10}" + "".join(f"{v:>10.4f}" for v in q[INDEX[s]]))


if __name__ == "__main__":
    q, steps, rewards = train()
    print(f"alpha={ALPHA} gamma={GAMMA} epsilon={EPSILON} episodes={EPISODES} seed={SEED}")
    for a in range(0, EPISODES, 100):
        print(f"Episodes {a + 1:>3}-{a + 100:<3}: mean steps = {np.mean(steps[a:a + 100]):.2f}, "
              f"mean reward = {np.mean(rewards[a:a + 100]):.2f}")
    show(q, "Final learned Q-table (* = terminal state)")
    print("\nLearned greedy policy:", policy(q))
    exact = theoretical_q()
    show(exact, "Theoretical Q* (Bellman optimality equation)")
    print("\nOptimal policy, including ties:", policy(exact))
    # Extra check: pure exploration visits every pair often enough to converge.
    q_long, _, _ = train(episodes=5000, epsilon=1.0)
    show(q_long, "Extra check: 5000 episodes with epsilon = 1.0")
    print(f"\nLargest |Q - Q*| in the extra check: {np.abs(q_long - exact).max():.2e}")
    Path(__file__).with_name("q_learning_results.json").write_text(json.dumps({
        "q": q.tolist(), "exact": exact.tolist(), "steps": steps, "policy": policy(q),
        "optimal": policy(exact), "long_error": float(np.abs(q_long - exact).max())}))
