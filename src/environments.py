"""GridWorld environments for CSCN8020 Assignment 1.

This module keeps environment dynamics separate from agents. The 5x5
environment follows the assignment statement: deterministic transitions,
invalid actions keep the agent in the same state, one goal state, and grey
penalty states.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple
import numpy as np

State = Tuple[int, int]

@dataclass(frozen=True)
class Action:
    name: str
    delta: State
    symbol: str

class GridWorldEnvironment:
    """Deterministic tabular GridWorld MDP."""
    def __init__(self, size: int = 5, goal_state: State = (4, 4),
                 grey_states: Iterable[State] = ((2, 2), (3, 0), (0, 4)),
                 goal_reward: float = 10.0, grey_reward: float = -5.0,
                 regular_reward: float = -1.0):
        self.size = size
        self.goal_state = goal_state
        self.grey_states = set(grey_states)
        self.actions: List[Action] = [
            Action("right", (0, 1), ">"),
            Action("left", (0, -1), "<"),
            Action("down", (1, 0), "v"),
            Action("up", (-1, 0), "^"),
        ]
        self.reward_grid = np.full((size, size), regular_reward, dtype=float)
        for state in self.grey_states:
            self.reward_grid[state] = grey_reward
        self.reward_grid[self.goal_state] = goal_reward

    def states(self) -> List[State]:
        return [(i, j) for i in range(self.size) for j in range(self.size)]

    def is_valid(self, state: State) -> bool:
        i, j = state
        return 0 <= i < self.size and 0 <= j < self.size

    def is_terminal(self, state: State) -> bool:
        return state == self.goal_state

    def step(self, state: State, action_index: int) -> Tuple[State, float, bool]:
        if self.is_terminal(state):
            return state, 0.0, True
        action = self.actions[action_index]
        next_state = (state[0] + action.delta[0], state[1] + action.delta[1])
        if not self.is_valid(next_state):
            next_state = state
        reward = float(self.reward_grid[next_state])
        done = self.is_terminal(next_state)
        return next_state, reward, done

    def action_count(self) -> int:
        return len(self.actions)

    def reward_table(self) -> np.ndarray:
        return self.reward_grid.copy()

class TwoByTwoGridWorld:
    """Small 2x2 GridWorld used for manual value-iteration verification."""
    def __init__(self, gamma: float = 1.0):
        self.gamma = gamma
        self.size = 2
        self.state_names = {(0,0): "s1", (0,1): "s2", (1,0): "s3", (1,1): "s4"}
        self.rewards = {(0,0): 5.0, (0,1): 10.0, (1,0): 1.0, (1,1): 2.0}
        self.actions = [Action("up", (-1,0), "^"), Action("down", (1,0), "v"),
                        Action("left", (0,-1), "<"), Action("right", (0,1), ">")]
    def states(self):
        return [(0,0), (0,1), (1,0), (1,1)]
    def is_valid(self, state):
        i, j = state
        return 0 <= i < 2 and 0 <= j < 2
    def step(self, state, action_index):
        """Return next state and reward for Problem 2.

        The assignment writes the reward as R(s), so this 2x2 verification
        uses the current-state reward. Invalid actions keep the agent in the
        same state, but the reward remains R(current_state).
        """
        action = self.actions[action_index]
        next_state = (state[0] + action.delta[0], state[1] + action.delta[1])
        if not self.is_valid(next_state):
            next_state = state
        return next_state, self.rewards[state], False
    def value_iteration_step(self, values):
        new_values = {}
        policy = {}
        for state in self.states():
            action_values = []
            for a in range(len(self.actions)):
                ns, r, _ = self.step(state, a)
                action_values.append(r + self.gamma * values[ns])
            best = max(action_values)
            new_values[state] = best
            policy[state] = [self.actions[i].name for i, v in enumerate(action_values) if abs(v-best) < 1e-9]
        return new_values, policy
