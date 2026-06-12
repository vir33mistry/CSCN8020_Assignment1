"""Policy helpers for Assignment 1."""
from __future__ import annotations
import numpy as np

class RandomBehaviorPolicy:
    """Uniform random behavior policy b(a|s)."""
    def __init__(self, action_count: int):
        self.action_count = action_count
        self.prob = 1.0 / action_count
    def sample(self, rng, state):
        return int(rng.integers(self.action_count))
    def probability(self, state, action):
        return self.prob

class GreedyTargetPolicy:
    """Deterministic greedy policy derived from Q(s,a)."""
    def __init__(self, action_count: int):
        self.action_count = action_count
    def greedy_action(self, q_values):
        return int(np.argmax(q_values))
    def probability(self, q_values, action):
        return 1.0 if action == self.greedy_action(q_values) else 0.0
