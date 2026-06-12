"""RL agents used in CSCN8020 Assignment 1.

The implementations are intentionally explicit so the notebook can map the
Python code to Sutton and Barto pseudocode: Bellman optimality backup for value
iteration and weighted importance sampling for off-policy Monte Carlo control.
"""
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from .environments import GridWorldEnvironment, State
from .policies import RandomBehaviorPolicy, GreedyTargetPolicy

@dataclass
class ExperimentResult:
    values: np.ndarray
    policy_symbols: np.ndarray
    iterations_or_episodes: int
    elapsed_seconds: float
    log_lines: List[str]

class ValueIterationAgent:
    def __init__(self, env: GridWorldEnvironment, gamma: float = 0.9, theta: float = 1e-6, max_iterations: int = 10000):
        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations
        self.values = np.zeros((env.size, env.size), dtype=float)

    def bellman_backup(self, state: State, values: np.ndarray) -> Tuple[float, int]:
        if self.env.is_terminal(state):
            return 0.0, 0
        action_returns = []
        for a in range(self.env.action_count()):
            next_state, reward, _ = self.env.step(state, a)
            action_returns.append(reward + self.gamma * values[next_state])
        best_action = int(np.argmax(action_returns))
        return float(action_returns[best_action]), best_action

    def run(self, in_place: bool = False) -> ExperimentResult:
        log = [f"ValueIteration start | in_place={in_place} gamma={self.gamma} theta={self.theta}"]
        start = time.perf_counter()
        for iteration in range(1, self.max_iterations + 1):
            delta = 0.0
            if in_place:
                target_values = self.values
            else:
                target_values = self.values.copy()
                new_values = self.values.copy()
            for state in self.env.states():
                if self.env.is_terminal(state):
                    continue
                old_v = self.values[state]
                new_v, _ = self.bellman_backup(state, target_values)
                if in_place:
                    self.values[state] = new_v
                else:
                    new_values[state] = new_v
                delta = max(delta, abs(old_v - new_v))
            if not in_place:
                self.values = new_values
            if iteration == 1 or iteration % 10 == 0 or delta < self.theta:
                log.append(f"iteration={iteration}, delta={delta:.8f}")
            if delta < self.theta:
                break
        elapsed = time.perf_counter() - start
        policy = self.extract_policy_symbols()
        log.append(f"ValueIteration end | iterations={iteration} elapsed={elapsed:.6f}s")
        return ExperimentResult(self.values.copy(), policy, iteration, elapsed, log)

    def extract_policy_symbols(self) -> np.ndarray:
        policy = np.empty((self.env.size, self.env.size), dtype=object)
        for state in self.env.states():
            if self.env.is_terminal(state):
                policy[state] = "G"
            else:
                _, a = self.bellman_backup(state, self.values)
                policy[state] = self.env.actions[a].symbol
        return policy

class OffPolicyMonteCarloAgent:
    def __init__(self, env: GridWorldEnvironment, gamma: float = 0.9, episodes: int = 20000,
                 max_steps: int = 200, seed: int = 8020):
        self.env = env
        self.gamma = gamma
        self.episodes = episodes
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros((env.size, env.size, env.action_count()), dtype=float)
        self.C = np.zeros_like(self.Q)
        self.behavior_policy = RandomBehaviorPolicy(env.action_count())
        self.target_policy = GreedyTargetPolicy(env.action_count())

    def generate_episode(self):
        non_terminal = [s for s in self.env.states() if not self.env.is_terminal(s)]
        state = non_terminal[int(self.rng.integers(len(non_terminal)))]
        episode = []
        for _ in range(self.max_steps):
            action = self.behavior_policy.sample(self.rng, state)
            next_state, reward, done = self.env.step(state, action)
            episode.append((state, action, reward))
            state = next_state
            if done:
                break
        return episode

    def run(self) -> ExperimentResult:
        log = [f"OffPolicyMC start | episodes={self.episodes} gamma={self.gamma} max_steps={self.max_steps}"]
        start = time.perf_counter()
        completed = 0
        for ep in range(1, self.episodes + 1):
            episode = self.generate_episode()
            if episode and self.env.is_terminal(self.env.step(episode[-1][0], episode[-1][1])[0]):
                completed += 1
            G = 0.0
            W = 1.0
            for state, action, reward in reversed(episode):
                G = self.gamma * G + reward
                idx = (state[0], state[1], action)
                self.C[idx] += W
                self.Q[idx] += (W / self.C[idx]) * (G - self.Q[idx])
                greedy_action = int(np.argmax(self.Q[state]))
                if action != greedy_action:
                    break
                W = W / self.behavior_policy.probability(state, action)
            if ep == 1 or ep % max(1, self.episodes // 5) == 0:
                log.append(f"episode={ep}, terminal_episodes={completed}")
        elapsed = time.perf_counter() - start
        values = np.max(self.Q, axis=2)
        values[self.env.goal_state] = 0.0
        policy = self.extract_policy_symbols()
        log.append(f"OffPolicyMC end | episodes={self.episodes} terminal_episodes={completed} elapsed={elapsed:.6f}s")
        return ExperimentResult(values, policy, self.episodes, elapsed, log)

    def extract_policy_symbols(self) -> np.ndarray:
        policy = np.empty((self.env.size, self.env.size), dtype=object)
        for state in self.env.states():
            if self.env.is_terminal(state):
                policy[state] = "G"
            else:
                a = int(np.argmax(self.Q[state]))
                policy[state] = self.env.actions[a].symbol
        return policy
