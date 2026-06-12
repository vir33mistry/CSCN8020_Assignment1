# CSCN8020 Assignment 1 - Reinforcement Learning Programming

**Student name:** Viraj Mistry  
**Student ID:** TODO_REPLACE_WITH_YOUR_STUDENT_ID

## Summary
This repository contains one Jupyter Notebook solution for CSCN8020 Assignment 1. It covers four reinforcement learning problems: pick-and-place robot MDP design, manual 2x2 gridworld value iteration, 5x5 gridworld value iteration with synchronous and in-place updates, and off-policy Monte Carlo with importance sampling.

## How to run
1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Open and run `CSCN8020_Assignment1.ipynb` from top to bottom.

## Repository structure
```text
CSCN8020_Assignment1/
├── README.md
├── requirements.txt
├── .gitignore
├── CSCN8020_Assignment1.ipynb
├── src/
│   ├── environments.py
│   ├── agents.py
│   ├── policies.py
│   └── utils.py
├── images/
│   ├── problem2_values_v0.png
│   ├── problem2_values_v1.png
│   ├── problem2_values_v2.png
│   ├── problem3_reward_heatmap.png
│   ├── problem3_convergence.png
│   ├── problem3_iteration_bar.png
│   ├── problem3_runtime_bar.png
│   ├── problem4_value_difference_heatmap.png
│   ├── problem4_vi_vs_mc_bar.png
│   ├── value_iteration_sync.png
│   ├── value_iteration_in_place.png
│   └── monte_carlo_policy.png
└── logs/
    └── sample_execution.log
```

## Visual outputs added
The notebook includes heatmaps and graphs where they are useful for evaluation:
- Problem 2 value heatmaps for V0, V1, and V2.
- Problem 3 reward heatmap, convergence graph, iteration comparison, and runtime comparison.
- Problem 4 value-difference heatmap and Value Iteration versus Monte Carlo bar chart.

## GymMaze / Course Library Note

The assignment PDF asks students to use the GymMaze/Gym development library from the course reference repository. This submission now includes `src/gymmaze_adapter.py`, which imports `gym` and `gym_maze`, registers the course 5x5 maze environment, and runs a small sample interaction when the dependency is installed. The main assignment algorithms still use the custom `GridWorldEnvironment` because Problems 3 and 4 require the exact CSCN8020 reward table with grey states and goal reward.

To install the course library, run:

```bash
pip install git+https://github.com/ProfEspinosaAIML/HelloGymMaze.git
```

## Assumptions and limitations
- For Problem 2, the reward is treated exactly as written in the assignment, R(s), meaning the current-state reward is used for the manual value-iteration calculation and code verification.
- A discount factor of gamma = 0.9 is used for the 5x5 value-iteration and Monte Carlo experiments so the comparison is consistent.
- Monte Carlo estimates are stochastic, so small numerical differences are expected even with a fixed seed.
- The one-page Brightspace PDF should be updated with your final public GitHub `.git` URL before submission.
