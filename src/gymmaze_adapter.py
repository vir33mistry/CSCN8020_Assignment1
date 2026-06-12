"""Optional Gym/GymMaze compatibility helper for CSCN8020 Assignment 1.

The assignment references the course HelloGymMaze/GymMaze environment. The
main algorithms in this submission use a custom deterministic GridWorldEnvironment
because the assignment also asks for the exact reward structure with grey states
and a goal state. This helper keeps the GymMaze reference explicit and testable
without making the notebook fail when the optional course package is not installed.
"""
from __future__ import annotations
from typing import Any, Dict


def check_gymmaze_availability() -> Dict[str, Any]:
    """Try to create the course GymMaze 5x5 environment.

    Returns a dictionary so the notebook can display whether the external course
    dependency is available. If installed, the function resets the environment
    and samples one action from the Gym action space.
    """
    try:
        import gym  # type: ignore
        import gym_maze  # type: ignore  # noqa: F401 - registers maze environments
    except Exception as exc:
        return {
            "gymmaze_available": False,
            "message": f"GymMaze is not installed in this runtime: {exc}",
            "how_to_install": "pip install git+https://github.com/ProfEspinosaAIML/HelloGymMaze.git",
        }

    try:
        env = gym.make("maze-sample-5x5-v0", enable_render=False)
        reset_result = env.reset()
        observation = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        action = env.action_space.sample()
        step_result = env.step(action)
        try:
            env.close()
        except Exception:
            pass
        return {
            "gymmaze_available": True,
            "environment_id": "maze-sample-5x5-v0",
            "observation_after_reset": str(observation),
            "sampled_action": int(action),
            "step_result_type": type(step_result).__name__,
            "note": "GymMaze was imported and a sample 5x5 maze interaction was executed.",
        }
    except Exception as exc:
        return {
            "gymmaze_available": False,
            "message": f"GymMaze import worked, but environment creation/test failed: {exc}",
            "how_to_install": "pip install git+https://github.com/ProfEspinosaAIML/HelloGymMaze.git",
        }
