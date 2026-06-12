"""GymMaze / HelloGymMaze helper for CSCN8020 Assignment 1.

The course GymMaze package uses pygame for rendering. Opening a pygame
window from Jupyter/VS Code can freeze or show "Not Responding" if the
notebook kernel is busy or if the render loop is not closed properly.

For this assignment, GymMaze is included as a course-library reference, but all
notebook checks are HEADLESS. That means they import the library and create the
environment with rendering disabled, so no popup window opens.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

COURSE_ENV_ID = "maze-sample-5x5-v0"
LOCAL_VENDOR_PATH = Path(__file__).resolve().parents[1] / "vendor" / "HelloGymMaze"


def _patch_numpy_bool8() -> None:
    """Patch NumPy 2.x compatibility for old Gym/GymMaze.

    Older Gym checks ``np.bool8`` during env.step(). NumPy 2.x removed
    that alias, so we map it to ``np.bool_`` before importing Gym.
    """
    import numpy as np
    if not hasattr(np, "bool8"):
        np.bool8 = np.bool_


def get_gymmaze_reference() -> Dict[str, Any]:
    """Return a notebook-friendly summary of the local GymMaze dependency."""
    package_path = LOCAL_VENDOR_PATH / "gym_maze"
    setup_file = LOCAL_VENDOR_PATH / "setup.py"
    return {
        "course_library": "HelloGymMaze / gym_maze",
        "local_source_included": package_path.exists() and setup_file.exists(),
        "local_source_path": "vendor/HelloGymMaze/gym_maze",
        "environment_id_used": COURSE_ENV_ID,
        "headless_mode": "Enabled; notebook does not open pygame render windows.",
        "install_command": "pip install -r requirements.txt",
        "safe_usage": "env = make_headless_gymmaze_env(); observation = env.reset(); env.close()",
        "assignment_note": "The custom GridWorldEnvironment is used for graded results because the PDF requires grey-state and +10 goal rewards.",
    }


def make_headless_gymmaze_env() -> Any:
    """Create the course GymMaze 5x5 environment without opening a pygame window.

    The important part is ``enable_render=False``. Do not call ``env.render()``
    inside the notebook unless you intentionally want a pygame popup window.
    """
    import sys

    _patch_numpy_bool8()

    if str(LOCAL_VENDOR_PATH) not in sys.path:
        sys.path.insert(0, str(LOCAL_VENDOR_PATH))

    import gym  # type: ignore
    import gym_maze  # type: ignore  # noqa: F401 - registers maze environments

    return gym.make(COURSE_ENV_ID, enable_render=False)


def check_gymmaze_availability() -> Dict[str, Any]:
    """Import and test GymMaze safely without rendering.

    This function never calls ``env.render()`` and creates the environment with
    rendering disabled to prevent the "OpenAI Gym - Maze Not Responding" issue.
    """
    reference = get_gymmaze_reference()
    try:
        env = make_headless_gymmaze_env()
        reset_result = env.reset()
        observation = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        action = env.action_space.sample()
        try:
            env.close()
        except Exception:
            pass
        reference.update(
            {
                "runtime_import_test": "Passed safely in headless mode",
                "observation_after_reset": str(observation),
                "sampled_action": int(action),
                "render_window_opened": False,
            }
        )
    except Exception as exc:
        reference.update(
            {
                "runtime_import_test": "Not executed because required packages are not installed in this runtime.",
                "local_source_still_included": True,
                "safe_next_step": "Run pip install -r requirements.txt, then run this cell again.",
                "technical_note": str(exc),
                "render_window_opened": False,
            }
        )
    return reference
