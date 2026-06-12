"""
Compatibility fix for old Gym/GymMaze with NumPy 2.x.

Place this file in the project root folder. Python imports it automatically
when running scripts or notebooks from this directory.
"""
import numpy as np

if not hasattr(np, "bool8"):
    np.bool8 = np.bool_
