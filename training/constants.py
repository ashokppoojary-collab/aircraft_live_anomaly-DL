"""Shared feature definitions for training and inference."""
FEATURES = [
    "speed",
    "altitude_agl",
    "vertical_speed",
    "alpha",
    "beta",
    "roll",
    "pitch",
    "yaw",
    "p_rate",
    "q_rate",
    "r_rate",
    "throttle",
]

SEQUENCE_LENGTH = 20
