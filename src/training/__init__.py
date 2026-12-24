"""Training pipeline: data generation, supervised fine-tuning, RL."""

from .data_gen import generate_self_play_data

__all__ = ["generate_self_play_data"]