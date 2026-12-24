"""Bridge agents: rule-based, neural, and search-based players."""

from .base import Agent
from .rule_based import RuleBasedAgent

__all__ = ["Agent", "RuleBasedAgent"]