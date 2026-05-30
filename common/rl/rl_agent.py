from abc import ABC, abstractmethod

class RLAgent(ABC):
    """Abstract base class for a Reinforcement Learning agent."""

    @abstractmethod
    def select_action(self, *args, **kwargs):
        """Return an action to take."""
        raise NotImplementedError

    @abstractmethod
    def store(self, *args, **kwargs):
        """Store a transition in memory."""
        raise NotImplementedError

    @abstractmethod
    def update(self, *args, **kwargs):
        """Update the agent's policy."""
        raise NotImplementedError

    @abstractmethod
    def save(self, *args, **kwargs):
        """Save the agent's policy to a file."""
        raise NotImplementedError

    @abstractmethod
    def load(self, *args, **kwargs):
        """Load the agent's policy from a file."""
        raise NotImplementedError

    @abstractmethod
    def get_memory(self, *args, **kwargs):
        """Return the current memory as a list of transitions."""
        raise NotImplementedError
