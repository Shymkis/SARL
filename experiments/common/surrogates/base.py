"""Abstract base class for all surrogate observers."""
from abc import ABC, abstractmethod


class SurrogateObserver(ABC):
    """
    Abstract surrogate observer.

    A surrogate observer fits a model on (observation, action) pairs and
    predicts the agent's action from a new observation. Used in the SARL
    framework to compute the modelability signal A.
    """

    @abstractmethod
    def fit(self, examples: list) -> None:
        """Fit on a list of example dicts (each has 'class' key = agent action)."""
        ...

    @abstractmethod
    def predict(self, obs_dict: dict) -> int:
        """Predict the agent's action from a feature dict."""
        ...

    def accuracy(self, examples: list) -> float:
        """Fraction of examples correctly predicted."""
        if not examples:
            return 0.0
        correct = sum(
            1 for ex in examples
            if self.predict({k: v for k, v in ex.items() if k != "class"}) == ex["class"]
        )
        return correct / len(examples)

    def is_fitted(self) -> bool:
        return False

    @property
    def config_str(self) -> str:
        return "unknown"
