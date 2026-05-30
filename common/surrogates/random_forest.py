import random
from .decision_tree import learn_decision_tree, entropy

class RandomForestSurrogate:
    def __init__(self, n_trees=10, max_depth=7, attributes=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.trees = []
        self.attributes = attributes

    def fit(self, examples, action_space_size):
        self.trees = [[] for _ in range(action_space_size)]
        for a in range(action_space_size):
            for _ in range(self.n_trees):
                sample = random.choices(examples, k=len(examples))
                tree = learn_decision_tree(
                    [{**ex, "class": ex["action"][a]} for ex in sample],
                    self.attributes, [], entropy, max_depth=self.max_depth
                )
                self.trees[a].append(tree)

    def predict(self, ex):
        action = []
        for tree_group in self.trees:
            votes = [tree.decide(ex) for tree in tree_group]
            try:
                action.append(max(set(votes), key=votes.count))
            except Exception:
                action.append(sum(votes) / len(votes))
        return action
