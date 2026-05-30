from itertools import groupby
from math import log, sqrt
from random import shuffle
import numpy as np


class Decision_Tree:
    def __init__(self, node_label, branches=None):
        self.node_label = node_label
        self.branches = branches if branches is not None else []

    def add_branch(self, branch):
        self.branches.append(branch)

    def decide(self, example):
        for b in self.branches:
            if b["branch_label"] == example[self.node_label]:
                return b["node"].decide(example)
            if isinstance(b["branch_label"], str):
                if "<=" in b["branch_label"] and example[self.node_label] <= float(b["branch_label"][2:]):
                    return b["node"].decide(example)
                if ">" in b["branch_label"] and example[self.node_label] > float(b["branch_label"][1:]):
                    return b["node"].decide(example)

        # If no branch matches
        if isinstance(self.node_label, (int, float, np.integer, np.floating)):
            return int(self.node_label)
        return self.node_label if not isinstance(self.node_label, str) else 0

    def accuracy(self, examples):
        num_correct = 0
        for ex in examples:
            if self.decide(ex) == ex["class"]:
                num_correct += 1
        return num_correct / len(examples) * 100

    def mae(self, examples):
        total_error = 0
        for ex in examples:
            pred_val = self.decide(ex)
            total_error += abs(pred_val - ex["class"])
        return total_error / len(examples)

    def mape(self, examples):
        total_error = 0
        for ex in examples:
            pred_val = self.decide(ex)
            if ex["class"] != 0:
                total_error += abs((pred_val - ex["class"]) / ex["class"])
        return total_error / len(examples) * 100

    def mse(self, examples):
        total_error = 0
        for ex in examples:
            pred_val = self.decide(ex)
            total_error += (pred_val - ex["class"]) ** 2
        return total_error / len(examples)

    def rmse(self, examples):
        return sqrt(self.mse(examples))

    def fidelity(self, examples, policy_fn, obs_keys=None):
        matches = 0
        total = len(examples)
        tol = 1e-2
        for ex in examples:
            obs = ex if obs_keys is None else {k: ex[k] for k in obs_keys}
            tree_pred = self.decide(obs)
            policy_pred = ex['action'] if 'action' in ex else policy_fn(obs)
            if isinstance(tree_pred, (int, float, np.integer, np.floating)) and isinstance(policy_pred, (int, float, np.integer, np.floating)):
                if abs(tree_pred - policy_pred) < tol:
                    matches += 1
            elif np.allclose(tree_pred, policy_pred, atol=tol):
                matches += 1
            elif tree_pred == policy_pred:
                matches += 1
        return matches / total * 100

    def __str__(self, level=1):
        ret = str(self.node_label) + "\n"
        for b in self.branches:
            ret += "\t" * level + str(b["branch_label"]) + ": " + b["node"].__str__(level + 1)
        return ret


def average_value(examples):
    total = 0
    for ex in examples:
        total += ex["class"]
    return total / len(examples)


def plurality_value(examples):
    """Return the majority class label among examples.

    Always uses mode (most-common class) for discrete integer labels,
    which is correct for classification.  The previous average_value()
    path was a regression fallback that caused wrong predictions for any
    mixed leaf: int(0.51) == 0 even when 'bet' (1) is the majority class.
    """
    if not examples:
        return 0
    count = {}
    for ex in examples:
        cl = int(ex["class"])
        count[cl] = count.get(cl, 0) + 1
    return max(count, key=count.get)


def all_equal(examples, attr):
    vals = [ex[attr] for ex in examples]
    return all(val == vals[0] for val in vals)


def numerical_split(examples, attr, impurity_measure):
    sorted_examples = sorted(examples, key=lambda x: x[attr])
    best_thresh = None
    best_impurity = float("inf")
    best_left = best_right = None
    for i in range(1, len(sorted_examples)):
        if sorted_examples[i - 1][attr] != sorted_examples[i][attr]:
            threshold = (sorted_examples[i - 1][attr] + sorted_examples[i][attr]) / 2
            left = sorted_examples[:i]
            right = sorted_examples[i:]
            impurity = (len(left) * impurity_measure(left) + len(right) * impurity_measure(right)) / len(sorted_examples)
            if impurity < best_impurity:
                best_impurity = impurity
                best_thresh = threshold
                best_left, best_right = left, right
    return best_thresh, best_left, best_right


def best_split(examples, attributes, impurity_measure):
    best_attr = None
    best_value = None
    best_sets = None
    best_impurity = float("inf")

    for attr in attributes:
        vals = [ex[attr] for ex in examples]
        if isinstance(vals[0], (int, float, np.integer, np.floating)):
            threshold, left, right = numerical_split(examples, attr, impurity_measure)
            if threshold is None:
                continue
            impurity = (len(left) * impurity_measure(left) + len(right) * impurity_measure(right)) / len(examples)
            if impurity < best_impurity:
                best_impurity = impurity
                best_attr = attr
                best_value = threshold
                best_sets = (left, right)
        else:
            impurity = sum(
                (len(list(group)) / len(examples)) * impurity_measure(list(group))
                for _, group in groupby(sorted(examples, key=lambda x: x[attr]), key=lambda x: x[attr])
            )
            if impurity < best_impurity:
                best_impurity = impurity
                best_attr = attr
                best_value = None
                best_sets = [list(group) for _, group in groupby(sorted(examples, key=lambda x: x[attr]), key=lambda x: x[attr])]
    return best_attr, best_value, best_sets


def learn_decision_tree(examples, attributes, parent_examples, impurity_measure, max_depth=float("inf"), depth=0):
    if not examples:
        return Decision_Tree(plurality_value(parent_examples))
    if depth >= max_depth:
        return Decision_Tree(plurality_value(examples))
    if all_equal(examples, "class"):
        return Decision_Tree(examples[0]["class"])
    if not attributes:
        return Decision_Tree(plurality_value(examples))

    best_attr, best_value, best_sets = best_split(examples, attributes, impurity_measure)

    if best_attr is None:
        return Decision_Tree(plurality_value(examples))

    tree = Decision_Tree(best_attr)

    if best_value is not None:
        left, right = best_sets
        tree.add_branch({"branch_label": f"<={best_value}", "node": learn_decision_tree(left, attributes, examples, impurity_measure, max_depth, depth + 1)})
        tree.add_branch({"branch_label": f">{best_value}", "node": learn_decision_tree(right, attributes, examples, impurity_measure, max_depth, depth + 1)})
    else:
        for subset in best_sets:
            if not subset:
                continue
            tree.add_branch({"branch_label": subset[0][best_attr], "node": learn_decision_tree(subset, attributes, examples, impurity_measure, max_depth, depth + 1)})

    return tree


def entropy(examples):
    if not examples:
        return 0
    values = [ex["class"] for ex in examples]
    probs = [values.count(v) / len(values) for v in set(values)]
    return -sum(p * log(p, 2) for p in probs)


def variance(examples):
    if not examples:
        return 0
    mean = sum(ex["class"] for ex in examples) / len(examples)
    return sum((ex["class"] - mean) ** 2 for ex in examples) / len(examples)


def gini(examples):
    if not examples:
        return 0
    values = [ex["class"] for ex in examples]
    probs = [values.count(v) / len(values) for v in set(values)]
    return 1 - sum(p ** 2 for p in probs)
