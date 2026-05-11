from __future__ import annotations

import math
import random


Vector = list[float]
Matrix = list[Vector]
Sample = tuple[list[str], str]


LABELS = ["技术", "运动", "音乐", "学习"]
TRAINING_DATA: list[Sample] = [
    (["我", "喜欢", "写", "代码"], "技术"),
    (["周末", "去", "操场", "跑步"], "运动"),
    (["晚上", "听", "钢琴", "音乐"], "音乐"),
    (["今天", "认真", "阅读", "论文"], "学习"),
]
TEST_DATA: list[Sample] = [
    (["我", "学习", "写", "代码"], "技术"),
    (["今天", "去", "操场", "跑步"], "运动"),
    (["晚上", "喜欢", "听", "音乐"], "音乐"),
    (["认真", "阅读", "学习", "论文"], "学习"),
]

EMBEDDINGS: dict[str, Vector] = {
    "我": [0.2, 0.1],
    "喜欢": [0.3, 0.2],
    "写": [0.9, 0.1],
    "代码": [1.0, 0.1],
    "周末": [0.1, 0.3],
    "去": [0.1, 0.2],
    "操场": [0.1, 0.9],
    "跑步": [0.1, 1.0],
    "晚上": [0.2, 0.4],
    "听": [0.4, 0.6],
    "钢琴": [0.3, 0.9],
    "音乐": [0.2, 1.0],
    "今天": [0.4, 0.2],
    "认真": [0.6, 0.4],
    "阅读": [0.8, 0.5],
    "论文": [1.0, 0.6],
    "学习": [0.8, 0.4],
}
POSITIONAL_ENCODING: Matrix = [
    [0.00, 0.00],
    [0.05, 0.00],
    [0.00, 0.05],
    [0.05, 0.05],
]


def dot(left: Vector, right: Vector) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def add(left: Vector, right: Vector) -> Vector:
    return [a + b for a, b in zip(left, right, strict=True)]


def softmax(values: Vector) -> Vector:
    max_value = max(values)
    exp_values = [math.exp(value - max_value) for value in values]
    total = sum(exp_values)
    return [value / total for value in exp_values]


def clip(value: float, limit: float = 1.0) -> float:
    return max(min(value, limit), -limit)


class TinyTrainableTransformer:
    """A tiny single-head Transformer classifier trained with numerical gradients."""

    def __init__(self) -> None:
        random.seed(3)
        self.params = {
            "wq00": 0.7,
            "wq01": -0.2,
            "wq10": 0.1,
            "wq11": 0.6,
            "wk00": 0.6,
            "wk01": 0.1,
            "wk10": -0.1,
            "wk11": 0.7,
            "wv00": 0.8,
            "wv01": 0.0,
            "wv10": 0.0,
            "wv11": 0.8,
        }
        for label in LABELS:
            self.params[f"{label}_w0"] = random.uniform(-0.2, 0.2)
            self.params[f"{label}_w1"] = random.uniform(-0.2, 0.2)
            self.params[f"{label}_b"] = 0.0

    def encode(self, tokens: list[str]) -> Vector:
        inputs = [
            add(EMBEDDINGS[token], POSITIONAL_ENCODING[index])
            for index, token in enumerate(tokens)
        ]
        queries = [self._linear(vector, "wq") for vector in inputs]
        keys = [self._linear(vector, "wk") for vector in inputs]
        values = [self._linear(vector, "wv") for vector in inputs]

        attended = []
        scale = math.sqrt(2)
        for query in queries:
            scores = [dot(query, key) / scale for key in keys]
            weights = softmax(scores)
            attended.append(self._weighted_sum(weights, values))

        return [
            sum(vector[index] for vector in attended) / len(attended)
            for index in range(2)
        ]

    def predict_proba(self, tokens: list[str]) -> list[float]:
        encoded = self.encode(tokens)
        logits = [
            self.params[f"{label}_w0"] * encoded[0]
            + self.params[f"{label}_w1"] * encoded[1]
            + self.params[f"{label}_b"]
            for label in LABELS
        ]
        return softmax(logits)

    def predict(self, tokens: list[str]) -> tuple[str, list[tuple[str, float]]]:
        probs = self.predict_proba(tokens)
        ranked = sorted(zip(LABELS, probs, strict=True), key=lambda item: item[1], reverse=True)
        return ranked[0][0], ranked

    def loss(self, data: list[Sample]) -> float:
        total = 0.0
        for tokens, target in data:
            probs = self.predict_proba(tokens)
            target_index = LABELS.index(target)
            total += -math.log(probs[target_index] + 1e-12)
        return total / len(data)

    def train(self, data: list[Sample], epochs: int = 80, learning_rate: float = 0.8) -> None:
        for epoch in range(1, epochs + 1):
            grads = self._numerical_gradients(data)
            for name, grad in grads.items():
                self.params[name] -= learning_rate * clip(grad)

            if epoch == 1 or epoch % 20 == 0:
                print(f"epoch={epoch:03d}, loss={self.loss(data):.4f}")

    def _numerical_gradients(self, data: list[Sample]) -> dict[str, float]:
        epsilon = 1e-4
        grads = {}
        for name in self.params:
            old_value = self.params[name]

            self.params[name] = old_value + epsilon
            loss_plus = self.loss(data)

            self.params[name] = old_value - epsilon
            loss_minus = self.loss(data)

            self.params[name] = old_value
            grads[name] = (loss_plus - loss_minus) / (2 * epsilon)

        return grads

    def _linear(self, vector: Vector, prefix: str) -> Vector:
        return [
            vector[0] * self.params[f"{prefix}00"] + vector[1] * self.params[f"{prefix}10"],
            vector[0] * self.params[f"{prefix}01"] + vector[1] * self.params[f"{prefix}11"],
        ]

    @staticmethod
    def _weighted_sum(weights: Vector, values: Matrix) -> Vector:
        result = [0.0, 0.0]
        for weight, value in zip(weights, values, strict=True):
            result[0] += weight * value[0]
            result[1] += weight * value[1]
        return result


def show_predictions(model: TinyTrainableTransformer, title: str, data: list[Sample]) -> None:
    print(f"\n{title}")
    for tokens, target in data:
        prediction, ranked = model.predict(tokens)
        probabilities = ", ".join(f"{label}:{prob:.2f}" for label, prob in ranked)
        print(f"{tokens} target={target}, prediction={prediction}, probs=({probabilities})")


def main() -> None:
    model = TinyTrainableTransformer()

    show_predictions(model, "Before training:", TEST_DATA)
    print("\nTraining:")
    model.train(TRAINING_DATA)
    show_predictions(model, "After training:", TEST_DATA)


if __name__ == "__main__":
    main()
