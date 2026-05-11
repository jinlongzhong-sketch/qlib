from __future__ import annotations

import math


Vector = list[float]
Matrix = list[Vector]


TOKENS = ["我", "喜欢", "学习", "AI"]
EMBEDDINGS: dict[str, Vector] = {
    "我": [1.0, 0.0, 0.0],
    "喜欢": [0.0, 1.0, 0.0],
    "学习": [0.0, 0.0, 1.0],
    "AI": [1.0, 1.0, 0.0],
}
POSITIONAL_ENCODING: Matrix = [
    [0.0, 0.0, 0.0],
    [0.1, 0.0, 0.0],
    [0.0, 0.1, 0.0],
    [0.0, 0.0, 0.1],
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


def weighted_sum(weights: Vector, values: Matrix) -> Vector:
    result = [0.0 for _ in values[0]]
    for weight, value in zip(weights, values, strict=True):
        for index, item in enumerate(value):
            result[index] += weight * item
    return result


def make_inputs(tokens: list[str]) -> Matrix:
    return [
        add(EMBEDDINGS[token], POSITIONAL_ENCODING[index])
        for index, token in enumerate(tokens)
    ]


def self_attention(inputs: Matrix) -> tuple[Matrix, Matrix]:
    queries = inputs
    keys = inputs
    values = inputs
    scale = math.sqrt(len(inputs[0]))

    all_weights = []
    outputs = []
    for query in queries:
        scores = [dot(query, key) / scale for key in keys]
        weights = softmax(scores)
        all_weights.append(weights)
        outputs.append(weighted_sum(weights, values))

    return outputs, all_weights


def feed_forward(vector: Vector) -> Vector:
    return [max(0.0, value) for value in vector]


def main() -> None:
    inputs = make_inputs(TOKENS)
    attention_outputs, attention_weights = self_attention(inputs)
    final_outputs = [feed_forward(output) for output in attention_outputs]

    print("Tokens:")
    print(TOKENS)
    print("\nAttention weights:")
    for token, weights in zip(TOKENS, attention_weights, strict=True):
        formatted = ", ".join(f"{other}:{weight:.2f}" for other, weight in zip(TOKENS, weights))
        print(f"{token} -> {formatted}")

    print("\nTransformer block outputs:")
    for token, output in zip(TOKENS, final_outputs, strict=True):
        print(f"{token}: {[round(value, 3) for value in output]}")


if __name__ == "__main__":
    main()
