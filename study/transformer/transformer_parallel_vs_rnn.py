from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor


Vector = list[float]
Matrix = list[Vector]


TOKENS = ["我", "今天", "想", "认真", "学习", "Transformer", "模型", "原理"]
EMBEDDINGS: dict[str, Vector] = {
    token: [index / 10, (index % 3) / 3, 1.0 if index % 2 == 0 else -1.0]
    for index, token in enumerate(TOKENS, start=1)
}


def dot(left: Vector, right: Vector) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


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


def rnn_forward(tokens: list[str]) -> list[Vector]:
    hidden = [0.0, 0.0, 0.0]
    outputs = []
    print("RNN schedule:")
    for step, token in enumerate(tokens, start=1):
        embedding = EMBEDDINGS[token]
        hidden = [math.tanh(embedding[index] + hidden[index]) for index in range(3)]
        outputs.append(hidden)
        print(f"stage {step}: compute token '{token}' after previous hidden is ready")
    return outputs


def attention_for_one_token(query_index: int, inputs: Matrix) -> Vector:
    query = inputs[query_index]
    scale = math.sqrt(len(query))
    scores = [dot(query, key) / scale for key in inputs]
    weights = softmax(scores)
    return weighted_sum(weights, inputs)


def transformer_attention_parallel(tokens: list[str]) -> list[Vector]:
    inputs = [EMBEDDINGS[token] for token in tokens]
    print("\nTransformer self-attention schedule:")
    print("stage 1: compute Q/K/V for all tokens at the same time")
    print("stage 2: compute every token's attention output independently")

    with ThreadPoolExecutor(max_workers=len(tokens)) as executor:
        outputs = list(executor.map(lambda index: attention_for_one_token(index, inputs), range(len(tokens))))

    return outputs


def main() -> None:
    print(f"Token count: {len(TOKENS)}")
    rnn_outputs = rnn_forward(TOKENS)
    transformer_outputs = transformer_attention_parallel(TOKENS)

    print("\nCritical path comparison:")
    print(f"RNN needs {len(TOKENS)} dependent stages for {len(TOKENS)} tokens.")
    print("Transformer self-attention needs about 2 stages in this demo: Q/K/V + attention rows.")

    print("\nSample outputs:")
    print(f"RNN last output: {[round(value, 3) for value in rnn_outputs[-1]]}")
    print(
        "Transformer output for last token: "
        f"{[round(value, 3) for value in transformer_outputs[-1]]}"
    )


if __name__ == "__main__":
    main()
