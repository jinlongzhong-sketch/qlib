from __future__ import annotations

import math


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class SimpleRNNMemory:
    """A tiny RNN whose hidden state fades across a long empty sequence."""

    def __init__(self, input_weight: float = 1.0, hidden_weight: float = 0.9) -> None:
        self.input_weight = input_weight
        self.hidden_weight = hidden_weight

    def forward(self, sequence: list[float]) -> float:
        hidden = 0.0
        for value in sequence:
            hidden = math.tanh(self.input_weight * value + self.hidden_weight * hidden)
        return hidden


class LSTMMemory:
    """A tiny LSTM cell that can keep information in its cell state."""

    def __init__(self, forget_bias: float = 6.0) -> None:
        self.forget_bias = forget_bias

    def forward(self, sequence: list[float]) -> float:
        hidden = 0.0
        cell = 0.0

        for step, value in enumerate(sequence):
            # Only write strongly at the first step; then mostly keep the cell.
            input_gate = 1.0 if step == 0 else 0.0
            forget_gate = sigmoid(self.forget_bias)
            output_gate = 1.0
            candidate = math.tanh(value)

            cell = forget_gate * cell + input_gate * candidate
            hidden = output_gate * math.tanh(cell)

        return hidden


def make_long_memory_sequence(signal: float = 1.0, delay_steps: int = 80) -> list[float]:
    return [signal] + [0.0] * delay_steps


def main() -> None:
    sequence = make_long_memory_sequence(signal=1.0, delay_steps=80)

    rnn = SimpleRNNMemory()
    lstm = LSTMMemory()

    rnn_memory = rnn.forward(sequence)
    lstm_memory = lstm.forward(sequence)

    print("Task: remember the first value after 80 empty time steps")
    print(f"expected memory: 1.0000")
    print(f"RNN final hidden: {rnn_memory:.4f}")
    print(f"LSTM final hidden: {lstm_memory:.4f}")
    print()
    print("RNN keeps memory in hidden state, so it decays step by step.")
    print("LSTM keeps memory in cell state, controlled by the forget gate.")


if __name__ == "__main__":
    main()
