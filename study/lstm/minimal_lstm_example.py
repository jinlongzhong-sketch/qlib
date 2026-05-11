from __future__ import annotations

from dataclasses import dataclass
import math


NORMALIZER = 100.2
TimeStep = tuple[float, float]  # (normalized value, marker)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def clip(value: float, min_value: float = -1.0, max_value: float = 1.0) -> float:
    return max(min(value, max_value), min_value)


def normalize(value: float) -> float:
    return value / NORMALIZER


def denormalize(value: float) -> float:
    return value * NORMALIZER


def make_decimal_series(start: float = 0.1, stop: float = 100.2) -> list[float]:
    start_index = round(start * 10)
    stop_index = round(stop * 10)
    return [index / 10 for index in range(start_index, stop_index + 1)]


@dataclass
class LSTMState:
    hidden: float = 0.0
    cell: float = 0.0


@dataclass
class LSTMStepCache:
    value: float
    marker: float
    previous_hidden: float
    previous_cell: float
    input_gate: float
    forget_gate: float
    output_gate: float
    candidate: float
    cell: float
    hidden: float


@dataclass
class RNNStepCache:
    value: float
    marker: float
    previous_hidden: float
    hidden: float


class TinyLSTM:
    """A one-unit trainable LSTM for a long-memory demo."""

    def __init__(self) -> None:
        self.params = {
            "input_value_w": 0.10,
            "input_marker_w": 11.00,
            "input_hidden_w": 0.00,
            "input_b": -8.00,
            "forget_value_w": 0.00,
            "forget_marker_w": 0.00,
            "forget_hidden_w": 0.00,
            "forget_b": 8.00,
            "output_value_w": 0.00,
            "output_marker_w": 0.00,
            "output_hidden_w": 0.00,
            "output_b": 1.00,
            "candidate_value_w": 0.50,
            "candidate_marker_w": 0.00,
            "candidate_hidden_w": 0.00,
            "candidate_b": 0.00,
            "prediction_w": 0.10,
            "prediction_b": 0.00,
        }

    def step(self, step_input: TimeStep, state: LSTMState) -> tuple[LSTMState, LSTMStepCache]:
        value, marker = step_input
        input_gate = sigmoid(self._raw("input", value, marker, state.hidden))
        forget_gate = sigmoid(self._raw("forget", value, marker, state.hidden))
        output_gate = sigmoid(self._raw("output", value, marker, state.hidden))
        candidate = math.tanh(self._raw("candidate", value, marker, state.hidden))

        cell = forget_gate * state.cell + input_gate * candidate
        hidden = output_gate * math.tanh(cell)
        next_state = LSTMState(hidden=hidden, cell=cell)
        cache = LSTMStepCache(
            value=value,
            marker=marker,
            previous_hidden=state.hidden,
            previous_cell=state.cell,
            input_gate=input_gate,
            forget_gate=forget_gate,
            output_gate=output_gate,
            candidate=candidate,
            cell=cell,
            hidden=hidden,
        )
        return next_state, cache

    def forward(self, sequence: list[TimeStep]) -> tuple[float, list[LSTMStepCache]]:
        state = LSTMState()
        caches = []
        for step_input in sequence:
            state, cache = self.step(step_input, state)
            caches.append(cache)

        prediction = self.params["prediction_w"] * state.hidden + self.params["prediction_b"]
        return prediction, caches

    def train_one(self, sequence: list[TimeStep], target: float, learning_rate: float) -> float:
        prediction, caches = self.forward(sequence)
        loss = 0.5 * (prediction - target) ** 2
        grads = dict.fromkeys(self.params, 0.0)

        d_prediction = prediction - target
        grads["prediction_w"] += d_prediction * caches[-1].hidden
        grads["prediction_b"] += d_prediction

        d_hidden_next = d_prediction * self.params["prediction_w"]
        d_cell_next = 0.0

        for cache in reversed(caches):
            tanh_cell = math.tanh(cache.cell)
            d_hidden = d_hidden_next
            d_output_gate = d_hidden * tanh_cell
            d_cell = d_hidden * cache.output_gate * (1.0 - tanh_cell**2) + d_cell_next

            d_forget_gate = d_cell * cache.previous_cell
            d_previous_cell = d_cell * cache.forget_gate
            d_input_gate = d_cell * cache.candidate
            d_candidate = d_cell * cache.input_gate

            d_input_raw = d_input_gate * cache.input_gate * (1.0 - cache.input_gate)
            d_forget_raw = d_forget_gate * cache.forget_gate * (1.0 - cache.forget_gate)
            d_output_raw = d_output_gate * cache.output_gate * (1.0 - cache.output_gate)
            d_candidate_raw = d_candidate * (1.0 - cache.candidate**2)

            self._add_gate_grads(grads, "input", d_input_raw, cache)
            self._add_gate_grads(grads, "forget", d_forget_raw, cache)
            self._add_gate_grads(grads, "output", d_output_raw, cache)
            self._add_gate_grads(grads, "candidate", d_candidate_raw, cache)

            d_hidden_next = (
                d_input_raw * self.params["input_hidden_w"]
                + d_forget_raw * self.params["forget_hidden_w"]
                + d_output_raw * self.params["output_hidden_w"]
                + d_candidate_raw * self.params["candidate_hidden_w"]
            )
            d_cell_next = d_previous_cell

        for name, grad in grads.items():
            self.params[name] -= learning_rate * clip(grad)

        return loss

    def _raw(self, gate_name: str, value: float, marker: float, previous_hidden: float) -> float:
        return (
            self.params[f"{gate_name}_value_w"] * value
            + self.params[f"{gate_name}_marker_w"] * marker
            + self.params[f"{gate_name}_hidden_w"] * previous_hidden
            + self.params[f"{gate_name}_b"]
        )

    @staticmethod
    def _add_gate_grads(
        grads: dict[str, float],
        gate_name: str,
        d_raw: float,
        cache: LSTMStepCache,
    ) -> None:
        grads[f"{gate_name}_value_w"] += d_raw * cache.value
        grads[f"{gate_name}_marker_w"] += d_raw * cache.marker
        grads[f"{gate_name}_hidden_w"] += d_raw * cache.previous_hidden
        grads[f"{gate_name}_b"] += d_raw


class TinyRNN:
    """A one-unit vanilla RNN baseline for comparison."""

    def __init__(self) -> None:
        self.params = {
            "value_w": 0.10,
            "marker_w": 0.10,
            "hidden_w": 0.50,
            "b": 0.00,
            "prediction_w": 0.10,
            "prediction_b": 0.00,
        }

    def forward(self, sequence: list[TimeStep]) -> tuple[float, list[RNNStepCache]]:
        hidden = 0.0
        caches = []
        for value, marker in sequence:
            previous_hidden = hidden
            hidden = math.tanh(
                self.params["value_w"] * value
                + self.params["marker_w"] * marker
                + self.params["hidden_w"] * previous_hidden
                + self.params["b"]
            )
            caches.append(RNNStepCache(value, marker, previous_hidden, hidden))

        prediction = self.params["prediction_w"] * hidden + self.params["prediction_b"]
        return prediction, caches

    def train_one(self, sequence: list[TimeStep], target: float, learning_rate: float) -> float:
        prediction, caches = self.forward(sequence)
        loss = 0.5 * (prediction - target) ** 2
        grads = dict.fromkeys(self.params, 0.0)

        d_prediction = prediction - target
        grads["prediction_w"] += d_prediction * caches[-1].hidden
        grads["prediction_b"] += d_prediction

        d_hidden_next = d_prediction * self.params["prediction_w"]
        for cache in reversed(caches):
            d_raw = d_hidden_next * (1.0 - cache.hidden**2)
            grads["value_w"] += d_raw * cache.value
            grads["marker_w"] += d_raw * cache.marker
            grads["hidden_w"] += d_raw * cache.previous_hidden
            grads["b"] += d_raw
            d_hidden_next = d_raw * self.params["hidden_w"]

        for name, grad in grads.items():
            self.params[name] -= learning_rate * clip(grad)

        return loss


def make_next_number_data(window_size: int = 1000) -> list[tuple[list[float], float]]:
    series = make_decimal_series(0.1, 100.2)
    samples = []
    for start in range(len(series) - window_size):
        window = series[start : start + window_size]
        target = series[start + window_size]
        samples.append((window, target))
    return samples


def make_long_memory_data() -> list[tuple[list[TimeStep], float]]:
    long_tail = [(normalize(value), 0.0) for value in make_decimal_series(0.1, 100.2)]
    signals = [10.0, 30.0, 50.0, 70.0, 90.0]

    samples = []
    for signal in signals:
        sequence = [(normalize(signal), 1.0)] + long_tail
        samples.append((sequence, normalize(signal)))
    return samples


def train_model(model, training_data: list[tuple[list[TimeStep], float]], epochs: int) -> None:
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for sequence, target in training_data:
            total_loss += model.train_one(sequence, target, learning_rate=0.05)

        if epoch == 1 or epoch % 100 == 0:
            print(f"epoch={epoch:04d}, loss={total_loss / len(training_data):.6f}")


def show_next_number_data() -> None:
    next_number_data = make_next_number_data()
    print("Long next-number samples built from 0.1 ... 100.2:")
    for sequence, target in next_number_data[-2:]:
        print(
            f"input starts={sequence[0]:.1f}, "
            f"input ends={sequence[-1]:.1f}, "
            f"target next={target:.1f}"
        )


def compare_lstm_with_rnn() -> None:
    training_data = make_long_memory_data()

    print("\nLong-memory task:")
    print("Each sample is [marked signal] + [0.1, 0.2, ..., 100.2].")
    print("The model must remember the marked first value after more than 1000 time steps.\n")

    print("Training TinyLSTM:")
    lstm = TinyLSTM()
    train_model(lstm, training_data, epochs=400)

    print("\nTraining TinyRNN:")
    rnn = TinyRNN()
    train_model(rnn, training_data, epochs=400)

    print("\nPredictions after training:")
    print("target | lstm_prediction | rnn_prediction")
    for sequence, target in training_data:
        lstm_prediction, _ = lstm.forward(sequence)
        rnn_prediction, _ = rnn.forward(sequence)
        print(
            f"{denormalize(target):6.1f} | "
            f"{denormalize(lstm_prediction):15.2f} | "
            f"{denormalize(rnn_prediction):14.2f}"
        )


def main() -> None:
    show_next_number_data()
    compare_lstm_with_rnn()


if __name__ == "__main__":
    main()
