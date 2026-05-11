from __future__ import annotations

from dataclasses import dataclass
import math


LABELS = ["累", "饿", "冷", "困"]

TEST_PROMPTS = [
    (
        "今天早上七点刚过我就出门了，地铁里人特别多，站了很久才挤到公司附近。"
        "刚坐到工位上，项目群里就开始讨论方案，上午连续开了两个会，"
        "中午只匆匆吃了几口饭，又被客户临时叫去改报告。下午一直在电脑前整理数据、"
        "回复消息、检查文档，到了晚上同事都走得差不多了，我还在加班确认最后一版方案。"
        "九点多下班时，地铁还是很挤，回到家坐在沙发上，肩膀和脑袋都沉沉的，感觉真的好"
    ),
    (
        "早上出门太急，只喝了一杯水就赶去学校。第一节课结束后本来想去食堂买饭，"
        "结果老师临时通知要交材料，我只好先去办公室打印。中午同学喊我一起吃面，"
        "但我还要赶着做实验记录，就随便啃了两口面包。下午连续上课，到了傍晚路过餐厅，"
        "闻到热菜和米饭的味道，肚子一直咕咕叫，走到宿舍门口还在想着外卖，感觉真的好"
    ),
    (
        "今天一早天气预报就说要降温，出门时天空阴沉沉的，我只穿了一件薄外套。"
        "下午开始下雨，冬天的风从衣领和袖口钻进来，伞也被吹得东倒西歪。"
        "下课后我在公交站等了很久，雨水打湿了鞋子，手指冻得发僵，"
        "回宿舍的路上又经过一段空旷的路，风吹得脸都有点疼。进门以后摸到杯子都是冰的，感觉真的好"
    ),
    (
        "昨晚为了完成作业和实验报告，我一直坐在电脑前查资料、改格式、补截图，"
        "快到凌晨三点才关灯睡觉。早上闹钟响的时候，脑子还像没启动一样，"
        "但第一节课不能迟到，只好赶紧洗漱出门。上午听课时已经有点走神，"
        "下午又开了一个很长的讨论会，我坐在电脑前不停打哈欠，眼皮越来越重，"
        "老师讲到后半段时我几乎要趴到桌子上，感觉真的好"
    ),
]

# 每组字符代表一种语义线索。这个最小例子不依赖大模型，只演示 LSTM 如何把前面的线索记到 cell 里。
KEYWORDS = {
    "累": set("班会公司方案客户报告项目加班忙下班地铁挤沙发电脑文档肩膀脑袋沉"),
    "饿": set("饭餐肚饿菜面包厨房冰箱外卖食堂米水宿舍"),
    "冷": set("冷冬风雨雪冰冻空调外套手指衣领袖口伞鞋杯子脸"),
    "困": set("困睡梦凌晨眼皮哈欠床闹钟作业实验报告走神趴桌"),
}


@dataclass
class LSTMState:
    hidden: list[float]
    cell: list[float]


@dataclass
class StepResult:
    char: str
    input_gate: list[float]
    forget_gate: list[float]
    candidate: list[float]
    cell: list[float]
    hidden: list[float]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def zeros() -> list[float]:
    return [0.0 for _ in LABELS]


def label_index(label: str) -> int:
    return LABELS.index(label)


class TinyTextLSTM:
    """A minimal character-level LSTM that predicts the missing Chinese character."""

    def __init__(self) -> None:
        self.forget_bias = 4.0
        self.output_bias = 3.0

    def step(self, char: str, state: LSTMState) -> tuple[LSTMState, StepResult]:
        input_gate = zeros()
        forget_gate = [sigmoid(self.forget_bias) for _ in LABELS]
        output_gate = [sigmoid(self.output_bias) for _ in LABELS]
        candidate = zeros()

        for label, keywords in KEYWORDS.items():
            index = label_index(label)
            if char in keywords:
                input_gate[index] = 0.85
                candidate[index] = 1.0
            else:
                input_gate[index] = 0.03
                candidate[index] = 0.0

        cell = [
            forget_gate[index] * state.cell[index] + input_gate[index] * candidate[index]
            for index in range(len(LABELS))
        ]
        hidden = [output_gate[index] * math.tanh(cell[index]) for index in range(len(LABELS))]

        next_state = LSTMState(hidden=hidden, cell=cell)
        result = StepResult(
            char=char,
            input_gate=input_gate,
            forget_gate=forget_gate,
            candidate=candidate,
            cell=cell,
            hidden=hidden,
        )
        return next_state, result

    def forward(self, text: str) -> tuple[str, list[tuple[str, float]], list[StepResult]]:
        state = LSTMState(hidden=zeros(), cell=zeros())
        steps = []
        for char in text:
            state, result = self.step(char, state)
            steps.append(result)

        scores = list(zip(LABELS, state.hidden, strict=True))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[0][0], scores, steps


def collect_evidence(text: str) -> dict[str, list[str]]:
    evidence = {label: [] for label in LABELS}
    for char in text:
        for label, keywords in KEYWORDS.items():
            if char in keywords and char not in evidence[label]:
                evidence[label].append(char)
    return evidence


def main() -> None:
    model = TinyTextLSTM()
    for index, prompt in enumerate(TEST_PROMPTS, start=1):
        predicted_char, scores, _ = model.forward(prompt)
        evidence = collect_evidence(prompt)

        print(f"\nExample {index}")
        print("Prompt:")
        print(prompt + "_。")
        print("\nEvidence remembered by the LSTM cell:")
        for label in LABELS:
            chars = " ".join(evidence[label]) or "无"
            print(f"{label}: {chars}")

        print("\nFinal candidate scores:")
        for label, score in scores:
            print(f"{label}: {score:.4f}")

        print("\nPrediction:")
        print(prompt + predicted_char + "。")
        print(f"filled phrase: 好{predicted_char}")


if __name__ == "__main__":
    main()
