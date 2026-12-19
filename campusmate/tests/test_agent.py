import numpy as np
import pytest

from campusmate import calculator, nlp
from campusmate.agent import Agent
from campusmate.neuralnet import NeuralNet
from campusmate.risk import RiskModel


def make_agent(**tools):
    return Agent(chat=lambda system, user, history=(): "MODEL REPLY", **tools)


def test_backpropagation_matches_numerical_gradient():
    rng = np.random.default_rng(1)
    net = NeuralNet([5, 4, 3], seed=1)
    x, y = rng.normal(size=(6, 5)), rng.integers(0, 3, 6)
    grads_w, _ = net.gradients(net.forward(x), y)
    eps = 1e-5
    for layer, grad in enumerate(grads_w):
        w = net.weights[layer]
        old = w[1, 2]
        w[1, 2] = old + eps
        up = net.loss(x, y)
        w[1, 2] = old - eps
        down = net.loss(x, y)
        w[1, 2] = old
        assert grad[1, 2] == pytest.approx((up - down) / (2 * eps), abs=1e-5)


@pytest.mark.parametrize("text,value", [
    ("what is 45 * 12", 540), ("18 percent of 250", 45), ("2 to the power 10", 1024),
    ("(8 + 7) * 3", 45), ("100 minus 48", 52)])
def test_calculator(text, value):
    assert calculator.evaluate(calculator.to_expression(text)) == pytest.approx(value)


@pytest.mark.parametrize("bad", ["__import__('os')", "9 ** 999999", "1/0", "open('x')"])
def test_calculator_refuses(bad):
    with pytest.raises(ValueError):
        calculator.evaluate(bad)


def test_values_and_sentiment():
    assert nlp.student_values("G1 is 8, G2 9 with 12 absences") == {"G1": 8, "G2": 9, "absences": 12}
    assert nlp.sentiment("I am very worried") == "negative"
    assert nlp.sentiment("not bad at all") == "positive"


def test_agent_uses_calculator():
    reply = make_agent().run("calculate 56 * 8")
    assert reply.tool == "calculate" and "448" in reply.text


def test_agent_predicts_and_remembers_marks():
    agent = make_agent(risk=RiskModel())
    low = agent.run("G1 is 5 will i pass")
    assert low.tool == "predict" and "High risk" in low.text and "Assumed" in low.text
    agent.run("my term 2 mark is 6")
    assert agent.student == {"G1": 5, "G2": 6}


def test_agent_rejects_impossible_mark():
    reply = make_agent(risk=RiskModel()).run("G1 is 45 will i pass")
    assert "0 to 20" in reply.text


def test_agent_without_uploads_asks_for_them():
    assert "Upload an image" in make_agent().run("what objects are in this photo").text
    assert "Upload a document" in make_agent().run("what does the syllabus say about attendance").text


def test_agent_vision_and_chat():
    agent = make_agent(detect=lambda image: {"laptop": 1})
    assert "1 x laptop" in agent.run("what is in this image", image=object()).text
    assert agent.run("hello").text == "MODEL REPLY"
