import json

import pytest

from campusmate import planner
from campusmate.agent import Agent
from campusmate.rag import Documents
from test_rag_vision import fake_embed

EXAMPLE = "read the attendance rule, check my 60% against it and make me a study plan"


def test_splits_only_real_tasks():
    assert len(planner.split_request(EXAMPLE)) == 3
    for single in ("G1 is 8 and I have 12 absences, will I pass?", "what is the average of 10 and 18",
                   "explain stacks and queues"):
        assert len(planner.split_request(single)) == 1


def test_bad_model_plan_falls_back_to_rules():
    parts = planner.split_request(EXAMPLE)
    bad = lambda s, u, schema: json.dumps({"tools": ["check", "study_plan", "chat"]})
    steps, who = planner.plan(EXAMPLE, parts, lambda p: "documents", ask=bad)
    assert who == "rules" and [t for t, _ in steps] == ["documents", "check", "documents"]


def make_agent(rule):
    docs = Documents(fake_embed)
    docs.add("rules.txt", "attendance must be at least 75 percent")

    def chat(system, user, history=()):
        return rule if "passages" in system else f"PLAN using: {user}"

    def fixed_plan(text, parts, classify):
        return list(zip(["documents", "check", "study_plan"], parts)), "test"

    return Agent(documents=docs, chat=chat, make_plan=fixed_plan)


def test_runs_steps_in_order_and_passes_results_on():
    reply = make_agent("Attendance must be at least 75 percent.").run(EXAMPLE)
    assert reply.tool == "multi_step" and "15 points below" in reply.text
    assert "PLAN using" in reply.text and "15 points below" in reply.text.split("PLAN using")[1]


def test_stops_when_a_step_fails():
    reply = make_agent("I could not find that.").run(EXAMPLE)
    assert "I stopped here" in reply.text and "PLAN using" not in reply.text


@pytest.mark.parametrize("rule,ok", [
    ("The minimum attendance required to sit the final exam is 75 percent.", True),
    ("Students need at least 75% attendance. Late work loses 10 percent.", True),
    ("The maximum penalty is 75 percent.", False),
    ("The minimum is 75 percent for theory or 80 percent is required for labs.", False)])
def test_check_reads_different_wordings(rule, ok):
    agent = Agent(chat=None)
    agent.findings = [rule]
    answer, worked = agent._use("check", "is my 80% enough", None, [])
    assert worked is ok and (not ok or "You meet it" in answer)
