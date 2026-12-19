import numpy as np
import pytest

from campusmate.rag import NOT_FOUND, Documents, split

WORDS = ["attendance", "exam", "library"]


def fake_embed(texts):
    return np.array([[t.lower().count(w) for w in WORDS] + [0.01] for t in texts], dtype=float)


def test_split_overlaps_and_keeps_the_end():
    pieces = split(" ".join(str(i) for i in range(250)), size=100, overlap=20)
    assert pieces[0].split()[-20:] == pieces[1].split()[:20] and pieces[-1].endswith("249")


def test_answers_from_the_right_document():
    docs = Documents(fake_embed)
    docs.add("rules.txt", "attendance must be 75 percent")
    docs.add("lib.txt", "library opens at nine")
    answer, sources = docs.answer("what about attendance", lambda s, u: "75 percent")
    assert answer == "75 percent" and sources == ["rules.txt"]


def test_unrelated_question_never_reaches_the_model():
    docs = Documents(fake_embed)
    docs.add("rules.txt", "attendance must be 75 percent")
    answer, sources = docs.answer("who won the match", lambda s, u: pytest.fail("model was called"))
    assert answer == NOT_FOUND and sources == []


def test_vision_finds_objects_in_a_real_photo():
    cv2 = pytest.importorskip("cv2")
    from campusmate.vision import PROJECT, Vision
    boxed, counts = Vision().annotate(cv2.imread(str(PROJECT / "images" / "000000000139.jpg")))
    assert counts and boxed.shape
