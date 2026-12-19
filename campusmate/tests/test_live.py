import pytest

cv2 = pytest.importorskip("cv2")

from campusmate.live import Live  # noqa: E402
from campusmate.vision import PROJECT, Vision  # noqa: E402


def make_video(path):
    frame = cv2.resize(cv2.imread(str(PROJECT / "images" / "000000000139.jpg")), (640, 426))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 426))
    for _ in range(3):
        writer.write(frame)
    writer.release()


def test_live_reads_detects_loops_and_closes(tmp_path):
    make_video(tmp_path / "v.mp4")
    live = Live(Vision(), str(tmp_path / "v.mp4"))
    results = [live.read() for _ in range(5)]  # more reads than frames
    assert results[-1][2] and "tvmonitor" in set().union(*(r[3] for r in results))
    live.close()
    assert live.capture is None


def test_live_reports_a_missing_source():
    with pytest.raises(RuntimeError, match="could not open"):
        Live(Vision(), "no_such_file.mp4").read()
