import threading
from types import SimpleNamespace

import numpy as np
import pytest

from vision_assistant import Announcer, Speaker, position, run


def test_position():
    assert [position((x, 0, x + 10, 10), 300) for x in (10, 145, 280)] == ["on your left", "ahead", "on your right"]


def test_nearest_first_and_no_repeats():
    objects = [("cup", (0, 0, 10, 10)), ("person", (100, 0, 200, 200)), ("chair", (250, 0, 290, 40))]
    announcer = Announcer(cooldown=6, per_frame=2)
    assert announcer.choose(objects, 300, now=0) == ["person ahead", "chair on your right"]
    assert announcer.choose(objects, 300, now=1) == ["cup on your left"]
    assert announcer.choose(objects, 300, now=2) == []
    assert announcer.choose(objects, 300, now=6.5)[0] == "person ahead"


def test_slow_speech_does_not_block_and_keeps_the_newest():
    started, release, spoken = threading.Event(), threading.Event(), []

    class Slow:
        def say(self, text):
            spoken.append(text)

        def runAndWait(self):
            started.set()
            release.wait(5)

    speaker = Speaker(Slow)
    speaker.say("0")
    assert started.wait(5)
    for i in range(1, 6):
        speaker.say(str(i))
    release.set()
    speaker.close()
    assert spoken == ["0", "4", "5"]


def test_missing_speech_engine_is_not_fatal(capsys):
    def broken():
        raise RuntimeError("no voice")

    speaker = Speaker(broken)
    speaker.say("person ahead")
    speaker.close()
    assert "No speech available" in capsys.readouterr().out


def test_run_on_a_picture(tmp_path):
    cv2 = pytest.importorskip("cv2")
    picture = tmp_path / "x.png"
    cv2.imwrite(str(picture), np.zeros((100, 300, 3), np.uint8))

    class Numbers(list):
        def tolist(self):
            return list(self)

    boxes = SimpleNamespace(cls=Numbers([0]), xyxy=Numbers([[10, 10, 40, 90]]))
    heard = []
    frames = run(str(picture), lambda *a, **k: [SimpleNamespace(names={0: "dog"}, boxes=boxes)],
                 SimpleNamespace(say=heard.append), show=False, gps_every=0)
    assert frames == 1 and heard == ["dog on your left"]
    with pytest.raises(SystemExit):
        run(str(tmp_path / "missing.mp4"), None, None, show=False)
