"""Speaks what the camera sees: "person ahead", "chair on your left".

python vision_assistant.py                 webcam 0
python vision_assistant.py street.mp4      a video or picture
"""

import argparse
import queue
import random
import threading
import time


def position(box, frame_width) -> str:
    centre = (box[0] + box[2]) / 2 / frame_width
    if centre < 1 / 3:
        return "on your left"
    return "on your right" if centre > 2 / 3 else "ahead"


class Announcer:
    """Decides what is worth saying, so the user is not flooded with the same sentence on every frame."""

    def __init__(self, cooldown: float = 6.0, per_frame: int = 2):
        self.cooldown, self.per_frame = cooldown, per_frame
        self.last_said: dict[str, float] = {}

    def choose(self, objects, frame_width, now) -> list[str]:
        """objects: list of (label, (x1, y1, x2, y2)). The largest ones, usually the nearest, come first."""
        chosen = []
        for label, box in sorted(objects, key=lambda o: -(o[1][2] - o[1][0]) * (o[1][3] - o[1][1])):
            text = f"{label} {position(box, frame_width)}"
            if len(chosen) < self.per_frame and now - self.last_said.get(text, -1e9) >= self.cooldown:
                self.last_said[text] = now
                chosen.append(text)
        return chosen


class Speaker:
    """Speaks in the background so the camera never waits. Old messages are dropped if speech falls behind."""

    def __init__(self, engine_factory=None):
        self.waiting: queue.Queue = queue.Queue(maxsize=2)
        self.thread = threading.Thread(target=self._run, args=(engine_factory,), daemon=True)
        self.thread.start()

    def _run(self, engine_factory):
        try:
            if engine_factory is None:
                import pyttsx3

                engine_factory = pyttsx3.init
            engine = engine_factory()
        except Exception as error:
            print(f"No speech available ({error}). Messages are only printed.")
            engine = None
        while (text := self.waiting.get()) is not None:
            if engine:
                engine.say(text)
                engine.runAndWait()

    def say(self, text: str) -> None:
        print(text)
        while True:
            try:
                return self.waiting.put_nowait(text)
            except queue.Full:
                try:
                    self.waiting.get_nowait()
                except queue.Empty:
                    pass

    def close(self) -> None:
        self.waiting.put(None)
        self.thread.join(timeout=10)


def simulated_gps() -> tuple[float, float]:
    """Made-up position near Hyderabad. Replace this with a real GPS receiver."""
    return 17.385 + random.uniform(-0.001, 0.001), 78.4867 + random.uniform(-0.001, 0.001)


def detect(model, frame, confidence) -> list:
    result = model(frame, conf=confidence, verbose=False)[0]
    return [(result.names[int(c)], tuple(b)) for c, b in zip(result.boxes.cls.tolist(), result.boxes.xyxy.tolist())]


def run(source, model, speaker, confidence=0.5, show=True, gps_every=0.0, clock=time.monotonic) -> int:
    """Returns the number of frames that were read."""
    import cv2

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open {'camera ' if isinstance(source, int) else ''}{source}")
    announcer, frames, next_gps = Announcer(), 0, clock() + gps_every
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames += 1
            objects = detect(model, frame, confidence)
            for text in announcer.choose(objects, frame.shape[1], clock()):
                speaker.say(text)
            if gps_every and clock() >= next_gps:
                next_gps = clock() + gps_every
                speaker.say("Simulated position: latitude {:.4f}, longitude {:.4f}".format(*simulated_gps()))
            if show:
                for label, box in objects:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("Vision assistant (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if show:
            cv2.destroyAllWindows()
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?", default="0", help="camera number, video or picture")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--no-window", action="store_true", help="for devices without a screen")
    parser.add_argument("--gps-every", type=float, default=0, metavar="SECONDS", help="speak a SIMULATED position")
    args = parser.parse_args()
    from ultralytics import YOLO

    speaker = Speaker()
    try:
        source = int(args.source) if args.source.isdigit() else args.source
        run(source, YOLO(args.model), speaker, args.confidence, not args.no_window, args.gps_every)
    except KeyboardInterrupt:
        pass
    finally:
        speaker.close()


if __name__ == "__main__":
    main()
