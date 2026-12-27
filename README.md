# Vision assistant

A small Python program that looks through a camera and says what is there: "person ahead", "chair on your left".

- Finds 80 kinds of everyday objects with YOLO11 (Ultralytics).
- Says the largest, usually nearest, objects first and does not repeat itself for 6 seconds.
- Speaks offline in the background, so the camera never waits.
- Can run without a screen, for example on a Raspberry Pi.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python vision_assistant.py                  # webcam
python vision_assistant.py street.mp4       # video or picture
python vision_assistant.py --no-window      # device without a screen
```

The model file (about 5 MB) is downloaded on the first start. On Linux, speech needs `sudo apt install espeak-ng`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Limits

- This is a learning project, **not a safety device**. Do not rely on it to walk or cross a road.
- It cannot measure distance. "Largest" is only a guess for "nearest".
- It does not know stairs, holes, walls or doors.
- There is no GPS hardware. `--gps-every 10` speaks a **made-up** position to show where a real receiver would go.
- The Ultralytics library and model are under the AGPL-3.0 licence.
