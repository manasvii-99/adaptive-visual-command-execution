# Adaptive Visual Command Execution

A real-time video/audio conferencing, chat, and file-sharing desktop application with AI-driven face and hand gesture controls using a client-server architecture.

## 🚀 Project Architecture

* **`client.py`**: PyQt6 client managing TCP/UDP connections, media streaming, chat, and safe file transfers (saved to `downloads/`).
* **`server.py`**: Thread-safe TCP/UDP relay server handling client registration, text/file multicasting, and video/audio broadcasting.
* **`gesture_control.py`**: MediaPipe-based face-presence and hand-gesture controller (`thumbs_up`, `peace_sign`, `open_palm`, `fist`, `pointing_up`) communicating with the UI via Qt signals.
* **`qt_gui.py`**: PyQt6 desktop interface with configurable server host login, dynamic video grid, floating controls overlay, and chat sidebar.
* **`constants.py`**: Network ports, protocol constants, length-prefixed socket helpers, and JSON+binary `Message` serialization.

## 🛠️ Tech Stack

* **Language:** Python 3.10+
* **Computer Vision:** OpenCV, MediaPipe
* **GUI Framework:** PyQt6
* **Audio:** PyAudio
* **Networking:** TCP (control/chat/files) + UDP (video/audio)

## Setup

```bash
pip install -r requirements.txt
python server.py
python client.py
```

By default, the client connects to `127.0.0.1` (configurable in the login dialog or via `AVCE_SERVER_HOST`).

## Tests

```bash
python -m unittest discover -s tests
```

## Status

Patent submitted, 2026.
