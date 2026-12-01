# Adaptive Visual Command Execution

A real-time video/audio conferencing, chat, and SHA-256 verified file-sharing desktop application powered by **PyQt6**, **OpenCV**, and **MediaPipe** hand & face gesture controls over a thread-safe TCP/UDP client-server architecture.

## 🚀 Features & Architecture

* **Thread-Safe TCP/UDP Relay (`server.py`)**: Handles client registration, text/file multicasting, and MTU-safe chunked video/audio broadcasting with `threading.RLock` synchronization, optional TLS (`ssl`), and optional token authentication.
* **Client & Media Pipeline (`client.py`)**: Manages TCP control/chat/file channels and UDP media streams with bounded audio buffering, explicit camera/mic mute markers, and per-sender file transfers saved to `downloads/` with SHA-256 verification.
* **AI Gesture Control (`gesture_control.py`)**: Uses MediaPipe face detection and hand landmark tracking (`thumbs_up`, `peace_sign`, `open_palm`, `fist`, `pointing_up`) with scale-invariant palm normalization, Qt-signal UI dispatch, and customizable command mappings stored in `gesture_config.json`.
* **Desktop Interface (`qt_gui.py`)**: PyQt6 interface with configurable server host/token/TLS login, dynamic video grid, floating controls overlay, chat sidebar, and a **Gesture Settings** dialog.
* **Shared Protocol & Utilities (`constants.py`)**: JSON-header + binary-payload `Message` framing, MTU-safe UDP chunking/reassembly (`1200`-byte payloads), length-prefixed socket helpers, and `AVCE_LOG_LEVEL` logging.

## 🛠️ Tech Stack

* **Language:** Python 3.10+
* **Computer Vision:** OpenCV, MediaPipe
* **GUI Framework:** PyQt6
* **Audio:** PyAudio
* **Networking:** TCP (control/chat/files, optional TLS) + UDP (chunked video/audio)

## ⚙️ Setup & Usage

```bash
pip install -r requirements.txt
python server.py
python client.py
```

By default, the client connects to `127.0.0.1` (configurable in the login dialog or via `AVCE_SERVER_HOST`).

### Optional Environment Variables

| Variable | Description |
| :--- | :--- |
| `AVCE_SERVER_HOST` | Default server IP/host in client login (default: `127.0.0.1`) |
| `AVCE_AUTH_TOKEN` | Shared authentication token required on handshake |
| `AVCE_TLS_CERT` / `AVCE_TLS_KEY` | Server TLS certificate and private key paths |
| `AVCE_USE_TLS` / `AVCE_TLS_CA` | Enable TLS on client (`1`/`true`) and optional CA bundle path |
| `AVCE_LOG_LEVEL` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

## 🧪 Tests

```bash
python -m unittest discover -s tests -v
```

## 📄 Status

Patent submitted, 2026.
