# Adaptive Visual Command Execution

An AI-driven computer vision system that translates real-time hand gestures into actionable system commands using a client-server architecture.

## 🚀 Project Architecture

The project is structured into modular components separating the core computer vision pipeline, networking protocols, and the graphical interface:

*   **`client.py`**: Handles video capture, frame processing pipeline, and network streaming of visual command requests.
*   **`server.py`**: The central communication hub that processes incoming client payloads and executes mapped system actions.
*   **`gesture_control.py`**: The core computer vision module leveraging AI models to track hand landmarks and recognize custom gestures.
*   **`qt_gui.py`**: A cross-platform desktop user interface built with PyQt for monitoring connection statuses and system logs.
*   **`constants.py`**: Central repository for application configurations, network configurations, and gesture mappings.

## 🛠️ Tech Stack
*   **Language:** Python
*   **Computer Vision:** OpenCV / MediaPipe
*   **GUI Framework:** PyQt
*   **Networking:** Socket Programming (TCP/IP)

## Setup
\`\`\`bash
pip install -r requirements.txt
python server.py
python client.py
\`\`\`

## Status
Patent submitted, 2026.