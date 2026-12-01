import errno
import hashlib
import json
import os
import socket
import ssl
import threading
import time
import sys
from collections import defaultdict, deque
from itertools import count
import os
from PyQt6.QtCore import QThreadPool, QRunnable, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QApplication, QMessageBox
from qt_gui import MainWindow, Camera, Microphone, Worker
import traceback
from datetime import datetime

from constants import *

DEFAULT_SERVER_HOST = os.environ.get("AVCE_SERVER_HOST", "127.0.0.1")


class Client:
    def __init__(self, name: str, current_device=False):
        self.name = name
        self.current_device = current_device

        self.video_frame = None
        self.audio_data = None
        self._audio_lock = threading.Lock()
        self._audio_queue = deque(maxlen=16)

        if self.current_device:
            self.camera = Camera()
            self.microphone = Microphone()
        else:
            self.camera = None
            self.microphone = None

        self.camera_enabled = True
        self.microphone_enabled = True

    def push_audio(self, data):
        with self._audio_lock:
            self.audio_data = data
            if data is not None:
                self._audio_queue.append(data)

    def pop_audio(self):
        with self._audio_lock:
            if self._audio_queue:
                return self._audio_queue.popleft()
            return None

    def get_video(self):
        """Get video frame for transmission or display"""
        if not self.camera_enabled:
            # Camera is disabled - send marker
            self.video_frame = CAMERA_OFF_MARKER
            return CAMERA_OFF_MARKER

        if self.camera is not None:
            frame = self.camera.get_frame(apply_overlays=False)

            # If camera returns None (hardware issue), send camera off marker
            if frame is None:
                self.video_frame = CAMERA_OFF_MARKER
                return CAMERA_OFF_MARKER

            # Valid frame received
            self.video_frame = frame
            return frame
        else:
            # No camera available
            self.video_frame = CAMERA_OFF_MARKER
            return CAMERA_OFF_MARKER

    def get_audio(self):
        if not self.microphone_enabled or self.microphone is None or not self.microphone.microphone_available:
            self.audio_data = None
            return AUDIO_OFF_MARKER

        data = self.microphone.get_data()
        if data is None:
            self.audio_data = None
            return AUDIO_OFF_MARKER

        self.audio_data = data
        return self.audio_data


class ServerConnection(QThread):
    add_client_signal = pyqtSignal(Client)
    remove_client_signal = pyqtSignal(str)
    add_msg_signal = pyqtSignal(str, str)
    connection_error_signal = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.threadpool = QThreadPool()

        self.main_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.video_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.audio_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self.server_host = DEFAULT_SERVER_HOST
        self.auth_token = os.environ.get("AVCE_AUTH_TOKEN", "")
        self.use_tls = os.environ.get("AVCE_USE_TLS", "").lower() in ("1", "true", "yes")
        self.tls_ca = os.environ.get("AVCE_TLS_CA", "")
        self.connected = False
        self.receiving_files = {}
        self.downloads_dir = "downloads"
        self._udp_packet_seq = count(1)

    def run(self):
        if not self.init_conn():
            return

        self.start_conn_threads()
        self.start_broadcast_threads()

        self.add_client_signal.emit(client)

        while self.connected:
            time.sleep(0.1)

        self.disconnect_server()

    def init_conn(self):
        try:
            print(f"[DEBUG] Attempting to connect to {self.server_host}:{MAIN_PORT}")

            self.main_socket.settimeout(10.0)
            self.video_socket.settimeout(5.0)
            self.audio_socket.settimeout(5.0)

            if self.use_tls:
                ctx = ssl.create_default_context(
                    cafile=self.tls_ca if self.tls_ca else None
                )
                self.main_socket = ctx.wrap_socket(
                    self.main_socket, server_hostname=self.server_host
                )

            self.main_socket.connect((self.server_host, MAIN_PORT))
            print(f"[DEBUG] Connected to main server successfully")

            client.name = self.name
            send_bytes(self.main_socket, encode_handshake(self.name, self.auth_token))
            conn_status = recv_bytes(self.main_socket).decode()
            print(f"[DEBUG] Server response: {conn_status}")

            if conn_status != OK:
                print(f"[ERROR] Server rejected connection: {conn_status}")
                self.main_socket.close()
                self.connection_error_signal.emit(conn_status)
                return False

            try:
                self.video_socket.bind(('', 0))
                self.audio_socket.bind(('', 0))
                print(f"[DEBUG] UDP sockets bound successfully")
            except Exception as e:
                print(f"[ERROR] Failed to bind UDP sockets: {e}")
                return False

            self.video_socket.settimeout(5.0)
            self.audio_socket.settimeout(5.0)

            print(f"[DEBUG] Sending video/audio registration messages")
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    self.send_msg(self.video_socket,
                                  Message(self.name, ADD, VIDEO))
                    self.send_msg(self.audio_socket,
                                  Message(self.name, ADD, AUDIO))
                    print(
                        f"[DEBUG] Media registration attempt {attempt + 1} completed")
                    break
                except Exception as e:
                    print(
                        f"[DEBUG] Media registration attempt {attempt + 1} failed: {e}")
                    if attempt == max_retries - 1:
                        raise e
                    time.sleep(0.5)

            self.main_socket.settimeout(None)
            self.video_socket.settimeout(None)
            self.audio_socket.settimeout(None)

            self.connected = True
            print(f"[DEBUG] Connection initialization complete")

            time.sleep(0.5)
            return True

        except socket.timeout:
            print(f"[ERROR] Connection timeout")
            self.connected = False
            return False
        except Exception as e:
            print(f"[ERROR] Connection failed: {e}")
            import traceback
            traceback.print_exc()
            self.connected = False
            return False

    def start_conn_threads(self):
        self.main_conn_thread = Worker(
            self.handle_conn, self.main_socket, TEXT)
        self.threadpool.start(self.main_conn_thread)

        self.video_conn_thread = Worker(
            self.handle_conn, self.video_socket, VIDEO)
        self.threadpool.start(self.video_conn_thread)

        self.audio_conn_thread = Worker(
            self.handle_conn, self.audio_socket, AUDIO)
        self.threadpool.start(self.audio_conn_thread)

    def start_broadcast_threads(self):
        self.video_broadcast_thread = Worker(
            self.media_broadcast_loop, self.video_socket, VIDEO)
        self.threadpool.start(self.video_broadcast_thread)

        self.audio_broadcast_thread = Worker(
            self.media_broadcast_loop, self.audio_socket, AUDIO)
        self.threadpool.start(self.audio_broadcast_thread)

    def disconnect_server(self):
        try:
            self.connected = False
        except:
            pass

        time.sleep(0.2)

        try:
            if getattr(self, 'main_socket', None):
                try:
                    self.send_msg(self.main_socket, Message(
                        self.name, DISCONNECT))
                except Exception:
                    pass
        except Exception:
            pass

        try:
            if getattr(self, 'main_socket', None):
                self.main_socket.close()
        except Exception:
            pass

        try:
            if getattr(self, 'video_socket', None):
                self.video_socket.close()
        except Exception:
            pass

        try:
            if getattr(self, 'audio_socket', None):
                self.audio_socket.close()
        except Exception:
            pass

        for sender, entry in list(self.receiving_files.items()):
            try:
                entry["handle"].close()
            except Exception:
                pass
        self.receiving_files.clear()

    def send_msg(self, conn: socket.socket, msg: Message):
        if not self.connected and msg.request != ADD:
            return
        try:
            msg_bytes = msg.serialize()
            if msg.data_type in [VIDEO, AUDIO]:
                max_size = MEDIA_SIZE[msg.data_type]
                if len(msg_bytes) > max_size:
                    print(
                        f"[WARNING] {msg.data_type} packet too large: {len(msg_bytes)} bytes - SKIPPING")
                    return
                pid = next(self._udp_packet_seq)
                target_addr = (self.server_host, VIDEO_PORT if msg.data_type == VIDEO else AUDIO_PORT)
                for chunk in pack_udp_chunks(pid, msg_bytes):
                    conn.sendto(chunk, target_addr)
            else:
                send_bytes(conn, msg_bytes)
        except OSError as e:
            winerr = getattr(e, 'winerror', None)
            errnum = getattr(e, 'errno', None)
            is_udp = getattr(conn, 'type', None) == socket.SOCK_DGRAM

            if is_udp and (winerr == 10038 or errnum in (errno.EBADF, errno.ENOTCONN)):
                return

            if not is_udp and (winerr == 10038 or errnum in (errno.EBADF, errno.ENOTCONN, errno.ECONNRESET)):
                self.connected = False
                return

            print(f"[ERROR] Send failed: {e}")
        except Exception as e:
            print(f"[ERROR] Send failed: {e}")

    def send_file(self, filepath: str, to_names: tuple[str]):
        filename = os.path.basename(filepath)
        try:
            file_size = os.path.getsize(filepath)
            digest = hashlib.sha256()
            with open(filepath, 'rb') as f:
                while True:
                    block = f.read(65536)
                    if not block:
                        break
                    digest.update(block)
            meta = json.dumps({
                "name": filename,
                "size": file_size,
                "sha256": digest.hexdigest(),
            })
            self.send_msg(self.main_socket, Message(self.name, POST, FILE, meta, to_names))

            chunk_size = 16384
            with open(filepath, 'rb') as f:
                while True:
                    data = f.read(chunk_size)
                    if not data:
                        break
                    msg = Message(self.name, POST, FILE, data, to_names)
                    self.send_msg(self.main_socket, msg)
                msg = Message(self.name, POST, FILE, None, to_names)
                self.send_msg(self.main_socket, msg)
            self.add_msg_signal.emit(self.name, f"File {filename} sent ({file_size} bytes).")
        except Exception as e:
            self.add_msg_signal.emit("System", f"Error sending file: {e}")

    def media_broadcast_loop(self, conn: socket.socket, media: str):
        consecutive_errors = 0
        max_errors = 5

        while self.connected:
            try:
                if media == VIDEO:
                    data = client.get_video()

                    # CRITICAL: Always send something, even if camera is off
                    if data is None:
                        # Fallback - should not happen with new logic
                        data = CAMERA_OFF_MARKER

                    # Build message
                    msg = Message(self.name, POST, media, data)
                    msg_bytes = msg.serialize()

                    # Check size
                    if len(msg_bytes) > MEDIA_SIZE[media]:
                        print(
                            f"[WARNING] {media} packet too large: {len(msg_bytes)} > {MEDIA_SIZE[media]} - SKIPPING")
                        time.sleep(0.033)
                        continue

                elif media == AUDIO:
                    data = client.get_audio()
                    if data is None:
                        time.sleep(0.023)
                        continue

                    msg = Message(self.name, POST, media, data)
                    msg_bytes = msg.serialize()

                    if len(msg_bytes) > MEDIA_SIZE[media]:
                        print(
                            f"[WARNING] {media} packet too large: {len(msg_bytes)} > {MEDIA_SIZE[media]} - SKIPPING")
                        time.sleep(0.023)
                        continue
                else:
                    print(f"[ERROR] Invalid media type: {media}")
                    break

                self.send_msg(conn, msg)
                consecutive_errors = 0

                if media == VIDEO:
                    time.sleep(0.033)  # ~30 FPS
                else:  # AUDIO
                    time.sleep(0.023)  # ~43 FPS

            except Exception as e:
                consecutive_errors += 1
                print(f"[ERROR] Media broadcast error ({media}): {e}")

                if consecutive_errors >= max_errors:
                    print(
                        f"[ERROR] Too many consecutive errors in {media} broadcast, stopping")
                    break

                time.sleep(0.1)

    def handle_conn(self, conn: socket.socket, media: str):
        """Handle connection for TEXT (TCP) or VIDEO/AUDIO (UDP)"""
        consecutive_errors = 0
        max_errors = 10
        assembler = UdpChunkAssembler() if media in [VIDEO, AUDIO] else None

        print(f"[{self.name}] [{media}] Handler started")

        while self.connected:
            try:
                if media in [VIDEO, AUDIO]:
                    datagram, addr = conn.recvfrom(UDP_RECV_SIZE)
                    msg_bytes = assembler.feed(addr, datagram) if datagram else b''
                else:
                    msg_bytes = recv_bytes(conn)

                if not msg_bytes:
                    if media not in [VIDEO, AUDIO]:
                        time.sleep(0.01)
                    continue

                try:
                    msg = Message.deserialize(msg_bytes)
                except (ValueError, KeyError, UnicodeDecodeError) as e:
                    print(f"[{self.name}] [{media}] [ERROR] Deserialization error: {e}")
                    consecutive_errors += 1
                    if consecutive_errors >= max_errors:
                        break
                    continue

                if msg.request == DISCONNECT:
                    print(f"[{media}] Received disconnect message")
                    break

                self.handle_msg(msg)
                consecutive_errors = 0

            except socket.timeout:
                continue
            except (ConnectionResetError, OSError, socket.error) as e:
                winerr = getattr(e, 'winerror', None)
                errnum = getattr(e, 'errno', None)
                is_udp = media in [VIDEO, AUDIO]

                if is_udp and (winerr == 10038 or errnum in (errno.EBADF, errno.ENOTCONN)):
                    print(f"[{media}] Socket closed (benign); exiting handler.")
                    break

                print(f"[{self.name}] [{media}] [ERROR] Connection error: {e}")
                break
            except Exception as e:
                consecutive_errors += 1
                print(f"[{self.name}] [{media}] [ERROR] {e}")
                if consecutive_errors >= max_errors:
                    print(f"[WARN] too many errors → pausing + retrying")
                    consecutive_errors = 0
                    time.sleep(0.25)
                time.sleep(0.1)

        print(f"[{media}] Handler thread exiting")
        if media == TEXT:
            self.connected = False

    def handle_msg(self, msg: Message):
        """Handle received message with camera off marker support"""
        global all_clients
        client_name = msg.from_name

        if msg.request == POST:
            if client_name not in all_clients:
                print(
                    f"[{self.name}] [ERROR] Invalid client name {client_name}: {msg}")
                return

            if msg.data_type == VIDEO:
                # Check if this is a camera off marker
                if isinstance(msg.data, bytes) and msg.data == CAMERA_OFF_MARKER:
                    all_clients[client_name].video_frame = None
                    print(
                        f"[{self.name}] [{client_name}] Camera OFF marker received")
                elif msg.data is None:
                    # Explicit None means camera off
                    all_clients[client_name].video_frame = None
                    print(f"[{self.name}] [{client_name}] Video frame is None")
                else:
                    # Valid video data
                    all_clients[client_name].video_frame = msg.data

            elif msg.data_type == AUDIO:
                if (isinstance(msg.data, (bytes, bytearray)) and bytes(msg.data) == AUDIO_OFF_MARKER) or msg.data is None:
                    all_clients[client_name].push_audio(None)
                else:
                    all_clients[client_name].push_audio(msg.data)
            elif msg.data_type == TEXT:
                self.add_msg_signal.emit(client_name, msg.data)
            elif msg.data_type == FILE:
                self.handle_file_message(msg, client_name)
            else:
                print(f"[{self.name}] [ERROR] Invalid data type {msg.data_type}")

        elif msg.request == ADD:
            if client_name in all_clients:
                print(
                    f"[{self.name}] [ERROR] Client already exists with name {client_name}")
                return
            all_clients[client_name] = Client(client_name)
            self.add_client_signal.emit(all_clients[client_name])

        elif msg.request == RM:
            if client_name not in all_clients:
                print(f"[{self.name}] [ERROR] Invalid client name {client_name}")
                return
            self.remove_client_signal.emit(client_name)
            all_clients.pop(client_name)

    def handle_file_message(self, msg, client_name):
        """Handle file transfer messages safely per sender in downloads/ with SHA-256 verification."""
        if isinstance(msg.data, str):
            raw_name = msg.data
            expected_size = None
            expected_sha256 = None
            if msg.data.startswith("{"):
                try:
                    meta = json.loads(msg.data)
                    raw_name = meta.get("name", "")
                    expected_size = meta.get("size")
                    expected_sha256 = meta.get("sha256")
                except json.JSONDecodeError:
                    pass

            safe_name = os.path.basename(raw_name).strip()
            if not safe_name or safe_name in (".", ".."):
                print(f"[{self.name}] [WARN] Rejected invalid filename from {client_name}: {msg.data!r}")
                return

            os.makedirs(self.downloads_dir, exist_ok=True)
            dest_path = os.path.join(self.downloads_dir, safe_name)
            if os.path.exists(dest_path):
                stem, ext = os.path.splitext(safe_name)
                i = 1
                while os.path.exists(os.path.join(self.downloads_dir, f"{stem}({i}){ext}")):
                    i += 1
                dest_path = os.path.join(self.downloads_dir, f"{stem}({i}){ext}")

            if client_name in self.receiving_files:
                try:
                    self.receiving_files[client_name]["handle"].close()
                except Exception:
                    pass

            fhandle = open(dest_path, 'wb')
            self.receiving_files[client_name] = {
                "path": dest_path,
                "handle": fhandle,
                "hasher": hashlib.sha256(),
                "received": 0,
                "expected_size": expected_size,
                "expected_sha256": expected_sha256,
            }
        elif msg.data is None:
            entry = self.receiving_files.pop(client_name, None)
            if entry:
                entry["handle"].close()
                fname = os.path.basename(entry["path"])
                actual_hash = entry["hasher"].hexdigest()
                expected_hash = entry.get("expected_sha256")
                if expected_hash and actual_hash != expected_hash:
                    self.add_msg_signal.emit(
                        client_name,
                        f"File {fname} received ({entry['received']} bytes) - WARNING: SHA-256 mismatch!",
                    )
                elif expected_hash:
                    self.add_msg_signal.emit(
                        client_name,
                        f"File {fname} received ({entry['received']} bytes, SHA-256 verified).",
                    )
                else:
                    self.add_msg_signal.emit(client_name, f"File {fname} received.")
        elif isinstance(msg.data, (bytes, bytearray)):
            entry = self.receiving_files.get(client_name)
            if entry:
                entry["handle"].write(msg.data)
                entry["hasher"].update(msg.data)
                entry["received"] += len(msg.data)


client = Client("You", current_device=True)
all_clients = defaultdict(lambda: Client(""))


if __name__ == "__main__":
    app = QApplication(sys.argv)

    server_conn = ServerConnection()
    window = MainWindow(client, server_conn)
    window.show()

    status_code = app.exec()
    server_conn.disconnect_server()
    server_conn.wait(2000)
    if client.camera is not None:
        client.camera.release()
    if client.microphone is not None:
        client.microphone.close()
    sys.exit(status_code)
