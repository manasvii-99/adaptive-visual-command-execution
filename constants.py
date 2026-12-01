import json
import logging
import os
import socket
import struct
import time
from dataclasses import astuple, dataclass
import numpy as np


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger respecting AVCE_LOG_LEVEL."""
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers:
        level_name = os.environ.get("AVCE_LOG_LEVEL", "INFO").upper()
        level = getattr(logging, level_name, logging.INFO)
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
    return logger

PORT = 53535
MAIN_PORT = 53530
VIDEO_PORT = 53531
AUDIO_PORT = 53532
DISCONNECT = 'QUIT!'
OK = 'OK'
SIZE = 1024

SERVER = 'SERVER'

# requests
GET = 'GET'
POST = 'POST'
ADD = 'ADD'
RM = 'RM'

# data types
VIDEO = 'Video'
AUDIO = 'Audio'
TEXT = 'Text'
FILE = 'File'

CAMERA_OFF_MARKER = b'CAMERA_OFF_MARKER_V1'
AUDIO_OFF_MARKER = b'AUDIO_OFF_MARKER_V1'

# UDP datagram chunking (keeps each datagram below standard 1500-byte Ethernet MTU)
UDP_CHUNK_PAYLOAD = 1200
UDP_RECV_SIZE = 2048
UDP_CHUNK_HEADER_FORMAT = ">IHH"
UDP_CHUNK_HEADER_SIZE = struct.calcsize(UDP_CHUNK_HEADER_FORMAT)

MEDIA_SIZE = {
    VIDEO: 26000,   # Max assembled video frame size
    AUDIO: 4500     # Max assembled audio packet size
}


def pack_udp_chunks(packet_id: int, data: bytes, max_payload: int = UDP_CHUNK_PAYLOAD) -> list[bytes]:
    """Split a serialized payload into MTU-safe UDP datagram chunks."""
    if not data:
        return []
    total_chunks = (len(data) + max_payload - 1) // max_payload
    if total_chunks > 65535:
        raise ValueError("Payload too large for UDP chunking")
    pid = packet_id & 0xFFFFFFFF
    chunks = []
    for idx in range(total_chunks):
        start = idx * max_payload
        part = data[start : start + max_payload]
        header = struct.pack(UDP_CHUNK_HEADER_FORMAT, pid, idx, total_chunks)
        chunks.append(header + part)
    return chunks


class UdpChunkAssembler:
    """Reassembles MTU-safe UDP chunks per sender address and packet_id."""

    def __init__(self, ttl_seconds: float = 1.0, max_pending: int = 128):
        self.ttl_seconds = ttl_seconds
        self.max_pending = max_pending
        self._pending = {}

    def feed(self, addr, datagram: bytes):
        if not datagram or len(datagram) <= UDP_CHUNK_HEADER_SIZE:
            return None
        packet_id, chunk_idx, total_chunks = struct.unpack(
            UDP_CHUNK_HEADER_FORMAT, datagram[:UDP_CHUNK_HEADER_SIZE]
        )
        payload = datagram[UDP_CHUNK_HEADER_SIZE:]
        if total_chunks == 0 or chunk_idx >= total_chunks:
            return None
        if total_chunks == 1:
            return payload

        now = time.monotonic()
        key = (addr, packet_id)
        entry = self._pending.get(key)
        if entry is None or entry["total"] != total_chunks:
            if len(self._pending) >= self.max_pending:
                self._prune(now)
            entry = {"total": total_chunks, "chunks": {}, "ts": now}
            self._pending[key] = entry

        entry["chunks"][chunk_idx] = payload
        entry["ts"] = now

        if len(entry["chunks"]) == total_chunks:
            self._pending.pop(key, None)
            return b"".join(entry["chunks"][i] for i in range(total_chunks))
        return None

    def _prune(self, now: float):
        expired = [k for k, v in self._pending.items() if now - v["ts"] > self.ttl_seconds]
        for k in expired:
            self._pending.pop(k, None)
        while len(self._pending) >= self.max_pending:
            oldest_key = next(iter(self._pending))
            self._pending.pop(oldest_key, None)


def is_socket_open(sock: socket.socket) -> bool:
    """Check whether a socket is still open without relying on private _closed."""
    try:
        return sock is not None and sock.fileno() != -1
    except OSError:
        return False


def send_bytes(sock: socket.socket, msg: bytes):
    """Send bytes with 4-byte length prefix."""
    if not msg:
        return
    try:
        msg_with_length = struct.pack('>I', len(msg)) + msg
        sock.sendall(msg_with_length)
    except (BrokenPipeError, ConnectionResetError, OSError, socket.error) as e:
        raise e


def recv_bytes(sock: socket.socket) -> bytes:
    """Receive bytes with 4-byte length prefix."""
    try:
        raw_msglen = recvall(sock, 4)
        if not raw_msglen:
            return b''
        msglen = struct.unpack('>I', raw_msglen)[0]

        if msglen <= 0 or msglen > 10 * 1024 * 1024:  # Max 10MB message
            print(f"[ERROR] Invalid message length: {msglen}")
            return b''

        return recvall(sock, msglen)
    except (BrokenPipeError, ConnectionResetError, OSError, socket.error, struct.error):
        return b''


def recvall(sock: socket.socket, n: int) -> bytes:
    """Helper function to recv n bytes or return b'' if EOF/error is hit."""
    if n <= 0:
        return b''

    data = bytearray()
    while len(data) < n:
        try:
            remaining = n - len(data)
            packet = sock.recv(remaining)
            if not packet:
                return b''
            data.extend(packet)
        except (BrokenPipeError, ConnectionResetError, OSError, socket.error):
            return b''
    return bytes(data)


def encode_handshake(name: str, token: str = "") -> bytes:
    """Encode client handshake payload (username + optional auth token)."""
    return json.dumps({"name": name, "token": token}, separators=(",", ":")).encode("utf-8")


def decode_handshake(raw: bytes) -> tuple[str, str]:
    """Decode client handshake payload, supporting legacy plain-username handshakes."""
    text = raw.decode("utf-8")
    if text.startswith("{"):
        payload = json.loads(text)
        return str(payload.get("name", "")), str(payload.get("token", ""))
    return text, ""


def disconnect_socket(sock: socket.socket):
    """Gracefully disconnect and close the socket."""
    try:
        if is_socket_open(sock):
            msg = Message(SERVER, DISCONNECT)
            try:
                send_bytes(sock, msg.serialize())
            except Exception:
                pass
        if sock is not None:
            sock.close()
    except Exception:
        pass

@dataclass
class Message:
    from_name: str
    request: str
    data_type: str = None
    data: any = None
    to_names: tuple[str] = None

    def serialize(self) -> bytes:
        """Safely serialize Message using a JSON header + raw binary payload."""
        header = {
            "from_name": self.from_name,
            "request": self.request,
            "data_type": self.data_type,
            "to_names": list(self.to_names) if self.to_names is not None else None,
        }
        payload = b""
        if self.data is None:
            header["payload_kind"] = "none"
        elif isinstance(self.data, str):
            header["payload_kind"] = "str"
            payload = self.data.encode("utf-8")
        elif isinstance(self.data, (bytes, bytearray)):
            header["payload_kind"] = "bytes"
            payload = bytes(self.data)
        elif isinstance(self.data, np.ndarray):
            header["payload_kind"] = "ndarray"
            header["dtype"] = str(self.data.dtype)
            header["shape"] = list(self.data.shape)
            payload = self.data.tobytes()
        else:
            header["payload_kind"] = "json"
            payload = json.dumps(self.data).encode("utf-8")

        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        return struct.pack(">I", len(header_bytes)) + header_bytes + payload

    @classmethod
    def deserialize(cls, raw: bytes) -> "Message":
        """Safely deserialize bytes produced by serialize()."""
        if not raw or len(raw) < 4:
            raise ValueError("Invalid message frame: too short")

        header_len = struct.unpack(">I", raw[:4])[0]
        if header_len <= 0 or 4 + header_len > len(raw):
            raise ValueError("Invalid message frame: bad header length")

        header = json.loads(raw[4 : 4 + header_len].decode("utf-8"))
        payload = raw[4 + header_len :]
        kind = header.get("payload_kind", "none")

        if kind == "none":
            data = None
        elif kind == "str":
            data = payload.decode("utf-8")
        elif kind == "bytes":
            data = payload
        elif kind == "ndarray":
            dtype = np.dtype(header["dtype"])
            shape = tuple(header["shape"])
            data = np.frombuffer(payload, dtype=dtype).reshape(shape).copy()
        elif kind == "json":
            data = json.loads(payload.decode("utf-8"))
        else:
            raise ValueError(f"Unsupported payload_kind: {kind}")

        to_names_raw = header.get("to_names")
        to_names = tuple(to_names_raw) if to_names_raw is not None else None

        return cls(
            from_name=header["from_name"],
            request=header["request"],
            data_type=header.get("data_type"),
            data=data,
            to_names=to_names,
        )

    def __str__(self):
        if self.data_type in [VIDEO, AUDIO]:
            data = f"<{self.data_type}_DATA>"
        else:
            data = str(self.data)[:100] + "..." if str(self.data) and len(str(self.data)) > 100 else self.data
        return f"[{self.from_name}] {self.request}:{self.data_type} -> {self.to_names} {data}"

    def __iter__(self):
        return iter(astuple(self))
    
    def __getitem__(self, keys):
        return iter(getattr(self, k) for k in keys)