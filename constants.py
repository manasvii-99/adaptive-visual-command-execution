import json
import socket
import struct
from dataclasses import astuple, dataclass
import numpy as np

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

# FIXED: Reduced UDP packet sizes to avoid network limits
# Most networks have MTU of 1500 bytes, so UDP payload should be well under that
MEDIA_SIZE = {
    VIDEO: 26000,   # ~29KB for encoded frame + overhead
    AUDIO: 4500     # ~1.5KB for audio data + overhead
} # Much smaller, safer sizes


def send_bytes(self, msg):
    """Send bytes with length prefix"""
    if not msg:
        return
    try:
        # Prefix each message with a 4-byte length (network byte order)
        msg_with_length = struct.pack('>I', len(msg)) + msg
        self.sendall(msg_with_length)
    except (BrokenPipeError, ConnectionResetError, OSError, socket.error) as e:
        raise e

def recv_bytes(self):
    """Receive bytes with length prefix"""
    try:
        # Read message length and unpack it into an integer
        raw_msglen = self.recvall(4)
        if not raw_msglen:
            return b''
        msglen = struct.unpack('>I', raw_msglen)[0]
        
        # Validate message length
        if msglen <= 0 or msglen > 10 * 1024 * 1024:  # Max 10MB message
            print(f"[ERROR] Invalid message length: {msglen}")
            return b''
            
        # Read the message data
        return self.recvall(msglen)
    except (BrokenPipeError, ConnectionResetError, OSError, socket.error, struct.error):
        return b''

def recvall(self, n):
    """Helper function to recv n bytes or return None if EOF is hit"""
    if n <= 0:
        return b''
        
    data = bytearray()
    while len(data) < n:
        try:
            remaining = n - len(data)
            packet = self.recv(remaining)
            if not packet:
                # Connection closed
                return b''
            data.extend(packet)
        except (BrokenPipeError, ConnectionResetError, OSError, socket.error):
            return b''
    return bytes(data)

def disconnect(self):
    """Gracefully disconnect the socket"""
    try:
        if hasattr(self, '_closed') and not self._closed:
            # Send disconnect message if it's a main connection
            msg = Message(SERVER, DISCONNECT)
            try:
                self.send_bytes(msg.serialize())
            except:
                pass  # Ignore errors when sending disconnect message
        self.close()
    except:
        pass  # Ignore any errors during disconnect

# Monkey patch the socket class
socket.socket.send_bytes = send_bytes
socket.socket.recv_bytes = recv_bytes
socket.socket.recvall = recvall
socket.socket.disconnect = disconnect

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