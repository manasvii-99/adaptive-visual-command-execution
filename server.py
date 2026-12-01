import hmac
import socket
import ssl
import threading
import time
import os
import traceback
from dataclasses import dataclass, field
from itertools import count

from constants import *

logger = get_logger("avce.server")

IP = ''  # Bind to all available interfaces

clients = {} # list of clients connected to the server
clients_lock = threading.RLock()
video_conn = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
audio_conn = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
media_conns = {VIDEO: video_conn, AUDIO: audio_conn}
_udp_packet_seq = count(1)

@dataclass
class Client:
    name: str
    main_conn: socket.socket
    connected: bool
    media_addrs: dict = field(default_factory=lambda: {VIDEO: None, AUDIO: None})

    def send_msg(self, from_name: str, request: str, data_type: str = None, data: any = None):
        if not self.connected:
            return
            
        msg = Message(from_name, request, data_type, data)
        try:
            if data_type in [VIDEO, AUDIO]:
                addr = self.media_addrs.get(data_type, None)
                if addr is None:
                    # Skip if no media address registered yet
                    return
                pid = next(_udp_packet_seq)
                for chunk in pack_udp_chunks(pid, msg.serialize()):
                    media_conns[data_type].sendto(chunk, addr)
            else:
                if is_socket_open(self.main_conn):
                    send_bytes(self.main_conn, msg.serialize())
        except (BrokenPipeError, ConnectionResetError, OSError, socket.error) as e:
            logger.error("[%s] Send failed: %s", self.name, e)
            self.connected = False
        except Exception as e:
            logger.error("[%s] Unexpected error: %s", self.name, e)
            self.connected = False


def broadcast_msg(from_name: str, request: str, data_type: str = None, data: any = None):
    """Broadcast message to all connected clients except sender"""
    clients_to_remove = []

    with clients_lock:
        snapshot = list(clients.items())

    for client_name, client in snapshot:
        if client.name == from_name:
            continue
        if not client.connected:
            clients_to_remove.append(client_name)
            continue
        try:
            client.send_msg(from_name, request, data_type, data)
        except Exception as e:
            print(f"[BROADCAST] Error sending to {client_name}: {e}")
            clients_to_remove.append(client_name)
    
    # Clean up disconnected clients
    for client_name in clients_to_remove:
        with clients_lock:
            target = clients.get(client_name)
        if target is not None:
            print(f"[CLEANUP] Removing disconnected client: {client_name}")
            cleanup_client(target)


def multicast_msg(from_name: str, request: str, to_names: tuple[str], data_type: str = None, data: any = None):
    """Send message to specific clients"""
    if not to_names:
        broadcast_msg(from_name, request, data_type, data)
        return

    with clients_lock:
        targets = [(name, clients[name]) for name in to_names if name in clients]

    for name, target in targets:
        if not target.connected:
            continue
        try:
            target.send_msg(from_name, request, data_type, data)
        except Exception as e:
            print(f"[MULTICAST] Error sending to {name}: {e}")


def media_server(media: str, port: int):
    """Handle UDP media server (video/audio)"""
    conn = media_conns[media]
    try:
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        conn.bind((IP, port))
        logger.info("%s server listening on %s:%s", media, IP if IP else 'all interfaces', port)
    except Exception as e:
        logger.error("Failed to bind %s server on port %s: %s", media, port, e)
        return

    consecutive_errors = 0
    max_errors = 10
    assembler = UdpChunkAssembler()
    
    while True:
        try:
            conn.settimeout(1.0)  # 1 second timeout for graceful shutdown
            datagram, addr = conn.recvfrom(UDP_RECV_SIZE)
            consecutive_errors = 0  # Reset error counter on success
            
            if not datagram:
                continue

            msg_bytes = assembler.feed(addr, datagram)
            if not msg_bytes:
                continue
                
            try:
                msg: Message = Message.deserialize(msg_bytes)
            except (ValueError, KeyError, UnicodeDecodeError) as e:
                print(f"[{addr}] [{media}] [ERROR] Deserialization error: {e}")
                continue

            if msg.request == ADD:
                with clients_lock:
                    client = clients.get(msg.from_name)
                    if client is None:
                        print(f"[{addr}] [{media}] [ERROR] Client {msg.from_name} not found for ADD request")
                        continue
                    client.media_addrs[media] = addr
                print(f"[{addr}] [{media}] {msg.from_name} registered")
                
            elif msg.request == POST:
                # Broadcast media data to all other clients
                broadcast_msg(msg.from_name, msg.request, msg.data_type, msg.data)
            else:
                print(f"[{addr}] [{media}] Unexpected request: {msg.request}")
                
        except socket.timeout:
            continue  # Normal timeout, continue loop
        except (ConnectionResetError, OSError) as e:
            consecutive_errors += 1
            if consecutive_errors >= max_errors:
                print(f"[{media}] Too many consecutive errors, restarting media server")
                break
            time.sleep(0.1)
        except Exception as e:
            consecutive_errors += 1
            print(f"[{media}] Unexpected error: {e}")
            if consecutive_errors >= max_errors:
                print(f"[{media}] Too many errors, stopping media server")
                break
            time.sleep(0.1)


def cleanup_client(client: Client):
    """Clean up client resources"""
    try:
        client.media_addrs.update({VIDEO: None, AUDIO: None})
        client.connected = False
        
        if is_socket_open(client.main_conn):
            disconnect_socket(client.main_conn)
                
        with clients_lock:
            if client.name in clients and clients[client.name] is client:
                clients.pop(client.name)
            
    except Exception as e:
        print(f"[CLEANUP] Error cleaning up {client.name}: {e}")


def disconnect_client(client: Client):
    """Properly disconnect a client"""
    if not client.connected:
        return
        
    print(f"[DISCONNECT] {client.name} disconnecting from Main Server")
    
    # Notify other clients
    broadcast_msg(client.name, RM)
    
    # Clean up resources
    cleanup_client(client)


def handle_main_conn(name: str):
    """Handle main TCP connection for a client"""
    with clients_lock:
        client: Client = clients.get(name)
    if client is None:
        print(f"[ERROR] Client {name} not found in handle_main_conn")
        return

    conn = client.main_conn

    try:
        # Send list of existing clients to new client
        with clients_lock:
            existing_clients = [
                c_name for c_name, c in clients.items()
                if c_name != name and c.connected
            ]
        for client_name in existing_clients:
            client.send_msg(client_name, ADD)
        
        # Notify other clients about new client
        broadcast_msg(name, ADD)

        # Main message handling loop
        while client.connected:
            try:
                conn.settimeout(30.0)  # 30 second timeout
                msg_bytes = recv_bytes(conn)
                
                if not msg_bytes:
                    print(f"[{name}] Empty message received, client disconnecting")
                    break
                    
                msg = Message.deserialize(msg_bytes)
                print(f"[{name}] Received: {msg}")
                
                if msg.request == DISCONNECT:
                    print(f"[{name}] Explicit disconnect request")
                    break
                elif msg.request == POST:
                    # Handle different types of POST messages
                    if msg.data_type == TEXT:
                        multicast_msg(name, msg.request, msg.to_names, msg.data_type, msg.data)
                    elif msg.data_type == FILE:
                        multicast_msg(name, msg.request, msg.to_names, msg.data_type, msg.data)
                    else:
                        print(f"[{name}] Unhandled POST data_type: {msg.data_type}")
                else:
                    print(f"[{name}] Unhandled request: {msg.request}")
                    
            except socket.timeout:
                # Check if client is still connected
                if not client.connected:
                    break
                continue
            except (ConnectionResetError, BrokenPipeError, OSError) as e:
                print(f"[{name}] Connection error: {e}")
                break
            except (ValueError, KeyError, UnicodeDecodeError) as e:
                print(f"[{name}] [ERROR] Deserialization error: {e}")
                continue
            except Exception as e:
                print(f"[{name}] Unexpected error: {e}")
                break
                
    except Exception as e:
        print(f"[{name}] Handler error: {e}")
        traceback.print_exc()
    finally:
        disconnect_client(client)


def main_server():
    """Main server function"""
    main_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    auth_token = os.environ.get("AVCE_AUTH_TOKEN", "")
    tls_cert = os.environ.get("AVCE_TLS_CERT", "")
    tls_key = os.environ.get("AVCE_TLS_KEY", "")
    ssl_ctx = None
    if tls_cert and tls_key:
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(certfile=tls_cert, keyfile=tls_key)
        print("[SECURITY] TLS enabled for TCP control channel")
    if auth_token:
        print("[SECURITY] Token authentication enabled")
    
    try:
        main_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        main_socket.bind((IP, MAIN_PORT))
        main_socket.listen(5)  # Allow up to 5 pending connections
        logger.info("Main server listening on %s:%s", IP if IP else 'all interfaces', MAIN_PORT)

        # Start media servers in daemon threads
        video_server_thread = threading.Thread(target=media_server, args=(VIDEO, VIDEO_PORT), daemon=True)
        audio_server_thread = threading.Thread(target=media_server, args=(AUDIO, AUDIO_PORT), daemon=True)
        
        video_server_thread.start()
        audio_server_thread.start()
        
        print("[INFO] Media servers started")

        while True:
            try:
                main_socket.settimeout(1.0)  # 1 second timeout for clean shutdown
                conn, addr = main_socket.accept()
                
                print(f"[NEW CONNECTION] Connection attempt from {addr}")
                
                # Set socket timeout for initial handshake
                conn.settimeout(10.0)
                if ssl_ctx is not None:
                    conn = ssl_ctx.wrap_socket(conn, server_side=True)
                
                # Receive client handshake (name + optional auth token)
                handshake_bytes = recv_bytes(conn)
                if not handshake_bytes:
                    conn.close()
                    continue

                try:
                    name, client_token = decode_handshake(handshake_bytes)
                except (ValueError, UnicodeDecodeError):
                    conn.close()
                    continue

                if auth_token and not hmac.compare_digest(client_token, auth_token):
                    send_bytes(conn, "Invalid authentication token".encode())
                    conn.close()
                    print(f"[REJECTED] {name or addr} - Invalid auth token")
                    continue
                
                # Check if name is already taken
                with clients_lock:
                    existing = clients.get(name)
                    if existing is not None and existing.connected:
                        error_msg = "Username already taken"
                        send_bytes(conn, error_msg.encode())
                        conn.close()
                        print(f"[REJECTED] {name} - Username taken")
                        continue
                
                # Accept the client
                send_bytes(conn, OK.encode())
                conn.settimeout(None)  # Remove timeout for normal operation
                
                # Clean up any existing disconnected client with same name
                if existing is not None:
                    cleanup_client(existing)
                
                # Create new client
                with clients_lock:
                    clients[name] = Client(name, conn, True)
                print(f"[ACCEPTED] {name} connected from {addr}")

                # Start handler thread for this client
                main_conn_thread = threading.Thread(
                    target=handle_main_conn, 
                    args=(name,), 
                    daemon=True
                )
                main_conn_thread.start()
                
            except socket.timeout:
                continue  # Normal timeout, continue listening
            except KeyboardInterrupt:
                print("\n[SHUTDOWN] Keyboard interrupt received")
                break
            except Exception as e:
                print(f"[ERROR] Accept error: {e}")
                time.sleep(1)  # Brief pause before continuing
                
    except Exception as e:
        print(f"[ERROR] Main server error: {e}")
        traceback.print_exc()
    finally:
        # Cleanup
        print("[SHUTDOWN] Cleaning up...")
        with clients_lock:
            remaining_clients = list(clients.values())
        for client in remaining_clients:
            disconnect_client(client)
        main_socket.close()
        video_conn.close()
        audio_conn.close()
        print("[SHUTDOWN] Server stopped")


if __name__ == "__main__":
    try:
        main_server()
    except KeyboardInterrupt:
        print("\n[EXITING] Keyboard Interrupt")
    except Exception as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()