import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import cv2
import numpy as np


class HasakeeDrone:
    """Hardware abstraction layer for HASAKEE Q8 Wi-Fi drones."""

    def __init__(
        self,
        ip: str = "192.168.1.1",
        rtsp_port: int = 7070,
        client_rtp_port: int = 27448,
        enable_video: bool = True,
        debug_ctrl: bool = False,
        trim: list | tuple | None = None,
    ):
        self.ip = ip
        self.rtsp_port = rtsp_port
        self.client_rtp_port = client_rtp_port
        self.client_ctrl_port = client_rtp_port + 1
        self.local_fwd_port = client_rtp_port + 2
        self.enable_video = enable_video
        self.debug_ctrl = debug_ctrl

        self.tcp_sock = None
        self.rtp_sock = None
        self.ctrl_sock = None
        self.fwd_sock = None
        self.srv_rtp_port = None
        self.srv_ctrl_port = None
        self.session_id = None
        self.cseq = 1

        self.running = False
        self.latest_frame = None
        self._frame_lock = threading.Lock()
        self._ffmpeg_proc = None

        self.roll = 0x80
        self.pitch = 0x80
        self.throttle = 0x80
        self.yaw = 0x80
        init_trim = list(trim) if trim is not None else [0, 0, 0]
        while len(init_trim) < 3:
            init_trim.append(0)
        self.trim = [max(-128, min(127, int(v))) for v in init_trim[:3]]
        self.command_flag = 0x00
        self._cmd_until = 0.0
        self._state_lock = threading.Lock()

    def _rtsp_request(self, method: str, path: str, extra_headers: str = "") -> str:
        req = (
            f"{method} rtsp://{self.ip}:{self.rtsp_port}{path} RTSP/1.0\r\n"
            f"CSeq: {self.cseq}\r\n"
            f"User-Agent: Lavf57.71.100\r\n"
            f"{extra_headers}\r\n"
        )
        self.cseq += 1
        self.tcp_sock.sendall(req.encode("ascii"))
        return self.tcp_sock.recv(4096).decode("ascii", errors="ignore")

    def _connect_rtsp(self):
        self.rtp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rtp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.rtp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
        self.rtp_sock.settimeout(1.0)
        self.rtp_sock.bind(("0.0.0.0", self.client_rtp_port))

        self.ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.ctrl_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.ctrl_sock.bind(("0.0.0.0", self.client_ctrl_port))

        self.fwd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self.tcp_sock = socket.create_connection((self.ip, self.rtsp_port), timeout=3.0)
        self._rtsp_request("OPTIONS", "/webcam")
        self._rtsp_request("DESCRIBE", "/webcam", "Accept: application/sdp\r\n")
        setup_resp = self._rtsp_request(
            "SETUP",
            "/webcam/track0",
            f"Transport: RTP/AVP/UDP;unicast;client_port={self.client_rtp_port}-{self.client_ctrl_port}\r\n",
        )

        m_port = re.search(r"server_port=(\d+)-(\d+)", setup_resp)
        m_sess = re.search(r"Session:\s*([^\r\n;]+)", setup_resp)
        if not m_port or not m_sess:
            raise RuntimeError(f"RTSP SETUP failed:\n{setup_resp}")

        self.srv_rtp_port = int(m_port.group(1))
        self.srv_ctrl_port = int(m_port.group(2))
        self.session_id = m_sess.group(1).strip()

        self.rtp_sock.sendto(bytes.fromhex("80 00 00 00 00 00 00 00 00 00 00 00"), (self.ip, self.srv_rtp_port))
        self.ctrl_sock.sendto(bytes.fromhex("80 c9 00 01 00 00 00 00"), (self.ip, self.srv_ctrl_port))

        self._rtsp_request("PLAY", "/webcam/", f"Range: npt=0.000-\r\nSession: {self.session_id}\r\n")
        print(f"[INFO] Session {self.session_id} | ctrl :{self.client_ctrl_port} -> {self.ip}:{self.srv_ctrl_port}")

    def start(self):
        if self.enable_video and shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg was not found, and the drone's video needs it. Install it, for example with: brew install ffmpeg")
        self._connect_rtsp()
        self.running = True
        threading.Thread(target=self._control_loop, daemon=True).start()
        threading.Thread(target=self._rtsp_keepalive_loop, daemon=True).start()
        if self.enable_video:
            threading.Thread(target=self._rtp_forward_loop, daemon=True).start()
            threading.Thread(target=self._ffmpeg_decode_loop, daemon=True).start()

    def stop(self):
        self.running = False
        time.sleep(0.1)
        if self._ffmpeg_proc:
            try:
                self._ffmpeg_proc.terminate()
                self._ffmpeg_proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._ffmpeg_proc.kill()  # a leftover decoder keeps the port and the next start gets no video
            except OSError:
                pass
        if self.tcp_sock and self.session_id:
            try:
                self._rtsp_request("TEARDOWN", "/webcam/", f"Session: {self.session_id}\r\n")
            except OSError:
                pass
        for sock in (self.tcp_sock, self.rtp_sock, self.ctrl_sock, self.fwd_sock):
            if sock:
                try:
                    sock.close()
                except OSError:
                    pass

    def set_controls(self, roll: float = 0.0, pitch: float = 0.0, throttle: float = 0.0, yaw: float = 0.0):
        def to_byte(val: float) -> int:
            clamped = max(-1.0, min(1.0, val))
            return int(128 + clamped * 127)

        with self._state_lock:
            self.roll = to_byte(roll)
            self.pitch = to_byte(pitch)
            self.throttle = to_byte(throttle)
            self.yaw = to_byte(yaw)

    def trigger_action(self, flag: int, duration: float = 1.1):
        with self._state_lock:
            self.command_flag = flag & 0xFF
            self._cmd_until = time.time() + duration

    def takeoff(self):
        self.trigger_action(0x01, duration=1.1)

    def land(self):
        self.trigger_action(0x02, duration=1.1)

    def emergency_stop(self):
        self.trigger_action(0x04, duration=1.1)

    def calibrate(self):
        self.trigger_action(0x80, duration=1.1)

    def toggle_lights(self, flag: int = 0x40):
        self.trigger_action(flag, duration=1.1)

    def get_frame(self):
        with self._frame_lock:
            return None if self.latest_frame is None else self.latest_frame.copy()

    def _rtsp_keepalive_loop(self):
        while self.running:
            time.sleep(15.0)
            if not self.running:
                break
            try:
                self._rtsp_request("OPTIONS", "/webcam/", f"Session: {self.session_id}\r\n")
            except OSError:
                pass

    def _control_loop(self):
        while self.running:
            with self._state_lock:
                if self.command_flag != 0x00 and time.time() > self._cmd_until:
                    self.command_flag = 0x00
                r, p, t, y = self.roll, self.pitch, self.throttle, self.yaw
                b5, b6, b7 = [v & 0xFF for v in self.trim]
                cmd = self.command_flag

            checksum = r ^ p ^ t ^ y ^ b5 ^ b6 ^ b7 ^ cmd
            pkt = bytes([0x66, r, p, t, y, b5, b6, b7, cmd, checksum, 0x99])
            try:
                self.ctrl_sock.sendto(pkt, (self.ip, self.srv_ctrl_port))
                if self.debug_ctrl:  # printing to a slow disk would hold up the sticks
                    print(f"[CTRL -> {self.ip}:{self.srv_ctrl_port}] {pkt.hex(' ')}")
            except OSError:
                pass
            time.sleep(0.04)

    def _rtp_forward_loop(self):
        while self.running:
            try:
                data, _ = self.rtp_sock.recvfrom(65535)
                self.fwd_sock.sendto(data, ("127.0.0.1", self.local_fwd_port))
            except socket.timeout:
                continue
            except OSError:
                break

    def _ffmpeg_decode_loop(self):
        sdp_content = (
            "v=0\n"
            "o=- 1 1 IN IP4 127.0.0.1\n"
            "s=Hasakee\n"
            "c=IN IP4 127.0.0.1\n"
            "t=0 0\n"
            f"m=video {self.local_fwd_port} RTP/AVP 26\n"
        )
        sdp_path = os.path.join(tempfile.gettempdir(), "hasakee_q8.sdp")
        with open(sdp_path, "w") as f:
            f.write(sdp_content)

        cmd = [
            "ffmpeg",
            "-loglevel", "quiet",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-protocol_whitelist", "file,udp,rtp",
            "-buffer_size", "524288",
            "-i", sdp_path,
            "-vcodec", "copy",
            "-f", "mjpeg",
            "pipe:1",
        ]
        # unbuffered pipe: a buffered read(65536) blocks until 64 KB arrive, i.e. several frames late
        self._ffmpeg_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0)
        fd = self._ffmpeg_proc.stdout.fileno()
        buf = bytearray()

        try:
            while self.running:
                chunk = os.read(fd, 1 << 20)  # returns as soon as any bytes are available
                if not chunk:
                    if self._ffmpeg_proc.poll() is not None:
                        if self.running:
                            print(f"[VIDEO] ffmpeg stopped (exit code {self._ffmpeg_proc.returncode}), there are no more pictures")
                        break
                    time.sleep(0.005)
                    continue
                buf.extend(chunk)

                # drain every complete JPEG and decode only the newest, so a backlog can never build up
                jpg = None
                while True:
                    start = buf.find(b"\xff\xd8")
                    end = buf.find(b"\xff\xd9", start + 2) if start != -1 else -1
                    if end == -1:
                        break
                    jpg = bytearray(buf[start:end + 2])
                    del buf[:end + 2]

                if jpg is not None:
                    dri = jpg.find(b"\xff\xdd\x00\x04")
                    if dri != -1:
                        jpg[dri + 4:dri + 6] = b"\x00\x28"

                    frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        with self._frame_lock:
                            self.latest_frame = frame
        finally:
            if self._ffmpeg_proc:
                self._ffmpeg_proc.terminate()
