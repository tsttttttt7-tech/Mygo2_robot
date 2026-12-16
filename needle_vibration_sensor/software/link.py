"""Connection to the needle sensor: USB cable (serial) or Wi-Fi (UDP). Both give the same packets.

    link = open_link(serial="COM5")          # USB cable (Windows: COM3, COM5 ... / Linux: /dev/ttyACM0 / Mac: /dev/cu.usbmodem...)
    link = open_link()                       # Wi-Fi: laptop joined to NEEDLE-SENSOR
    link.hello()                             # call about once a second: tells the ESP32 to keep streaming
    pkt = link.recv()                        # one packet (bytes) or None after ~0.5 s without data
"""
import socket
import struct
import time


class UdpLink:
    def __init__(self, esp="192.168.4.1", port=5005, esp_port=None):
        self.addr = (esp, esp_port or port)
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.s.bind(("0.0.0.0", port))
        self.s.settimeout(0.5)
        self.name = "Wi-Fi NEEDLE-SENSOR"

    def hello(self):
        self.s.sendto(b"hello", self.addr)

    def recv(self):
        try:
            return self.s.recvfrom(2048)[0]
        except socket.timeout:
            return None

    def close(self):
        self.s.close()


class SerialLink:
    """USB cable. The ESP32 sends  uint16 length | packet  (packet starts with b'NDL1')."""

    def __init__(self, dev):
        try:
            import serial
        except ImportError:
            raise SystemExit("USB mode needs pyserial:  pip install pyserial")
        self.ser = serial.Serial(dev, 115200, timeout=0.02)   # native USB: the baud number is ignored
        self.ser.reset_input_buffer()
        self.buf = bytearray()
        self.name = f"USB {dev}"

    def hello(self):
        self.ser.write(b"hello\n")

    def recv(self):
        t_end = time.time() + 0.5
        while True:
            i = self.buf.find(b"NDL1")
            if i >= 2:
                n = struct.unpack_from("<H", self.buf, i - 2)[0]
                if not 16 <= n <= 1500:                       # not a real frame start: skip it
                    del self.buf[:i + 1]
                    continue
                if len(self.buf) >= i + n:
                    pkt = bytes(self.buf[i:i + n])
                    del self.buf[:i + n]
                    return pkt
            elif i >= 0:                                     # sync found without its length bytes
                del self.buf[:i + 1]
                continue
            elif len(self.buf) > 4096:                       # text / garbage: keep only the tail
                del self.buf[:-4]
            if time.time() > t_end:
                return None
            self.buf += self.ser.read(max(1, self.ser.in_waiting))

    def close(self):
        self.ser.close()


def open_link(serial=None, esp="192.168.4.1", port=5005, esp_port=None):
    return SerialLink(serial) if serial else UdpLink(esp, port, esp_port)


def list_ports():
    try:
        from serial.tools import list_ports as lp
    except ImportError:
        return []
    return [(p.device, p.description) for p in lp.comports()]
