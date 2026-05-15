"""Minimal X-Plane Connect UDP client for reading DREFs (bundled for portability)."""
import socket
import struct


class XPlaneConnect:
    def __init__(self, xpHost="127.0.0.1", xpPort=49009, port=0, timeout=1000):
        self.xpDst = (socket.gethostbyname(xpHost), xpPort)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("0.0.0.0", port))
        self.socket.settimeout(timeout / 1000.0)

    def close(self):
        self.socket.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def sendUDP(self, buffer):
        self.socket.sendto(buffer, self.xpDst)

    def readUDP(self):
        return self.socket.recv(16384)

    def getDREF(self, dref):
        if isinstance(dref, str):
            dref = dref.encode("utf-8")

        buffer = struct.pack("<4sxB", b"GETD", 1)
        buffer += struct.pack("<B{}s".format(len(dref)), len(dref), dref)

        self.sendUDP(buffer)
        response = self.readUDP()

        count = struct.unpack_from("B", response, 5)[0]
        if count < 1:
            return [0.0]

        row_len = struct.unpack_from("B", response, 6)[0]
        values = struct.unpack_from("<{}f".format(row_len), response, 7)

        return values

    def getPOSI(self, ac=0):
        buffer = struct.pack("<4sxB", b"GETP", ac)
        self.sendUDP(buffer)

        response = self.readUDP()

        if len(response) != 34:
            raise ValueError("Unexpected response length: " + str(len(response)))

        result = struct.unpack("<4sxBfffffff", response)

        return result[2:]

    def getCTRL(self, ac=0):
        buffer = struct.pack("<4sxB", b"GETC", ac)
        self.sendUDP(buffer)

        response = self.readUDP()

        if len(response) != 31:
            raise ValueError("Unexpected response length: " + str(len(response)))

        result = struct.unpack("<4sxffffbfBf", response)

        return result[1:7] + result[8:]
