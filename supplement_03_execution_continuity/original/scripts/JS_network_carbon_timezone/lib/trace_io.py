"""Read-only selected-column access to local ZIP_STORED Parquet data."""
import io
import struct
import time
from pathlib import Path


class LocalReader(io.RawIOBase):
    def __init__(self, path):
        self.path = str(path)
        self.file = open(path, 'rb', buffering=0)
        self.size = Path(path).stat().st_size
        self.transferred = self.requests = 0
        self.retries = 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.file.tell()
    def seek(self, offset, whence=0): return self.file.seek(offset, whence)
    def read(self, size=-1):
        offset = self.file.tell()
        for attempt in range(3):
            try:
                data = self.file.read(size)
                break
            except OSError as exc:
                if attempt == 2:
                    raise OSError(f'Failed local read: {self.path}, offset={offset}, size={size}: {exc}') from exc
                self.retries += 1
                self.file.close()
                time.sleep(0.5)
                self.file = open(self.path, 'rb', buffering=0)
                self.file.seek(offset)
        self.transferred += len(data); self.requests += 1
        return data
    def close(self):
        self.file.close()
        super().close()


class StoredMember(io.RawIOBase):
    def __init__(self, reader, entry):
        if entry['compression'] != 0:
            raise ValueError('Column selection requires ZIP_STORED, refusing full extraction.')
        self.reader = reader
        self.size = entry['uncompressed_bytes']
        reader.seek(entry['offset'])
        header = reader.read(30)
        fields = struct.unpack('<4s5H3I2H', header)
        if fields[0] != b'PK\x03\x04' or fields[2] & 1 or fields[3] != 0:
            raise ValueError('Invalid, encrypted or compressed local ZIP header')
        name_size, extra_size = fields[-2:]
        name = reader.read(name_size).decode('utf-8')
        if name != entry['name']:
            raise ValueError('ZIP member name differs from archived index')
        self.offset = entry['offset'] + 30 + name_size + extra_size
        self.pos = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if pos < 0: raise ValueError('Negative member seek')
        self.pos = pos
        return pos
    def read(self, size=-1):
        count = min(self.size - self.pos, size if size >= 0 else self.size - self.pos)
        if count <= 0: return b''
        self.reader.seek(self.offset + self.pos)
        data = self.reader.read(count)
        self.pos += len(data)
        return data
    def readinto(self, buffer):
        data = self.read(len(buffer)); buffer[:len(data)] = data; return len(data)


