import urllib.request
import zipfile
import io

# Test streaming zip central directory of reference.zip
url = "https://data.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/bulk-downloads/reference.zip"

req = urllib.request.Request(url, method="HEAD")
with urllib.request.urlopen(req) as resp:
    print("Content-Length:", resp.headers.get("Content-Length"))
    size = int(resp.headers.get("Content-Length", 0))

# Read the last 65536 bytes to get the zip central directory
req = urllib.request.Request(url, headers={"Range": f"bytes={max(0, size - 131072)}-{size - 1}"})
with urllib.request.urlopen(req) as resp:
    tail_data = resp.read()

print("Read tail data:", len(tail_data), "bytes")
try:
    # Use ZipFile with a seekable wrapper or search central directory
    class RemoteZip(io.RawIOBase):
        def __init__(self, url, size, tail):
            self.url = url
            self.size = size
            self.tail = tail
            self.tail_offset = max(0, size - len(tail))
            self.pos = 0

        def seek(self, offset, whence=0):
            if whence == 0: self.pos = offset
            elif whence == 1: self.pos += offset
            elif whence == 2: self.pos = self.size + offset
            return self.pos

        def tell(self):
            return self.pos

        def read(self, n=-1):
            if self.pos >= self.tail_offset:
                rel = self.pos - self.tail_offset
                chunk = self.tail[rel:rel+n if n > 0 else None]
                self.pos += len(chunk)
                return chunk
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
            with urllib.request.urlopen(req) as r:
                chunk = r.read()
            self.pos += len(chunk)
            return chunk

    rz = RemoteZip(url, size, tail_data)
    zf = zipfile.ZipFile(rz)
    print(f"Total files in reference.zip: {len(zf.namelist())}")
    for n in sorted(zf.namelist()):
        print("  -", n)
except Exception as e:
    print("Error parsing zip central directory:", e)
