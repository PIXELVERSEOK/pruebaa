"""Static file server for the live preview: HTTP Range support + Content-Disposition: attachment (one-click download)."""
import os, re, sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dist')
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8080


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def end_headers(self):
        p = self.path.split('?')[0]
        if os.path.isfile(os.path.join(ROOT, p.lstrip('/'))):
            self.send_header('Content-Disposition', f'attachment; filename="{os.path.basename(p)}"')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def send_head(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path) or not os.path.isfile(path):
            return super().send_head()
        rng = self.headers.get('Range')
        size = os.path.getsize(path)
        f = open(path, 'rb')
        if rng:
            m = re.match(r'bytes=(\d*)-(\d*)', rng)
            if m and (m.group(1) or m.group(2)):
                start = int(m.group(1)) if m.group(1) else max(0, size - int(m.group(2)))
                end = int(m.group(2)) if m.group(1) and m.group(2) else size - 1
                end = min(end, size - 1)
                if start > end:
                    f.close(); self.send_response(416); self.send_header('Content-Range', f'bytes */{size}'); self.end_headers(); return None
                self.send_response(206)
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
                self.send_header('Content-Length', str(end - start + 1))
                self.send_header('Content-Type', self.guess_type(path))
                self.end_headers()
                f.seek(start)
                self._range_left = end - start + 1
                return _Limited(f, self._range_left)
        self.send_response(200)
        self.send_header('Content-Type', self.guess_type(path))
        self.send_header('Content-Length', str(size))
        self.end_headers()
        return f

    def list_directory(self, path):
        html = super().list_directory(path)
        return html


class _Limited:
    def __init__(self, f, n):
        self.f = f; self.n = n

    def read(self, k=-1):
        if self.n <= 0:
            return b''
        if k < 0 or k > self.n:
            k = self.n
        d = self.f.read(k); self.n -= len(d); return d

    def close(self):
        self.f.close()


if __name__ == '__main__':
    srv = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
    print(f'serving {os.path.abspath(ROOT)} on 0.0.0.0:{PORT}', flush=True)
    srv.serve_forever()
