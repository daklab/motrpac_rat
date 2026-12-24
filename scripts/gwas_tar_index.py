"""List member offsets of a remote (uncompressed) tar file by reading its 512-byte headers with HTTP range requests, so
single members can be downloaded with `curl -r start-end`. Usage: gwas_tar_index.py <url> <out.tsv>"""
import subprocess
import sys

url, out = sys.argv[1], sys.argv[2]


def get(start, n, tries=5):
    for _ in range(tries):
        r = subprocess.run(["curl", "-sL", "--retry", "3", "-r", f"{start}-{start + n - 1}", url], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == n:
            return r.stdout
    return b""


rows, off = [], 0
while True:
    h = get(off, 512)
    if len(h) < 512 or h == b"\0" * 512:
        break
    name = h[:100].rstrip(b"\0").decode()
    prefix = h[345:500].rstrip(b"\0").decode() if h[257:262] == b"ustar" else ""
    name = f"{prefix}/{name}" if prefix else name
    size = int(h[124:136].rstrip(b"\0 ").decode() or "0", 8)
    rows.append((name, off + 512, size))
    off += 512 + (size + 511) // 512 * 512
with open(out, "w") as f:
    f.write("name\tstart\tsize\n")
    for r in rows:
        f.write("%s\t%d\t%d\n" % r)
print(len(rows), "members")
