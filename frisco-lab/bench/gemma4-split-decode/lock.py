"""Take the shared GPU lock: atomic mkdir, retry every 15 s. Usage: python lock.py NAME"""
import os
import sys
import time

LOCK = r"C:\PROJECTS\basalt\.work\gpu.lock"
name = sys.argv[1] if len(sys.argv) > 1 else "gemma4-attn"
t0 = time.time()
while True:
    try:
        os.mkdir(LOCK)
        break
    except FileExistsError:
        try:
            who = open(os.path.join(LOCK, "owner"), encoding="utf-8").read().strip()
        except OSError:
            who = "?"
        print(f"lock held by {who}, waiting ({time.time() - t0:.0f} s)", flush=True)
        time.sleep(15)
with open(os.path.join(LOCK, "owner"), "w", encoding="utf-8") as f:
    f.write(f"{name} pid={os.getpid()} since={time.strftime('%H:%M:%S')}\n")
print(f"lock taken after {time.time() - t0:.0f} s")
