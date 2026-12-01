"""
count_datasets.py -- verify the downloaded datasets: unzip if needed, count audio files, total size.
Produces the honest "files on disk" number for the meeting.
"""
import os, glob

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")
AUDIO_EXT = (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".stem.mp4", ".mp4")

def count_dir(d):
    n = 0; size = 0
    for root, _, files in os.walk(d):
        for f in files:
            if f.lower().endswith(AUDIO_EXT):
                n += 1
                try: size += os.path.getsize(os.path.join(root, f))
                except OSError: pass
    return n, size

total_n = 0; total_gb = 0.0
print("DATASETS ON DISK:")
for d in sorted(os.listdir(BASE)):
    p = os.path.join(BASE, d)
    if os.path.isdir(p):
        n, size = count_dir(p)
        gb = size / 1e9
        total_n += n; total_gb += gb
        print(f"  {d:20s}  {n:6d} audio files   {gb:6.2f} GB")
    elif d.endswith(".zip"):
        print(f"  {d:20s}  (zip, {os.path.getsize(p)/1e9:.2f} GB — not extracted yet)")
print(f"\nTOTAL EXTRACTED: {total_n:,} audio files, {total_gb:.1f} GB")
