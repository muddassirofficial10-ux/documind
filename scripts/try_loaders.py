import sys
from documind.loaders import load_file

segments = load_file(sys.argv[1])
print(f"Found {len(segments)} segments")
for s in segments[:3]:  # show the first 3
    print(f"\n--- {s.source} | {s.location} ---")
    print(s.text[:300])  # first 300 characters