# utils/make_text_csv_from_txt.py
import os, csv, re

IN_DIR = "data/labeled_data/texts"
OUT_CSV = "data/labeled_data/texts.csv"

os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

header = ["sample_id","technique","text","text_type","split","video_id","frame_start","frame_end"]
rows = []

for fname in sorted(os.listdir(IN_DIR)):
    if not fname.endswith(".txt"):
        continue
    sample_id = fname.replace(".txt","")   # e.g., vid001_c000_full
    path = os.path.join(IN_DIR, fname)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    m_vid = re.match(r"^(vid\d+)_", sample_id)
    video_id = m_vid.group(1) if m_vid else "unknown"

    text_type = "full" if sample_id.endswith("_full") else "atomic"
    split = "train"  # default to train, manually change when copying to val/test later

    # Frame numbers not filled here; you can script reading them as needed
    frame_start, frame_end = 0, 0

    rows.append([sample_id, "捻转补", text, text_type, split, video_id, frame_start, frame_end])

with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)

print(f"Wrote {len(rows)} rows to {OUT_CSV}")