import json
import os
import sys
import tempfile

from huggingface_hub import hf_hub_download

sys.path.insert(0, "OmniEVIE")

from omnievie import OmniEVIE, ThreeStageIndex

# How many videos to index. The full dataset has 12,562 clips (hundreds of GB
# and many hours of GPU time), so start small and raise this later if you want.
LIMIT = 200
SAVE_EVERY = 25
INDEX_FILE = "index.pt"

with open("video_list.json", "r") as f:
    videos = [v for v in json.load(f) if v.endswith(".mp4")][:LIMIT]

# Resume: if index.pt already exists, keep it and skip videos already in it.
if os.path.exists(INDEX_FILE):
    index = ThreeStageIndex.load(INDEX_FILE)
    print(f"Resuming: {len(index)} videos already indexed")
else:
    index = ThreeStageIndex()
done = set(index.ids)

model = OmniEVIE.from_pretrained("tencent/OmniEVIE-4B", device="cuda")

added = 0
for i, video in enumerate(videos, start=1):
    if video in done:
        continue
    print(f"[{i}/{len(videos)}] Processing: {video}")

    try:
        with tempfile.TemporaryDirectory() as temp:
            path = hf_hub_download(
                repo_id="ayushsdev/qvhighlights-videos",
                repo_type="dataset",
                filename=video,
                local_dir=temp,
            )
            modality, vectors = model.encode_document(path)
            index.add(video, vectors, modality)
            added += 1
    except Exception as e:
        print(f"  Skipped {video}: {e}")
        continue

    if added % SAVE_EVERY == 0:
        index.save(INDEX_FILE)
        print(f"  Saved progress ({len(index)} videos)")

index.save(INDEX_FILE)
print(f"Completed video indexing! {len(index)} videos in {INDEX_FILE}")
