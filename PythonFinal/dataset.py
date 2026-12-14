from huggingface_hub import HfApi
import json

api = HfApi()

files = api.list_repo_files(
    repo_id="ayushsdev/qvhighlights-videos",
    repo_type="dataset"
)

with open("video_list.json", "w") as f:
    json.dump(files, f, indent=4)

print("Total files:", len(files))
print("Dataset connected!")