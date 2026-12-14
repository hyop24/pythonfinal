import sys
sys.path.insert(0, "OmniEVIE")

from flask import Flask, render_template, request
from omnievie import OmniEVIE, QueryGate, ThreeStageIndex

app = Flask(__name__)

model = OmniEVIE.from_pretrained(
    "tencent/OmniEVIE-4B", device="cuda"
)
gate = QueryGate.from_pretrained(
    "tencent/OmniEVIE-4B")
index = ThreeStageIndex.load("index.pt")


@app.route("/", methods=["GET", "POST"])
def home():
    results = []
    search_query = ""
    if request.method == "POST":
        search_query = request.form.get("search_query")
        query = model.encode_query(
            text=search_query,
            target="video")
        weights = gate.weights(
            query.vectors,
            query.vision_mask,
            query.aug_mask,
            query.has_text)

        results = index.search(
            query.vectors,
            weights=weights,
            modality="video",
            topk=5)

    return render_template(
        "index.html",
        results=results,
        search_query=search_query)


if __name__ == "__main__":
    app.run(port=5000, use_reloader=False)
