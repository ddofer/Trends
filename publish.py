"""Assemble the Hugging Face model repository and demo Space in dist/, and upload them when asked.

    python publish.py                                  # build dist/model and dist/space
    python publish.py upload OWNER/SciTrends           # create or update both as private repositories
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent
DIST = ROOT / "dist"
CODE = ["features.py", "models.py", "net.py"]


def copy(folder, files):
    for source, target in files.items():
        target = DIST / folder / target
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / source, target)


def build():
    shutil.rmtree(DIST, ignore_errors=True)
    saved = ("config.json", "model.safetensors")
    weights = {f"models/{m}/{f}": f"{m}/{f}" for m in ("listed", "any_topic") for f in saved}
    tables = {f"data/{f}.parquet": f"data/{f}.parquet" for f in ("forecasts", "history")}
    copy("model", weights | tables | {f: f for f in CODE} | {"model_card.md": "README.md"})
    parts = ("app.py", "live.py", "about.md", "calibration.json", "requirements.txt", "README.md", "UPLOAD.md")
    app = {f"space/{f}": f for f in parts}
    copy("space", app | {f: f"models/{t}" for f, t in weights.items()} | tables | {f: f for f in CODE})
    shutil.make_archive(str(DIST / "SciTrends-space"), "zip", DIST / "space")  # to hand over as one file


def upload(repo):
    from huggingface_hub import HfApi

    api = HfApi()
    space = {"space_sdk": "gradio", "space_hardware": "zero-a10g"}
    for folder, kind, extra in (("model", "model", {}), ("space", "space", space)):
        api.create_repo(repo, repo_type=kind, private=True, exist_ok=True, **extra)
        api.upload_folder(repo_id=repo, repo_type=kind, folder_path=DIST / folder, commit_message="SciTrends v3",
                          delete_patterns="*")


if __name__ == "__main__":
    build()
    if sys.argv[1:2] == ["upload"]:
        upload(sys.argv[2])
