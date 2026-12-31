"""Downloads the model (135 MB) from Hugging Face into model/download. Run it once:   python fetch.py"""
import hashlib
import time
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/Jamshidbek0722/names-places/resolve/8c49f107dda5cca11339fd99c01f551394fa838a/"   # one fixed version
FILES = {   # name: SHA-256
    "model.onnx": "043b31d83035a8d78cdf3c7ab43a479c777af33aa0d570afee00ab109fdc1150",
}
FOLDER = Path(__file__).resolve().parent / "model" / "download"


def right(path, sha):
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha


def fetch(name, sha):
    path = FOLDER / Path(name).name
    FOLDER.mkdir(parents=True, exist_ok=True)
    for pause in (0, 10, 30, 60, 120, 120):   # Hugging Face sometimes asks to wait
        if right(path, sha):
            return
        time.sleep(pause)
        try:
            urllib.request.urlretrieve(URL + name, path)
        except OSError as error:
            print(name, error)
    if not right(path, sha):
        raise SystemExit(f"{name} did not download, try again later")


if __name__ == "__main__":
    for name, sha in FILES.items():
        fetch(name, sha)
        print(FOLDER / Path(name).name)
