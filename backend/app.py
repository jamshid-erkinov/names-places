"""Finds people, organisations and places in a text. API and page.   uvicorn backend.app:app"""
import asyncio
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MEMORY_MB = 190   # measured, with the model in memory
SHOW = [26, 58, 62, 145, 114]   # test sentences on the page, one per language; the model is wrong once, in the last one
# a word, a French "l'" or an English "'s" before or after it, or one sign: the training sentences were cut the same way
WORD = re.compile(r"\w+['’](?=\w{3})|(?<=\w)['’]s\b|\w+(?:[-.]\w+)*|[^\w\s]")
END = re.compile(r"(?<=\w\w[.!?…])\s+(?=[^a-zа-яё])|\n+")
app = FastAPI(title="Names and places")
one_at_a_time = asyncio.Lock()


async def work(function, *args):
    """The model runs in a thread, one visitor at a time. The website puts its own version here, shared by all its apps."""
    async with one_at_a_time:
        return await run_in_threadpool(function, *args)


class Text(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


def spans(tags, places):
    """["B-LOC", "I-LOC", "O"] and the place of every word in the text -> [{begin, end, kind}]"""
    found, last = [], "O"
    for tag, (begin, end) in zip(tags, places):
        if tag != "O":
            if tag[0] == "B" or last[1:] != tag[1:]:
                found.append({"begin": begin, "end": end, "kind": tag[2:]})
            else:
                found[-1]["end"] = end
        last = tag
    return found


def glue(words):
    """Words of a test sentence -> a normal text and the place of every word in it"""
    text, places, quote = "", [], False
    for i, word in enumerate(words):
        before = words[i - 1] if i else ""
        tight = not i or before in "([«" or before.endswith("'") or word in ".,;:!?)]»%" or word == "'s" or (quote and "\"" in (word, before))
        if word == "\"":
            tight, quote = quote or not i, not quote
        text += word if tight else " " + word
        places.append((len(text) - len(word), len(text)))
    return text, places


@lru_cache(maxsize=1)
def report_data():
    report = json.loads((ROOT / "model" / "report.json").read_text())
    tests = json.loads((ROOT / "model" / "examples.json").read_text())
    examples = []
    for i in SHOW:
        text, places = glue(tests[i]["words"])
        examples.append({"language": tests[i]["language"], "text": text, "names": spans([report["labels"][t] for t in tests[i]["tags"]], places)})
    facts = report["facts"] | report["facts"]["by_language"]
    return report | {"facts": facts, "examples": examples}


@lru_cache(maxsize=1)
def model():
    import onnxruntime as ort
    from tokenizers import Tokenizer
    path = ROOT / "model" / "download" / "model.onnx"
    if not path.exists():
        raise HTTPException(503, "The model is not here yet: python fetch.py")
    tokenizer = Tokenizer.from_file(str(ROOT / "model" / "tokenizer.json"))
    tokenizer.enable_truncation(report_data()["max_len"])
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]), tokenizer


def tag(words):
    """One tag for every word; the first part of a word decides, as in training"""
    session, tokenizer = model()
    code = tokenizer.encode(words, is_pretokenized=True)
    logits = session.run(None, {"input_ids": np.array([code.ids], np.int64), "attention_mask": np.ones((1, len(code.ids)), np.int64)})[0][0]
    tags, labels = ["O"] * len(words), report_data()["labels"]
    for place in reversed(range(len(code.ids))):
        if code.word_ids[place] is not None:
            tags[code.word_ids[place]] = labels[logits[place].argmax()]
    return tags


def read(text):
    names, start = [], 0
    for end in [m.end() for m in END.finditer(text)] + [len(text)]:   # sentence by sentence
        words = [(m[0], (m.start(), m.end())) for m in WORD.finditer(text, start, end)]
        for i in range(0, len(words), 60):
            part = words[i:i + 60]
            names += spans(tag([w for w, _ in part]), [p for _, p in part])
        start = end
    return {"names": names}


@app.get("/api/report")
async def report():
    return report_data()


@app.get("/api/ready")
async def ready():
    return {"ready": model.cache_info().currsize > 0}


@app.post("/api/predict")
async def predict(body: Text):
    if not body.text.strip():
        raise HTTPException(422, "empty")
    return await work(read, body.text)


app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
