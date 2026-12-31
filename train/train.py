"""Train the names and places model. It was run on a Kaggle GPU (T4), about 25 minutes; the results are in model/report.json.

    pip install -r requirements-train.txt
    python train/train.py          # needs a GPU; downloads the data and DistilBERT, writes model/

Data: WikiNEuRal (Tedeschi et al., 2021), Babelscape, CC BY-NC-SA 4.0: Wikipedia sentences marked by a program.
"""
import collections
import json
import random
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from seqeval.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "model"
BASE, MAX_LEN = "distilbert-base-multilingual-cased", 128
LANGS = ["en", "de", "es", "fr", "ru"]
TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
SIZE, EPOCHS = 32, 2


def rows(split, n):
    """n random sentences: (words, tags)"""
    d = load_dataset("Babelscape/wikineural", split=split).shuffle(seed=42)
    d = d.select(range(min(n, len(d))))
    return list(zip(d["tokens"], d["ner_tags"]))


def data():
    train = [r for lang in LANGS for r in rows("train_" + lang, 12000)]
    val = [r for lang in LANGS for r in rows("val_" + lang, 300)]
    return train, val, {lang: rows("test_" + lang, 1000) for lang in LANGS}


def marks(gold, guess):
    """A name counts only when its beginning, end and kind are all right"""
    return {"f1": 100 * f1_score(gold, guess), "precision": 100 * precision_score(gold, guess), "recall": 100 * recall_score(gold, guess)}


def baseline(train, test):
    """Every word gets the tag it had most often in training"""
    seen = collections.defaultdict(collections.Counter)
    for words, tags in train:
        for word, tag in zip(words, tags):
            seen[word][tag] += 1
    usual = {word: TAGS[count.most_common(1)[0][0]] for word, count in seen.items()}
    return marks([[TAGS[t] for t in tags] for _, tags in test], [[usual.get(w, "O") for w in words] for words, _ in test])


def encode(tokenizer, batch):
    """Words -> parts of words. Only the first part of a word carries the tag, the others are skipped (-100)."""
    import torch
    e = tokenizer([w for w, _ in batch], is_split_into_words=True, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    target = torch.full(e["input_ids"].shape, -100)
    for i, (_, tags) in enumerate(batch):
        last = None
        for j, word in enumerate(e.word_ids(i)):
            if word is not None and word != last:
                target[i, j] = tags[word]
            last = word
    return e["input_ids"], e["attention_mask"], target


def score(tokenizer, test, run):
    gold, guess = [], []
    for i in range(0, len(test), 32):
        ids, mask, target = encode(tokenizer, test[i:i + 32])
        out = run(ids, mask).argmax(-1)
        for k in range(len(target)):
            keep = (target[k] != -100).numpy()
            gold.append([TAGS[x] for x in target[k][keep].tolist()])
            guess.append([TAGS[x] for x in out[k][keep]])
    return marks(gold, guess)


def onnx_runner(path, threads=4):
    """The finished 8-bit model on a CPU, the way the app runs it"""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return lambda ids, mask: session.run(None, {"input_ids": ids.numpy(), "attention_mask": mask.numpy()})[0]


def fit(tokenizer, train, val):
    """DistilBERT + one layer on top, two passes over the data; the pass with the best validation F1 stays"""
    import torch
    from transformers import AutoModelForTokenClassification, get_linear_schedule_with_warmup
    model = AutoModelForTokenClassification.from_pretrained(BASE, num_labels=len(TAGS), attn_implementation="eager").float().cuda()

    def gpu(ids, mask):
        model.eval()
        with torch.no_grad():
            return model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits.float().cpu().numpy()

    steps = EPOCHS * ((len(train) + SIZE - 1) // SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    best, keep = -1, None
    for epoch in range(EPOCHS):
        model.train()
        random.shuffle(train)
        for i in range(0, len(train), SIZE):
            ids, mask, target = encode(tokenizer, train[i:i + SIZE])
            loss = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=target.cuda()).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
        f1 = score(tokenizer, val, gpu)["f1"]
        print("pass", epoch + 1, "validation F1", round(f1, 2))
        if f1 > best:
            best, keep = f1, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(keep)
    return model, gpu


def export(model, tokenizer):
    """PyTorch -> ONNX -> 8-bit numbers, four times smaller"""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    class Logits(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    e = tokenizer(["a short example", "another one"], padding=True, return_tensors="pt")
    axes = {0: "b", 1: "n"}
    raw = ROOT / "data" / "raw" / "full.onnx"
    raw.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(Logits(model.eval().cpu()), (e["input_ids"], e["attention_mask"]), str(raw), input_names=["input_ids", "attention_mask"],
                      output_names=["logits"], dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": axes}, opset_version=17, dynamo=False)
    (MODEL / "download").mkdir(parents=True, exist_ok=True)
    quantize_dynamic(raw, MODEL / "download" / "model.onnx", weight_type=QuantType.QInt8)
    tokenizer.backend_tokenizer.save(str(MODEL / "tokenizer.json"))


def main():
    import torch
    from transformers import AutoTokenizer
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    train, val, test = data()
    everything = [r for lang in LANGS for r in test[lang]]
    size = len(train)
    base = baseline(train, everything)["f1"]
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model, gpu = fit(tokenizer, train, val)
    full = score(tokenizer, everything, gpu)["f1"]
    export(model, tokenizer)
    small = onnx_runner(MODEL / "download" / "model.onnx")
    start = time.time()
    result = score(tokenizer, everything, small)
    ms = 1000 * (time.time() - start) / len(everything)
    facts = {"train": size, "test": len(everything), "ms": ms, "mb": (MODEL / "download" / "model.onnx").stat().st_size / 1e6, **result,
             "full_f1": full, "base_f1": base, "by_language": {lang: score(tokenizer, test[lang], small)["f1"] for lang in LANGS}}
    (MODEL / "report.json").write_text(json.dumps({"facts": facts, "labels": TAGS, "max_len": MAX_LEN, "base_model": BASE,
                                                   "data": "WikiNEuRal (Babelscape), CC BY-NC-SA 4.0"}, indent=1))
    (MODEL / "examples.json").write_text(json.dumps([{"language": lang, "words": w, "tags": t} for lang in LANGS for w, t in test[lang][:30]],
                                                    ensure_ascii=False, indent=1))
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
