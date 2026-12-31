# Names and places

Paste a text in English, German, Spanish, French or Russian. The app marks people, places, organisations and other names, like a marker on paper.

<img src="docs/screenshot.jpg" width="360" alt="The app on a phone">

| F1 on 5,000 test sentences | |
|---|---|
| The usual tag of each word | 46.0% |
| DistilBERT, 8-bit | **89.9%** |
| The same before 8-bit | 93.1% |

By language: Spanish 93.0, German 91.9, French 90.4, English 88.3, Russian 84.1.

## Run it on your computer

You need Python 3.12. In this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.app:app --port 8000
```

Then open http://localhost:8000. To run the tests, open the notebook or train again:

```bash
pip install -r requirements-train.txt
pytest
python train/train.py
```

Training needs a GPU; it was run on Kaggle (T4). `train/train.py` is that code. The notebook tests the finished model again on a CPU.

## Data

- WikiNEuRal, S. Tedeschi and others, Babelscape, 2021, CC BY-NC-SA 4.0 (non-commercial): https://huggingface.co/datasets/Babelscape/wikineural
- DistilBERT multilingual, Apache 2.0: https://huggingface.co/distilbert/distilbert-base-multilingual-cased

## Limits

The marks in the data were made by a program and some are wrong. Long names are sometimes cut. Uzbek was not in the training.

Code: MIT, Jamshid Erkinov. Live: https://jamshidbek-ml.work/names-places
