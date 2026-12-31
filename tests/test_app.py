import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.app import app, glue, spans  # noqa: E402

client = TestClient(app)


def ask(text):
    reply = client.post("/api/predict", json={"text": text})
    assert reply.status_code == 200, (text, reply.text)
    return {(text[n["begin"]:n["end"]], n["kind"]) for n in reply.json()["names"]}


def test_pages():
    assert client.get("/").status_code == 200
    f = client.get("/api/report").json()["facts"]
    assert f["f1"] > f["base_f1"] and f["ru"] > 50


def test_five_languages():
    assert ask("Tim Cook runs Apple in Cupertino.") == {("Tim Cook", "PER"), ("Apple", "ORG"), ("Cupertino", "LOC")}
    assert ("Angela Merkel", "PER") in ask("Angela Merkel wohnt in Berlin.")
    assert ("Madrid", "LOC") in ask("El tren sale de Madrid por la mañana.")
    assert ask("L'Espagne a battu l'équipe d'Allemagne à Berlin.") == {("Espagne", "LOC"), ("Allemagne", "LOC"), ("Berlin", "LOC")}
    assert ("Лев Толстой", "PER") in ask("Лев Толстой родился в Ясной Поляне.")


def test_examples_have_one_mistake_only():
    wrong = 0
    for x in client.get("/api/report").json()["examples"]:
        wrong += len({(x["text"][n["begin"]:n["end"]], n["kind"]) for n in x["names"]} - ask(x["text"]))
    assert wrong == 1


def test_words_and_spans():
    text, places = glue(["l'", "ONU", "(", "Paris", ")", "."])
    assert text == "l'ONU (Paris)." and [text[a:b] for a, b in places] == ["l'", "ONU", "(", "Paris", ")", "."]
    assert spans(["B-PER", "I-PER", "B-PER", "O", "I-LOC"], [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]) == [
        {"begin": 0, "end": 3, "kind": "PER"}, {"begin": 4, "end": 5, "kind": "PER"}, {"begin": 8, "end": 9, "kind": "LOC"}]


def test_long_text_keeps_the_last_name():
    assert ("Paris", "LOC") in ask("This is a very long story about nothing. " * 20 + "He lives in Paris.")


def test_strange_input():
    for text in ("", " \n", "x" * 1001):
        assert client.post("/api/predict", json={"text": text}).status_code == 422
    for text in ("👍👍", "...", "<b>hello</b>"):
        ask(text)
