import csv
import json

import pytest

from oiwer_en.cli import main


def test_score_command(capsys):
    main(["score", "--reference", "So we're leaving at two thirty.", "--hypothesis", "So we're leaving at 2:30"])
    out = json.loads(capsys.readouterr().out)
    assert out["errors"] == 2 and out["N"] == 6 and out["plain_wer"] == 33.333
    assert out["oicer"] > 0


def test_score_with_a_list_lattice(tmp_path, capsys):
    p = tmp_path / "lattice.json"
    p.write_text(json.dumps([["so"], ["we're", "we are"], ["leaving"], ["at"], ["two thirty", "2:30"]]))
    main(["score", "--lattice", str(p), "--hypothesis", "So we are leaving at 3:30"])
    out = json.loads(capsys.readouterr().out)
    assert (out["errors"], out["N"], out["subs"]) == (1, 6, 1)
    assert out["oicer"] == 4.0  # 1 character in 25


def test_normalize_and_prompt(capsys):
    main(["normalize", "I dont know"])
    assert json.loads(capsys.readouterr().out) == ["i", "don't", "know"]
    main(["prompt", "--profile", "en-IN"])
    assert "Indian English" in capsys.readouterr().out


def test_add_model_estimate_and_rescore(tmp_path, capsys):
    data = tmp_path / "data.csv"
    with data.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "reference", "asr-a"])
        w.writerow(["x1", "Um, I am here.", "I'm here"])
        w.writerow(["x2", "Two cats.", "2 cats"])
    store = tmp_path / "shared.jsonl"
    main(
        [
            "add-model",
            "--csv",
            str(data),
            "--model",
            "asr-a",
            "--store",
            str(store),
            "--id-column",
            "id",
            "--method",
            "judge",
            "--estimate",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert out == {"model": "asr-a", "regions": 2, "covered": 0, "reused": 0, "to_judge": 2, "requests": 2}
    assert not store.exists()

    from oiwer_en import SharedLattice

    s = SharedLattice("en-US", judge="test")
    s.models = ["asr-a"]
    s.add_form("x2", (0, 1, ("2",)), "asr-a")
    s.save(store)
    main(["rescore", "--csv", str(data), "--store", str(store), "--id-column", "id", "--out", str(tmp_path / "s.csv")])
    rows = list(csv.DictReader((tmp_path / "s.csv").open()))
    assert rows[0]["model"] == "asr-a" and rows[0]["errors"] == "3" and rows[0]["N"] == "6"
    assert rows[0]["oicer"] == "27.778"  # 5 character edits over 18 aligned reference characters


def test_evaluate_estimate(tmp_path, capsys):
    data = tmp_path / "data.csv"
    with data.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "reference", "asr-a", "asr-b"])
        w.writerow(["x1", "Um, I am here.", "I'm here", "I am here"])
        w.writerow(["x2", "Two cats.", "2 cats", "two cats"])
    main(["evaluate", "--csv", str(data), "--id-column", "id", "--profile", "en-IN", "--method", "judge", "--estimate"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert [json.loads(x)["model"] for x in lines[:2]] == ["asr-a", "asr-b"]
    assert json.loads(lines[0])["to_judge"] == 2 and json.loads(lines[1])["to_judge"] == 1
    assert not (tmp_path / "data.lattice.jsonl").exists()


def test_verified_is_the_default_method(tmp_path, capsys):
    data = tmp_path / "data.csv"
    with data.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "reference", "accent", "asr-a", "asr-b"])
        w.writerow(["x1", "Um, I am here.", "Nigerian English", "I'm here", "I am here"])
        w.writerow(["x2", "Two cats.", "Nigerian English", "2 cats", "two cats"])
    main(["evaluate", "--csv", str(data), "--id-column", "id", "--accent-column", "accent", "--estimate"])
    first = json.loads(capsys.readouterr().out.strip().splitlines()[0])
    assert first["step"] == "base" and first["models"] == 2 and first["requests_propose"] == 2
    assert not (tmp_path / "data.lattice.jsonl").exists()
    with pytest.raises(SystemExit, match="build-base"):
        main(["add-model", "--csv", str(data), "--model", "asr-a", "--store", str(tmp_path / "s.jsonl")])


def test_prompt_stages(capsys):
    for stage, text in (("base", "System outputs"), ("add", "Answer key so far"), ("verify", "WITH CANDIDATE")):
        main(["prompt", "--stage", stage])
        assert text in capsys.readouterr().out
