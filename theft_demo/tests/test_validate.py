import json
from types import SimpleNamespace

from theft_demo.tools.validate import AnswerLog, sha1
from theft_demo.verify import Verdict


def test_answer_log_keeps_the_full_answer_and_the_exact_frames(tmp_path):
    qwen = SimpleNamespace(verifier=SimpleNamespace(reasoning="none", prompt="the prompt"))
    log = AnswerLog(tmp_path, "ucf_017", qwen)
    check = SimpleNamespace(n=3, tid=7, t=12.5, act_t=9.0, last_cue_t=11.0, reasons=["pickup"],
                            frame_idxs=[1, 2, 3], crop=[0, 0, 10, 10])
    raw = "VERDICT: NORMAL\nCONFIDENCE: 80\nDESCRIPTION: " + "x" * 600      # longer than results.json keeps
    frames = [b"jpg-1", b"jpg-2"]
    log.add(check, Verdict("NORMAL", 80, "x" * 600, raw, 3.04, "qwen/qwen3.6-plus", 900, 60, 0, 0.0005), frames)

    row = json.loads((tmp_path / "answers.jsonl").read_text(encoding="utf-8"))
    assert (row["video"], row["check"], row["tid"], row["verdict"]) == ("ucf_017", 3, 7, "NORMAL")
    assert row["raw"] == raw and len(row["reason"]) == 600
    assert (row["model"], row["reasoning"], row["prompt_sha1"]) == ("qwen/qwen3.6-plus", "none", sha1("the prompt"))
    assert row["input_sha1"] == sha1(b"jpg-1jpg-2") and row["cost_usd"] == 0.0005
    assert [(tmp_path / p).read_bytes() for p in row["frames"]] == frames
