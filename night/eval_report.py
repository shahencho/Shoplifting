"""Report and annotated video for night/eval_offline.py."""
from __future__ import annotations

import json
from pathlib import Path

# golden_clips.csv "rule" -> rules that count as caught
EXPECTED = {"loitering_near_cars": {"loitering"}, "crowd_escalation": {"crowd", "escalation"},
            "crowd_gathering": {"crowd"}, "intrusion": {"intrusion"}}
RULES = ("intrusion", "loitering", "crowd", "escalation")


def mmss(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:04.1f}"


def verdict(r: dict) -> str:
    lab = r["label"]
    if not lab:
        return "no label"
    want = EXPECTED.get(lab["rule"], set())
    hits = [e for e in r["events"] if e.rule in want]
    if lab["expected"] != "alert":
        return "OK (silent)" if not hits else f"FALSE ALARM ({len(hits)})"
    if not hits:
        return "MISS"
    deadline = float(lab["must_alert_before_s"]) if lab.get("must_alert_before_s") else None
    if deadline is not None and hits[0].t > deadline:
        return f"LATE ({hits[0].t:.0f} s > {deadline:.0f} s)"
    return "CAUGHT"


def write_report(results: list[dict], cfg: dict, out_dir: Path) -> None:
    lines = ["# Night rules: offline test", "",
             f"Rules config: `{json.dumps(cfg['rules'], separators=(',', ':'))}`", "",
             "| clip | size | length | person ids | expected | result | first alert per rule |",
             "|---|---|---|---|---|---|---|"]
    with (out_dir / "events.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            d = r["data"]
            dur = d["checks"][-1][0] if d["checks"] else 0
            pids = {b[6] for _, bs in d["checks"] for b in bs if b[0] == "person" and b[6] is not None}
            first = {}
            for e in r["events"]:
                first.setdefault(e.rule, e.t)
                f.write(json.dumps({"clip": r["video"].name, "rule": e.rule, "t": round(e.t, 1),
                                    "since": round(e.since, 1), "detail": e.detail, "tracks": e.tracks}) + "\n")
            lab = r["label"] or {}
            exp = f"{lab.get('rule', '?')}" + (f" < {lab['must_alert_before_s']} s" if lab.get("must_alert_before_s") else "")
            lines.append(f"| {r['video'].stem} | {d['width']}x{d['height']} | {mmss(dur)} | {len(pids)} | {exp} | "
                         f"**{verdict(r)}** | " + ", ".join(f"{k} {mmss(first[k])}" for k in RULES if k in first) + " |")
    lines.append("")
    for r in results:
        lines += [f"## {r['video'].stem}", ""]
        lines += [f"- {mmss(e.t)} **{e.rule}**: {e.detail} (since {mmss(e.since)})" for e in r["events"]] or ["- no alerts"]
        lines.append("")
    text = "\n".join(lines)
    (out_dir / "report.md").write_text(text, encoding="utf-8")
    print("\n" + "\n".join(lines[4:4 + len(results) + 2]))


def annotated_video(video: Path, data: dict, cfg: dict, out: Path) -> None:
    """Replays the rules over the cached tracks and draws: people (track id, speed), parked cars (slot id, people
    near time), the biggest group, and the alerts of the last 5 s."""
    import cv2

    from night.eval_offline import boxes_from
    from night.evidence import video_writer
    from night.rules import Rules
    from night.stream import Stream

    rules = Rules(cfg, (data["width"], data["height"]), use_schedule=False)
    checks = {round(t, 3): raw for t, raw in data["checks"]}
    writer, recent = None, []
    stream = Stream(str(video), buffer_s=0.1, buffer_fps=1)
    for _, t, frame in stream.frames(checks_per_s=cfg["checks_per_s"]):
        raw = checks.get(round(t, 3))
        if raw is None:
            continue
        boxes = boxes_from(raw)
        recent = [e for e in recent if t - e.t < 5] + rules.update(t, boxes)
        img = frame
        s = max(1, 720 // img.shape[0])
        if s > 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        P = lambda x: int(x * s)
        for sl in rules.slots:
            x1, y1, x2, y2 = map(P, sl.box)
            near = rules.loitering.slot_near.get(sl.id, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 160, 0), 1)
            cv2.putText(img, f"P{sl.id} {near:.0f}s", (x1 + 2, y2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 1)
        g = rules.crowd.last_group
        if g is not None and g.t == t:
            x1, y1, x2, y2 = map(P, g.box)
            big = len(g.people) >= rules.crowd.min_group
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255) if big else (0, 160, 255), 2)
            cv2.putText(img, f"group {len(g.people)}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255) if big else (0, 160, 255), 1)
        for p in rules.people:
            x1, y1, x2, y2 = map(P, p.xyxy)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
            near = sum(rules.loitering.track_near.get(p.tid, {}).values()) if p.tid is not None else 0
            v = rules.escalation.speed.get(p.tid)
            label = f"{p.tid} near {near:.0f}s" + (f" v{v:.1f}" if v is not None else "")
            cv2.putText(img, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
        cv2.putText(img, mmss(t), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        for i, e in enumerate(recent[-3:]):
            cv2.putText(img, f"ALERT {e.rule}: {e.detail}"[:90], (8, 48 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255), 2)
        if writer is None:
            writer = video_writer(out, cfg["checks_per_s"], (img.shape[1], img.shape[0]))
        writer.write(img)
    if writer is not None:
        writer.release()
