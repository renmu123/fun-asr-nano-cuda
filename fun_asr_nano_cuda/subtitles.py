"""Turn FunASRNano text and second-based token times into millisecond cues."""
from dataclasses import dataclass
from difflib import SequenceMatcher
from html import escape
import json
import re
import unicodedata


@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    text: str


# Keep Latin words and numbers together and bind closing punctuation to them.
UNIT = re.compile(r"""[A-Za-z0-9]+(?:[.,'’:-][A-Za-z0-9]+)*|[^\s]""")
CLOSING = "。！？；，、：.!?;,:…）】》」』”’)]"
STOP = "。！？.!?…"
CLAUSE = "，、；：,;:"
TRAILING = STOP + CLAUSE + "．｡､‥⁉⁈‼⁇ \t\u3000"
END_QUOTES = "”’」』）》】〉〕］)]}\"'"


def hide_trailing_punctuation(cues):
    """Clean display text after segmentation, retaining closing quotes and brackets."""
    cleaned = []
    for cue in cues:
        lines = []
        for line in cue.text.splitlines():
            line = line.rstrip(TRAILING)
            body = line.rstrip(END_QUOTES)
            text = body.rstrip(TRAILING) + line[len(body) :]
            if text:
                lines.append(text)
        if lines:
            cleaned.append(Cue(cue.start, cue.end, "\n".join(lines)))
    return cleaned


def width(text):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def starts(text, timestamps, duration):
    """Map token onsets onto original text. Split UTF-8 tokens can decode as �."""
    tokens, times = [], []
    for item in timestamps:
        token = item["token"]
        onset = round(item["start_time"] * 1000)
        if onset < 0 or onset > duration or (times and onset < times[-1]):
            continue
        tokens.append(token)
        times.extend([onset] * len(token))
    matches = SequenceMatcher(None, "".join(tokens), text, autojunk=False).get_matching_blocks()
    anchors = {b + i: times[a + i] for a, b, size in matches for i in range(size)}
    estimated = len(anchors) < len(text) * 0.6
    if estimated:
        anchors.clear()
    anchors[0] = 0
    anchors[len(text)] = duration
    positions = [0] * (len(text) + 1)
    prev = 0
    for pos in sorted(anchors):
        for i in range(prev + 1, pos + 1):
            positions[i] = anchors[prev] + round(
                (anchors[pos] - anchors[prev]) * (i - prev) / (pos - prev)
            )
        prev = pos
    return positions, estimated


def segment(result, start, end):
    """Prefer complete sentences, then clauses, then word breaks near the limit."""
    text = " ".join(result["text"].split())
    if not text or end <= start:
        return [], False
    times, estimated = starts(text, result.get("timestamps") or [], end - start)
    breaks = [m.start() for m in UNIT.finditer(text) if m.group()[0] not in CLOSING]
    breaks = [i for i in breaks if i > 0] + [len(text)]
    cues = []
    left = 0
    while left < len(text):
        choice = clause = None
        for right in breaks:
            if right <= left or times[right] <= times[left]:
                continue
            line = text[left:right].strip()
            elapsed = times[right] - times[left]
            if choice and (width(line) > 44 or elapsed > 6000):
                choice = clause or choice
                break
            choice = right
            if elapsed >= 850 and line[-1] in STOP:
                break
            if elapsed >= 1400 and line[-1] in CLAUSE:
                clause = right
        right = choice or len(text)
        if times[-1] - times[right] < 550:
            right = len(text)
        cues.append(Cue(start + times[left], start + times[right], text[left:right].strip()))
        left = right
    return cues, estimated


def clock(ms, vtt):
    seconds, millis = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    sep = "." if vtt else ","
    return f"{hours:02}:{minutes:02}:{seconds:02}{sep}{millis:03}"


def render(cues, vtt=False):
    blocks = ["WEBVTT"] if vtt else []
    for index, cue in enumerate(cues, 1):
        timing = f"{clock(cue.start, vtt)} --> {clock(cue.end, vtt)}"
        label = "" if vtt else f"{index}\n"
        blocks.append(f"{label}{timing}\n{escape(cue.text, quote=False)}")
    return "\n\n".join(blocks) + "\n\n"


def render_json(model, cues, segments):
    """Keep Nano's relative timestamps intact alongside absolute media times."""
    words = []
    for index, part in enumerate(segments):
        offset = part["start_ms"]
        for stamp in part["timestamps"]:
            word = {
                "segment_index": index,
                "word": stamp["token"],
                "start_ms": offset + round(stamp["start_time"] * 1000),
                "end_ms": offset + round(stamp["end_time"] * 1000),
            }
            if "score" in stamp:
                word["score"] = stamp["score"]
            words.append(word)
    data = {
        "model": model,
        "cues": [{"start_ms": c.start, "end_ms": c.end, "text": c.text} for c in cues],
        "words": words,
        "segments": segments,
    }
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
