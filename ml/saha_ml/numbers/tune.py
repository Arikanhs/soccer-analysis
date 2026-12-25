"""`saha numbers train <run>`: the shirt-number reader taught our shirts with the captain's names.

Labels come free from the captain's names and the roster (data/roster.json, never in git): on a
training match with saved identities, its named players; on an unchecked training match, the
pieces answered yes on the teaching page (`saha review teach`; taught on, never checked). Every
box the numbers stage reads (`box_rows`: our team's croppable boxes) is cached from the video:
its top `tune.torso` share, full width, at full resolution (identity/number_torsos.parquet). The zero-shot reader then scores each box on each
window: its own read, and the probability of exactly the roster number of the player the captain
named there. A box whose number is at least `tune.min_label_probability` likely on a window is
labelled with that number on that window. Other boxes of named players are left out (a number not
worn that day, turned away, too small), and so is a box whose confident zero-shot read is another
number. The zero-shot reader's confident reads that aren't 1-2 digits (any text) on boxes not
labelled with a number are kept as its own labels, `tune.teacher_share` of each batch, so the
reader doesn't learn to see a number in everything. Each label's chance of being wrong is checked
with a decoy: another roster number, scored the same way on the same boxes.

Training follows PARSeq's own (strhub/models/parseq/system.py: permuted autoregressive targets,
the left-to-right order and its reverse for one or two digits), from the pretrained weights, each
window's edges moved by up to `tune.jitter` of the box, with light changes of brightness, contrast
and sharpness.

Each match is left out in turn: the reader taught on the others reads the left-out match's boxes
(confident at numbers.yaml's `min_confidence`), against the zero-shot reader at its own bar
(`tune.zero_shot_min_confidence`): confident reads of the named player's number, of another number, on
players without one; our groups numbered right and wrong by the vote): the honest numbers, in
train.json and the accuracy history. Then the reader taught on all of them, in
models/<run>/<date>_<tag>/ (reader.pt, reader_without_<match>.pt, train.json). With numbers.yaml
`model.tuned` naming that folder, the numbers stage reads with it; on a match it was taught on,
with the copy taught without it. Golden is never taught on.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.numbers.config import NumbersConfig, Tune, load_numbers_config
from saha_ml.numbers.read import INPUT, box_images, box_rows, cut, is_number
from saha_ml.paths import git_commit, models_dir

TORSOS = "number_torsos.parquet"
TORSOS_INFO = "number_torsos.json"
READER = "reader.pt"


def held_out_name(match_id: str) -> str:
    return f"reader_without_{match_id}.pt"


def tuned_weights(run: str, match_id: str | None) -> Path:
    """The taught reader's weights in models/<run>: on a match it was taught on, the copy taught
    without that match, so reads there stay honest."""
    folder = models_dir() / run
    meta = json.loads((folder / "train.json").read_text())
    if match_id in meta["matches"]:
        path = folder / held_out_name(match_id)
        if not path.exists():
            raise RuntimeError(f"{run} was taught on {match_id} and has no copy without it")
        return path
    return folder / READER


def on_torso(window: Sequence[float], torso: float) -> tuple[float, float, float, float]:
    """A window given on the box ([y0, y1, x0, x1] as shares) on the cached torso, the box's top
    `torso` share."""
    y0, y1, x0, x1 = window
    return min(y0 / torso, 1.0), min(y1 / torso, 1.0), x0, x1


# -- the cache -----------------------------------------------------------------------------------


def torsos(match_id: str, cfg: NumbersConfig, log: Callable[[str], None] = print) -> pa.Table:
    """The cached torsos (row: the people table's, jpeg) of the boxes the numbers stage reads,
    made from the video if missing or older than the teams stage."""
    import cv2

    from saha_ml.identity.crops import identity_dir
    from saha_ml.team.assign import INFO, teams_dir

    assert cfg.tune is not None and cfg.boxes is not None
    folder = identity_dir(match_id)
    want = {
        "teams_created_at": json.loads((teams_dir(match_id) / INFO).read_text()).get("created_at"),
        "torso": cfg.tune.torso,
        "min_height_px": cfg.boxes.min_height_px,
    }
    if (folder / TORSOS).exists() and (folder / TORSOS_INFO).exists():
        info = json.loads((folder / TORSOS_INFO).read_text())
        if all(info.get(k) == v for k, v in want.items()):
            return pq.read_table(folder / TORSOS)
    started = time.monotonic()
    rows, frame, boxes, _ = box_rows(match_id, cfg)
    log(f"{match_id}: caching the torsos of {len(rows)} boxes from the video")
    done: list[int] = []
    jpegs: list[bytes] = []
    for row, image in box_images(match_id, rows, frame, boxes):
        top = image[: max(round(cfg.tune.torso * image.shape[0]), 1)]
        ok, buf = cv2.imencode(
            ".jpg", np.ascontiguousarray(top[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        if ok:
            done.append(row)
            jpegs.append(buf.tobytes())
    table = pa.table({"row": pa.array(done, pa.int64()), "jpeg": pa.array(jpegs, pa.binary())})
    pq.write_table(table, folder / TORSOS)
    info = {
        "match_id": match_id,
        **want,
        "boxes": len(done),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seconds": round(time.monotonic() - started, 1),
    }
    (folder / TORSOS_INFO).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    log(f"{match_id}: {len(done)} torsos cached in {info['seconds']} s")
    return table


def decode(jpeg: bytes) -> np.ndarray:
    import cv2

    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]


def to_tensor(images: list[np.ndarray], device: str) -> Any:
    import torch

    x = np.stack(images)
    return torch.from_numpy(x).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1


# -- the zero-shot reader's scores ----------------------------------------------------------------


def text_probability(model: Any, tokenizer: Any, memory: Any, texts: list[str]) -> np.ndarray:
    """The probability of exactly each text (its characters, then the end), read left to right
    with the text as context; 0 for ''."""
    import torch

    out = np.zeros(len(texts))
    some = [i for i, t in enumerate(texts) if t]
    if not some:
        return out
    with torch.inference_mode():
        tgt = tokenizer.encode([texts[i] for i in some], memory.device)
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
        length = tgt_in.shape[1]
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=memory.device), 1)
        padding = (tgt_in == tokenizer.pad_id) | (tgt_in == tokenizer.eos_id)
        logits = model.head(
            model.decode(tgt_in, memory[some], mask, padding, tgt_query_mask=mask)
        )  # fmt: skip
        logp = logits.float().log_softmax(-1)
        keep = tgt_out != tokenizer.pad_id
        picked = logp.gather(-1, tgt_out.clamp(max=logp.shape[-1] - 1)[..., None])[..., 0]
        out[some] = torch.exp((picked * keep).sum(-1)).cpu().numpy()
    return out


@dataclass
class Scores:
    """Per cached box and window: the zero-shot read and its confidence, and the probability of
    the box's target number and of its decoy (0 where there is none)."""

    windows: list[str]
    text: list[list[str]] = field(default_factory=list)  # [window][box]
    confidence: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    target: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    decoy: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))


def score(
    jpegs: list[bytes],
    targets: list[str],
    decoys: list[str],
    model: Any,
    tokenizer: Any,
    cfg: NumbersConfig,
    device: str,
) -> Scores:
    import torch

    assert cfg.tune is not None
    names = list(cfg.windows)
    n = len(jpegs)
    s = Scores(
        names,
        [[""] * n for _ in names],
        np.zeros((len(names), n)),
        np.zeros((len(names), n)),
        np.zeros((len(names), n)),
    )
    for b in range(0, n, cfg.batch_size):
        images = [decode(j) for j in jpegs[b : b + cfg.batch_size]]
        for k, name in enumerate(names):
            window = on_torso(cfg.windows[name], cfg.tune.torso)
            x = to_tensor([cut(im, window) for im in images], device)
            with torch.inference_mode():
                memory = model.encoder(x)
                probs = model(tokenizer, x, memory=memory).softmax(-1).float().cpu()
            for i, (text, p) in enumerate(tokenizer.decode(probs)):
                s.text[k][b + i] = text
                s.confidence[k, b + i] = float(p.prod())
            s.target[k, b : b + len(images)] = text_probability(
                model, tokenizer, memory, targets[b : b + len(images)]
            )
            s.decoy[k, b : b + len(images)] = text_probability(
                model, tokenizer, memory, decoys[b : b + len(images)]
            )
    return s


def best_reads(s: Scores) -> tuple[list[str], np.ndarray]:
    """Per box the most confident read of 1-2 digits over the windows ('' and 0 if none), as the
    numbers stage keeps it."""
    n = s.confidence.shape[1]
    text, conf = [""] * n, np.zeros(n)
    for k in range(len(s.windows)):
        for i in range(n):
            t, c = s.text[k][i], s.confidence[k, i]
            if is_number(t) and c > conf[i]:
                text[i], conf[i] = t, c
    return text, conf


# -- labels ---------------------------------------------------------------------------------------


@dataclass
class MatchData:
    """A training match's cached boxes, who the captain named on each, and the labels."""

    match_id: str
    rows: np.ndarray  # people-table rows of the cached boxes
    jpegs: list[bytes]
    name: list[str | None]  # the captain's name (roster spelling) per box, our team only
    group: list[str | None]  # the identity stage's group per box
    number: list[str]  # the named player's roster number ('' if none or unnamed)
    scores: Scores | None = None
    positives: list[tuple[int, str, str]] = field(default_factory=list)  # (box, window, label)
    teacher: list[tuple[int, str, str]] = field(default_factory=list)


def match_data(match_id: str, cfg: NumbersConfig, log: Callable[[str], None] = print) -> MatchData:
    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.group import BOXES
    from saha_ml.identity.roster import canonical, load_roster
    from saha_ml.numbers.vote import roster_numbers
    from saha_ml.review.identities import labels_path

    table = torsos(match_id, cfg, log)
    rows = table["row"].to_numpy()
    roster = load_roster()
    if labels_path(match_id).exists():
        from saha_ml.identity.teach import checked_fixes

        labels = json.loads(labels_path(match_id).read_text())
        _, wrong = checked_fixes(match_id)  # pieces answered "no" in the teaching page's strip
        who = {
            (int(t), int(p)): canonical(g["name"], roster)
            for g in labels["groups"]
            if g.get("name") and g.get("team") == labels.get("ours")
            for t, p in g["pieces"]
            if (int(t), int(p), canonical(g["name"], roster)) not in wrong
        }
    else:  # an unchecked match: the pieces answered yes on the teaching page
        from saha_ml.identity.teach import answered

        who = {tp: name for name, pieces in answered(match_id, "yes").items() for tp in pieces}
    b = pq.read_table(
        identity_dir(match_id) / BOXES, columns=["frame", "track_id", "piece", "group"]
    )
    track, piece, group = (b[c].to_pylist() for c in ("track_id", "piece", "group"))
    names = [who.get((int(track[r]), int(piece[r]))) for r in rows]
    names = _without_removed(match_id, rows, names, b["frame"].to_numpy(), track, piece)
    number_of = {n: k for k, ns in roster_numbers().items() for n in ns}
    return MatchData(
        match_id,
        rows,
        table["jpeg"].to_pylist(),
        names,
        [group[r] for r in rows],
        [number_of.get(n, "") if n else "" for n in names],
    )


def _without_removed(
    match_id: str,
    rows: np.ndarray,
    names: list[str | None],
    frame: np.ndarray,
    track: list[int],
    piece: list[int],
) -> list[str | None]:
    """`names` without the boxes of named pieces (yes answers, or a checked match's names fixed
    in the teaching page's strip) nearer in time to a crop the captain removed (someone else)
    than to a kept one."""
    from saha_ml.identity.crops import load_crops
    from saha_ml.identity.split import crop_pieces
    from saha_ml.identity.teach import near_kept, removed_frames

    removed = removed_frames(match_id)
    if not removed:
        return names
    crops = load_crops(match_id)
    assert crops is not None
    crop_at: dict[tuple[int, int], list[int]] = {}
    for t, p, f in zip(
        crops["track_id"].to_numpy(), crop_pieces(match_id, crops), crops["frame"].to_numpy(),
        strict=True,
    ):  # fmt: skip
        crop_at.setdefault((int(t), int(p)), []).append(int(f))
    out = list(names)
    at: dict[tuple[int, int, str], list[int]] = {}
    for i, (r, n) in enumerate(zip(rows, names, strict=True)):
        key = (int(track[r]), int(piece[r]), n or "")
        if n and key in removed:
            at.setdefault(key, []).append(i)
    for (t, p, n), idx in at.items():
        keep = near_kept(frame[rows[idx]], np.asarray(crop_at.get((t, p), [])), removed[(t, p, n)])
        for i, k in zip(idx, keep, strict=True):
            if not k:
                out[i] = None
    return out


def decoys(numbers: list[str], seed: int) -> list[str]:
    """Per box with a number, another roster number at random (the label check's decoy)."""
    from saha_ml.numbers.vote import roster_numbers

    pool = sorted(roster_numbers(), key=int)
    rng = np.random.default_rng(seed)
    out = []
    for k in numbers:
        others = [n for n in pool if n != k]
        out.append(str(rng.choice(others)) if k and others else "")
    return out


def make_labels(d: MatchData, t: Tune) -> dict[str, Any]:
    """The match's number labels and the zero-shot reader's own labels (see the module's
    docstring); returns their counts and the decoy check."""
    s = d.scores
    assert s is not None
    d.positives, d.teacher = [], []
    numbered = Counter()
    decoy_hits = 0
    for i, k in enumerate(d.number):
        conf_digits = {
            s.text[w][i] for w in range(len(s.windows))
            if is_number(s.text[w][i]) and s.confidence[w, i] >= t.teacher_min_confidence
        }  # fmt: skip
        if k:
            w = int(np.argmax(s.target[:, i]))
            decoy_hits += bool(s.decoy[:, i].max() >= t.min_label_probability)
            if s.target[w, i] >= t.min_label_probability and conf_digits <= {k}:
                d.positives.append((i, s.windows[w], k))
                numbered[k] += 1
                continue
        if conf_digits:
            continue  # a confident number not known to be right
        for w, name in enumerate(s.windows):
            text = s.text[w][i]
            if text and s.confidence[w, i] >= t.teacher_min_confidence and len(text) <= 8:
                d.teacher.append((i, name, text))
    with_number = sum(bool(k) for k in d.number)
    return {
        "boxes": len(d.number),
        "named_boxes": sum(n is not None for n in d.name),
        "boxes_with_a_roster_number": with_number,
        "number_labels": len(d.positives),
        "numbers_labelled": len(numbered),
        "decoy_labels": decoy_hits,
        "teacher_labels": len(d.teacher),
    }


# -- training -------------------------------------------------------------------------------------


def target_perms(max_chars: int, rng: np.random.Generator, pairs: int = 3) -> list[list[int]]:
    """PARSeq's target permutations for a batch whose longest label has `max_chars` characters,
    as positions (0 <bos>, 1..max_chars the characters, max_chars + 1 <eos>): the left-to-right
    order first, then up to `pairs - 1` others, each followed by its mirror; the second is the
    right-to-left order with <eos> first."""
    if max_chars <= 1:
        return [list(range(max_chars + 2))]
    forward = tuple(range(max_chars))
    wanted = min(pairs, math.factorial(max_chars) // 2)
    if max_chars < 5:
        pool = [p for p in itertools.permutations(forward) if p[0] < p[-1] and p != forward]
        picked = [pool[i] for i in rng.choice(len(pool), wanted - 1, replace=False)] if pool else []
    else:
        picked = [tuple(int(v) for v in rng.permutation(max_chars)) for _ in range(wanted - 1)]
    perms: list[list[int]] = []
    for p in [forward, *picked]:
        perms += [list(p), list(reversed(p))]
    out = [[0, *(v + 1 for v in p), max_chars + 1] for p in perms]
    out[1] = [0, *range(max_chars + 1, 0, -1)]
    return out


def perm_masks(perm: list[int], device: Any) -> tuple[Any, Any]:
    """Attention masks of a permutation (True: may not attend): the content stream's and the
    query stream's, as PARSeq's generate_attn_masks."""
    import torch

    sz = len(perm)
    mask = torch.zeros((sz, sz), dtype=torch.bool)
    for i in range(sz):
        mask[perm[i], perm[i + 1 :]] = True
    content = mask[:-1, :-1].clone()
    mask[torch.eye(sz, dtype=torch.bool)] = True
    return content.to(device), mask[1:, :-1].to(device)


def plm_loss(
    model: Any, tokenizer: Any, images: Any, labels: list[str], rng: np.random.Generator
) -> Any:
    """PARSeq's training loss on a batch: cross-entropy over the permutations' predictions; <eos>
    is predicted in the first two orders only."""
    import torch
    from torch.nn import functional as F

    tgt = tokenizer.encode(labels, images.device)
    memory = model.encoder(images)
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
    padding = (tgt_in == tokenizer.pad_id) | (tgt_in == tokenizer.eos_id)
    loss = torch.zeros((), device=images.device)
    total = 0
    n = int((tgt_out != tokenizer.pad_id).sum())
    for i, perm in enumerate(target_perms(tgt.shape[1] - 2, rng)):
        content, query = perm_masks(perm, images.device)
        out = model.decode(tgt_in, memory, content, padding, tgt_query_mask=query)
        logits = model.head(out).flatten(end_dim=1)
        loss = loss + n * F.cross_entropy(logits, tgt_out.flatten(), ignore_index=tokenizer.pad_id)
        total += n
        if i == 1:
            tgt_out = torch.where(tgt_out == tokenizer.eos_id, tokenizer.pad_id, tgt_out)
            n = int((tgt_out != tokenizer.pad_id).sum())
    return loss / max(total, 1)


def jittered(window: Sequence[float], jitter: float, rng: np.random.Generator) -> tuple[float, ...]:
    """A window with each edge moved by up to `jitter` (shares of the box), kept inside it."""
    y0, y1, x0, x1 = (float(v) + rng.uniform(-jitter, jitter) for v in window)
    y0, x0 = max(y0, 0.0), max(x0, 0.0)
    return y0, max(min(y1, 1.0), y0 + 0.05), x0, max(min(x1, 1.0), x0 + 0.05)


def augmented(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light changes of brightness and contrast, and sometimes of sharpness (blurred, or shrunk
    and grown back)."""
    import cv2

    x = image.astype(np.float32)
    x = (x - x.mean()) * rng.uniform(0.75, 1.25) + x.mean() + rng.uniform(-25, 25)
    x = np.clip(x, 0, 255).astype(np.uint8)
    r = rng.random()
    if r < 0.15:
        x = cv2.GaussianBlur(x, (3, 3), 0)
    elif r < 0.3:
        f = rng.uniform(0.4, 0.8)
        small = cv2.resize(x, (max(int(INPUT[1] * f), 8), max(int(INPUT[0] * f), 4)))
        x = cv2.resize(small, (INPUT[1], INPUT[0]), interpolation=cv2.INTER_CUBIC)
    return x


def train(
    data: list[MatchData],
    start: dict[str, Any],
    tokenizer: Any,
    cfg: NumbersConfig,
    device: str,
    log: Callable[[str], None] = print,
) -> Any:
    """The reader taught on the matches' labels, from the pretrained weights `start`."""
    import torch

    from saha_ml.numbers.parseq.model import PARSeq

    t = cfg.tune
    assert t is not None
    torch.manual_seed(t.seed)
    rng = np.random.default_rng(t.seed)
    model = PARSeq(len(tokenizer))
    model.load_state_dict(start)
    model.to(device).train()
    positives = [(d, i, w, k) for d in data for i, w, k in d.positives]
    teacher = [(d, i, w, k) for d in data for i, w, k in d.teacher]
    if not positives:
        raise RuntimeError("no number labels: are the matches' identities saved?")
    count = Counter(k for *_, k in positives)
    weight = np.array([1 / math.sqrt(count[k]) for *_, k in positives])
    weight /= weight.sum()
    opt = torch.optim.AdamW(model.parameters(), lr=t.learning_rate, weight_decay=0.0)
    warm = max(t.steps // 20, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(s / t.steps, 1.0)))),
    )
    n_teacher = round(t.batch_size * t.teacher_share) if teacher else 0
    started, running = time.monotonic(), 0.0
    for step in range(t.steps):
        picks = [
            positives[j] for j in rng.choice(len(positives), t.batch_size - n_teacher, p=weight)
        ]
        picks += (
            [teacher[j] for j in rng.integers(len(teacher), size=n_teacher)] if n_teacher else []
        )
        images, labels = [], []
        for d, i, w, k in picks:
            window = on_torso(jittered(cfg.windows[w], t.jitter, rng), t.torso)
            images.append(augmented(cut(decode(d.jpegs[i]), window), rng))
            labels.append(k)
        loss = plm_loss(model, tokenizer, to_tensor(images, device), labels, rng)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)
        opt.step()
        sched.step()
        running = 0.98 * running + 0.02 * loss.item() if step else loss.item()
        if (step + 1) % max(t.steps // 10, 1) == 0:
            log(
                f"  step {step + 1}/{t.steps}: loss {running:.3f} ({time.monotonic() - started:.0f} s)"
            )
    return model.eval()


# -- the check on a left-out match ----------------------------------------------------------------


def read_cached(
    d: MatchData, model: Any, tokenizer: Any, cfg: NumbersConfig, device: str
) -> tuple[list[str], np.ndarray]:
    """Per cached box of the match, the reader's most confident 1-2 digit read over the windows,
    as the numbers stage reads (on the cached torsos)."""
    from saha_ml.numbers.read import read_images

    assert cfg.tune is not None
    windows = {k: on_torso(v, cfg.tune.torso) for k, v in cfg.windows.items()}
    text: list[str] = []
    conf: list[np.ndarray] = []
    for b in range(0, len(d.jpegs), cfg.batch_size):
        t, c, _ = read_images(
            [decode(j) for j in d.jpegs[b : b + cfg.batch_size]], model, tokenizer, cfg, device,
            windows=windows,
        )  # fmt: skip
        text += t
        conf.append(c)
    return text, np.concatenate(conf) if conf else np.zeros(0)


def check(d: MatchData, text: list[str], conf: np.ndarray, cfg: NumbersConfig) -> dict[str, Any]:
    """Reads on the match's boxes against the captain's names: confident reads of the named
    player's own number, of another number, and on players without one; and our groups numbered
    by the vote with a number of the roster (right: the number of the player the captain named on
    most of the group's boxes), with the share of our named boxes in groups numbered right."""
    from saha_ml.numbers.vote import group_number, roster_numbers, votes

    worn = set(roster_numbers())
    sure = conf >= cfg.min_confidence
    own = other = no_number = 0
    reads: dict[str, list[tuple[str, float]]] = {}
    who: dict[str, Counter[str]] = {}
    numbers: dict[str, str] = {}
    for i, (name, k) in enumerate(zip(d.name, d.number, strict=True)):
        if name is None:
            continue
        g = d.group[i]
        if g:
            reads.setdefault(g, []).append((text[i], float(conf[i])))
            who.setdefault(g, Counter())[name] += 1
        numbers[name] = k
        if not (sure[i] and text[i]):
            continue
        if not k:
            no_number += 1
        elif text[i] == k:
            own += 1
        else:
            other += 1
    named = sum(n is not None for n in d.name)
    right_groups = wrong_groups = right_boxes = 0
    for g, c in who.items():
        res = group_number(votes(reads[g], cfg.min_confidence), cfg.vote)
        if res is None or res[0] not in worn:
            continue  # a number no one of ours wears names no one
        if res[0] == numbers.get(c.most_common(1)[0][0]):
            right_groups += 1
            right_boxes += sum(c.values())
        else:
            wrong_groups += 1
    with_number = sum(bool(k) for k in d.number)
    return {
        "named_boxes": named,
        "boxes_with_a_roster_number": with_number,
        "own_number_reads": own,
        "own_number_read_share": round(own / max(with_number, 1), 4),
        "other_number_reads": other,
        "reads_on_players_without_a_number": no_number,
        "groups": len(who),
        "groups_numbered_right": right_groups,
        "groups_numbered_wrong": wrong_groups,
        "named_boxes_in_groups_numbered_right": round(right_boxes / max(named, 1), 4),
    }


def run_train(
    run: str,
    *,
    tag: str = "v1",
    matches: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    import torch

    from saha_ml.detect.backends import pick_device
    from saha_ml.identity.config import load_identity_config
    from saha_ml.ingest.sampler import golden_matches
    from saha_ml.numbers.read import load_reader
    from saha_ml.review.identities import labels_path

    cfg = load_numbers_config()
    if cfg.tune is None or cfg.boxes is None:
        raise RuntimeError("numbers.yaml needs its `tune` and `boxes` blocks")
    if matches is None:
        matches = [m for m in load_identity_config().bakeoff.matches if labels_path(m).exists()]
    matches = list(matches)
    if set(matches) & set(golden_matches()):
        raise RuntimeError("the reader is taught on training matches only, never golden")
    if not matches:
        raise RuntimeError("no training match has saved identities")
    from saha_ml.identity.teach import answered, taught_matches

    golden = set(golden_matches())
    extra = [  # unchecked matches with pieces answered yes: taught on, never checked
        m for m in taught_matches() if m not in matches and m not in golden and answered(m, "yes")
    ]
    device = pick_device(cfg.device)
    model, tokenizer = load_reader(cfg, device, zero_shot=True)
    start = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    data: dict[str, MatchData] = {}
    labels: dict[str, dict[str, Any]] = {}
    zero_shot: dict[str, dict[str, Any]] = {}
    for m in [*matches, *extra]:
        d = match_data(m, cfg, log)
        began = time.monotonic()
        d.scores = score(
            d.jpegs, d.number, decoys(d.number, cfg.tune.seed), model, tokenizer, cfg, device
        )
        labels[m] = make_labels(d, cfg.tune)
        if m in matches:
            bar = cfg.model_copy(update={"min_confidence": cfg.tune.zero_shot_min_confidence})
            zero_shot[m] = check(d, *best_reads(d.scores), bar)
        data[m] = d
        c = labels[m]
        log(
            f"{m}: {c['number_labels']} number labels on {c['boxes_with_a_roster_number']} boxes "
            f"of named players with a number ({c['decoy_labels']} for a decoy number), "
            f"{c['teacher_labels']} of the zero-shot reader's own ({time.monotonic() - began:.0f} s)"
        )
    held_out: dict[str, dict[str, Any]] = {}
    without: dict[str, dict[str, Any]] = {}
    if len(matches) > 1:
        for test in matches:
            log(f"reader without {test}:")
            taught = train(
                [d for m, d in data.items() if m != test], start, tokenizer, cfg, device, log
            )
            without[test] = {k: v.detach().cpu() for k, v in taught.state_dict().items()}
            held_out[test] = check(
                data[test], *read_cached(data[test], taught, tokenizer, cfg, device), cfg
            )
            z, h = zero_shot[test], held_out[test]
            log(
                f"{test}: own number read confidently on {z['own_number_reads']} -> "
                f"{h['own_number_reads']} boxes, another number {z['other_number_reads']} -> "
                f"{h['other_number_reads']}; groups numbered right {z['groups_numbered_right']} -> "
                f"{h['groups_numbered_right']}, wrong {z['groups_numbered_wrong']} -> "
                f"{h['groups_numbered_wrong']}"
            )
    log("reader on all of them:")
    taught = train(list(data.values()), start, tokenizer, cfg, device, log)
    stamp = datetime.now(UTC)
    folder = models_dir() / run / f"{stamp:%Y-%m-%d}_{tag}"
    folder.mkdir(parents=True, exist_ok=False)
    torch.save({k: v.detach().cpu() for k, v in taught.state_dict().items()}, folder / READER)
    for m, state in without.items():
        torch.save(state, folder / held_out_name(m))
    meta = {
        "task": "numbers-reader",
        "run": run,
        "base_model": cfg.model.url,
        "settings": cfg.tune.model_dump(),
        "windows": {k: list(v) for k, v in cfg.windows.items()},
        "min_confidence": cfg.min_confidence,
        "zero_shot_min_confidence": cfg.tune.zero_shot_min_confidence,
        "vote": cfg.vote.model_dump(),
        "matches": matches,
        "taught_also": extra,  # unchecked matches' pieces answered yes (`saha review teach`)
        "labels": labels,
        "zero_shot": zero_shot,
        "held_out": held_out,
        "created_at": stamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (folder / "train.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    log(f"saved {folder}")
    from saha_ml.progress import sync

    sync(log)
    return folder
