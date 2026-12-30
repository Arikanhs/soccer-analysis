"""Settings of the identity stages (configs/identity.yaml)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from saha_ml.config import ConfigModel, load_config


class Embedder(ConfigModel):
    kind: Literal["hf", "colour", "concat", "head"]
    model: str | None = None  # Hugging Face model id (kind hf)
    input: tuple[int, int] | None = None  # height, width fed to the model (kind hf)
    parts: bool = False  # kind hf: patch tokens averaged per horizontal band, not overall
    of: list[str] | None = None  # kind concat: other embedders, joined
    weights: list[float] | None = None  # kind concat: each one's weight in the cosine
    run: str | None = None  # kind head: its folder under models/ (<run>/<date>_<tag>)

    @model_validator(mode="after")
    def _complete(self) -> Embedder:
        if self.kind == "hf" and not (self.model and self.input):
            raise ValueError("an hf embedder needs model and input")
        if self.kind == "concat" and not (
            self.of and self.weights and len(self.of) == len(self.weights)
        ):
            raise ValueError("a concat embedder needs of and weights, one weight each")
        if self.kind == "head" and not self.run:
            raise ValueError("a head embedder needs run (its folder under models/)")
        return self


class Bakeoff(ConfigModel):
    matches: list[str]
    min_gap_s: float = Field(gt=0)
    min_together_s: float = Field(gt=0)
    max_together_iou: float = Field(ge=0, le=1)
    min_piece_crops: int = Field(ge=3)
    max_pairs: int = Field(ge=1000)


class Apart(ConfigModel):
    """Two pieces (or clip tracks) that each clearly look like a different one of our named
    players are never one person: most alike at `min_similarity` or more, beating the next by
    `min_margin`, over `min_crops` crops or more."""

    min_similarity: float = Field(ge=-1, le=1)
    min_margin: float = Field(ge=0, le=2)
    min_crops: int = Field(ge=1)


class Group(ConfigModel):
    min_common_frames: int = Field(ge=1)
    max_common_iou: float = Field(ge=0, le=1)
    max_speed_mps: float = Field(gt=0)
    position_slack_m: float = Field(ge=0)
    link_quantile: float = Field(gt=0, le=1)
    apart: Apart | None = None  # None: grouping by look and the constraints only


class Cut(ConfigModel):
    min_change: float = Field(gt=0)
    min_side: int = Field(ge=1)
    max_cuts: int = Field(ge=0)
    team_margin: float = Field(ge=0)


class HeadNames(ConfigModel):
    share: float = Field(gt=0, le=1)
    names_per_batch: int = Field(ge=2)
    pieces_per_name: int = Field(ge=1)
    # "piece": a player's pieces picked evenly from all of them; "day": a different day (match) for
    # each piece first, so heavily labelled days don't crowd out the rest
    balance: Literal["piece", "day"] = "piece"
    split_clip_tracks: bool = False  # a clips day's answer split into its tracks (one piece each)


class Head(ConfigModel):
    of: list[str]
    hidden: int = Field(ge=8)
    dim: int = Field(ge=8)
    steps: int = Field(ge=1)
    pieces_per_batch: int = Field(ge=4)
    crops_per_piece: int = Field(ge=2)
    learning_rate: float = Field(gt=0)
    temperature: float = Field(gt=0)
    seed: int
    names: HeadNames | None = None  # the captain's names on training matches, if trained on
    clip_tracks: bool = False  # `saha identity clips` tracks as free labels (one person each)


class GroupCheck(ConfigModel):
    split_min_crops: int = Field(ge=3)
    hidden_share: float = Field(gt=0, lt=1)


class Gallery(ConfigModel):
    embedder: str | None = None  # looks compared across matches; None: the stage's embedder
    min_crops: int = Field(ge=1)
    min_similarity: float = Field(ge=-1, le=1)
    min_margin: float = Field(ge=0, le=2)
    max_together_share: float = Field(gt=0, le=1)
    taught: bool = True  # the teaching page's yes pieces are looks too
    quick: bool = False  # and the quick crops kept as a player (`saha identity quick`)
    eliminate: bool = False  # a blank group compared only with players not seen with it
    biggest_first: bool = False  # the look pass names the biggest groups first


class Review(ConfigModel):
    maybe_ours_margin: float = Field(ge=-1, le=1)


class Players(ConfigModel):
    """`saha identity players`: a player's rows are the groups holding this share of them."""

    row_min_share: float = Field(gt=0, lt=1)


class Teach(ConfigModel):
    """`saha review teach`: yes/no questions about pieces of unchecked matches."""

    focus_below: float = Field(gt=0, le=1)
    per_player: int = Field(ge=1)
    per_group: int = Field(ge=1)
    per_group_asked: int = Field(ge=1)
    min_crops: int = Field(ge=1)
    min_similarity: float = Field(ge=-1, le=1)
    crops_shown: int = Field(ge=1)
    references: int = Field(ge=1)


class Quick(ConfigModel):
    """`saha identity quick`: crops of people on sampled frames, to find our players fast."""

    every_s: float = Field(gt=0)
    min_score: float = Field(ge=0, le=1)
    kinds: list[str]
    crops_per_row: int = Field(ge=1)
    rows_per_player: int = Field(ge=1)
    min_gap_s: float = Field(ge=0)
    more_rows: int = Field(ge=1)
    people_groups: int = Field(ge=1)
    min_group_crops: int = Field(ge=1)
    group_shown: int = Field(ge=1)


class Check(ConfigModel):
    """`saha review check`: two pieces with the same name on screen together for `min_together_s`
    seconds or more and `min_together_share` or more of the shorter one's frames."""

    min_together_s: float = Field(gt=0)
    min_together_share: float = Field(gt=0, le=1)
    strip: int = Field(ge=1)  # crops shown per piece
    ref_pieces: int = Field(ge=1)  # pieces shown of how a player looks elsewhere on the match
    suggestions: str = "reports/identity/check_suggestions.json"  # under data/: suggested fixes
    unlike_margin: float = Field(0.05, ge=0)  # players page: flagged when another look beats this


class Clips(ConfigModel):
    """`saha identity clips`: people followed through short clips of matches not used yet."""

    at: list[float] = Field(min_length=1)  # clip starts, as shares of the video's length
    duration_s: float = Field(gt=0)
    format: str  # yt-dlp's format selector (video only)
    stride: int = Field(ge=1)  # detect every stride-th frame
    track_min_score: float = Field(ge=0, le=1)
    link_iou: float = Field(ge=0, le=1)
    link_dist: float = Field(gt=0)
    max_height_ratio: float = Field(ge=1)
    ambiguity: float = Field(ge=0)
    max_misses: int = Field(ge=0)
    crop_every: int = Field(ge=1)
    min_track_crops: int = Field(ge=1)
    strip: int = Field(ge=1)
    not_ours_below: float


class IdentityConfig(ConfigModel):
    every_n_frames: int = Field(ge=1)
    min_height_px: float = Field(gt=0)
    max_overlap: float = Field(ge=0, le=1)
    edge_px: float = Field(ge=0)
    crops_per_piece: int = Field(ge=1)
    crop_size: tuple[int, int]
    jpeg_quality: int = Field(ge=50, le=100)
    embedder: str
    group_embedder: str | None = None  # groups pieces by its looks; None: `embedder`'s, as cut
    embedders: dict[str, Embedder]
    batch_size: int = Field(ge=1)
    device: str
    bakeoff: Bakeoff
    cut: Cut
    group: Group
    group_check: GroupCheck
    head: Head
    gallery: Gallery
    review: Review
    players: Players
    teach: Teach
    quick: Quick
    clips: Clips
    check: Check

    @model_validator(mode="after")
    def _known(self) -> IdentityConfig:
        if self.embedder not in self.embedders:
            raise ValueError(f"embedder {self.embedder!r} is not in embedders")
        if self.gallery.embedder is not None and self.gallery.embedder not in self.embedders:
            raise ValueError(f"gallery embedder {self.gallery.embedder!r} is not in embedders")
        if self.group_embedder is not None and self.group_embedder not in self.embedders:
            raise ValueError(f"group embedder {self.group_embedder!r} is not in embedders")
        for name, spec in self.embedders.items():
            if spec.kind == "concat" and any(
                o not in self.embedders or self.embedders[o].kind in ("concat", "head")
                for o in spec.of or ()
            ):
                raise ValueError(f"{name}: concat joins other embedders, not concat or head")
        return self


def load_identity_config() -> IdentityConfig:
    return load_config("identity", IdentityConfig)
