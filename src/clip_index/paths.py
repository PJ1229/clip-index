"""Path rules shared by scan and the social.project / social.graded fields."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from clip_index.schema import VIDEO_EXTENSIONS


def is_personal_segment(name: str) -> bool:
    """A folder segment named personal, in any case, is never indexed."""
    return name.lower() == "personal"


def is_skipped_dir(name: str) -> bool:
    """Dot directories and zip leftovers are drive metadata, not footage."""
    return name.startswith(".") or name == "__MACOSX" or is_personal_segment(name)


def is_video_filename(name: str) -> bool:
    if not name or name.startswith("."):
        return False
    return PurePosixPath(name).suffix.lower() in VIDEO_EXTENSIONS


def project_name(rel_posix: str, root_name: str) -> str:
    """Top-level folder under the scan root, or the root's own name."""
    parts = PurePosixPath(rel_posix).parts
    if len(parts) >= 2:
        return parts[0]
    return root_name


def graded_from_path(rel_posix: str) -> bool:
    """True when a parent folder looks like a graded or renders-proxy bin.

    The filename itself does not count. Matching is case-insensitive and
    uses substrings so names like ``05_renders_proxies`` and ``02_graded``
    both count. ``personal_notes`` is not personal, and ``grades`` is not
    graded.
    """
    parents = PurePosixPath(rel_posix).parts[:-1]
    for part in parents:
        low = part.lower()
        if "graded" in low or "renders_proxies" in low:
            return True
    return False


# AutoLog sport codes (um-autolog writes autolog.sport). A known indoor code
# wins, and a known outdoor code vetoes folder names: a "hockey" folder can
# hold soccer clips.
INDOOR_SPORTS = frozenset({"IHM", "IHW", "BKM", "BKW", "VBM", "VBW", "WRM", "WRW", "GYM", "GYW", "SWM", "SWW"})
OUTDOOR_SPORTS = frozenset({"SOM", "SOW", "FB", "FH", "XC", "XCM", "XCW", "BS", "SB", "GFM", "GFW", "ROW", "LAM", "LAW"})
# Folder-name words for arena, rink, gym and pool footage. "hockey" is ice
# hockey on this drive; field hockey clips carry FH from autolog and are vetoed.
INDOOR_WORDS = frozenset({
    "hockey", "basketball", "volleyball", "wrestling", "gymnastics", "swim", "swimming",
    "rink", "arena", "gym", "natatorium", "yost", "crisler", "indoor", "indoors",
})


def indoor_venue(rel_posix: str, autolog: object = None) -> bool:
    """True when the clip was shot in an arena, rink, gym or pool.

    ``autolog["sport"]`` decides when it is a known code. Otherwise any word
    of a parent folder name (split on non-alphanumerics, case-insensitive)
    in INDOOR_WORDS counts. The filename does not.
    """
    sport = autolog.get("sport") if isinstance(autolog, dict) else None
    if isinstance(sport, str):
        code = sport.strip().upper()
        if code in INDOOR_SPORTS:
            return True
        if code in OUTDOOR_SPORTS:
            return False
    for part in PurePosixPath(rel_posix).parts[:-1]:
        if any(word in INDOOR_WORDS for word in re.split(r"[^a-z0-9]+", part.lower())):
            return True
    return False
