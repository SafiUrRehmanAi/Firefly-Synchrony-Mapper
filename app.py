from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import streamlit as st


# ============================================================
# FIRELFY SYNCHRONY MAPPER — STREAMLIT DASHBOARD
# ============================================================

st.set_page_config(
    page_title="Firefly Synchrony Mapper",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

ORIGINAL_VIDEO = BASE_DIR / "firefly_forest.mp4"
PROCESSED_VIDEO = OUTPUT_DIR / "fireflies_processed_web.mp4"
PATTERN_DIR = OUTPUT_DIR / "patterns"
PATTERN_METADATA = OUTPUT_DIR / "patterns.json"


# ============================================================
# VISUAL THEME
# ============================================================

st.markdown(
    """
<style>
.stApp {
    background:
        radial-gradient(circle at 85% 8%, rgba(235,211,125,.055), transparent 28%),
        radial-gradient(circle at 10% 75%, rgba(83,165,151,.04), transparent 30%),
        #05080a;
    color: #edf3f2;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#071013,#05090b);
    border-right: 1px solid rgba(255,255,255,.055);
}

.hero { padding: 2rem 0 1.2rem; }

.eyebrow {
    color:#aebdb9;
    font-size:.68rem;
    font-weight:800;
    letter-spacing:.22em;
    text-transform:uppercase;
    margin-bottom:.55rem;
}

.hero-title {
    font-size:clamp(2.4rem,5vw,4.6rem);
    line-height:.96;
    font-weight:850;
    letter-spacing:-.055em;
    margin:0;
    background:linear-gradient(105deg,#fff 0%,#f4e5a3 45%,#a7c5bf 100%);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}

.hero-subtitle {
    color:#899895;
    font-size:1rem;
    line-height:1.65;
    max-width:760px;
    margin-top:1rem;
}

.hero-line {
    height:1px;
    margin-top:1.6rem;
    background:linear-gradient(90deg,rgba(235,215,145,.45),rgba(255,255,255,.04),transparent);
}

.metric-card {
    background:linear-gradient(145deg,rgba(255,255,255,.045),rgba(255,255,255,.014));
    border:1px solid rgba(255,255,255,.065);
    border-radius:16px;
    padding:1rem 1.1rem;
    min-height:105px;
    box-shadow:0 16px 40px rgba(0,0,0,.16);
}

.metric-label {
    color:#758581;
    font-size:.65rem;
    letter-spacing:.16em;
    text-transform:uppercase;
    font-weight:800;
}

.metric-value {
    color:#f2eedb;
    font-size:1.7rem;
    font-weight:850;
    letter-spacing:-.04em;
    margin-top:.3rem;
}

.metric-caption {
    color:#65736f;
    font-size:.72rem;
    margin-top:.1rem;
}

.section-kicker {
    color:#d7c989;
    font-size:.66rem;
    letter-spacing:.2em;
    font-weight:800;
    text-transform:uppercase;
    margin-bottom:.25rem;
}

.section-title {
    color:#f0f4f2;
    font-size:1.55rem;
    font-weight:800;
    letter-spacing:-.025em;
    margin:0 0 .3rem;
}

.section-description {
    color:#7c8b87;
    font-size:.88rem;
    line-height:1.6;
    margin-bottom:1rem;
}

.video-stage {
    background:#020405;
    border:1px solid rgba(255,255,255,.07);
    border-radius:18px;
    padding:.5rem;
    box-shadow:0 25px 70px rgba(0,0,0,.38);
}

.video-label {
    color:#95a39f;
    font-size:.64rem;
    letter-spacing:.18em;
    font-weight:800;
    text-transform:uppercase;
    padding:.35rem .35rem .6rem;
}

.pattern-card {
    background:linear-gradient(145deg,rgba(255,255,255,.045),rgba(255,255,255,.012));
    border:1px solid rgba(255,255,255,.065);
    border-radius:15px;
    padding:.55rem;
    height:100%;
}

.pattern-number {
    color:#e4d38f;
    font-size:.66rem;
    font-weight:850;
    letter-spacing:.15em;
    text-transform:uppercase;
    padding:.45rem .35rem .25rem;
}

.pattern-meta {
    color:#74827f;
    font-size:.7rem;
    padding:.3rem .35rem .45rem;
}

.sidebar-brand {
    color:#f1edda;
    font-size:1.25rem;
    font-weight:850;
    letter-spacing:-.035em;
}

.sidebar-small {
    color:#71807d;
    font-size:.76rem;
    line-height:1.55;
}

.status-pill {
    display:inline-block;
    padding:.32rem .6rem;
    border-radius:999px;
    background:rgba(218,197,121,.08);
    border:1px solid rgba(218,197,121,.16);
    color:#d8cb99;
    font-size:.64rem;
    letter-spacing:.12em;
    font-weight:800;
    text-transform:uppercase;
}

.footer {
    color:#505e5b;
    font-size:.7rem;
    text-align:center;
    padding:3rem 0 1rem;
    letter-spacing:.04em;
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# DATA HELPERS
# ============================================================

@st.cache_data(show_spinner=False)
def load_metadata(path_string: str) -> dict[str, Any]:
    path = Path(path_string)
    if not path.exists():
        return {"pattern_count": 0, "patterns": []}

    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"pattern_count": 0, "patterns": []}


@st.cache_data(show_spinner=False)
def video_info(path_string: str) -> dict[str, Any]:
    path = Path(path_string)
    if not path.exists():
        return {
            "exists": False,
            "fps": 0,
            "frames": 0,
            "width": 0,
            "height": 0,
            "duration": 0,
        }

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {
            "exists": False,
            "fps": 0,
            "frames": 0,
            "width": 0,
            "height": 0,
            "duration": 0,
        }

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    return {
        "exists": True,
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "duration": frames / fps if fps else 0,
    }


def fmt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m:02d}:{s:05.2f}"


def metric(label: str, value: str, caption: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="section-kicker">{kicker}</div>
        <div class="section-title">{title}</div>
        <div class="section-description">{description}</div>
        """,
        unsafe_allow_html=True,
    )


def resolve_pattern_image(entry: dict[str, Any]) -> Path | None:
    raw = entry.get("image")
    if not raw:
        return None

    p = Path(raw)

    candidates = [
        p if p.is_absolute() else BASE_DIR / p,
        PATTERN_DIR / p.name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


metadata = load_metadata(str(PATTERN_METADATA))
patterns = metadata.get("patterns", [])

processed = video_info(str(PROCESSED_VIDEO))
original = video_info(str(ORIGINAL_VIDEO))

group_sizes = [
    int(p.get("group_size", 0))
    for p in patterns
]

largest_group = max(group_sizes, default=0)
average_group = (
    sum(group_sizes) / len(group_sizes)
    if group_sizes else 0
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">✨ Firefly Mapper</div>
        <div class="sidebar-small" style="margin-top:.35rem;">
            Explore the lights, tracks and constellations
            discovered inside the night forest.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<span class="status-pill">Analysis Ready</span>',
        unsafe_allow_html=True,
    )

    st.markdown("### Navigation")

    page = st.radio(
        "Navigation",
        ["Overview", "Pattern Gallery", "About"],
        label_visibility="collapsed",
    )

    st.markdown("### Gallery")

    columns = st.slider(
        "Images per row",
        2,
        5,
        3,
    )

    show_details = st.toggle(
        "Show pattern details",
        value=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="sidebar-small">
        <b>Pipeline</b><br>
        YOLO + SAHI<br>
        Lightweight tracking<br>
        Temporal co-occurrence<br>
        Constellation visualization
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">
            Computer Vision · Temporal Analysis · Visualization
        </div>
        <div class="hero-title">Firefly Synchrony Mapper</div>
        <div class="hero-subtitle">
            Detect the tiny lights hidden inside a night forest,
            follow their movement through time, and transform
            moments of activity into living constellations.
        </div>
        <div class="hero-line"></div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# METRICS
# ============================================================

c1, c2, c3, c4 = st.columns(4)

with c1:
    metric(
        "Patterns",
        str(len(patterns)),
        "saved constellation events",
    )

with c2:
    metric(
        "Largest Group",
        str(largest_group),
        "fireflies in one pattern",
    )

with c3:
    metric(
        "Average Group",
        f"{average_group:.1f}",
        "fireflies per pattern",
    )

with c4:
    metric(
        "Video",
        fmt_time(processed["duration"]),
        "processed duration",
    )

st.markdown("<br>", unsafe_allow_html=True)


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    section(
        "01 · The Mapper",
        "From darkness to constellation",
        "Compare the source footage with the final visualization "
        "created by the computer-vision pipeline.",
    )

    if original["exists"] or processed["exists"]:
        left, right = st.columns(2, gap="large")

        with left:
            st.markdown(
                '<div class="video-stage"><div class="video-label">'
                'Original night forest</div>',
                unsafe_allow_html=True,
            )

            if original["exists"]:
                st.video(str(ORIGINAL_VIDEO))
            else:
                st.warning("Original video not found.")

            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown(
                '<div class="video-stage"><div class="video-label">'
                'Mapped firefly activity</div>',
                unsafe_allow_html=True,
            )

            if processed["exists"]:
                st.video(str(PROCESSED_VIDEO))
            else:
                st.warning("Run main.py to create the processed video.")

            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.warning(
            "No video outputs were found. Run main.py first."
        )

    st.markdown("<br><br>", unsafe_allow_html=True)

    section(
        "02 · Constellation Preview",
        "Moments captured from the forest",
        "A preview of the individual pattern images exported by main.py.",
    )

    preview = patterns[:6]

    if not preview:
        st.info("No pattern images are available yet.")
    else:
        cols = st.columns(min(3, len(preview)))

        for i, pattern in enumerate(preview):
            with cols[i % len(cols)]:
                path = resolve_pattern_image(pattern)

                st.markdown(
                    '<div class="pattern-card">',
                    unsafe_allow_html=True,
                )

                if path:
                    st.image(
                        str(path),
                        use_container_width=True,
                    )
                else:
                    st.warning("Pattern image unavailable.")

                st.markdown(
                    f"""
                    <div class="pattern-number">
                        Pattern {int(pattern.get("pattern_id", i + 1)):03d}
                    </div>
                    <div class="pattern-meta">
                        {fmt_time(pattern.get("timestamp_seconds", 0))}
                        &nbsp; · &nbsp;
                        {int(pattern.get("group_size", 0))} fireflies
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)

    section(
        "03 · Pipeline",
        "How the mapper works",
        "Five stages turn raw night-forest footage into the final visual map.",
    )

    pipeline = [
        ("01", "DETECT", "YOLO + SAHI locate tiny firefly candidates."),
        ("02", "TRACK", "Nearby detections are connected across frames."),
        ("03", "ANALYZE", "Recent temporal co-occurrence is evaluated."),
        ("04", "CONNECT", "Related activity becomes constellation edges."),
        ("05", "VISUALIZE", "The result becomes a cinematic night-sky map."),
    ]

    cols = st.columns(5)

    for col, (num, title, text) in zip(cols, pipeline):
        with col:
            st.markdown(
                f"""
                <div class="metric-card" style="min-height:155px;">
                    <div class="metric-label">{num}</div>
                    <div style="
                        color:#eee8d1;
                        font-weight:850;
                        margin-top:.55rem;
                        letter-spacing:.04em;
                    ">{title}</div>
                    <div style="
                        color:#71807d;
                        font-size:.76rem;
                        line-height:1.55;
                        margin-top:.5rem;
                    ">{text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ============================================================
# PATTERN GALLERY
# ============================================================

elif page == "Pattern Gallery":

    section(
        "Pattern Gallery",
        "The forest's constellations",
        "Each image is a standalone snapshot of a detected "
        "spatial-temporal pattern.",
    )

    if not patterns:
        st.info(
            "No patterns found. Run main.py first."
        )
    else:
        f1, f2 = st.columns([1, 2])

        with f1:
            min_size = min(group_sizes)
            max_size = max(group_sizes)

            min_group = st.slider(
                "Minimum group size",
                min_size,
                max_size,
                min_size,
            )

        with f2:
            sort_by = st.selectbox(
                "Sort patterns",
                [
                    "Timeline",
                    "Largest groups first",
                    "Latest first",
                ],
            )

        filtered = [
            p for p in patterns
            if int(p.get("group_size", 0)) >= min_group
        ]

        if sort_by == "Largest groups first":
            filtered.sort(
                key=lambda x: int(x.get("group_size", 0)),
                reverse=True,
            )
        elif sort_by == "Latest first":
            filtered.sort(
                key=lambda x: float(x.get("timestamp_seconds", 0)),
                reverse=True,
            )
        else:
            filtered.sort(
                key=lambda x: int(x.get("pattern_id", 0))
            )

        st.caption(
            f"Showing {len(filtered)} of {len(patterns)} patterns."
        )

        for start in range(0, len(filtered), columns):
            row = filtered[start:start + columns]
            cols = st.columns(len(row))

            for col, pattern in zip(cols, row):
                with col:
                    pid = int(pattern.get("pattern_id", 0))
                    timestamp = float(
                        pattern.get("timestamp_seconds", 0)
                    )
                    size = int(pattern.get("group_size", 0))
                    path = resolve_pattern_image(pattern)

                    st.markdown(
                        '<div class="pattern-card">',
                        unsafe_allow_html=True,
                    )

                    if path:
                        st.image(
                            str(path),
                            use_container_width=True,
                        )
                    else:
                        st.warning("Image unavailable.")

                    st.markdown(
                        f"""
                        <div class="pattern-number">
                            Pattern {pid:03d}
                        </div>
                        <div class="pattern-meta">
                            {fmt_time(timestamp)}
                            &nbsp; · &nbsp;
                            {size} fireflies
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if show_details:
                        track_ids = pattern.get("track_ids", [])
                        st.caption(
                            f"{len(track_ids)} tracked nodes"
                        )

                    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# ABOUT
# ============================================================

else:

    section(
        "About",
        "Firefly Synchrony Mapper",
        "A computer-vision experiment for exploring firefly activity "
        "through detection, tracking and temporal visualization.",
    )

    left, right = st.columns([1.35, 1], gap="large")

    with left:
        st.markdown(
            """
### The idea

Individual fireflies appear as tiny points of light in dark
forest footage. This project detects those candidates, follows
them through time, and transforms their spatial-temporal activity
into a dynamic constellation.

### Detection

A YOLO-based detector is combined with SAHI slicing to help with
very small targets.

### Tracking

Detections are associated between frames using a lightweight
distance/velocity tracker.

### Synchrony visualization

The current mapper visualizes temporal co-occurrence between
active tracked candidates. It should therefore be interpreted
as a computer-vision synchrony visualization, rather than a
direct biological measurement of individual flash timing.

### Dashboard

The dashboard presents both the source and processed videos,
then exposes the individual constellation snapshots generated
by main.py so the detected patterns can be explored separately.
            """
        )

    with right:
        metric(
            "Patterns exported",
            str(len(patterns)),
            "available in the gallery",
        )

        st.markdown("<br>", unsafe_allow_html=True)

        metric(
            "Largest constellation",
            str(largest_group),
            "simultaneous tracked members",
        )

        st.markdown("<br>", unsafe_allow_html=True)

        resolution = (
            f'{processed["width"]} × {processed["height"]}'
            if processed["exists"]
            else "Unavailable"
        )

        metric(
            "Resolution",
            resolution,
            "processed video",
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        FIREFLY SYNCHRONY MAPPER
        &nbsp;·&nbsp;
        COMPUTER VISION × TEMPORAL VISUALIZATION
    </div>
    """,
    unsafe_allow_html=True,
)
