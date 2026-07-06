from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class TranscriptSegment:
    text: str
    start_time: str = ""


def video_suffixes() -> set[str]:
    return {".mp4", ".mov", ".m4v", ".webm"}


def transcript_candidates(path: Path) -> list[Path]:
    return [
        path.with_name(f"{path.name}.txt"),
        path.with_name(f"{path.name}.vtt"),
        path.with_name(f"{path.name}.srt"),
        path.with_suffix(".transcript.txt"),
        path.with_suffix(".vtt"),
        path.with_suffix(".srt"),
    ]


def transcript_sidecar_paths(root: Path) -> set[Path]:
    paths = set()
    for video_path in sorted(root.rglob("*")):
        if not video_path.is_file() or video_path.suffix.lower() not in video_suffixes():
            continue
        for candidate in transcript_candidates(video_path):
            if candidate.exists() and candidate.is_file():
                paths.add(candidate)
    return paths


def load_transcript_segments(video_path: Path) -> tuple[Path, list[TranscriptSegment]] | None:
    for transcript_path in transcript_candidates(video_path):
        if not transcript_path.exists() or not transcript_path.is_file():
            continue
        text = transcript_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        return transcript_path, parse_transcript_text(text)
    return None


def parse_transcript_text(text: str) -> list[TranscriptSegment]:
    segments = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.upper() == "WEBVTT" or stripped.isdigit():
            continue
        if "-->" in stripped:
            start = stripped.split("-->", 1)[0].strip()
            segments.append(TranscriptSegment(text="", start_time=start))
            continue
        match = re.match(r"^(\d{1,2}:\d{2}(?::\d{2})?)\s+(.+)$", stripped)
        if match:
            segments.append(TranscriptSegment(text=match.group(2).strip(), start_time=match.group(1)))
            continue
        if segments and not segments[-1].text:
            segments[-1] = TranscriptSegment(text=stripped, start_time=segments[-1].start_time)
        else:
            segments.append(TranscriptSegment(text=stripped))
    return [segment for segment in segments if segment.text]
