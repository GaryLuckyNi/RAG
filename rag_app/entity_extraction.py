import re
from dataclasses import dataclass
from itertools import combinations


ACRONYM_PATTERN = re.compile(r"\b[A-Z][A-Z0-9]{1,9}\b")
HEADING_PATTERN = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", re.MULTILINE)
CHINESE_TECHNICAL_TERMS = (
    "检索增强生成",
    "知识库",
    "向量检索",
    "知识图谱",
    "实体关系",
    "语义检索",
    "重排模型",
)
CHINESE_TERM_PATTERN = re.compile("|".join(re.escape(term) for term in CHINESE_TECHNICAL_TERMS))


@dataclass
class Entity:
    name: str
    normalized_name: str
    entity_type: str


@dataclass
class Relation:
    source: str
    target: str
    relation_type: str


@dataclass
class GraphChunkRecord:
    chunk_id: str
    source_path: str
    citation: str
    text_preview: str
    entities: list[Entity]
    relations: list[Relation]


def normalize_entity_name(name: str) -> str:
    normalized = _collapse_whitespace(name)
    if normalized.isascii():
        return normalized.lower()
    return normalized


def extract_entities(text: str) -> list[Entity]:
    candidates: list[tuple[int, int, str, str]] = []

    for match in HEADING_PATTERN.finditer(text):
        heading = _clean_heading(match.group(1))
        if heading:
            candidates.append((match.start(1), 0, heading, "heading"))

    for match in ACRONYM_PATTERN.finditer(text):
        candidates.append((match.start(), 1, match.group(0), "acronym"))

    for match in CHINESE_TERM_PATTERN.finditer(text):
        term = match.group(0)
        if _is_conservative_chinese_term(term):
            candidates.append((match.start(), 2, term, "term"))

    entities = []
    seen = set()
    for _, _, name, entity_type in sorted(candidates, key=lambda item: (item[0], item[1], item[2])):
        normalized_name = normalize_entity_name(name)
        if not normalized_name or normalized_name in seen:
            continue
        seen.add(normalized_name)
        entities.append(
            Entity(
                name=name,
                normalized_name=normalized_name,
                entity_type=entity_type,
            )
        )
    return entities


def build_relations(entities: list[Entity]) -> list[Relation]:
    normalized_names = sorted({entity.normalized_name for entity in entities if entity.normalized_name})
    return [
        Relation(source=source, target=target, relation_type="RELATED_TO")
        for source, target in combinations(normalized_names, 2)
    ]


def graph_record_for_chunk(
    chunk_id: str,
    source_path: str,
    citation: str,
    text: str,
) -> GraphChunkRecord:
    entities = extract_entities(text)
    return GraphChunkRecord(
        chunk_id=chunk_id,
        source_path=source_path,
        citation=citation,
        text_preview=_preview_text(text),
        entities=entities,
        relations=build_relations(entities),
    )


def _clean_heading(heading: str) -> str:
    return re.sub(r"\s+#+\s*$", "", _collapse_whitespace(heading)).strip()


def _is_conservative_chinese_term(term: str) -> bool:
    return term in CHINESE_TECHNICAL_TERMS


def _preview_text(text: str) -> str:
    return _collapse_whitespace(text)[:240]


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())
