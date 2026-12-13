"""Final answer cleanup, citation formatting, and response model."""

import re
from urllib.parse import urlsplit

from pydantic import BaseModel

from owl_rag.agent.citations import normalize_citations, remove_source_sections


class AgentResult(BaseModel):
    answer: str
    sources: list[dict]
    tools: list[dict]
    model_steps: int
    finish_reason: str = "stop"
    trace_id: str | None = None


def finish_answer(
    draft: str,
    sources: list[dict],
    truncated: bool = False,
    include_sources: bool = True,
) -> tuple[str, list[dict]]:
    if not sources:
        return (
            "No supporting sources were retrieved. Please refine the question or add sources.",
            [],
        )
    valid = {source["id"] for source in sources}
    draft = normalize_citations(remove_source_sections(draft), valid)
    draft = re.sub(r"\bsha256:[0-9a-f]{64}\b", "", draft, flags=re.IGNORECASE)
    draft = re.sub(r"\[(S\d+)\]", lambda match: match[0] if match[1] in valid else "", draft)
    if not include_sources:
        draft = re.sub(r"\[(?:S\d+|\d+)\]", "", draft)
        draft = re.sub(r"[ \t]{2,}", " ", draft)
        draft = re.sub(r"[ \t]+([.,;:!?])", r"\1", draft)
    cited = set(re.findall(r"\[(S\d+)\]", draft))
    selected = [source for source in sources if source["id"] in cited] if cited else sources
    if truncated:
        if draft.count("```") % 2:
            draft = draft.rsplit("```", 1)[0].rstrip()
        warning = (
            "Ответ обрезан по длине. Уточни вопрос или попроси продолжение."
            if re.search(r"[А-Яа-яЁё]", draft)
            else "The answer reached its length limit. Narrow the question or ask to continue."
        )
        draft += "\n\n" + warning
    lines: list[str] = []
    numbers: dict[str, int] = {}
    pages: dict[tuple, int] = {}
    for source in selected:
        target = source.get("url") or source.get("iri")
        ontology = source.get("type") == "ontology"
        key = ((source.get("iri") if ontology else target) or source["id"], source.get("page"))
        if key in pages:
            numbers[source["id"]] = pages[key]
            continue
        number = len(lines) + 1
        pages[key] = number
        numbers[source["id"]] = number
        label = str(source.get("title") or target or source["id"])
        if ontology and source.get("iri"):
            label = str(source["iri"]).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
        # Keep untrusted document titles from introducing Markdown links or HTML.
        label = re.sub(r"[\[\]<>\r\n]", " ", label)[:180]
        link = str(target or "")
        if ontology:
            host = urlsplit(link).hostname or ""
            if any(
                host == domain or host.endswith("." + domain)
                for domain in ("example.org", "example.com", "example.net")
            ):
                link = ""
        if link.startswith(("http://", "https://")) and not re.search(r"[\s<>]", link):
            label = f"[{label}](<{link}>)"
        if ontology and source.get("url"):
            label += " — related documentation"
        page = f", page {source['page']}" if source.get("page") else ""
        lines.append(f"{number}. {label}{page}")
    if not include_sources:
        return draft.strip(), sources
    draft = re.sub(r"\[(S\d+)\]", lambda match: f"[{numbers[match[1]]}]", draft)
    draft = re.sub(r"(\[\d+\])(?:[ \t]*\1)+", r"\1", draft)
    return draft.strip() + "\n\nSources:\n" + "\n".join(lines), selected


def wants_sources(question: str) -> bool:
    """Default to visible citations unless the user explicitly opts out."""
    opt_out = re.compile(
        r"\b(?:without|no|don't|do not|skip|omit|exclude|avoid)\b"
        r".{0,48}\b(?:sources?|citations?|references?|links?)\b"
        r"|\b(?:без|не добавляй|не указывай|не цитируй|убери)\b"
        r".{0,48}\b(?:источник\w*|ссылк\w*|цитат\w*)\b",
        re.IGNORECASE | re.DOTALL,
    )
    return opt_out.search(question) is None
