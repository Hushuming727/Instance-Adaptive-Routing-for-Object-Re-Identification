import argparse
import base64
import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from icmr_router.config import OUTPUTS_DIR, require_file, resolve_path

SUMMARY_PROMPT = (
    "Describe the image for object re-identification routing. Include subject type, modality, "
    "viewpoint, illumination, occlusion, motion blur, and other visible conditions."
)
PRIORITY_GUIDE = "Prioritize subject type, then modality, viewpoint, conditions, and appearance."


@dataclass(frozen=True)
class KnowledgeEntry:
    image: Path
    text: str


def load_entries(json_path: str | Path) -> list[KnowledgeEntry]:
    source = require_file(json_path)
    with source.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    records = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError("Knowledge base must be a list or an object containing a data list")
    entries: list[KnowledgeEntry] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("image"), str) or not isinstance(record.get("text"), str):
            raise ValueError(f"Invalid knowledge-base record at index {index}")
        image_path = require_file(record["image"], source.parent)
        entries.append(KnowledgeEntry(image=image_path, text=record["text"].strip()))
    if not entries:
        raise ValueError("Knowledge base is empty")
    return entries


def encode_image(image_path: str | Path) -> tuple[str, str]:
    path = require_file(image_path)
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return encoded, mime_type


class OpenAIImageSummarizer:
    def __init__(self, model: str = "gpt-4o", max_tokens: int = 300) -> None:
        from langchain_openai import ChatOpenAI

        self.client = ChatOpenAI(model=model, max_tokens=max_tokens, temperature=0)

    def summarize(self, image_path: str | Path, prompt: str = SUMMARY_PROMPT) -> str:
        from langchain_core.messages import HumanMessage

        encoded, mime_type = encode_image(image_path)
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}},
            ]
        )
        response = self.client.invoke([message])
        return str(response.content).strip()


class RoutingKnowledgeBase:
    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str = "icmr_routing_knowledge",
        embedding_model: str = "text-embedding-3-small",
    ) -> None:
        from langchain_chroma import Chroma
        from langchain_openai import OpenAIEmbeddings

        directory = resolve_path(persist_directory)
        directory.mkdir(parents=True, exist_ok=True)
        embeddings = OpenAIEmbeddings(model=embedding_model)
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(directory),
        )

    def build(self, entries: list[KnowledgeEntry], summarizer: OpenAIImageSummarizer) -> int:
        from langchain_core.documents import Document

        documents = []
        ids = []
        for index, entry in enumerate(entries):
            summary = summarizer.summarize(entry.image)
            documents.append(
                Document(
                    page_content=summary,
                    metadata={"text": entry.text, "image": str(entry.image)},
                )
            )
            ids.append(f"entry-{index}-{entry.image.stem}")
        self.vector_store.add_documents(documents, ids=ids)
        return len(documents)

    def search(self, query: str, k: int = 1) -> list[dict[str, Any]]:
        documents = self.vector_store.similarity_search(query, k=k)
        return [
            {
                "text": document.metadata.get("text", ""),
                "image": document.metadata.get("image", ""),
                "summary": document.page_content,
            }
            for document in documents
        ]

    def search_image(self, image_path: str | Path, summarizer: OpenAIImageSummarizer, text: str = "", k: int = 1) -> list[dict[str, Any]]:
        image_summary = summarizer.summarize(image_path)
        query = f"{PRIORITY_GUIDE}\nText query: {text}\nImage summary: {image_summary}"
        return self.search(query, k=k)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build or query the routing knowledge base")
    parser.add_argument("action", choices=("build", "query"))
    parser.add_argument("--knowledge-json", type=Path)
    parser.add_argument("--persist-directory", type=Path, default=OUTPUTS_DIR / "rag_index")
    parser.add_argument("--query", default="")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--vision-model", default="gpt-4o")
    parser.add_argument("--embedding-model", default="text-embedding-3-small")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    knowledge_base = RoutingKnowledgeBase(args.persist_directory, embedding_model=args.embedding_model)
    summarizer = OpenAIImageSummarizer(args.vision_model)
    if args.action == "build":
        if args.knowledge_json is None:
            raise SystemExit("--knowledge-json is required for build")
        count = knowledge_base.build(load_entries(args.knowledge_json), summarizer)
        print(json.dumps({"indexed": count}, ensure_ascii=False))
        return
    if args.image is not None:
        results = knowledge_base.search_image(args.image, summarizer, args.query, args.k)
    elif args.query:
        results = knowledge_base.search(args.query, args.k)
    else:
        raise SystemExit("--query or --image is required for query")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
