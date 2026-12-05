"""Run individual demonstration steps against the local Compose deployment."""

import argparse
import asyncio
import os

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from rdflib import URIRef

from owl_rag.agent.mcp import connect_toolbox
from owl_rag.agent.settings import AgentSettings
from owl_rag.common.observability import (
    observation,
    shutdown_tracing,
    trace_content,
    tracing_client,
)


def check():
    endpoints = {
        "WebUI": "http://localhost:3000/health",
        "Agent / MCP": "http://localhost:8000/health/ready",
        "Qdrant": "http://localhost:6333/readyz",
        "LiteLLM": os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1").removesuffix("/v1")
        + "/health/readiness",
    }
    if os.getenv("LANGFUSE_TRACING_ENABLED", "false").lower() == "true":
        endpoints["Langfuse"] = "http://localhost:3001/api/public/health"
    failed = False
    with httpx.Client(timeout=10) as client:
        for name, url in endpoints.items():
            try:
                response = client.get(url)
                response.raise_for_status()
                print(f"OK  {name}")
            except httpx.HTTPError:
                print(f"NOT READY  {name}: {url}")
                failed = True
    if failed:
        raise SystemExit(1)


async def tools_demo(args, settings):
    with observation(f"demo-{args.step}", input=trace_content(args.question)) as span:
        async with connect_toolbox(settings, settings.ontology_id, "default") as tools:
            if args.step == "ontology":
                iri = args.iri or (
                    "https://example.org/demo/Computer"
                    if settings.ontology_id == "demo"
                    else "https://example.org/ai-ml-architecture#DurableDocumentIngestion_vector"
                )
                result = await tools.call("owl__get_entity", {"iri": iri})
                print("Entity:", result["iri"])
                print("Types:", ", ".join(result["types"]))
                for statement in result["statements"]:
                    print(
                        statement["subject"]["n3"],
                        URIRef(statement["predicate"]).n3(),
                        statement["object"]["n3"],
                        ".",
                    )
            else:
                if args.step == "web":
                    indexed = await tools.call(
                        "knowledge__web_search_and_index",
                        {
                            "query": args.question,
                            "max_results": 1,
                        },
                    )
                    print("Indexed web documents:", indexed["indexed_documents"])
                    for entry in indexed["results"]:
                        print(entry["status"], entry["url"], entry.get("indexed_chunks", 0))
                query = (
                    args.question
                    if args.step == "web"
                    else "HyDE hypothetical document embeddings zero-shot dense retrieval"
                )
                for attempt in range(2 if args.step == "web" else 1):
                    result = await tools.call(
                        "knowledge__search_knowledge",
                        {
                            "query": query,
                            "source_type": "web" if args.step == "web" else "pdf",
                            "use_hyde": False,
                            "limit": 3,
                        },
                    )
                    print("Read", attempt + 1, "without web search:")
                    for hit in result["hits"]:
                        print(hit.get("title"), hit.get("url"), "page", hit.get("page", "-"))
                        print(hit["text"][:300])
            if span:
                span.update(output={"step": args.step, "completed": True})
                print("Trace ID:", span.trace_id)


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["check", "ontology", "papers", "web", "chat", "trace"])
    parser.add_argument("--trace-id", help="Trace ID printed by the chat command")
    parser.add_argument("--iri", help="Full entity IRI for a custom ontology")
    parser.add_argument(
        "--question",
        default="What is HyDE in dense retrieval? Answer briefly and cite the original paper.",
    )
    args = parser.parse_args()
    settings = AgentSettings.from_env()
    try:
        if args.step == "check":
            check()
        elif args.step == "trace":
            client = tracing_client()
            if client is None or not args.trace_id:
                parser.error("trace requires configured Langfuse and --trace-id")
            result = client.api.observations.get_many(
                trace_id=args.trace_id,
                fields="core,basic,usage",
                limit=100,
            )
            print("Stored observations:", len(result.data))
            for item in result.data:
                print(item.name, item.type)
        elif args.step == "chat":
            # The official OpenAI client consumes our compatible chat API.
            with OpenAI(
                base_url="http://localhost:8000/v1",
                api_key=settings.api_key or "not-needed",
                timeout=settings.request_timeout + 10,
                max_retries=0,
            ) as client:
                result = client.chat.completions.create(
                    model=settings.public_model,
                    temperature=0,
                    messages=[{"role": "user", "content": args.question}],
                    extra_body={"ontology_id": settings.ontology_id},
                )
                print(result.choices[0].message.content)
                print(
                    "Trace ID:", result.model_extra.get("trace_id") if result.model_extra else None
                )
        else:
            asyncio.run(tools_demo(args, settings))
    finally:
        shutdown_tracing()


if __name__ == "__main__":
    main()
