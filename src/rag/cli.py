"""Ask questions about your own documents."""
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer

from . import service
from .evaluate import KS
from .retrieval import Passage

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
Question = Annotated[str, typer.Argument(help="Put it in quotes")]
K = Annotated[int | None, typer.Option("--k", help="How many passages to use (default: RAG_TOP_K, or 4)")]
MinSimilarity = Annotated[float | None, typer.Option(help="Leave out passages scoring lower than this")]


@contextmanager
def friendly_errors() -> Iterator[None]:
    try:
        yield
    except (ValueError, RuntimeError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e


def show(passages: list[Passage]) -> None:
    for i, p in enumerate(passages, 1):
        typer.echo(f"[{i}] {p.similarity:.3f}  {p.source}\n{p.content}\n")


@app.command()
def ingest(folder: Path, force: Annotated[bool, typer.Option(help="Re-embed every file, even unchanged ones")] = False):
    """Load a folder of PDF, DOCX, MD, TXT and HTML files. Unchanged files are skipped."""
    with friendly_errors():
        s = service.ingest(folder, force, typer.echo)
    typer.echo(f"{len(s.saved)} saved ({s.chunks} passages), {len(s.unchanged)} unchanged, "
               f"{len(s.removed)} removed, {len(s.failed)} failed")
    if s.failed:
        raise typer.Exit(1)


@app.command()
def ask(question: Question, k: K = None, min_similarity: MinSimilarity = None,
        show_passages: Annotated[bool, typer.Option("--show-passages", help="Print what was retrieved")] = False):
    """Answer a question with Claude, citing your documents. Costs a fraction of a cent."""
    with friendly_errors():
        result = service.ask(question, k, min_similarity)
    if show_passages:
        show(result.passages)
        typer.echo("-" * 70)
    typer.echo(result.text)
    if result.sources:
        typer.echo("\nSources:")
        for number, source in result.sources:
            typer.echo(f"  [{number}] {source}")
    typer.echo(f"\nCost: ${result.cost_usd:.5f}", err=True)


@app.command()
def search(question: Question, k: K = None, min_similarity: MinSimilarity = None):
    """Show the closest passages without calling Claude. Free."""
    with friendly_errors():
        passages = service.search(question, k, min_similarity)
    show(passages)
    if not passages:
        typer.echo("No passages found.")


@app.command()
def stats():
    """Show what is stored and what has been spent."""
    with friendly_errors():
        s = service.stats()
    kinds = ", ".join(f"{n} {kind}" for kind, n in s.documents.items())
    typer.echo(f"Documents:  {sum(s.documents.values())}" + (f" ({kinds})" if kinds else ""))
    typer.echo(f"Passages:   {s.passages}, average {s.average_tokens} tokens")
    typer.echo(f"Embeddings: {', '.join(s.embedding_models) or 'none'}")
    typer.echo(f"Last added: {s.last_ingested.astimezone():%Y-%m-%d %H:%M}" if s.last_ingested else "Last added: never")
    typer.echo(f"Claude:     {s.questions} calls, ${s.spent_usd:.5f} of ${s.budget_usd:.2f} spent")


@app.command()
def evaluate(data: Annotated[Path, typer.Option(help="Folder with the llmqa question-answer pairs")] = Path("data")):
    """Measure how often search finds the right passage. Free."""
    with friendly_errors():
        result = service.evaluate(data)
    if not result["questions"]:
        typer.echo("No pair matches a stored passage. Ingest the documents the pairs were made from.", err=True)
        raise typer.Exit(1)
    typer.echo(f"{result['questions']} questions, {result['passages_searched']} passages, "
               f"{len(result['unmatched'])} pairs left out because their quote was not found\n")
    for name, scores in {"all": result["overall"], **result["by_document"]}.items():
        typer.echo(f"{name} ({scores['recall@1']['n']} questions)")
        for k in KS:
            r = scores[f"recall@{k}"]
            typer.echo(f"  top {k}: recall {r['rate']:.0%} ({r['hits']}/{r['n']}, 95% CI {r['ci95'][0]:.0%}-"
                       f"{r['ci95'][1]:.0%}), MRR {scores[f'mrr@{k}']:.2f}")
    path = data / "rag_eval.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    typer.echo(f"\nFull results, with every miss: {path}")


if __name__ == "__main__":
    app()
