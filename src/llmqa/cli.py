"""Command line: run, db, label, evaluate, stress, test, report."""
import json
import random
from pathlib import Path
from typing import Annotated

import typer

from . import evaluate as ev
from .database import read_labels, save_records
from .llm import LLMError, OllamaClient
from .pipeline import export, read_records, run as run_pipeline
from .report import write_report
from .tester import filter_tester as tester

app = typer.Typer(add_completion=False, help=__doc__)
Out = Annotated[Path, typer.Option(help="Dataset folder")]
Db = Annotated[Path, typer.Option(help="SQLite database file")]
Model = Annotated[str, typer.Option(help="Ollama model")]


def save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")
    typer.echo(json.dumps(data, indent=2))


@app.command()
def run(sources: list[str], out: Out = Path("data"), model: Model = "qwen2.5:3b",
        limit: Annotated[int, typer.Option(help="Passages per source, spread evenly (0 = all)")] = 0,
        db: Db = Path("qa.db")):
    """Generate, check and export question-answer pairs from files or URLs."""
    try:
        records, stats = run_pipeline(sources, OllamaClient(model), limit, lambda m: typer.echo(m, err=True))
    except LLMError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)
    export(records, stats | {"model": model}, out)
    typer.echo(json.dumps(stats, indent=2))
    show_saved(db, save_records(db, records, read_labels(out)))


def show_saved(path: Path, totals: dict) -> None:
    typer.echo(f"Database {path} now holds {totals['pairs']} pairs: {totals['accepted']} accepted, "
               f"{totals['labelled']} labelled by hand.")


@app.command()
def db(out: Out = Path("data"), path: Annotated[Path, typer.Option(help="SQLite database file")] = Path("qa.db")):
    """Save an existing dataset folder, with your labels, to the database."""
    show_saved(path, save_records(path, read_records(out), read_labels(out)))


@app.command()
def label(out: Out = Path("data"), n: int = 50):
    """Label a blind sample by hand. Progress is saved after every answer."""
    path = out / "labels.json"
    labels = json.loads(path.read_text()) if path.exists() else {}
    todo = [r for r in ev.labelling_sample(read_records(out), n) if r.id not in labels]
    typer.echo("Good = the question is clear on its own AND the passage fully supports the answer.\n")
    for i, r in enumerate(todo, 1):
        typer.echo(f"\n{'=' * 70}\n[{i}/{len(todo)}] PASSAGE\n{r.passage}\n\nQ: {r.question}\nA: {r.answer}\n")
        while (key := typer.prompt("Good? y / n / q to stop").strip().lower()) not in {"y", "n", "q"}:
            pass
        if key == "q":
            break
        labels[r.id] = key == "y"
        path.write_text(json.dumps(labels, indent=2) + "\n")
    typer.echo(f"{len(labels)} labels saved to {path}. Next: llmqa evaluate")


@app.command()
def evaluate(out: Out = Path("data")):
    """Compare the filter's decisions with your labels."""
    path = out / "labels.json"
    if not path.exists():
        typer.echo("No labels yet. Run: llmqa label", err=True)
        raise typer.Exit(1)
    save(out / "human_eval.json", ev.human_agreement(read_records(out), json.loads(path.read_text())))


@app.command()
def stress(out: Out = Path("data"), model: Model = "qwen2.5:3b", n: int = 30):
    """Plant known errors in accepted pairs and count how many the filter catches."""
    save(out / "stress_test.json", ev.planted_error_test(read_records(out), OllamaClient(model), n))


@app.command()
def test(out: Out = Path("data"), model: Model = "qwen2.5:3b",
         steps: Annotated[int, typer.Option(help="Attacks the agent may try")] = 20):
    """Find where the filter works and fails: fixed cases, awkward files, then an attacking agent."""
    llm = OllamaClient(model)
    try:
        targets = [r for r in read_records(out) if r.accepted]
        random.Random(1).shuffle(targets)
        typer.echo("Running fixed cases...", err=True)
        result = {"model": model, "cases": tester.run_cases(llm), "inputs": tester.run_input_checks(),
                  "agent": tester.run_agent(targets, llm, steps, lambda m: typer.echo(m, err=True))}
    except LLMError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)
    (out / "tester.json").write_text(json.dumps(result, indent=2) + "\n")
    text = tester.to_markdown(result)
    (out / "tester_report.md").write_text(text, encoding="utf-8")
    typer.echo(text.split("## Suspected failures")[0])
    typer.echo(f"Full report: {out / 'tester_report.md'}")


@app.command()
def report(out: Out = Path("data")):
    """Write a self-contained HTML page for browsing the results."""
    typer.echo(f"Wrote {write_report(out)}")


if __name__ == "__main__":
    app()
