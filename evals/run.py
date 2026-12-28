"""Phase 10: run the golden set through the real pipeline and score it.

    python -m evals.run                      all 57 questions (~10 min; uses Gemini, Cohere and Groq quota)
    python -m evals.run --only leave-days,hi a few questions
    python -m evals.run --limit 6            the first 6
    python -m evals.run --limit 32 / --skip 32   in two halves (one day's free Cloudflare quota each)
    python -m evals.run --rescore evals/results/<run>.jsonl   score a saved run again, no API calls

What it does:
    1. Uses its own database (rag_eval) and Redis db, never the app's. PDFs go to an in-memory store.
    2. Uploads the 8 corpus PDFs through the real worker: parse, chunk, embed.
    3. Asks each question the way the app does: a new chat (with the row's history), the queue, and
       answer_worker.answer(). Questions run one at a time.
    4. Records what each step did (search order, rerank order, the chunk checker's reason, what was sent, the answer),
       then runs the groundedness judge on it.
    5. Saves every question's record to evals/results/<time>.jsonl as soon as it finishes, then scores the
       run (evals/scoring.py) and prints the summary.

Manual, not on every push: a full run is ~57 Cohere calls (the trial allows 1,000 a month) and ~200 Gemini calls.
"""

import os
import sys

EVAL_DATABASE = "rag_eval"
LOCAL_POSTGRES = "postgresql://rag:rag_local@localhost:5433"
# Set before anything from app is imported, so the run can never touch the app's own data.
os.environ.update(
    DATABASE_URL=f"{LOCAL_POSTGRES}/{EVAL_DATABASE}",
    REDIS_URL="redis://localhost:6380/2",
    REDIS_PREFIX="rag-eval:",
    S3_BUCKET="",  # PDFs go to the in-memory store
    GOOGLE_CLIENT_ID="",
    GOOGLE_CLIENT_SECRET="",
    RUN_WORKER_IN_API="false",
    GROUNDEDNESS_CHECK="false",  # the runner calls the judge itself, so a broken judge is told apart from a skip
    LANGSMITH_TRACING="false",
    RERANK_TIMEOUT_SECONDS="30",  # the trial key timed out at 10 s in 2 of 6 smoke questions
)

import argparse  # noqa: E402
import asyncio  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import asyncpg  # noqa: E402

from app import (  # noqa: E402
    answer_worker, answers, embeddings, files, chunk_check, groundedness, guards, llm, prompt, rag_graph, rerank, storage,
    worker,
)
from app.config import get_settings  # noqa: E402
from evals import scoring  # noqa: E402

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
QUESTION_TIMEOUT_SECONDS = 300  # a question put back after a 429 waits before it is tried again
settings = get_settings()


def load_golden() -> list[dict]:
    return [json.loads(line) for line in (ROOT / "golden.jsonl").read_text(encoding="utf-8").splitlines()]


# ---------- what each step did ----------

class Recorder:
    """Wraps the pipeline's steps to record what they returned, without changing them.
    The app calls each step as a module attribute (storage.search_chunks, ...), so swapping it here is enough."""

    def __init__(self):
        self.searches: list[dict] = []
        self.reranks: list[dict] = []
        self.checks: list[dict] = []
        self.state: dict | None = None
        self.guard: str | None = None  # the input check's verdict
        self.warnings: list[str] = []

    def install(self) -> None:
        search, rank, check_chunks, run, check = storage.search_chunks, rerank.rerank, chunk_check.check, rag_graph.run, guards.check_input

        async def search_chunks(user_id, vector, query, *args, **kwargs):
            chunks = await search(user_id, vector, query, *args, **kwargs)
            self.searches.append({"query": query, "ids": [c["id"] for c in chunks]})
            return chunks

        async def rerank_chunks(query, chunks):
            ranked = await rank(query, chunks)
            self.reranks.append({"ids": [c["id"] for c in ranked], "reranked": any("rerank_score" in c for c in ranked)})
            return ranked

        async def check_sources(message, sources):
            result = await check_chunks(message, sources)
            # check() answers not_found without calling the LLM when there are no sources
            self.checks.append({"ids": [s.chunk_id for s in sources], "reason": result.reason, "called": bool(sources)})
            return result

        async def run_graph(user_id, question, history):
            self.state = await run(user_id, question, history)
            return self.state

        async def check_input(message):
            result = await check(message)
            self.guard = result.verdict
            return result

        storage.search_chunks, rerank.rerank, chunk_check.check, rag_graph.run, guards.check_input = (
            search_chunks, rerank_chunks, check_sources, run_graph, check_input,
        )

    def reset(self) -> None:
        self.__init__()


class WarningCollector(logging.Handler):
    """Collects the app's warnings for the current question: a rerank, chunk checker, summary or Groq failure is
    logged as a warning and then fails open, so without this a degraded answer looks like a normal one."""

    def __init__(self, recorder: Recorder):
        super().__init__(logging.WARNING)
        self.recorder = recorder

    def emit(self, record: logging.LogRecord) -> None:
        error = getattr(record, "error", None)
        self.recorder.warnings.append(f"{record.name}: {record.getMessage()}" + (f" ({error})" if error else ""))


# ---------- set up ----------

async def connect() -> None:
    await storage.connect()
    name = await storage.postgres().fetchval("SELECT current_database()")
    if name != EVAL_DATABASE:  # never wipe anything else
        raise SystemExit(f"refusing to run: connected to {name!r}, not {EVAL_DATABASE!r}")
    files.use(files.MemoryStore())
    embeddings.connect()
    llm.connect()
    rerank.connect()
    missing = [n for n, on in (("GEMINI_API_KEY", embeddings.enabled()), ("COHERE_API_KEY", rerank.enabled())) if not on]
    if missing:  # the reranker fails open: without its key the run would quietly score the search order
        raise SystemExit(f"set {', '.join(missing)} in .env first")


async def create_database() -> None:
    admin = await asyncpg.connect(f"{LOCAL_POSTGRES}/rag")
    if not await admin.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", EVAL_DATABASE):
        await admin.execute(f'CREATE DATABASE "{EVAL_DATABASE}"')
    await admin.close()


async def upload_corpus() -> int:
    """A clean database with the 8 PDFs, processed by the real worker. Returns the eval user's id."""
    await storage.postgres().execute("TRUNCATE users RESTART IDENTITY CASCADE")
    await storage.cache().flushdb()
    user = await storage.find_or_create_google_user("eval-user", None, "Eval")
    pdfs = sorted((ROOT / "corpus").glob("*.pdf"))
    for pdf in pdfs:  # the same steps as the upload route
        data = pdf.read_bytes()
        document, key = await storage.add_document(
            user.id, pdf.name, len(data), hashlib.sha256(data).hexdigest(), max(len(pdfs), settings.max_pdfs_per_user)
        )
        await files.put(key, data)
        await storage.mark_document_queued(document.id)
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if not await worker.process_next():  # nothing claimable: done, or a PDF waits for its retry
            ready, pending = await storage.document_counts(user.id)
            failed = await storage.postgres().fetchval(
                "SELECT count(*) FROM documents WHERE user_id = $1 AND status = 'failed'", user.id
            )
            if failed:
                raise SystemExit(f"{failed} PDF(s) failed to process")
            if ready == len(pdfs) and pending == 0:
                return user.id
            await asyncio.sleep(2)
    raise SystemExit("the PDFs were not processed in time")


async def corpus_chunks(user_id: int) -> list[dict]:
    rows = await storage.postgres().fetch(
        "SELECT c.id, d.filename, c.text FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.user_id = $1",
        user_id,
    )
    return [dict(r) for r in rows]


# ---------- one question ----------

async def ask(user_id: int, row: dict, recorder: Recorder) -> dict:
    recorder.reset()
    started = time.perf_counter()
    chat = await storage.create_chat(user_id)
    for role, text in row["history"]:  # earlier turns, saved as finished messages before the question
        await storage.add_message(chat.id, role, text)
    message_id = await answers.enqueue(user_id, chat.id, row["question"])

    status, deadline = "waiting", time.monotonic() + QUESTION_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        job = await answers.claim()
        if job is not None:
            await answer_worker.answer(job)
        status = await storage.postgres().fetchval("SELECT status FROM messages WHERE id = $1", message_id)
        if status in ("done", "failed"):
            break
        await asyncio.sleep(2)  # put back after an error: it becomes claimable after its delay

    raw = {"id": row["id"], "status": status, "seconds": round(time.perf_counter() - started, 1),
           "searches": recorder.searches, "reranks": recorder.reranks, "checks": recorder.checks,
           "warnings": recorder.warnings}
    if status != "done":
        error = await storage.postgres().fetchval("SELECT error FROM messages WHERE id = $1", message_id)
        return raw | {"error": error or f"not answered within {QUESTION_TIMEOUT_SECONDS} s"}

    reply = await storage.postgres().fetchrow(
        "SELECT content, citations FROM messages WHERE reply_to = $1 AND role = 'assistant'", message_id
    )
    state = recorder.state or {}
    sources = state.get("sources", [])
    raw |= {
        "guard": recorder.guard,
        "reason": state.get("reason"),
        "sent": [s.chunk_id for s in sources],
        "answer": reply["content"],
        "citations": [c["chunk_id"] for c in _json(reply["citations"])],
        "judge": None,
    }
    judged = reply["content"] != prompt.NOT_FOUND and reply["content"] not in guards.FIXED_REPLIES
    if sources and judged:  # the same rule as the answer worker
        check = await groundedness.judge(reply["content"], sources, row["question"])
        raw["judge"] = None if check is None else {
            "score": round(check.score, 3), "claims": check.claims, "unsupported": check.unsupported,
        }
        if check is None:
            raw["warnings"].append("judge returned nothing")
    return raw


def _json(value):
    return json.loads(value) if isinstance(value, str) else value


# ---------- report ----------

def report(header: dict, raws: list[dict]) -> dict:
    golden = {r["id"]: r for r in load_golden()}
    results = [scoring.score(golden[raw["id"]], raw, header["chunks"]) for raw in raws if raw["id"] in golden]
    summary = scoring.summarize(results)
    print("\n=== models ===")
    for key, value in header["models"].items():
        print(f"  {key}: {value}")
    print("\n=== scores ===")
    for key, value in summary.items():
        if not isinstance(value, dict):
            print(f"  {key}: {value}")
    print(f"  broke at: {summary['broke_at']}")
    print(f"  passed by category: {summary['by_category']}")
    failed = [r for r in results if r["broke_at"] != "ok"]
    if failed:
        print("\n=== not ok ===")
        for r in failed:
            detail = r.get("error") or ", ".join(r.get("problems", [])) or ""
            ranks = f"rank {r.get('rank_before_rerank')}->{r.get('rank_after_rerank')}" if "recall" in r else ""
            print(f"  {r['id']:<20} {r['broke_at']:<17} reason={r.get('reason')} {ranks} {detail}")
            for item in r.get("unsupported", []):
                print(f"      unsupported: {item}")
            for warning in r.get("degraded", []):
                print(f"      warning: {warning}")
    return summary


def commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        return sha + ("+uncommitted" if dirty else "")
    except OSError:
        return "unknown"


async def run(rows: list[dict]) -> Path:
    await create_database()
    await connect()
    recorder = Recorder()
    recorder.install()
    logging.getLogger("app").addHandler(WarningCollector(recorder))
    try:
        print(f"uploading {len(list((ROOT / 'corpus').glob('*.pdf')))} PDFs ...", flush=True)
        user_id = await upload_corpus()
        chunks = await corpus_chunks(user_id)
        header = {
            "started": datetime.now().isoformat(timespec="seconds"),
            "commit": commit(),
            "models": {
                "answer": settings.chat_model, "helpers": settings.rewrite_model, "chunk_checker": settings.chunk_checker_model,
                "judge": settings.judge_model, "guard": settings.guard_model if settings.input_check else "off",
                "groq_on": llm.provider_on("groq"), "cloudflare_on": llm.provider_on("cf"), "fallback": settings.fallback_model,
                "safety": settings.answer_safety_threshold, "pii_mask": settings.pii_mask_types,
                "embedding": settings.embedding_model, "rerank": settings.rerank_model,
                "search_limit": settings.search_limit, "context_token_budget": settings.context_token_budget,
            },
            "chunks": chunks,
        }
        RESULTS.mkdir(exist_ok=True)
        path = RESULTS / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as out:
            out.write(json.dumps({"header": header}, ensure_ascii=False) + "\n")
            raws = []
            for n, row in enumerate(rows, 1):
                raw = await ask(user_id, row, recorder)
                raws.append(raw)
                out.write(json.dumps(raw, ensure_ascii=False) + "\n")
                out.flush()  # a crash keeps every finished question
                print(f"[{n}/{len(rows)}] {row['id']}: {raw['status']}, {raw['seconds']} s", flush=True)
        report(header, raws)
        print(f"\nsaved: {path}")
        return path
    finally:
        await storage.disconnect()


def rescore(path: Path) -> None:
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    report(lines[0]["header"], lines[1:])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the golden set through the RAG pipeline and score it.")
    parser.add_argument("--only", help="comma-separated question ids")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--skip", type=int, help="leave out the first N questions (with --limit: run in parts)")
    parser.add_argument("--rescore", type=Path, help="score a saved run again, without calling any API")
    args = parser.parse_args()
    errors_only = logging.StreamHandler(sys.stderr)
    errors_only.setLevel(logging.ERROR)  # warnings are collected per question and shown in the report
    logging.getLogger().addHandler(errors_only)
    logging.getLogger("app").setLevel(logging.WARNING)
    if args.rescore:
        return rescore(args.rescore)
    rows = load_golden()
    if args.only:
        wanted = args.only.split(",")
        unknown = set(wanted) - {r["id"] for r in rows}
        if unknown:
            raise SystemExit(f"unknown ids: {', '.join(sorted(unknown))}")
        rows = [r for r in rows if r["id"] in wanted]
    if args.skip:
        rows = rows[args.skip:]
    if args.limit:
        rows = rows[: args.limit]
    asyncio.run(run(rows))


if __name__ == "__main__":
    main()
