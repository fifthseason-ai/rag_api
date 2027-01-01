# app/routes/document_routes.py
import os
import re
import errno
import ipaddress
import uuid
from pathlib import Path
import hashlib
import traceback
import aiofiles
import aiofiles.os
from shutil import copyfileobj
from typing import Awaitable, Callable, List, Iterable, Optional, TYPE_CHECKING
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Request,
    UploadFile,
    HTTPException,
    File,
    Form,
    Body,
    Query,
    status,
)
from fastapi.responses import JSONResponse
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import asyncio
import threading

if TYPE_CHECKING:
    from app.services.vector_store.async_pg_vector import AsyncPgVector
    from langchain_community.vectorstores.pgvector import PGVector as PgVector

from app.build_info import build_summary
from app.config import (
    logger,
    vector_store,
    llm,
    RAG_UPLOAD_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MAX_QUEUE_SIZE,
    FILE_WRITE_LOCK_WAIT_SECONDS,
    VECTOR_DB_TYPE,
    VectorDBType,
    HYBRID_SEARCH_ENABLED,
    RERANK_ENABLED,
    RERANK_CANDIDATES,
    RERANK_TOP_N, SUM_UP_KNOWLEDGE_FILES,
    SUMMARY_TIMEOUT_SECONDS,
)
from app.constants import ERROR_MESSAGES
from app.models import (
    StoreDocument,
    QueryRequestBody,
    QueryByEntityBody,
    QueryHit,
    QueryDocument,
    DocumentResponse,
    QueryMultipleBody,
    DeleteDocumentsBody,
    DocumentOriginType,
    DocumentOwnerType,
)
from app.services.summarization import summarize_files
from app.services.summary_store import (
    upsert_file_summary,
    get_summaries_by_user,
    delete_summaries_by_file_ids,
)
from app.services.vector_store.async_pg_vector import AsyncPgVector
from app.services.database import PSQLDatabase
from app.services.file_write_lock import (
    FileWriteBusy,
    NoFileWriteLock,
    PgAdvisoryFileLock,
)
from app.services.hybrid_search import keyword_search, reciprocal_rank_fusion
from app.services.reranker import rerank
from app.services.score_kind import (
    COSINE_DISTANCE,
    DIRECTION,
    RRF,
    VECTOR_SEARCH_SCORE,
    ScoredHits,
    kind_of,
)
from app.services.vector_store.atlas_mongo_vector import AtlasMongoVector
from langchain_community.vectorstores.pgvector import DistanceStrategy, PGVector
from app.utils.document_loader import (
    get_loader,
    clean_text,
    process_documents,
    cleanup_temp_encoding_file,
    DocumentVerdictError,
    DEGRADED_KEY,
)
from app.utils.extraction_budget import (
    ATTEMPTED_KEY,
    NOT_INCLUDED_KEY,
    STOPPED_KEY,
    ExtractionBudget,
)
from app.utils.ocr import ENGINE_NAME as OCR_ENGINE_NAME, OcrBudget, OcrCancelled
from app.utils.health import is_health_ok, keyword_search_health

router = APIRouter()


def calculate_num_batches(total: int, batch_size: int) -> int:
    """Calculate the number of batches needed to process total items."""
    if batch_size <= 0:
        return 1
    return (total + batch_size - 1) // batch_size


def get_user_id(request: Request, entity_id: str = None) -> str:
    """Extract user ID from request or entity_id."""
    if not hasattr(request.state, "user"):
        return entity_id if entity_id else "public"
    else:
        return entity_id if entity_id else request.state.user.get("id")


# --- Entitlement enforcement (D-KSPT-1) -------------------------------------
# Authority is the signed token's entitlement, attached to request.state by
# app.middleware. Caller-supplied ids (path/body/form) are only ever FILTERS: a
# request is allowed for an id iff that id is within the token's entitlement and
# the route's action is authorized. We never fall back to caller ids or widen.


def _require_action(request: Request, action: str) -> dict:
    """Return the entitlement after asserting the route's action is authorized.

    The middleware fails closed, so a protected route always has an entitlement;
    a missing one (or an action not granted) is forbidden. Never falls open.
    """
    ent = getattr(request.state, "entitlement", None)
    if ent is None:
        raise HTTPException(status_code=403, detail="Missing entitlement")
    if action not in ent["actions"]:
        raise HTTPException(
            status_code=403, detail=f"Action '{action}' not authorized"
        )
    return ent


def _require_entity(request: Request, action: str, entity_id: Optional[str]) -> dict:
    """Assert the action is authorized AND the given entity id is within the token
    entitlement. Returns the entitlement."""
    ent = _require_action(request, action)
    if entity_id is None or str(entity_id) not in ent["entity_ids"]:
        raise HTTPException(
            status_code=403, detail="Not authorized for the requested entity"
        )
    return ent


async def save_upload_file_async(file: UploadFile, temp_file_path: str) -> None:
    """Save uploaded file asynchronously."""
    try:
        async with aiofiles.open(temp_file_path, "wb") as temp_file:
            chunk_size = 64 * 1024  # 64 KB
            while content := await file.read(chunk_size):
                await temp_file.write(content)
    except Exception as e:
        logger.error(
            "Failed to save uploaded file | Path: %s | Error: %s | Traceback: %s",
            temp_file_path,
            str(e),
            traceback.format_exc(),
        )
        # KI-02 SP-01.13 -- a save failure is OUR storage (our temp directory), so it is a service fault:
        # 503, no str(e), no temp path. describe_failure logs the exception and traceback under a
        # reference the caller is given. The path is still in the log line above for the operator.
        raise failure_http_exception(e, getattr(file, "filename", None))


def save_upload_file_sync(file: UploadFile, temp_file_path: str) -> None:
    """Save uploaded file synchronously."""
    try:
        with open(temp_file_path, "wb") as temp_file:
            copyfileobj(file.file, temp_file)
    except Exception as e:
        logger.error(
            "Failed to save uploaded file | Path: %s | Error: %s | Traceback: %s",
            temp_file_path,
            str(e),
            traceback.format_exc(),
        )
        # KI-02 SP-01.13 -- see save_upload_file_async.
        raise failure_http_exception(e, getattr(file, "filename", None))


def validate_file_path(base_dir: str, file_path: str) -> Optional[str]:
    """Validate that file_path resolves within base_dir. Returns resolved absolute path or None."""
    if not file_path or not file_path.strip():
        return None
    try:
        allowed = Path(base_dir).resolve()
        requested = Path(os.path.join(base_dir, file_path)).resolve()
        requested.relative_to(allowed)
        return str(requested)
    except (ValueError, RuntimeError, TypeError, OSError):
        return None


def _make_unique_temp_path(user_id: str, filename: str) -> Optional[str]:
    """Build a unique temp file path under RAG_UPLOAD_DIR/{user_id}/ to prevent
    concurrent upload collisions. Returns a validated absolute path, or None if
    the raw filename would escape RAG_UPLOAD_DIR (path traversal rejection)."""
    # Validate the raw filename to reject traversal attempts
    if validate_file_path(RAG_UPLOAD_DIR, os.path.join(user_id, filename)) is None:
        return None
    # unique_name is stem + "_" + [0-9a-f]{32} + suffix — no path separators,
    # so it cannot escape the directory validated above.
    p = Path(filename)
    unique_name = f"{p.stem}_{uuid.uuid4().hex}{p.suffix}"
    return str(Path(RAG_UPLOAD_DIR, user_id, unique_name).resolve())


# ── KI-02 SP-01.10 — honest failure attribution ───────────────────────────────────────────────────
#
# SP-01.5 fixed the production Excel failure by pinning `msoffcrypto-tool`. That fixed the INSTANCE.
# The CLASS was this: a dependency missing from OUR image surfaced as
#
#     400 "Error during file processing: No module named 'msoffcrypto'"
#
# — our fault, reported to the uploader as their file's fault, over a status code that means "your
# request is bad, do not retry", so Core's listener recorded those files as failed instead of retrying
# them once the image was fixed. Reproduced against this seam for a missing dependency, an
# out-of-memory, and a parser error that echoed our internal temp path back to the caller.
#
# These types are unambiguously OURS. Nothing about the uploaded bytes can cause them:
#   * ImportError        — includes ModuleNotFoundError: our image is missing a package.
#   * MemoryError        — our process, our limits.
#   * OSError            — includes ConnectionError, TimeoutError, PermissionError, FileNotFoundError
#                          and "no space left on device". The file we would be reading is one WE just
#                          wrote to OUR temp directory, so an OS-level failure on it is our storage,
#                          never the uploader's content.
#   * RecursionError     — our parser, not their document.
# `asyncio.TimeoutError` is listed separately because on Python 3.10 it is NOT an OSError subclass.
#
# Everything else is left at its existing status ON PURPOSE. There is no evidence for a different code,
# and changing it would silently change retry behaviour for every consumer. What changes is that the
# caller stops receiving our exception text and is told plainly that the cause is not established.
_SERVICE_FAULT_TYPES = (
    ImportError,
    MemoryError,
    OSError,
    RecursionError,
    asyncio.TimeoutError,
)


# SP-01.10b, after independent review checked the class hierarchy instead of assuming it. The typed set
# above was both too narrow and too wide.
#
# TOO NARROW, and this is the part that mattered: psycopg2.OperationalError,
# sqlalchemy.exc.OperationalError, httpx.ConnectError, redis.ConnectionError and botocore's connection
# errors are NOT OSError subclasses. A vector-DB or embeddings-API outage therefore landed on the
# non-retryable 400 path -- the exact production harm this correction exists to close, left open for its
# most likely cause. Exceptions from these libraries are always about REACHING something; none of them
# parses a document, so none can be provoked by the uploaded bytes.
#
# Detection is by MODULE, not by type, on purpose: this file must not import a driver the image may not
# carry, and a driver upgrade that renames a class must not silently reopen the hole.
_SERVICE_FAULT_MODULE_ROOTS = frozenset(
    {
        "psycopg2",
        "psycopg",
        "asyncpg",
        "sqlalchemy",
        "redis",
        "httpx",
        "httpcore",
        "urllib3",
        "requests",
        "aiohttp",
        "botocore",
        "boto3",
        # config.py supports these embeddings providers too; production uses bedrock (botocore).
        "openai",
        "google",
        "ollama",
    }
)

# TOO WIDE: PIL.UnidentifiedImageError IS an OSError and is a statement about CONTENT -- a document
# parser reaches it through embedded media. Excusing it as retryable would retry, forever, a file that
# can never work. Checked BEFORE the typed set so inheritance cannot override the specific knowledge.
_CONTENT_FAULT_MODULE_ROOTS = frozenset({"PIL"})


# SP-01.10c, after re-review found the module-root set TOO BROAD. A DB driver raises BOTH kinds of
# error: an outage (OperationalError -- ours, transient) and a complaint about the VALUE being written
# (DataError -- permanent, and in this service that value is text extracted from the uploaded file: a NUL
# byte, an invalid UTF-8 sequence, an over-length field). Module root cannot tell them apart, so 10b
# promoted DataError to a retryable 503 and would retry, forever, a file that can never work -- the PIL
# bug-shape arriving through psycopg2. Denied by CLASS NAME because every DB driver spells these the
# same way (PEP 249) and this file imports none of them.
_CONTENT_FAULT_TYPE_NAMES = frozenset(
    {
        "DataError",
        "IntegrityError",
        "UnidentifiedImageError",
    }
)

# Bounded so a self-referential chain cannot hang a request.
_CAUSE_CHAIN_LIMIT = 10


def _causes(error: BaseException):
    """The exception and its __cause__/__context__ chain, each link once, bounded.

    langchain wraps provider calls in tenacity, so a real outage can arrive as a RetryError whose cause
    is the httpx/botocore error that actually happened. Reading only the top exception's module missed
    every one of those.
    """
    seen, queue, out = set(), [error], []
    while queue and len(out) < _CAUSE_CHAIN_LIMIT:
        current = queue.pop(0)
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        out.append(current)
        # `raise X from None` sets __suppress_context__: the author has said explicitly that whatever was
        # being handled is INCIDENTAL. Python's own traceback machinery hides a suppressed context, and
        # this must mirror it -- otherwise a genuine transient outage raised while some unrelated content
        # error happened to be in flight is marked permanent, which is the laundering problem running in
        # reverse and costs a file that would have worked. An explicit __cause__ is never suppressed.
        queue.append(current.__cause__)
        if not getattr(current, "__suppress_context__", False):
            queue.append(current.__context__)
    return out


def _is_name_too_long(error: BaseException) -> bool:
    """Whether any link in the chain is an ENAMETOOLONG. SP-01.15: the temp path is built from the user's
    filename, so a name too long for the filesystem is a permanent CONTENT fault -- it fails identically
    forever, so it must never be a retryable 503. Whether the length is the user's filename or our temp
    directory cannot be told from the errno, but 503 "retry, it's us" is wrong either way; the actionable
    half a caller can act on is the filename, so the message names it."""
    return any(
        isinstance(link, OSError) and link.errno == errno.ENAMETOOLONG
        for link in _causes(error)
    )


def _is_pandoc_missing(error: BaseException) -> bool:
    """Whether this failure is pandoc not being installed on the server.

    FILES-01 F2 -- this is a REGRESSION REPAIR, not a new policy. `/text` and `/local/embed` each carry
    an explicit `"No pandoc was found" in str(e)` branch answering with
    `ERROR_MESSAGES.PANDOC_NOT_INSTALLED`. Those branches sit on the OUTER handler, but the failure they
    target is raised inside `loader.lazy_load()`, and SP-01.10 now converts that into an `HTTPException`
    at the `load_file_content` seam -- which the outer handlers re-raise untouched. So the branches
    stopped being reached and the one actionable answer on those handlers was silently replaced by "the
    cause is not established". Measured, not inferred: a route test drives a pandoc-less loader and reads
    the response.

    It belongs HERE because `describe_failure` is now the single classifier every intake path flows
    through; putting it back on the outer handlers would restore a branch that can no longer execute.

    Status stays 400, exactly as it was before the regression. A missing server package is infrastructure
    but it is not TRANSIENT: no amount of retrying installs pandoc, and a 503 would tell Core's listener
    to retry forever a file that cannot work until an operator acts -- the same harm the DataError and
    ENAMETOOLONG corrections exist to prevent. The message carries the operator action instead.

    HOW IT MATCHES, and why not the obvious way. An independent review broke the first version of this,
    which was `"No pandoc was found" in str(link)` over the whole chain. That substring is
    CALLER-INFLUENCEABLE: a save-path `OSError` carries the temp path in its message, and that path is
    built by `_make_unique_temp_path` from the UPLOADER'S FILENAME. A file named
    `No pandoc was found.txt` therefore made a genuine, retryable storage outage answer 400 "install
    pandoc" -- turning a 503 into a permanent do-not-retry for every route sharing this classifier. That
    is exactly the harm the DataError and ENAMETOOLONG corrections exist to prevent, re-opened by me.

    So the match is pinned to what the library actually does, verified in the shipped image rather than
    assumed: `pypandoc/__init__.py:802` raises `OSError("No pandoc was found: either install pandoc ...")`
    -- the phrase is the START of the message. A user-controlled filename can only ever reach an OSError
    message through the `[Errno N] strerror: 'path'` form, where it is never at position 0, so
    `startswith` closes the injection. `isinstance(OSError)` narrows it further, and no code in `app/`
    constructs a single-argument OSError from user input (checked).

    NOTE for anyone tempted by the reviewer's other suggestion -- moving this check to run only when
    `is_service_fault` is False. It looks safer and would SILENTLY BREAK THE REPAIR: pypandoc raises an
    OSError, OSError is a service-fault type, so the real case would never reach the branch and the
    actionable message would be lost again. Discriminate by type and position, not by order.
    """
    return any(
        isinstance(link, OSError) and str(link).startswith("No pandoc was found")
        for link in _causes(error)
    )


def _is_libreoffice_missing(error: BaseException) -> bool:
    """Whether this failure is LibreOffice not being installed on the server.

    THE SAME CLASS AS `_is_pandoc_missing`, found by uploading a legacy `.ppt` for the first time.
    F2 recorded `.xls .ppt .epub .rst .xml` as owned backlog and nobody had ever run one; measured
    2026-09-20, `.xls` answers a truthful `422 unsupported` with zero rows and `.ppt` answered
    **503**.

    503 is "the service is unavailable, retry" -- and this file already says, one function up, why
    that is the wrong answer to a missing server package: no amount of retrying installs it, and a
    503 tells Core's listener to retry forever a file that cannot work until an operator acts. That
    guard was written for the dependency that had been hit rather than for the class, so the next
    one inherited the defect it was built to prevent.

    `unstructured.partition.common.common.convert_office_doc` raises
    `FileNotFoundError("soffice command was not found. Please install libreoffice ...")` -- read in
    the shipped image, not assumed. It is the SOLE argument, so the phrase begins at position 0,
    and `startswith` closes the same caller-influenceable-substring hole an independent review
    found in the first pandoc version: a filename can only reach an OSError message through the
    `[Errno N] strerror: 'path'` form, where it is never at position 0.

    Legacy Office formats are the reachable case, and they are exactly the ones a person still has
    lying in a folder.
    """
    return any(
        isinstance(link, OSError) and str(link).startswith("soffice command was not found")
        for link in _causes(error)
    )


def is_service_fault(error: BaseException) -> bool:
    """Whether this failure is OURS. Fail-safe direction: when unsure, say no and do not exonerate
    ourselves -- but never accuse the file either (see `describe_failure`).

    CONTENT WINS OVER THE WHOLE CHAIN, and is checked first. A permanent content fault wrapped in a
    retry must not be laundered into a transient one; that would retry forever a file that can never
    work, which is the opposite harm to the one this correction exists to fix but no less wrong.
    """
    if _is_name_too_long(error):
        return False
    chain = _causes(error)
    for link in chain:
        root = (type(link).__module__ or "").split(".")[0]
        if root in _CONTENT_FAULT_MODULE_ROOTS or type(link).__name__ in _CONTENT_FAULT_TYPE_NAMES:
            return False
    for link in chain:
        root = (type(link).__module__ or "").split(".")[0]
        if isinstance(link, _SERVICE_FAULT_TYPES) or root in _SERVICE_FAULT_MODULE_ROOTS:
            return True
    return False


def client_safe_error(exc: BaseException, context: str, status_code: int = 500) -> HTTPException:
    """Log an unexpected error under a reference and return a caller-safe HTTPException.

    The read/delete routes (`/documents`, `/documents/{id}/context`, `/query`,
    `/query/{entity_id}`, `/query_multiple`) used to `raise HTTPException(detail=str(e))`,
    handing the caller the raw exception text. The intake surfaces and the auth middleware
    already stopped doing that (#26/#34/#35): the operator gets the exception, its traceback
    and the route context in the LOG under a reference; the caller gets a generic sentence
    and that reference. This extends the same rule to the routes that still leaked.

    Why it matters even though these routes are authenticated: this is a multi-tenant
    service, and an exception string can carry store internals or another tenant's data
    (a DB error quoting a row, a path built from a filename). One authenticated tenant must
    not receive another's internals. `status_code` is left to the caller so a route keeps
    the status it already returned -- this changes only what text crosses the wire.
    """
    reference = uuid.uuid4().hex[:12]
    logger.error("%s [reference=%s]: %s\n%s", context, reference, exc, traceback.format_exc())
    return HTTPException(
        status_code=status_code,
        detail=(
            "An internal error occurred processing this request. "
            f"Quote reference {reference} to an operator."
        ),
        # CARD-P2-01 S1 D: the reference as a field, so a consumer never regexes the sentence.
        headers={HEADER_ERROR_REFERENCE: reference},
    )


#: Machine-readable failure typing on the FAILED paths (CARD-P2-01 S1, part D). `detail` stays a
#: plain string there on purpose (Core interpolates it into a toast -- see `describe_failure`), so the
#: typed half rides RESPONSE HEADERS, additively; no status code changes.
#:   X-Failure-Attribution  the SAME token this module already logs as `[attribution=...]`, so the
#:                          log and the wire share one vocabulary (see `FAILURE_ATTRIBUTIONS`)
#:   X-Error-Reference      the reference quoted in the sentence, without parsing the sentence
HEADER_FAILURE_ATTRIBUTION = "X-Failure-Attribution"
HEADER_ERROR_REFERENCE = "X-Error-Reference"

#: Every attribution token the failure paths can send. What each lets a consumer decide WITHOUT
#: reading prose:
#:   service                            503 -- ours, transient: retry
#:   undetermined                       400 -- cause not established: do not blame the file, do not loop
#:   service:pandoc_not_installed       400 -- ours, permanent until an operator installs pandoc
#:   service:libreoffice_not_installed  400 -- ours, permanent until an operator acts; re-saving as
#:                                      .docx/.xlsx/.pptx works today
#:   content:name_too_long              400 -- the uploader's file NAME: rename and retry
#:   request:invalid_path               400 -- the upload path (file name or entity id) was refused
#:                                      before any work (path validation): fix the request
#: A new token APPENDS here; renaming one silently breaks a consumer that branches on it.
FAILURE_ATTRIBUTIONS = (
    "service",
    "undetermined",
    "service:pandoc_not_installed",
    "service:libreoffice_not_installed",
    "content:name_too_long",
    "request:invalid_path",
)


def _failure_headers(attribution: str, reference: Optional[str] = None) -> dict:
    headers = {HEADER_FAILURE_ATTRIBUTION: attribution}
    if reference:
        headers[HEADER_ERROR_REFERENCE] = reference
    return headers


def describe_failure(error: BaseException, filename: str) -> tuple:
    """Turn a non-verdict failure into `(status_code, caller_message)` and log the real detail.

    Kept for callers that need only the pair. Routes raise `failure_http_exception`, which carries the
    same answer plus the typed headers.
    """
    status_code, message, _attribution, _reference = _attribute_failure(error, filename)
    return status_code, message


def failure_http_exception(error: BaseException, filename: str) -> HTTPException:
    """The HTTPException every intake failure path raises: `describe_failure`'s status and sentence,
    plus `X-Failure-Attribution` and `X-Error-Reference` so a consumer can branch on
    retry / operator / rename / unknown without parsing the sentence (CARD-P2-01 S1, part D)."""
    status_code, message, attribution, reference = _attribute_failure(error, filename)
    return HTTPException(
        status_code=status_code,
        detail=message,
        headers=_failure_headers(attribution, reference),
    )


def _attribute_failure(error: BaseException, filename: str) -> tuple:
    """`(status_code, caller_message, attribution, reference)` for a non-verdict failure; logs it.

    The caller gets a sentence and a reference. The operator gets the exception, its type and the
    traceback under that same reference. Withholding internals is only acceptable because the reference
    makes them findable — a test asserts the reference actually reaches the log.

    `detail` is deliberately a plain STRING on these paths. Core's direct-upload consumer interpolates
    `detail` straight into the user's toast (`crud.js:341`), so an object renders there as
    `[object Object]` — a live defect this lane found and recorded. The machine-readable half is the
    STATUS CODE, which every consumer already reads; the human half is the sentence. Neither needs the
    other to be fixed first. WITHIN one status (four different 400s), the typed half is the
    `attribution` token returned here, which `failure_http_exception` puts on the wire as
    `X-Failure-Attribution` -- the same token the log line carries, so there is one vocabulary.
    """
    reference = uuid.uuid4().hex[:12]
    name = filename or "the uploaded file"
    if _is_pandoc_missing(error):
        # FILES-01 F2 -- restore the actionable answer the outer handlers can no longer produce.
        # An operator can fix this; "the cause is not established" told nobody anything.
        logger.error(
            "File processing failed [reference=%s] [file=%s] [attribution=%s] [type=%s]: %s\nTraceback: %s",
            reference,
            name,
            "service:pandoc_not_installed",
            type(error).__name__,
            error,
            traceback.format_exc(),
        )
        return (
            status.HTTP_400_BAD_REQUEST,
            f"{ERROR_MESSAGES.PANDOC_NOT_INSTALLED} Reference: {reference}.",
            "service:pandoc_not_installed",
            reference,
        )
    if _is_libreoffice_missing(error):
        # Same repair as pandoc's, for the same reason: permanent until an operator acts, so it
        # must not be a retryable 503. The message names the format family and the action, because
        # "the cause is not established" told a caller holding a .ppt nothing at all.
        logger.error(
            "File processing failed [reference=%s] [file=%s] [attribution=%s] [type=%s]: %s\nTraceback: %s",
            reference,
            name,
            "service:libreoffice_not_installed",
            type(error).__name__,
            error,
            traceback.format_exc(),
        )
        return (
            status.HTTP_400_BAD_REQUEST,
            # DELIBERATELY NOT A LIST OF EXTENSIONS. The first version said "a legacy Office
            # format (.doc, .xls, .ppt) and this service cannot read one", and measurement
            # showed that to be false for `.xls`: a genuine BIFF8 workbook parses with NO
            # LibreOffice installed (200, rows stored). `.doc` was never tested, so it is not
            # claimed either. The enumeration was never load-bearing -- this branch fires on the
            # soffice error whatever raised it -- so dropping it removes a false claim without
            # weakening either action.
            f"'{name}' could not be read: it is in an older Office format that needs LibreOffice, "
            f"which is not installed on this server. Re-saving it in the current format "
            f"(.docx, .xlsx, .pptx) will work today; installing LibreOffice is the operator fix. "
            f"Retrying this upload unchanged will not help. Reference: {reference}.",
            "service:libreoffice_not_installed",
            reference,
        )
    if _is_name_too_long(error):
        # SP-01.15 -- we know exactly what is wrong here, so say it instead of "cause not established".
        logger.error(
            "File processing failed [reference=%s] [file=%s] [attribution=%s] [type=%s]: %s\nTraceback: %s",
            reference,
            name,
            "content:name_too_long",
            type(error).__name__,
            error,
            traceback.format_exc(),
        )
        return (
            status.HTTP_400_BAD_REQUEST,
            f"'{name}' could not be saved because the file name is too long. Shorten it and upload "
            f"again. Reference: {reference}.",
            "content:name_too_long",
            reference,
        )
    service = is_service_fault(error)
    if service:
        status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        message = (
            f"'{name}' could not be processed because of a problem on our side, "
            f"not with your file. It is safe to try again. Reference: {reference}."
        )
    else:
        status_code = status.HTTP_400_BAD_REQUEST
        message = (
            f"'{name}' could not be read. The cause is not established \u2014 it may be the file "
            f"or this service. Reference: {reference}."
        )
    logger.error(
        "File processing failed [reference=%s] [file=%s] [attribution=%s] [type=%s]: %s\nTraceback: %s",
        reference,
        name,
        "service" if service else "undetermined",
        type(error).__name__,
        error,
        traceback.format_exc(),
    )
    return status_code, message, ("service" if service else "undetermined"), reference


async def load_file_content(
    filename: str, content_type: str, file_path: str, executor,
    still_wanted: "Optional[StillWanted]" = None,
) -> tuple:
    """Load file content using appropriate loader.

    A loader that reaches a terminal verdict about the file (KI-02 SP-01.5:
    password-protected, damaged container) raises `DocumentVerdictError`, which
    is translated here into a 422 carrying BOTH the machine-readable verdict and
    a sentence the uploader can act on. This is the single seam every embed/text
    route loads through, and each of those routes re-raises `HTTPException`
    unchanged, so the honest answer reaches the caller instead of collapsing into
    the generic "Error during file processing: ..." 400. The verdict is raised
    during loading, before any `add_documents` call, so nothing is stored.
    """
    loader = None
    # Bounded local OCR for scanned PDF pages (FILES-01). `stop` is the cancellation
    # half: `run_in_executor` cancels the FUTURE when the caller goes away, but the
    # worker THREAD keeps running -- so without this a disconnected client leaves a
    # 50-page OCR burning CPU for nobody. The loader checks this flag between pages.
    #
    # `OcrCancelled` IS handled below, and that is a reversal worth stating. An earlier
    # version had no handler because the flag was set only in the CancelledError branch,
    # which re-raises at once, so nobody was left awaiting the future. F04B added the
    # disconnect watcher, which sets the flag WHILE this coroutine is still awaiting --
    # measured: the loader then raises OcrCancelled through the route's generic handler,
    # logged as "File processing failed ... attribution=undetermined", an error that
    # blames nothing for a caller who simply left. It is answered as the same 499 F04 uses.
    stop = threading.Event()
    try:
        loader, known_type, file_ext = get_loader(
            filename,
            content_type,
            file_path,
            ocr_budget=OcrBudget(should_stop=stop.is_set),
            # Unconfigured by default: `ExtractionBudget` with both bounds at 0 is a no-op,
            # so this call costs and behaves exactly as before until an operator sets a limit.
            extraction_budget=ExtractionBudget(),
        )
        loop = asyncio.get_running_loop()
        # F04B: a departed caller must stop the OCR too. The CancelledError branch below
        # never runs for a disconnect -- Starlette does not cancel the handler (measured
        # for F04) -- so without this a 12-page scan was OCR'd to the last page, 15 s after
        # the client had left. Polls the request's shared disconnect probe and trips the
        # same `stop` flag the loader already checks between pages.
        stop_watch = None
        if still_wanted is not None:

            async def _stop_when_caller_leaves():
                while not stop.is_set():
                    if not await still_wanted():
                        logger.info("Caller left during extraction of %s; stopping OCR", filename)
                        stop.set()
                        return
                    await asyncio.sleep(0.25)

            stop_watch = asyncio.create_task(_stop_when_caller_leaves())
        try:
            data = await loop.run_in_executor(executor, lambda: list(loader.lazy_load()))
        except asyncio.CancelledError:
            stop.set()
            raise
        except OcrCancelled as cancelled:
            logger.info("Extraction of %s stopped: the caller left; nothing stored", filename)
            raise HTTPException(
                status_code=CALLER_GONE_STATUS,
                detail={
                    "message": "The caller stopped waiting while the file was being read; "
                    "nothing from this request was kept.",
                    "stage": "during extraction",
                    "rows_removed": 0,
                },
            ) from cancelled
        finally:
            if stop_watch is not None:
                stop_watch.cancel()
        return data, known_type, file_ext
    except DocumentVerdictError as verdict_error:
        logger.warning(
            "Terminal verdict for %s [verdict=%s]: %s",
            filename,
            verdict_error.verdict,
            verdict_error,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "message": f"'{filename or 'uploaded file'}': {verdict_error}",
                "extraction": {
                    "status": "unsupported",
                    "verdict": verdict_error.verdict,
                    "locator_kind": "none",
                    "units_total": 0,
                    "units_extracted": 0,
                    "units_empty": 0,
                    "units_image_only": 0,
                    "empty_locators": [],
                    "reasons": [
                        {"locator": None, "reason": verdict_error.verdict}
                    ],
                },
            },
        ) from verdict_error
    except HTTPException:
        # Already an honest, deliberate answer (e.g. raised by `get_loader`). Never re-wrap it.
        raise
    except Exception as error:
        # KI-02 SP-01.10 — anything that is not a terminal verdict about the FILE. The uploader is never
        # told their file is bad on the strength of an exception we have not classified, and never
        # receives `str(error)`.
        raise failure_http_exception(error, filename) from error
    finally:
        # Clean up temporary UTF-8 file if it was created for encoding conversion
        if loader is not None:
            cleanup_temp_encoding_file(loader)


def extract_text_from_documents(documents: List[Document], file_ext: str) -> str:
    """Extract text content from loaded documents."""
    text_content = ""
    if documents:
        for doc in documents:
            if hasattr(doc, "page_content"):
                # Clean text if it's a PDF
                if file_ext == "pdf":
                    text_content += clean_text(doc.page_content) + "\n"
                else:
                    text_content += doc.page_content + "\n"

    # Remove trailing newline
    return text_content.rstrip("\n")


async def cleanup_temp_file_async(file_path: str) -> None:
    """Clean up temporary file asynchronously."""
    try:
        await aiofiles.os.remove(file_path)
    except Exception as e:
        logger.error(
            "Failed to remove temporary file | Path: %s | Error: %s | Traceback: %s",
            file_path,
            str(e),
            traceback.format_exc(),
        )


@router.get("/ids")
async def get_all_ids(request: Request):
    """File identifiers the CALLER may see. Previously: every identifier in the store.

    Measured on the wire before this change -- tenant B calls /ids and receives tenant A's
    `acme-merger-2026-confidential`. The route asserted the `read` ACTION and then ran a
    query with no entity predicate, so a valid token for any tenant returned a complete
    list of every file the service held.

    A file identifier is not page content, and it is not nothing either: it is the
    argument every other route takes, it is frequently the customer's own document id or
    filename, and the full list is a map of what another tenant holds. The sibling routes
    `GET /documents` and `/documents/{id}/context` already keep only rows whose `user_id`
    is within the entitlement; this route was the one that did not.
    """
    ent = _require_action(request, "read")
    try:
        if not hasattr(vector_store, "get_ids_for_entities"):
            # FAIL CLOSED. The alternative -- falling back to the unscoped list -- is the
            # exact disclosure this change exists to stop, and it would be invisible
            # because the response shape is identical.
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail=(
                    "This vector store cannot scope identifiers to the caller, so no "
                    "identifiers are returned."
                ),
            )
        if isinstance(vector_store, AsyncPgVector):
            ids = await vector_store.get_ids_for_entities(
                ent["entity_ids"], executor=request.app.state.thread_pool
            )
        else:
            ids = vector_store.get_ids_for_entities(ent["entity_ids"])

        return list(set(ids))
    except HTTPException as http_exc:
        logger.error(
            "HTTP Exception in get_all_ids | Status: %d | Detail: %s",
            http_exc.status_code,
            http_exc.detail,
        )
        raise http_exc
    except Exception as e:
        # The exception text stays in the LOG, never in the response. `str(e)` here was
        # handing the caller internal class and ORM attribute names, and on a database
        # fault it would carry connection or schema details -- the same disclosure shape
        # repaired for PyJWT's own diagnoses in the SEPARATE branch #35, which is NOT in
        # this branch's base -- independent review correctly pointed out that the earlier
        # wording here read as though that repair were already present in this tree. It is
        # the same shape and a different change. The reference ties the caller's report to
        # this log line without telling them anything about the service.
        reference = uuid.uuid4().hex[:12]
        logger.error(
            "Failed to list ids [reference=%s] | Error: %s | Traceback: %s",
            reference,
            str(e),
            traceback.format_exc(),
        )
        raise HTTPException(
            status_code=500,
            detail=(
                "The identifier list could not be produced. Quote reference "
                f"{reference} to an operator."
            ),
        )


@router.get("/health")
async def health_check():
    # A FastAPI route that RETURNS a (body, status) tuple does not send that status. The tuple is
    # serialised as the body, so the caller receives `200 [{"status":"DOWN"},503]` -- a JSON ARRAY,
    # HTTP 200, on the path that exists to say the service is unwell. Measured on the wire at
    # 36d4fb6, not inferred: every DOWN answer this service has ever given has been an HTTP 200.
    #
    # Two things fail at once and both matter:
    #   - anything reading the STATUS CODE (a load balancer, an orchestrator, a probe) is told the
    #     service is healthy while its vector store is unreachable -- failure wearing success's
    #     clothes, which is the one shape this lane exists to remove;
    #   - anything reading the BODY gets an array, so `body.status` is undefined and a consumer's
    #     own "is it up" check silently answers no-to-everything.
    #
    # `JSONResponse` sends the status. The body stays an object with the same `status` key and the
    # same two values, so a caller that was reading `status` correctly on the UP path is unaffected.
    try:
        if await is_health_ok():
            # `build` is additive: `status` keeps its exact existing value and meaning, so a
            # caller that only reads `status` is unaffected. It is here because this is the route
            # that actually answers in the deployed app, and a health check that cannot say WHICH
            # build is healthy leaves the only question a deployment receipt needs unanswerable.
            # `keyword_search` is additive too (F-HYBRID-HEALTH): the keyword arm fails per query
            # into a dense-only answer, so without this an operator never learns it is gone.
            # It never flips `status` -- dense retrieval still serves.
            return {
                "status": "UP",
                "build": build_summary(),
                "keyword_search": await keyword_search_health(),
            }
        logger.error("Health check failed")
        return JSONResponse(status_code=503, content={"status": "DOWN"})
    except Exception as e:
        logger.error(
            "Error during health check | Error: %s | Traceback: %s",
            str(e),
            traceback.format_exc(),
        )
        # `str(e)` is NOT echoed. /health is reachable WITHOUT a token -- the fail-closed identity
        # middleware exempts it -- so whatever this returns is unauthenticated output, and asyncpg
        # exceptions carry host names, ports and database names. The operator already has the whole
        # exception and its traceback in the log line above; the wire gets the verdict only. Same
        # fix this lane already made on /text (#26), applied to the one route that has no token in
        # front of it.
        return JSONResponse(status_code=503, content={"status": "DOWN"})


@router.get("/documents", response_model=list[DocumentResponse])
async def get_documents_by_ids(request: Request, ids: list[str] = Query(...)):
    ent = _require_action(request, "read")
    try:
        if isinstance(vector_store, AsyncPgVector):
            documents = await vector_store.get_documents_by_ids(
                ids, executor=request.app.state.thread_pool
            )
        else:
            documents = vector_store.get_documents_by_ids(ids)

        # Entitlement filter (D-KSPT-1): a document is only visible if its
        # owning entity (user_id) is within the token entitlement. Ids outside
        # the entitlement are treated as not found and never disclosed.
        documents = [
            d for d in documents if d.metadata.get("user_id") in ent["entity_ids"]
        ]
        authorized_ids = {d.metadata.get("file_id") for d in documents}
        if not all(id in authorized_ids for id in ids):
            raise HTTPException(status_code=404, detail="One or more IDs not found")

        # Ensure documents list is not empty
        if not documents:
            raise HTTPException(
                status_code=404, detail="No documents found for the given IDs"
            )

        # R2 redaction (RV-197 F1(a)): every exit that serves metadata must strip a raw quarantined
        # link, exactly as the query seam (`_on_the_wire`) does -- previously only /query* did, so a
        # LEGACY raw-string row was served verbatim here. Applied AFTER the entitlement filter and
        # WITHOUT mutating the stored ORM metadata (`_redacted_metadata` copies only when it redacts),
        # so a same-tenant read is never turned into a 404 and the raw URL never leaves the process.
        return [
            DocumentResponse(
                page_content=d.page_content,
                metadata=_redacted_metadata(getattr(d, "metadata", None) or {}),
            )
            for d in documents
        ]
    except HTTPException as http_exc:
        logger.error(
            "HTTP Exception in get_documents_by_ids | Status: %d | Detail: %s",
            http_exc.status_code,
            http_exc.detail,
        )
        raise http_exc
    except Exception as e:
        raise client_safe_error(e, f"Error getting documents by IDs | IDs: {ids}")


#: The producers a delete may be narrowed to. These are the exact values the PDF loader
#: writes into `text_source` on every stored chunk; they are a CONTRACT SURFACE that Core
#: reads at retrieval time, so renaming one silently breaks a consumer.
_DELETABLE_TEXT_SOURCES = frozenset({"native", "ocr"})


async def _hold_file_locks(
    file_ids: Optional[List[str]], still_wanted: "Optional[StillWanted]"
) -> AsyncExitStack:
    """Hold the write lock of every named file_id (F02B), in SORTED order so two
    multi-file deletes can never wait on each other in a cycle. The caller closes the
    returned stack when done. Nothing has been deleted if this raises: a 499 when the
    caller left while waiting, a 409 when another write outlasted the wait."""

    async def _stop_waiting():
        await _stop_if_caller_gone(still_wanted, "waiting for a write of this file")

    stack = AsyncExitStack()
    try:
        for file_id in sorted(set(file_ids or [])):
            await stack.enter_async_context(
                file_write_lock.hold(
                    file_id, stop_waiting=_stop_waiting,
                    max_wait=FILE_WRITE_LOCK_WAIT_SECONDS,
                )
            )
    except CallerGone as gone:
        await stack.aclose()
        raise HTTPException(
            status_code=CALLER_GONE_STATUS,
            detail={"message": "The caller stopped waiting; nothing was deleted.",
                    "stage": gone.stage},
        ) from gone
    except FileWriteBusy as busy:
        await stack.aclose()
        raise HTTPException(
            status_code=FILE_BUSY_STATUS,
            detail=(
                f"A write of file {busy.file_id!r} was still in progress after "
                f"{busy.waited:.0f}s; nothing was deleted. Retry once it has finished."
            ),
        ) from busy
    except BaseException:
        await stack.aclose()
        raise
    return stack


@router.delete("/documents")
async def delete_documents(
    body: DeleteDocumentsBody,
    request: Request,
):
    document_ids = body.file_ids
    user_id = body.entity_id
    document_origin_type = body.document_origin_type
    subscription_id = body.subscription_id
    # FILES-01: when set, only the rows written by this producer are removed and the
    # file itself survives. Validated against a closed set rather than passed through,
    # because every filter in the delete path NARROWS: a value that reached the SQL
    # unmatched would delete nothing, but a value that got DROPPED on the way would
    # delete the whole file. A typo must be a refusal, never a wider delete.
    text_source = body.text_source
    if text_source is not None and text_source not in _DELETABLE_TEXT_SOURCES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "message": (
                    f"Unknown text_source '{text_source}'. Expected one of: "
                    f"{', '.join(sorted(_DELETABLE_TEXT_SOURCES))}. Nothing was deleted."
                )
            },
        )

    # Entitlement (D-KSPT-1): delete is scoped to an authorized entity. The
    # caller-supplied entity_id is only a filter; it must be within the token
    # entitlement and the token must grant the delete action. We never delete by
    # file id alone (which would cross entities).
    ent = _require_action(request, "delete")
    if user_id is None or str(user_id) not in ent["entity_ids"]:
        raise HTTPException(
            status_code=403, detail="Not authorized for the requested entity"
        )

    # F02B: take each file's write lock before touching its rows. Measured 2026-09-21:
    # a delete that landed between two batches of an in-flight upload removed batch 1,
    # the upload then wrote batches 2..7, and BOTH calls answered success -- leaving a
    # partial document (6 of 7 chunks) that neither caller knew about. Waiting for the
    # upload makes the delete apply to the whole file it finished writing.
    #
    # F-BULK-DELETE-LOCK: with NO file_ids this is a bulk purge of the entity, and the lock
    # set used to be that empty list -- so the purge locked nothing and reopened the exact
    # race F02B closed (reproduced: purge mid-upload, both 200, the file survived without
    # its first batch). Resolve the purge to the entity's file_ids first, lock THOSE, and
    # delete exactly the locked set, never the open entity filter. A file whose first batch
    # had not landed when the purge resolved is left whole, ordered after the purge. Only
    # the pgvector store is resolved here: the other store's lookup is not entity-scoped
    # (F-MONGO-DELETE-SCOPE) and its path is left as it was.
    origin_type_value = document_origin_type.value if document_origin_type else None
    bulk_purge = not document_ids
    if bulk_purge and isinstance(vector_store, AsyncPgVector):
        document_ids = sorted(set(await vector_store.get_filtered_ids(
            [],
            user_id=user_id,
            document_origin_type=origin_type_value,
            subscription_id=subscription_id,
            executor=request.app.state.thread_pool,
        )))
    file_locks = await _hold_file_locks(document_ids, caller_still_waiting(request))

    try:
        logger.info(
            "[delete_documents] request [user_id=%s][file_ids=%s][document_origin_type=%s][subscription_id=%s]",
            user_id, document_ids, origin_type_value, subscription_id,
        )
        if isinstance(vector_store, AsyncPgVector):
            existing_ids = await vector_store.get_filtered_ids(
                document_ids,
                user_id=user_id,
                document_origin_type=origin_type_value,
                subscription_id=subscription_id,
                executor=request.app.state.thread_pool,
            )
            # A resolved purge that found nothing must not fall through to ids=[] -- that
            # is the open entity filter, which could halve a file that started writing
            # after the resolve.
            if document_ids:
                await vector_store.delete(
                    ids=document_ids,
                    user_id=user_id,
                    document_origin_type=origin_type_value,
                    subscription_id=subscription_id,
                    text_source=text_source,
                    executor=request.app.state.thread_pool,
                )
        else:
            existing_ids = vector_store.get_filtered_ids(document_ids)
            if text_source is not None:
                # Only the pgvector store can narrow a delete by producer. Refusing is
                # the only honest answer for the others: silently deleting the whole
                # file would destroy exactly the text the caller asked to keep.
                raise HTTPException(
                    status_code=status.HTTP_501_NOT_IMPLEMENTED,
                    detail={
                        "message": (
                            "Deleting by text_source is only supported on the pgvector "
                            "store. Nothing was deleted."
                        )
                    },
                )
            vector_store.delete(ids=document_ids)

        if not bulk_purge:
            if not all(id in existing_ids for id in document_ids):
                raise HTTPException(status_code=404, detail="One or more IDs not found")
        else:
            document_ids = list(set(existing_ids))

        logger.info(
            "[delete_documents] matched [existing_ids=%d][to_delete=%d]",
            len(existing_ids), len(document_ids),
        )

        # Delete cached summaries for the removed files. This runs for a text_source
        # delete too, and deliberately: a summary built from text that has just been
        # superseded is stale, and a stale summary presented as current is worse than
        # no summary. It is regenerated on next use.
        if VECTOR_DB_TYPE == VectorDBType.PGVECTOR:
            try:
                await delete_summaries_by_file_ids(document_ids, user_id=user_id)
            except Exception as summary_err:
                logger.warning(
                    "Failed to delete summaries for file_ids %s: %s",
                    document_ids,
                    summary_err,
                )

        file_count = len(document_ids)
        if text_source is not None:
            # NOT "deleted successfully": the file still exists and still has its other
            # rows. Saying otherwise would be the same shape of dishonest success this
            # service has spent the whole lane removing.
            return {
                "message": (
                    f"Removed the '{text_source}' rows for {file_count} "
                    f"file{'s' if file_count > 1 else ''}. The file"
                    f"{'s' if file_count > 1 else ''} and any rows from other sources "
                    f"remain."
                ),
                "text_source": text_source,
            }
        return {
            "message": f"Documents for {file_count} file{'s' if file_count > 1 else ''} deleted successfully"
        }
    except HTTPException as http_exc:
        logger.error(
            "HTTP Exception in delete_documents | Status: %d | Detail: %s",
            http_exc.status_code,
            http_exc.detail,
        )
        raise http_exc
    except Exception as e:
        raise client_safe_error(e, f"Failed to delete documents | IDs: {document_ids}")
    finally:
        await file_locks.aclose()


# The embedding function is wrapped with the Redis cache in app.config, so
# embed_query transparently caches results.
# It blocks on the cache and the provider, so an async route calls it through
# asyncio.to_thread: on the event loop, every other request would wait for it.
def get_cached_query_embedding(query: str):
    return vector_store.embedding_function.embed_query(query)


def _to_langchain_filter(filters: dict) -> dict:
    """Convert a plain {key: value} filter into LangChain PGVector syntax.

    Every value becomes {"$in": [...]}, a scalar as a list of one. LangChain renders "$eq" as
    jsonb_path_match(), which no index can serve, and "$in" as cmetadata->>'key' IN (...), which the
    expression indexes on file_id and user_id do serve. None values are dropped.
    """
    lc_filter: dict = {}
    for key, value in filters.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple, set)):
            lc_filter[key] = {"$in": list(value)}
        else:
            lc_filter[key] = {"$in": [value]}
    return lc_filter


def _dense_kind(store) -> Optional[str]:
    """What a DENSE search on this store returns as its score -- declared only when KNOWN.

    pgvector returns a DISTANCE for its configured strategy; only COSINE is declared, because
    the consumer's calibration (relevance = 1 - distance, its 0.45 floor) is cosine-shaped and
    a euclidean or inner-product number is not that. Atlas returns MongoDB's
    `vectorSearchScore`, a similarity. Anything else -- including every fake store a test
    installs -- is UNKNOWN (None), never a guess.
    """
    if isinstance(store, AtlasMongoVector):
        return VECTOR_SEARCH_SCORE
    if isinstance(store, PGVector) and getattr(store, "_distance_strategy", None) == DistanceStrategy.COSINE:
        return COSINE_DISTANCE
    return None


async def _hybrid_or_dense_search(
    request: Request,
    query: str,
    embedding,
    k: int,
    filters: dict,
):
    """Retrieve chunks for a query, using hybrid (dense + keyword) search when
    enabled and falling back to dense-only otherwise or on keyword failure.

    `filters` is a plain {key: value} dict (e.g. {"file_id": ..., "user_id": ...});
    list values are supported (matched with IN/ANY semantics). Returns a list of
    (Document, score) tuples, ordered best-first, as a `ScoredHits` that declares what
    the scores mean for the branch that ACTUALLY ran -- so the keyword-failure fallback
    declares the dense kind, not RRF.
    """
    lc_filter = _to_langchain_filter(filters)

    if not isinstance(vector_store, AsyncPgVector):
        logger.info(
            "[retrieve] mode=dense-only (sync vector store) | k=%d | filters=%s | query=%r",
            k, filters, query,
        )
        results = vector_store.similarity_search_with_score_by_vector(
            embedding, k=k, filter=lc_filter
        )
        logger.info("[retrieve] dense-only returned %d documents", len(results))
        return ScoredHits(results, _dense_kind(vector_store))

    dense_coro = vector_store.asimilarity_search_with_score_by_vector(
        embedding,
        k=k,
        filter=lc_filter,
        executor=request.app.state.thread_pool,
    )

    if not HYBRID_SEARCH_ENABLED:
        logger.info(
            "[retrieve] mode=dense-only (HYBRID_SEARCH_ENABLED=false) | k=%d | filters=%s | query=%r",
            k, filters, query,
        )
        results = await dense_coro
        logger.info("[retrieve] dense-only returned %d documents", len(results))
        return ScoredHits(results, _dense_kind(vector_store))

    logger.info(
        "[retrieve] mode=hybrid (dense + keyword) | k=%d | filters=%s | query=%r",
        k, filters, query,
    )

    # Run dense + keyword search concurrently. return_exceptions lets us salvage
    # the dense results if the keyword path fails (e.g. the document_tsv column /
    # GIN index from tempo migration 10081 has not been applied yet).
    dense_results, keyword_results = await asyncio.gather(
        dense_coro,
        keyword_search(query, k=k, filters=filters),
        return_exceptions=True,
    )

    if isinstance(dense_results, Exception):
        raise dense_results
    if isinstance(keyword_results, Exception):
        logger.warning(
            "[retrieve] keyword search failed; falling back to dense-only "
            "(dense=%d documents): %s",
            len(dense_results), keyword_results,
        )
        # The configuration says hybrid; what RAN is dense. Declare what ran.
        return ScoredHits(dense_results, _dense_kind(vector_store))

    # Intermediate results, before fusion.
    logger.info(
        "[retrieve] intermediate: dense=%d documents, keyword=%d documents",
        len(dense_results), len(keyword_results),
    )
    logger.debug(
        "[retrieve] dense scores (distance, lower=better): %s",
        [round(score, 4) for _doc, score in dense_results],
    )
    logger.debug(
        "[retrieve] keyword scores (ts_rank_cd, higher=better): %s",
        [round(score, 4) for _doc, score in keyword_results],
    )

    fused = reciprocal_rank_fusion([dense_results, keyword_results], k=k)
    logger.info(
        "[retrieve] fused (RRF) -> %d documents returned (from %d dense + %d keyword)",
        len(fused), len(dense_results), len(keyword_results),
    )
    return ScoredHits(fused, RRF)


def _cohere_rerank_enabled(args: Optional[dict]) -> bool:
    """Per-request rerank gate (VI-535).

    Reranking requires the deployment capability (RERANK_ENABLED). When callers pass
    a `cohere` flag in args (knowledge queries), it overrides on a per-request basis;
    when absent (e.g. file_id queries), the deployment default applies.
    """
    if not RERANK_ENABLED:
        return False
    if args is not None and "cohere" in args:
        return bool(args["cohere"])
    return True


async def _retrieve_documents(
    request: Request,
    query: str,
    embedding,
    k: int,
    filters: dict,
    args: Optional[dict] = None,
):
    """Full retrieval pipeline: hybrid/dense search + optional cross-encoder rerank.

    When reranking is available (VI-438) and enabled for the request (VI-535), a
    larger candidate pool is fetched from hybrid search (RERANK_CANDIDATES) and
    reranked against the question down to min(k, RERANK_TOP_N). Otherwise the
    hybrid/dense top-k is returned directly.
    Returns a list of (Document, score) tuples, ordered best-first.
    """
    if not _cohere_rerank_enabled(args):
        return await _hybrid_or_dense_search(request, query, embedding, k, filters)

    fetch_k = max(RERANK_CANDIDATES, k)
    top_n = min(k, RERANK_TOP_N)
    logger.info(
        "[retrieve] reranking enabled | fetching %d candidates, returning top %d",
        fetch_k, top_n,
    )

    candidates = await _hybrid_or_dense_search(request, query, embedding, fetch_k, filters)
    return await rerank(query, candidates, top_n=top_n)


def _authorized_only(documents, entity_ids):
    """Defensive entitlement post-filter shared by every query route (D-KSPT-1).

    Keeps only (Document, score) pairs whose owning entity (`user_id`) is within the
    token entitlement. The retrieval arms already filter by user_id; this is defence in
    depth, so a filter dropped from any arm (dense, keyword, fused, reranked) can never
    put another entity's row on the wire. On correct data it is the identity.

    It rebuilds the list, so it carries the input's declared score kind across explicitly;
    dropping a pair never changes what the remaining scores mean.
    """
    return ScoredHits(
        [
            (doc, score)
            for (doc, score) in documents
            if doc.metadata.get("user_id") in entity_ids
        ],
        kind_of(documents),
    )


#: The key the stored-link backfill MOVES a refused `link` into
#: (C:/fswt/.coord/FILES-DEV/CARD-F-EMBED-LINK-BACKFILL-2026-09-24T113102Z.md, MUTATION). Its
#: PRESENCE is the quarantine marker -- the same predicate the card's own idempotency guard uses
#: (`NOT (cmetadata ? 'quarantined_link')`). Read here; rag_api ingestion never writes it (a bad
#: `link` is refused at write time, 422, before any store), so the only writer is the backfill.
QUARANTINED_LINK_KEY = "quarantined_link"
#: The separate reason key the backfill also writes; folded into the redacted marker's
#: `refusal_reason` on the wire.
QUARANTINED_REASON_KEY = "quarantined_reason"
_DEFAULT_QUARANTINE_REASON = "link_scheme_not_allowed"

LINK_STATE_PRESENT = "present"
LINK_STATE_QUARANTINED = "quarantined"
LINK_STATE_NONE = "none"


def _redact_quarantined_link(raw: str, reason: Optional[str] = None) -> dict:
    """The REDACTED form of a quarantined citation link (CARD-P2-01 S1, INTEGRATION decision (2)).

    A quarantined marker must NEVER carry the raw URL string -- at rest or on the wire. The raw
    value can hold credentials, a token in the query, or a `javascript:`/`data:` payload; the
    whole reason it was quarantined is that it is not to be trusted in front of a reader. So the
    marker keeps only what a consumer legitimately needs to describe and correlate it:

      scheme         the URL scheme, lower-cased (or None) -- WHY it was refused, at a glance
      host           the hostname ONLY (urlparse.hostname drops any userinfo/credentials and the
                     port), or None for a scheme with no host (javascript:, data:)
      refusal_reason the reason the backfill recorded, or the default
      sha256         hex digest of the raw value, so two rows carrying the same refused link can
                     be correlated WITHOUT the link ever being reconstructable from it

    Deterministic and total: any string in, a dict out, the raw never returned. `urlparse` on a
    hostile value cannot itself execute anything -- it only splits the string.
    """
    parsed = urlparse(raw or "")
    return {
        "scheme": (parsed.scheme or "").lower() or None,
        "host": parsed.hostname or None,
        "refusal_reason": reason or _DEFAULT_QUARANTINE_REASON,
        "sha256": hashlib.sha256((raw or "").encode("utf-8", "ignore")).hexdigest(),
    }


#: The EXACT key set of the canonical redacted marker. Only this shape is trusted to be safe at
#: rest; every other `quarantined_link` value is redacted (fail-CLOSED).
_REDACTED_MARKER_KEYS = frozenset({"scheme", "host", "refusal_reason", "sha256"})

#: VALUE-shape validators for the canonical marker (RV-197 re-review N1/N7; RV-197D N11 tightened
#: each field -- SHAPE alone is not enough). A dict can carry the canonical KEYS while its VALUES
#: hold content; checking the key set (or a loose shape) alone let that ride the wire. Every field
#: must match its shape or the whole object is treated as un-redacted and stripped (fail-CLOSED).
#: `\Z` (not `$`) anchors the END of the string: Python's `$` also matches just before a trailing
#: '\n', so `$` let "h.example\n" / "<64 hex>\n" / "http\n" pass as canonical -- `\Z` closes that.
_MARKER_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.\-]*\Z")   # a URL scheme, lower-cased
_MARKER_HOST_RE = re.compile(r"^[a-z0-9.\-]+\Z")           # a strict hostname: letters/digits/hyphen/dot -- no ':' (userinfo/IPv6), no whitespace/newline
_MARKER_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")         # a hex digest, exactly 64 chars
#: N11: the refusal_reason of a canonical marker is EXACTLY one of the typed refusal reasons this
#: module emits (exact case) -- never a free TOKEN and never a raw value. A lowercase-but-unknown
#: token (the old regex accepted any token) fails, and the marker is redacted. `_DEFAULT_QUARANTINE_REASON`
#: is one of these, so a freshly-redacted marker is itself canonical.
_KNOWN_REFUSAL_REASONS = frozenset({
    "link_scheme_not_allowed",
    "link_host_not_allowed",
    "link_malformed_authority",
})


def _is_canonical_redacted_marker(value) -> bool:
    """True iff `value` is EXACTLY the redacted object the redaction-aware backfill writes at rest:
    a dict whose keys are precisely {scheme, host, refusal_reason, sha256} AND whose VALUES each
    match their expected shape (RV-197 re-review N1/N7). A near-miss key set, an extra key, OR a
    canonical key set carrying a raw URL in any value is treated as un-redacted and stripped
    (fail-CLOSED). `scheme`/`host` may be None (a hostless scheme, e.g. javascript:/data:)."""
    if not (isinstance(value, dict) and frozenset(value.keys()) == _REDACTED_MARKER_KEYS):
        return False
    scheme, host = value["scheme"], value["host"]
    sha256, reason = value["sha256"], value["refusal_reason"]
    if not (scheme is None or (isinstance(scheme, str) and _MARKER_SCHEME_RE.match(scheme))):
        return False
    if not (host is None or (isinstance(host, str) and _MARKER_HOST_RE.match(host))):
        return False
    if not (isinstance(sha256, str) and _MARKER_SHA256_RE.match(sha256)):
        return False
    if reason not in _KNOWN_REFUSAL_REASONS:  # N11: exact typed reason, never a free token/raw value
        return False
    return True


def _redact_any_quarantined_link(raw, reason: Optional[str] = None) -> dict:
    """The redacted marker for ANY non-canonical `quarantined_link` value (RV-197 F1(b)).

    A `str` is parsed for its scheme/host exactly as before (`_redact_quarantined_link`; the raw
    never survives). Any OTHER shape ({"url": raw}, [raw], ...) cannot be parsed as a URL, so
    scheme/host are None and only a one-way digest of a stable serialization is kept -- the raw
    value, wherever it is nested, never leaves the process. Total: always returns the canonical
    {scheme, host, refusal_reason, sha256} object.
    """
    if isinstance(raw, str):
        return _redact_quarantined_link(raw, reason)
    return {
        "scheme": None,
        "host": None,
        "refusal_reason": reason or _DEFAULT_QUARANTINE_REASON,
        "sha256": hashlib.sha256(repr(raw).encode("utf-8", "ignore")).hexdigest(),
    }


def _redacted_metadata(metadata: dict) -> dict:
    """`metadata` with any quarantined link replaced by its redacted marker UNLESS it is ALREADY the
    canonical redacted object, so the raw URL never leaves the process (CARD-P2-01 S1, decision (2);
    RV-197 F1(b) hardened it to fail CLOSED).

    New rows are redacted AT REST (the backfill writes the {scheme,host,refusal_reason,sha256}
    object; see the card), so this is a no-op for them -- the canonical object passes through and
    `retrieved == stored`. FAIL-CLOSED: the earlier version redacted only a `str`, so a non-string
    non-canonical marker ({"url": raw}, [raw], a near-miss dict) rode the wire UNCHANGED. Now
    anything that is not EXACTLY the canonical object is redacted -- a legacy raw string AND any
    unexpected shape are both replaced. When there is nothing under quarantine the SAME dict is
    returned (no churn), so the equality tests that assert metadata is untouched still hold.
    """
    if QUARANTINED_LINK_KEY not in metadata:
        return metadata
    value = metadata.get(QUARANTINED_LINK_KEY)
    if _is_canonical_redacted_marker(value):
        # Already the redacted object at rest: nothing to strip, no churn.
        return metadata
    shaped = dict(metadata)
    shaped[QUARANTINED_LINK_KEY] = _redact_any_quarantined_link(
        value, metadata.get(QUARANTINED_REASON_KEY)
    )
    return shaped


def _link_state(metadata: dict) -> str:
    """'quarantined' | 'present' | 'none' for one stored chunk (CARD-P2-01 S1, part C).

    Before this, a consumer could not tell "this source never had a link" from "its link was
    quarantined by the backfill": both simply lack `link`. QUARANTINED WINS over a `link` that
    is somehow also present (not producible by the card's SQL, which removes `link` in the same
    statement): a row under quarantine is never reported as carrying a usable link. An empty
    `link` is `none` -- the write path never stores one (`_prepare_documents_sync`), and the
    backfill's dry-run treats '' as absent too.
    """
    if QUARANTINED_LINK_KEY in metadata:
        return LINK_STATE_QUARANTINED
    if metadata.get("link"):
        return LINK_STATE_PRESENT
    return LINK_STATE_NONE


def _on_the_wire(documents) -> list:
    """The `[document, score]` pairs a query route returns, each document declaring what the
    score means (`score_kind`, `score_direction`; P06-5 contract addendum 2) and whether its
    citation link is present, quarantined or absent (`link_state`; CARD-P2-01 S1).

    The ONE place every query route builds its response, so the three routes cannot disagree.
    The pair shape and the number are unchanged; the fields are additive and top-level on
    the document. `metadata` goes out exactly as stored EXCEPT that a raw quarantined link is
    redacted on emit (decision (2)) -- the raw URL never leaves the process, at rest or on the
    wire. An undeclared list (built outside the pipeline) goes out as null/null: UNKNOWN, stated
    rather than guessed.
    """
    kind = kind_of(documents)
    direction = DIRECTION.get(kind) if kind else None
    hits = []
    for (doc, score) in documents:
        stored = getattr(doc, "metadata", None) or {}
        hits.append(
            (
                QueryDocument(
                    id=getattr(doc, "id", None),
                    metadata=_redacted_metadata(stored),
                    page_content=doc.page_content,
                    type=getattr(doc, "type", None),
                    score_kind=kind,
                    score_direction=direction,
                    link_state=_link_state(stored),
                ),
                score,
            )
        )
    return hits


@router.post("/query", response_model=List[QueryHit])
async def query_embeddings_by_file_id(
    body: QueryRequestBody,
    request: Request,
):
    # Entitlement (D-KSPT-1): authority is the token entitlement. A caller-supplied
    # entity_id is only a filter and must be within the entitlement. Retrieval is
    # constrained to the authorized entity set, and results are defensively
    # re-filtered so a document owned by an unauthorized entity is never returned.
    ent = _require_action(request, "read")
    if body.entity_id is not None and str(body.entity_id) not in ent["entity_ids"]:
        raise HTTPException(
            status_code=403, detail="Not authorized for the requested entity"
        )
    user_filter = [body.entity_id] if body.entity_id else list(ent["entity_ids"])

    authorized_documents = []

    try:
        embedding = await asyncio.to_thread(get_cached_query_embedding, body.query)

        documents = await _retrieve_documents(
            request,
            body.query,
            embedding,
            body.k,
            {"file_id": body.file_id, "user_id": user_filter},
        )

        if not documents:
            return authorized_documents

        authorized_documents = _authorized_only(documents, ent["entity_ids"])
        if len(authorized_documents) != len(documents):
            logger.warning(
                "[query] filtered %d unauthorized document(s) out of %d for file_id=%s",
                len(documents) - len(authorized_documents),
                len(documents),
                body.file_id,
            )

        return _on_the_wire(authorized_documents)

    except HTTPException as http_exc:
        logger.error(
            "HTTP Exception in query_embeddings_by_file_id | Status: %d | Detail: %s",
            http_exc.status_code,
            http_exc.detail,
        )
        raise http_exc
    except Exception as e:
        raise client_safe_error(e, f"Error in query embeddings | File ID: {body.file_id}")


# response_model as on `/query` (#45, F-QC1): SIBLING ROUTE, MEASURED byte-identical.
# The non-empty wire of this route is byte-for-byte the same as `/query` -- same envelope
# `[[document, score], ...]`, same document keys `id`/`metadata`/`page_content`/`type`,
# same OPEN `metadata` dict -- so the model that describes `/query` describes this one, and
# publishing it here is the additive close of an asymmetry, not a redesign. `metadata` MUST
# stay open: FastAPI re-serialises through the model, so naming its keys would DELETE every
# locator (page/page_label/page_name/slide_number/row/...) a citation is built from while the
# diff read as purely additive. The empty result of all three query routes is now `[]` (200):
# `/query_multiple`'s former 404-on-empty was aligned to `[]` in a later PR (Core Q3 decision,
# CORE-TO-FILES-CONTRACT-ANSWERS-20260921.md -- zero Core call sites), so they agree on empty too.
@router.post("/query/{entity_id}", response_model=List[QueryHit])
async def query_embeddings_by_entity_id(
    entity_id: str,
    body: QueryByEntityBody,
    request: Request,
):
    # Entitlement (D-KSPT-1): the path entity_id is a filter; it must be within the
    # token entitlement and read must be granted. Results are defensively re-filtered to
    # the entitlement exactly as /query and /query_multiple do (F-ENTITLEMENT-FUSED).
    ent = _require_entity(request, "read", entity_id)
    logger.info(
        "[query_embeddings_by_entity_id] request [entity_id=%s][query=%r][k=%d][args=%s]",
        entity_id, body.query, body.k, body.args
    )
    try:
        embedding = await asyncio.to_thread(get_cached_query_embedding, body.query)

        documents = await _retrieve_documents(
            request,
            body.query,
            embedding,
            body.k,
            {"user_id": entity_id},
            body.args,
        )

        logger.info(
            "[query_embeddings_by_entity_id] results [entity_id=%s][documents_found=%d]",
            entity_id, len(documents),
        )

        if not documents:
            return []

        authorized_documents = _authorized_only(documents, ent["entity_ids"])
        if len(authorized_documents) != len(documents):
            logger.warning(
                "[query_embeddings_by_entity_id] filtered %d unauthorized document(s) out of %d for entity_id=%s",
                len(documents) - len(authorized_documents),
                len(documents),
                entity_id,
            )

        return _on_the_wire(authorized_documents)

    except HTTPException as http_exc:
        logger.error(
            "HTTP Exception in query_embeddings_by_entity_id | Status: %d | Detail: %s",
            http_exc.status_code,
            http_exc.detail,
        )
        raise http_exc
    except Exception as e:
        raise client_safe_error(e, f"Error in query by entity | Entity ID: {entity_id}")


#: HTTP 499 ("client closed request"). Nobody reads this response -- the caller has gone --
#: but it is what the access log records, so an abandoned write is distinguishable there
#: from a stored file (200) and from a failure the caller was told about (4xx/5xx).
CALLER_GONE_STATUS = 499


class CallerGone(Exception):
    """The HTTP caller stopped waiting before this request's rows were final.

    FILES-01 F04. Measured 2026-09-21 against a real uvicorn server, the real middleware
    stack and the real /embed route: a client that gave up at 0.8 s did NOT cancel the
    handler. The insert committed at 2.05 s and the route returned its success receipt to
    nobody; on the batched path every later batch kept inserting after the caller left.
    Core's /embed client times out at 120 s and reports the upload as failed -- so a
    document the uploader was told had FAILED became retrievable afterwards, and a retry
    of that "failed" upload wrote the same file a second time.

    Starlette does not cancel a handler when its client disconnects; it only reports it
    through `request.is_disconnected()`. So the write path asks, at each point where
    stopping is still possible, whether anyone is still waiting for the answer.
    """

    def __init__(self, stage: str):
        super().__init__(f"caller stopped waiting ({stage})")
        self.stage = stage


StillWanted = Callable[[], Awaitable[bool]]


def caller_still_waiting(request: Request) -> StillWanted:
    """The `still_wanted` probe for a route: True while the HTTP caller is connected.

    NOT `request.is_disconnected()`. That was the first implementation and it never fired:
    measured through this app's real stack, it answered "connected" at every check for 8 s
    after the client had gone. It polls `receive` inside an already-cancelled scope, and
    each BaseHTTPMiddleware layer (this app has two: LogMiddleware and the security
    middleware) routes `receive` through a task group whose exit is itself a checkpoint --
    so the cancellation always wins and the disconnect message is never returned.

    Instead a watcher task makes a BLOCKING `receive()`, the way a streaming response
    learns its client left. It starts on the first check, which every caller makes only
    after the request body has been read, so it can never consume the upload itself. Once
    the response is sent the middleware answers it with `http.disconnect` and it ends.

    If the watcher fails, the caller is treated as STILL WAITING: an unexplained error
    must not discard an upload that someone may be waiting for. It is logged.

    ONE probe per request, cached on `request.state`: extraction (F04B) and storage both
    ask, and two watchers would be two concurrent `receive()` calls on one connection."""
    cached = getattr(request.state, "caller_still_waiting", None)
    if cached is not None:
        return cached
    gone = asyncio.Event()
    watcher: Optional[asyncio.Task] = None

    async def _watch() -> None:
        try:
            # Bounded: after the body, the only message left is the disconnect. Anything
            # else repeating means this is not the server this code was measured against,
            # and the answer is then "unknown", which is treated as still waiting.
            for _ in range(64):
                message = await request.receive()
                if message.get("type") == "http.disconnect":
                    gone.set()
                    return
        except asyncio.CancelledError:
            raise
        except Exception as watch_error:  # noqa: BLE001 - see docstring: fail towards storing
            logger.warning("Disconnect watcher stopped without an answer: %r", watch_error)

    async def _still_waiting() -> bool:
        nonlocal watcher
        if watcher is None:
            watcher = asyncio.create_task(_watch())
            await asyncio.sleep(0)
        return not gone.is_set()

    request.state.caller_still_waiting = _still_waiting
    return _still_waiting


async def _stop_if_caller_gone(still_wanted: Optional[StillWanted], stage: str) -> None:
    if still_wanted is not None and not await still_wanted():
        raise CallerGone(stage)


async def _process_documents_async_pipeline(
    documents: List[Document],
    file_id: str,
    vector_store: "AsyncPgVector",
    executor: "ThreadPoolExecutor",
    protected_row_uuids: Optional[List[str]] = None,
    still_wanted: Optional[StillWanted] = None,
) -> List[str]:
    """
    Process documents using async producer-consumer pattern for batched embedding and insertion.

    Args:
        documents: List of Document objects to process
        file_id: Unique identifier for the file being processed
        vector_store: AsyncPgVector instance for document storage
        executor: ThreadPoolExecutor for concurrent operations

    Returns:
        List of document IDs that were successfully inserted
    """
    total_chunks = len(documents)
    if total_chunks == 0:
        return []

    # Create queues for producer-consumer pattern
    # embedding_queue is bounded to limit document data held in memory.
    # results_queue is unbounded — it holds only small UUID lists, and the
    # drain loop runs after gather(), so bounding it would deadlock when
    # num_batches > maxsize.
    embedding_queue = asyncio.Queue(maxsize=EMBEDDING_MAX_QUEUE_SIZE)
    results_queue = asyncio.Queue()
    all_ids = []

    num_batches = calculate_num_batches(total_chunks, EMBEDDING_BATCH_SIZE)

    logger.info(
        "Starting async pipeline for file %s: %d chunks with %d batch size",
        file_id,
        total_chunks,
        EMBEDDING_BATCH_SIZE,
    )

    async def batch_producer():
        """Produce document batches and put them in the queue."""
        try:
            for batch_idx in range(num_batches):
                start_idx = batch_idx * EMBEDDING_BATCH_SIZE
                end_idx = min(start_idx + EMBEDDING_BATCH_SIZE, total_chunks)
                batch_documents = documents[start_idx:end_idx]
                batch_ids = [file_id] * len(batch_documents)

                logger.info(
                    "Generating embeddings for batch %d/%d: chunks %d-%d",
                    batch_idx + 1,
                    num_batches,
                    start_idx,
                    end_idx - 1,
                )

                # Put batch in queue for processing
                await embedding_queue.put(
                    (batch_documents, batch_ids, batch_idx + 1, num_batches)
                )
        except Exception as e:
            logger.error("Error in batch producer: %s", e)
            raise
        finally:
            # Always signal end of production
            await embedding_queue.put(None)

    async def embedding_consumer():
        """Consume batches from queue, embed and insert into database."""
        try:
            while True:
                item = await embedding_queue.get()
                if item is None:  # End signal
                    embedding_queue.task_done()
                    break

                batch_documents, batch_ids, batch_num, total_batches = item

                # F04: outside the per-batch try on purpose. That try records a failed
                # batch and CONTINUES to the next one; a departed caller must stop the
                # loop, so CallerGone has to reach the outer handler and end the consumer.
                await _stop_if_caller_gone(still_wanted, f"before batch {batch_num}")

                logger.info(
                    "Inserting batch %d/%d into database (%d chunks)",
                    batch_num,
                    total_batches,
                    len(batch_documents),
                )

                try:
                    # Insert batch into database
                    batch_result_ids = await vector_store.aadd_documents(
                        batch_documents, ids=batch_ids, executor=executor
                    )
                    await results_queue.put(batch_result_ids)
                except Exception as e:
                    logger.error(
                        "Error processing batch %d/%d: %s", batch_num, total_batches, e
                    )
                    await results_queue.put(e)  # Put exception object
                finally:
                    embedding_queue.task_done()

        except Exception as e:
            logger.error("Fatal error in embedding consumer: %s", e)
            await results_queue.put(e)
            raise

    producer_task = None
    consumer_task = None

    try:
        # Start producer and consumer concurrently
        producer_task = asyncio.create_task(batch_producer())
        consumer_task = asyncio.create_task(embedding_consumer())

        # Wait for both to complete
        await asyncio.gather(producer_task, consumer_task, return_exceptions=False)

        # Collect results from all batches
        for _ in range(num_batches):
            result = await results_queue.get()
            if isinstance(result, Exception):
                raise result
            all_ids.extend(result)

        logger.info(
            "Async pipeline completed for file %s: %d embeddings created",
            file_id,
            len(all_ids),
        )

        return all_ids

    except Exception as e:
        logger.error("Pipeline failed for file %s: %s", file_id, e)
        if consumer_task is not None or producer_task is not None:
            # if one of the tasks is still running, cancel it
            if consumer_task is not None and not consumer_task.done():
                consumer_task.cancel()
            if producer_task is not None and not producer_task.done():
                producer_task.cancel()

            # F04: the producer's `finally` puts an end marker on a BOUNDED queue. Once the
            # consumer has stopped nothing takes from it, so with the queue full that put
            # blocks forever and the gather below never returns -- measured: the request
            # never finished once a departed caller stopped the consumer with more batches
            # queued than EMBEDDING_MAX_QUEUE_SIZE (default 3). Keep the queue drained
            # until the producer has actually exited.
            while producer_task is not None and not producer_task.done():
                while not embedding_queue.empty():
                    embedding_queue.get_nowait()
                await asyncio.sleep(0)

            # Await cancelled tasks to ensure proper cleanup
            if consumer_task is None:
                await asyncio.gather(producer_task, return_exceptions=True)
            elif producer_task is None:
                await asyncio.gather(consumer_task, return_exceptions=True)
            else:
                await asyncio.gather(
                    consumer_task, producer_task, return_exceptions=True
                )

        # Attempt rollback only if we inserted something
        if all_ids:
            try:
                logger.warning("Performing rollback of file %s", file_id)
                if protected_row_uuids:
                    # A REPLACEMENT IS IN FLIGHT AND THE OLD VERSION IS STILL THE ONLY GOOD
                    # COPY. The plain rollback below deletes by custom_id, i.e. EVERY row for
                    # this file -- which here means the rows this call was supposed to
                    # supersede, not merely the ones it wrote. Independent review demonstrated
                    # it end to end: with the production default EMBEDDING_BATCH_SIZE=500, a
                    # failure on any batch after the first left the file with ZERO rows and
                    # answered 400, so a caller retrying only on 5xx would treat the document
                    # as done while the only good copy was gone.
                    #
                    # Roll back only what THIS call inserted: everything present now that was
                    # not present at capture.
                    protected = set(protected_row_uuids)
                    current = await vector_store.get_row_uuids(file_id, executor=executor)
                    inserted = [u for u in current if u not in protected]
                    await vector_store.delete_rows_by_uuid(inserted, executor=executor)
                    logger.info(
                        "Rollback completed for file %s: removed %d newly inserted row(s), "
                        "kept %d pre-existing", file_id, len(inserted), len(protected),
                    )
                else:
                    await vector_store.delete(ids=[file_id], executor=executor)
                    logger.info("Rollback completed for file %s", file_id)
            except Exception as cleanup_error:
                logger.error("Rollback failed for file %s: %s", file_id, cleanup_error)

        # Re-raise the original error
        raise


async def _process_documents_batched_sync(
    documents: List[Document],
    file_id: str,
    vector_store: "PgVector",
    executor: "ThreadPoolExecutor",
    protected_row_uuids: Optional[List[str]] = None,
    still_wanted: Optional[StillWanted] = None,
) -> List[str]:
    """
    Process documents in batches using synchronous vector store operations.

    Args:
        documents: List of Document objects to process
        file_id: Unique identifier for the file being processed
        vector_store: Synchronous PgVector instance for document storage
        executor: ThreadPoolExecutor for running sync operations

    Returns:
        List of document IDs that were successfully inserted
    """
    total_chunks = len(documents)
    if total_chunks == 0:
        return []

    all_ids = []
    num_batches = calculate_num_batches(total_chunks, EMBEDDING_BATCH_SIZE)

    logger.info(
        "Processing file %s with sync batching: %d batches of %d chunks each",
        file_id,
        num_batches,
        EMBEDDING_BATCH_SIZE,
    )

    loop = asyncio.get_running_loop()

    for batch_idx in range(num_batches):
        start_idx = batch_idx * EMBEDDING_BATCH_SIZE
        end_idx = min(start_idx + EMBEDDING_BATCH_SIZE, total_chunks)
        batch_documents = documents[start_idx:end_idx]
        batch_ids = [file_id] * len(batch_documents)

        logger.info(
            "Processing batch %d/%d: chunks %d-%d (%d chunks)",
            batch_idx + 1,
            num_batches,
            start_idx,
            end_idx - 1,
            len(batch_documents),
        )

        # F04: before the try, so a departed caller is not handled as a batch failure.
        # The rollback of what earlier batches wrote belongs to store_data_in_vector_db.
        await _stop_if_caller_gone(still_wanted, f"before batch {batch_idx + 1}")

        try:
            # Wrap sync call in executor to avoid blocking the event loop
            batch_result_ids = await loop.run_in_executor(
                executor,
                lambda docs=batch_documents, ids=batch_ids: vector_store.add_documents(
                    documents=docs, ids=ids
                ),
            )
            all_ids.extend(batch_result_ids)

        except Exception as batch_error:
            logger.error("Batch %d failed: %s", batch_idx + 1, batch_error)

            # Rollback entire file from vector store
            if (
                all_ids
            ):  # any batch succeeded (i.e., any chunks for this file were inserted)
                logger.warning("Rolling back file %s due to batch failure", file_id)
                try:
                    if protected_row_uuids:
                        # See the same guard in _process_documents_async_pipeline: under a
                        # replacement, a delete-by-file_id removes the version this call was
                        # superseding, which is still the only good copy while the new one
                        # has failed. Roll back only what THIS call inserted.
                        protected = set(protected_row_uuids)
                        current = await loop.run_in_executor(
                            executor, lambda: vector_store.get_row_uuids(file_id)
                        )
                        inserted = [u for u in current if u not in protected]
                        await loop.run_in_executor(
                            executor, lambda: vector_store.delete_rows_by_uuid(inserted)
                        )
                        logger.info(
                            "Rollback completed for file %s: removed %d newly inserted "
                            "row(s), kept %d pre-existing",
                            file_id, len(inserted), len(protected),
                        )
                    else:
                        await loop.run_in_executor(
                            executor, lambda: vector_store.delete(ids=[file_id])
                        )
                        logger.info("Rollback completed for file %s", file_id)
                except Exception as rollback_error:
                    logger.error(
                        "Rollback failed for file %s: %s", file_id, rollback_error
                    )

            raise batch_error

    return all_ids


def generate_digest(page_content: str) -> str:
    return hashlib.md5(page_content.encode("utf-8", "ignore")).hexdigest()


def _prepare_documents_sync(
    data: Iterable[Document],
    file_id: str,
    user_id: str,
    clean_content: bool,
    document_origin_type: str = DocumentOriginType.ORGANIC.value,
    filename: str = None,
    link: str = None,
    subscription_id: str = None,
    tenant_id: str = None,
    ingest_id: str = None,
) -> List[Document]:
    """
    Synchronous document preparation - runs in executor to avoid blocking event loop.
    Handles text splitting, cleaning, and metadata preparation.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    documents = text_splitter.split_documents(data)

    # If `clean_content` is True, clean the page_content of each document (remove null bytes)
    if clean_content:
        for doc in documents:
            doc.page_content = clean_text(doc.page_content)

    # Preparing documents with page content and metadata for insertion.
    #
    # ORDER IS LOAD-BEARING. The loader's metadata goes FIRST and this service's fields
    # go LAST, so the service always wins a collision. It used to be the other way round.
    #
    # The visible consequence was a wrong filename: `UnstructuredExcelLoader` writes its
    # own `filename` from the path it was handed -- our unique temp path -- so an XLSX
    # chunk carried `book_f8af9976fbc44873bd34c21c359c686b.xlsx` for a file uploaded as
    # `book.xlsx`, and a citation would have shown the user a name they never chose.
    # PPTX, PDF, CSV and DOCX kept the real one; spreadsheets were the single format that
    # did not, which is why it was easy to miss.
    #
    # The consequence that matters more was never visible: `file_id`, `user_id`,
    # `tenant_id`, `digest` and `document_origin_type` were equally overridable, and
    # `user_id`/`tenant_id` are the fields `/ids`, `GET /documents`,
    # `/documents/{id}/context`, `/query` and `get_ids_for_entities` all filter on. No
    # shipped loader emits those keys today -- checked, not assumed -- so nothing was
    # breached. What was wrong is that PARSER OUTPUT, derived from an uploaded file,
    # could take over an authorization field, and a dependency upgrade would have done it
    # silently. Identity is not something a document gets to assert about itself.
    #
    # Everything the loader contributes that we do NOT set -- the locator keys
    # (`page`, `page_label`, `slide_number`, `slide_title`, `page_name`, `page_number`,
    # `row`), `text_source`, `filetype`, `text_as_html` and the rest -- is preserved
    # exactly, because it comes first and nothing below collides with it.
    service_fields = lambda doc: {
        "file_id": file_id,
        "user_id": user_id,
        "digest": generate_digest(doc.page_content),
        "document_origin_type": document_origin_type,
        # Tenant tag (D-KSPT-1): stored on every embed path so a later
        # increment can filter by tenant. rag_api has no tenant column
        # today, so this lives in cmetadata.
        **({"tenant_id": tenant_id} if tenant_id else {}),
        **({"filename": filename} if filename else {}),
        **({"link": link} if link else {}),
        **({"subscription_id": subscription_id} if subscription_id else {}),
        # FILES-01 F03 / Core C05 (CORE-TO-FILES-CONTRACT-ANSWERS-20260921.md, Q1). One id
        # per write, on every chunk of it. A citation records the id it was taken from; if
        # the file is later replaced, the current rows carry a DIFFERENT id, so Core can say
        # "this source has changed since it was cited" instead of silently opening new text.
        # A service field, so it wins over anything a loader emits: a document must not be
        # able to assert which version it is. Absent on rows written before this existed,
        # and Core reads absent as UNKNOWN, never as unchanged.
        **({"ingest_id": ingest_id} if ingest_id else {}),
    }

    return [
        Document(
            page_content=doc.page_content,
            metadata={
                **(doc.metadata or {}),
                **service_fields(doc),
            },
        )
        for doc in documents
    ]


# Per-unit locator metadata keys, in detection precedence. Each loader emits at
# most ONE of these families -- PDF `page`, PPTX `slide_number`, XLSX elements
# `page_name`, CSV `row`, Markdown `section_index`, DOCX body `block_index` -- so
# the precedence only guards a defensive mixed-metadata edge. A chunk with none of
# them folds into a single `none` unit. That is the RULE; the cases are examples,
# not a list to keep complete: every format whose loader emits none of these keys
# (document_loader.py get_loader -- e.g. TXT and the other TextLoader formats, RST,
# XML, EPUB, legacy .ppt), a DOCX header/footer unit, and a DOCX whose structured
# walk fell back to the fail-safe path (SafeDocxLoader). That last case is told apart
# by `extraction.degraded` (DEGRADED_KEY on the chunk), NOT by the locator family --
# card F-DEGRADED-EXTRACTION-SIGNAL, CARD-P2-01 S1. ORDER IS PRECEDENCE
# (the detection loop breaks on the first family present), so a new family APPENDS
# AT THE END and no current format's answer changes. No count of families is
# written here on purpose: the count this comment used to carry went stale the moment
# more families were appended. tests/utils/test_receipt_docstring_names_every_family.py
# pins this comment to the tuple -- every key, in tuple order, and no count.
_UNIT_LOCATOR_KEYS = (
    ("page", "page"),           # PDF: 0-indexed page (SafePyPDFLoader / pypdf)
    ("slide", "slide_number"),  # PPTX: 1-indexed true slide index (SlidePowerPointLoader)
    ("sheet", "page_name"),     # XLSX: sheet name (UnstructuredExcelLoader mode="elements")
    ("row", "row"),             # CSV: 0-indexed data row (RowCSVLoader / langchain CSVLoader)
    ("section", "section_index"),  # Markdown: 0-indexed heading section in doc order (HeadingMarkdownLoader)
    # DOCX (E1): 0-indexed per-block unit (SafeDocxLoader), RULED by the FILES lead
    # (PACKET-1-LOCATOR-TUPLE-AGREEMENT-ADDENDUM 2026-09-23). APPENDED AT THE END on
    # purpose -- the detection loop below breaks on the FIRST family present, and a
    # DOCX body chunk carries exactly this one family, so appending never shadows or
    # inverts another format's answer. Header/footer chunks carry NO block_index and
    # fall to this loop's `none` group. The value + key MUST equal
    # SafeDocxLoader._DOCX_LOCATOR_KIND / ._DOCX_LOCATOR_KEY (pinned equal by
    # tests/utils/test_docx_locator_fidelity.py::test_registry_entry_mirrors_loader_constants).
    ("block", "block_index"),   # RULED 2026-09-23 (FILES lead)
)


#: How one page's local-OCR outcome becomes the receipt's unit reason (FILES-01).
#:
#: `no_page_image` and `disabled` deliberately map to nothing, so those pages keep the
#: plain `empty` they reported before OCR existed: a page with no embedded image is
#: indistinguishable HERE from a blank page, and claiming it needs escalation would be
#: inventing a fact. Everything else names what went wrong specifically.
#:
#: `ocr_no_text` and `page_limit`/`time_limit`/`cancelled` map to DIFFERENT reasons on
#: purpose. "We read the page and got nothing" and "we never looked at the page" are
#: the pair Core called out as the one that gets collapsed by accident.
_OCR_REASON_TO_UNIT_REASON = {
    "ocr_no_text": "ocr_no_text",
    "ocr_low_confidence": "ocr_low_confidence",
    "ocr_orientation_suspect": "ocr_orientation_suspect",
    "engine_unavailable": "ocr_unavailable",
    "page_limit": "ocr_not_attempted",
    "time_limit": "ocr_not_attempted",
    "cancelled": "ocr_not_attempted",
    "budget_exhausted": "ocr_not_attempted",
}

#: Outcomes where a better reader might succeed -- the ONLY ones that set
#: `escalation.recommended`. `ocr_low_confidence` belongs here even though such a page
#: DID yield stored text: it is the "nonempty text is not success" case.
_ESCALATABLE_OCR_REASONS = frozenset(
    {"ocr_no_text", "ocr_low_confidence", "ocr_orientation_suspect", "engine_unavailable",
     "page_limit", "time_limit", "cancelled", "budget_exhausted"}
)

#: Outcomes where OCR DID produce stored text that should not read as clean success.
#: Deliberately NOT used for any per-reason count: each weak page is counted under its own
#: reason exactly once, so the buckets stay addable.
#:
#: Review caught the first version counting an orientation-suspect page under BOTH
#: `pages_low_confidence` and `pages_orientation_suspect` -- one weak page, two increments.
#: The label was false as well as duplicated: a sideways page comes back at HIGH
#: confidence (~0.96 measured), which is the entire reason the geometric signal exists, so
#: reporting it as low confidence contradicted the data and this module's own docstring.
_OCR_WEAK_REASONS = frozenset({"ocr_low_confidence", "ocr_orientation_suspect"})

#: Page-level outcomes that mean a BOUND stopped the work rather than the page itself
#: being unreadable. Surfaced as `ocr.stopped_reason` so a truncated run is never
#: mistaken for a complete one.
_OCR_STOP_REASONS = frozenset({"page_limit", "time_limit", "cancelled", "budget_exhausted"})


#: D-F05 image/OCR coverage states, worst first. The document rollup takes the WORST
#: across its pages, so an un-inspected or un-OCR'd image anywhere is never rounded up.
#: `not_applicable` (no image at all) ranks best -- there is nothing to cover.
_IMAGE_COVERAGE_RANK = {"unknown": 0, "not_attempted": 1, "attempted": 2, "not_applicable": 3}

#: Document-level image coverage that means "some image content's coverage is not
#: established", so a `complete` status would overstate what was read (D-F05).
_IMAGE_COVERAGE_INCOMPLETE = {"unknown", "not_attempted"}


def _worse_image_coverage(a: Optional[str], b: Optional[str]) -> Optional[str]:
    """The least-covered of two image-coverage states (None = absent, ignored)."""
    if a is None:
        return b
    if b is None:
        return a
    return a if _IMAGE_COVERAGE_RANK.get(a, 0) <= _IMAGE_COVERAGE_RANK.get(b, 0) else b


def _extraction_receipt(data: Iterable[Document]) -> dict:
    """Build the additive extraction receipt for the /embed response (KI-02 WP-G1).

    Reports, per UNIT (a page, slide, sheet, row, section or block -- the families
    `_UNIT_LOCATOR_KEYS` registers; the tuple decides, this prose only describes),
    whether real text was extracted — derived ONLY from loader signals that already
    exist (empty `page_content` on a scanned PDF page / image-only slide, the PPTX
    `image_only` marker, the per-unit locator metadata), NEVER success-by-default. A unit counts as EXTRACTED
    only when its content survives `clean_text(...).strip()` — the exact same
    normalization the empty guard uses and the pipeline persists — so
    `units_extracted` equals the units that actually contribute stored chunks
    (empty/image-only units carry empty content and split to zero chunks). A
    document with some extracted and some empty units is therefore reported
    `partial`, and `partial` can never be reported as a plain success.

    Shape:
      status:         'complete' (every unit extracted) | 'partial' (>=1 extracted
                      AND >=1 empty/image-only unit) | 'empty' (0 extracted units;
                      this is the 422 path).
                      ALSO forced to 'partial' when `escalation.recommended` is true,
                      so a document with pages that still need a better reader can
                      never read as `complete` on the field consumers already check --
                      including when every page yielded some text the engine does not
                      vouch for. Nonempty text is not success. Likewise forced when
                      `extraction_bound`, `degraded`, or an incomplete `coverage.image_ocr`
                      is present: nothing short, stopped or degraded reads `complete`.
      locator_kind:   'page' | 'slide' | 'sheet' | 'row' | 'section' | 'block' | 'none'
                      One member per family in `_UNIT_LOCATOR_KEYS`, in that order, plus
                      'none'; a test pins this line against the tuple because it went
                      stale once (2026-09-23: four listed, six registered, found by CORE).
                      NEW 2026-09-20: 'row' (CSV). Core's two consumers of this field
                      (sourceLifecycle.js, ingestionReceipts.js) pass any string through
                      and default only a NON-string to 'none', so a new member is additive
                      -- measured at release head e3dbdf296, not assumed.
                      NEW 2026-09-23: 'section' (Markdown, #92) and 'block' (DOCX, #90).
                      They rely on the same pass-through; NOT re-measured against Core
                      here -- the consumer side is CORE-LOCATOR-ENUMERATION-FOR-90-91.
      units_total / units_extracted / units_empty / units_image_only
      empty_locators: sorted locators (page ints / slide ints / sheet names / row ints /
                      section ints / block ints) of every unit that yielded NO
                      extractable text (locator-bearing units only)
      reasons:        [{locator, reason: 'image_only' | 'empty'}] per non-extracted
                      locator-bearing unit
      ocr:            PRESENT ONLY when local OCR ran on at least one unit (FILES-01) —
                      {engine,
                       pages_attempted,      pages the engine actually looked at
                       pages_recovered,      pages whose stored text came from OCR
                       pages_no_text,        attempted, engine returned nothing
                       pages_not_attempted,  skipped because a bound was already spent
                       pages_low_confidence, recovered but the engine does not vouch
                       mean_confidence,      over recovered pages, or null
                       stopped_reason}       'page_limit'|'time_limit'|'cancelled'|null
                      `pages_attempted` and `pages_not_attempted` are deliberately
                      separate: "read it and got nothing" and "never looked" are
                      different facts about coverage.
      escalation:     PRESENT with `ocr`. The typed outcome for a controlled fallback
                      to the approved AWS document route — {recommended, reason,
                      locators}. rag_api states what it could not read well; it never
                      calls, chooses or pays for the fallback and owns no policy about
                      whether escalating is worth it.
      extraction_bound: PRESENT ONLY when a configured read bound stopped the loader
                      before the end of the document (FILES-01) —
                      {stopped_reason: 'page_limit' | 'time_limit',
                       pages_read: int,
                       pages_not_included: int | null    (null = the file's own page
                                                          count could not be established).
                                                          NOT "not opened": one page beyond the
                                                          bound is pulled and discarded, so this
                                                          counts pages ABSENT FROM THIS RECEIPT}
                      `status` is forced to `partial` whenever this is present: a
                      stopped read is never a finished one. The pages that were never
                      opened have no locators, so they cannot appear in
                      `empty_locators` — this block is the only place their absence is
                      visible.
      degraded:       PRESENT ONLY when the loader degraded the read (CARD-DEGRADED-
                      EXTRACTION-SIGNAL; today: the DOCX structured-walk fail-safe) —
                      {reason: 'docx_block_unrepresentable' | 'docx_structure_unreadable',
                       scope: 'document',
                       lost: 'unit_locators',
                       units_affected: int}
                      ABSENT means nothing degraded, never "unknown". It is what tells a
                      degraded `none` apart from a document that legitimately has no
                      addressable units (which carries NO block). `status` is forced to
                      `partial` whenever this is present. The same reason rides every
                      stored chunk as cmetadata `extraction_degraded`.
      text_sources:   Per-page provenance grouped by producer —
                      {'native': [...], 'ocr': [...], 'none': [...]} — so a citation
                      can say WHICH pages came from the text layer and which from OCR.
      formulas:       PRESENT ONLY for formats that report a formula scan
                      (spreadsheets; KI-02 SP-01.5) —
                      {scan: 'complete' | 'unavailable',
                       uncached_cells_total: int,
                       uncached: [{locator, cells: [...]}]}
                      A formula cell whose result was never cached in the file
                      extracts with its NUMBER MISSING (the label survives, the
                      value does not). We never compute a substitute, so this
                      block is how the caller learns the extraction is short of
                      values; `scan: 'unavailable'` means the workbook could not
                      be re-read to check (never a silent zero).

    Honesty note: PDF has no image-only signal at the loader (a scanned page and a
    truly blank page are both empty `page_content`), so PDF empty pages are
    reported `empty`, never `image_only`; only PPTX marks `image_only`.
    """
    docs = list(data)

    locator_kind = "none"
    meta_key: Optional[str] = None
    for kind, key in _UNIT_LOCATOR_KEYS:
        if any((getattr(d, "metadata", None) or {}).get(key) is not None for d in docs):
            locator_kind, meta_key = kind, key
            break

    # Group Documents into units. With no locator family every Document folds into
    # ONE logical unit (honest: the loader exposes no sub-locator to cite).
    units: dict = {}
    order: list = []
    # Spreadsheet-only, additive (KI-02 SP-01.5): a formula whose result was never
    # cached in the file extracts as a MISSING number, not a wrong one, so the
    # receipt must say so rather than let a "Total" row arrive silently blank.
    formula_scan: Optional[str] = None
    uncached_cells: dict = {}
    #: Spreadsheet-only, additive (F-XLSX-YEAR-FORMAT-DESTROYS-DATE). The year-display
    #: pass rewrites a date cell formatted to show only its year down to that year. It
    #: is the only content-changing step in the loader that used to leave no trace on
    #: success, so a rewritten year was indistinguishable from a year that was always a
    #: year. `None` means the pass did not run at all.
    date_normalised: Optional[int] = None
    date_reduced: list = []
    #: Set when a configured read bound stopped the extraction early (FILES-01). Absent means the
    #: whole document was read -- never "we did not check".
    extraction_stop: Optional[dict] = None
    #: Degradation reasons the loader stamped (`DEGRADED_KEY`), in first-seen document order,
    #: each once. Empty means nothing degraded -- the loader stamps ONLY a degraded read.
    degraded_reasons: list = []
    for d in docs:
        meta = getattr(d, "metadata", None) or {}
        degraded_reason = meta.get(DEGRADED_KEY)
        if degraded_reason is not None and degraded_reason not in degraded_reasons:
            degraded_reasons.append(degraded_reason)
        loc = meta.get(meta_key) if meta_key is not None else None
        if loc not in units:
            units[loc] = {
                "content": False,
                "image_only": False,
                "ocr": None,
                "source": None,
                "attempted": False,
                "image_ocr_coverage": None,
            }
            order.append(loc)
        pc = getattr(d, "page_content", None)
        if pc and clean_text(pc).strip():
            units[loc]["content"] = True
        if meta.get("image_only") is True:
            units[loc]["image_only"] = True
        if meta.get("ocr_reason") is not None:
            units[loc]["ocr"] = meta["ocr_reason"]
            if meta.get("ocr_attempted"):
                units[loc]["attempted"] = True
            if meta.get("ocr_confidence") is not None:
                units[loc]["ocr_confidence"] = meta["ocr_confidence"]
        if meta.get("text_source") is not None:
            units[loc]["source"] = meta["text_source"]
        if meta.get("image_ocr_coverage") is not None:
            # D-F05: worst-case wins per unit. A unit split across several Documents (or a
            # unit some of whose pages were OCR'd and some not) takes the least-covered
            # state, so a receipt can never round an un-inspected page up to "attempted".
            units[loc]["image_ocr_coverage"] = _worse_image_coverage(
                units[loc].get("image_ocr_coverage"), meta["image_ocr_coverage"]
            )
        if meta.get(STOPPED_KEY) is not None:
            # Scanned across ALL documents rather than read off the last one: which page
            # carries the marker is an implementation detail of the loader, and a receipt
            # that depended on it would go quietly wrong the day that changed.
            extraction_stop = {
                "stopped_reason": meta[STOPPED_KEY],
                "pages_read": meta.get(ATTEMPTED_KEY),
                "pages_not_included": meta.get(NOT_INCLUDED_KEY),
            }
        if meta.get("formula_scan") is not None:
            formula_scan = meta["formula_scan"]
        if meta.get("date_display_normalised") is not None:
            # Scanned across ALL documents rather than read off one, exactly as the
            # stop marker is: the loader stamps the same workbook-level totals onto
            # every sheet, and a receipt that depended on which sheet it read would go
            # quietly wrong the day that changed.
            date_normalised = meta["date_display_normalised"]
            for ref in meta.get("date_display_reduced") or ():
                if ref not in date_reduced:
                    date_reduced.append(ref)
        cells = meta.get("formula_uncached_cells")
        if cells:
            # Same unit reported twice (elements mode emits several Documents per
            # sheet) carries the same cell list; keep one copy, not a duplicate.
            uncached_cells.setdefault(loc, list(cells))

    units_total = len(units)
    extracted = [loc for loc in order if units[loc]["content"]]
    image_only = [
        loc for loc in order
        if not units[loc]["content"] and units[loc]["image_only"]
    ]
    empty = [
        loc for loc in order
        if not units[loc]["content"] and not units[loc]["image_only"]
    ]

    units_extracted = len(extracted)
    if units_extracted == 0:
        status_str = "empty"
    elif units_extracted == units_total:
        status_str = "complete"
    else:
        status_str = "partial"

    def _sort_key(loc):
        return (0, loc) if isinstance(loc, (int, float)) else (1, str(loc))

    non_extracted = sorted(image_only + empty, key=_sort_key)
    reason_by_loc = {loc: "image_only" for loc in image_only}
    reason_by_loc.update({loc: "empty" for loc in empty})

    # --- local OCR outcome, and the typed escalation signal Core acts on -------------
    #
    # Every value here is derived from what the loader actually did to each page; none
    # of it decides anything about cost or providers. A page whose OCR fell short keeps
    # the honest `empty` family it already had, but gains a SPECIFIC reason, because
    # "this page is a scan we could not read well enough" and "this page is blank" are
    # different facts and only one of them is worth escalating.
    for loc in non_extracted:
        mapped = _OCR_REASON_TO_UNIT_REASON.get(units[loc]["ocr"])
        if mapped:
            reason_by_loc[loc] = mapped

    receipt = {
        "status": status_str,
        "locator_kind": locator_kind,
        "units_total": units_total,
        "units_extracted": units_extracted,
        "units_empty": len(empty),
        "units_image_only": len(image_only),
        # Only locator-bearing units are listed; a `none`-kind empty unit has no
        # locator to point at (its emptiness is conveyed by status/units_empty).
        "empty_locators": [loc for loc in non_extracted if loc is not None],
        "reasons": [
            {"locator": loc, "reason": reason_by_loc[loc]}
            for loc in non_extracted
            if loc is not None
        ],
    }

    # Present ONLY when OCR actually ran on at least one unit, so every receipt for a
    # native PDF, a workbook or a deck keeps its exact previous shape.
    ocr_locs = [loc for loc in order if units[loc]["ocr"] is not None]
    if ocr_locs:
        recovered = [loc for loc in ocr_locs if units[loc]["source"] == "ocr"]
        weak = [loc for loc in recovered if units[loc]["ocr"] == "ocr_low_confidence"]
        suspect = [loc for loc in recovered if units[loc]["ocr"] == "ocr_orientation_suspect"]
        attempted = [loc for loc in ocr_locs if units[loc]["attempted"]]
        not_attempted = [
            loc for loc in ocr_locs
            if _OCR_REASON_TO_UNIT_REASON.get(units[loc]["ocr"]) == "ocr_not_attempted"
        ]
        no_text = [loc for loc in ocr_locs if units[loc]["ocr"] == "ocr_no_text"]
        confidences = [
            units[loc]["ocr_confidence"]
            for loc in recovered
            if units[loc].get("ocr_confidence") is not None
        ]
        escalate = sorted(
            (loc for loc in ocr_locs if units[loc]["ocr"] in _ESCALATABLE_OCR_REASONS),
            key=_sort_key,
        )
        stopped = next(
            (units[loc]["ocr"] for loc in ocr_locs if units[loc]["ocr"] in _OCR_STOP_REASONS),
            None,
        )
        receipt["ocr"] = {
            "engine": OCR_ENGINE_NAME,
            # COVERAGE, in three separable counts. `pages_attempted` counts only pages
            # the engine actually looked at; a page skipped because a bound was already
            # spent is in `pages_not_attempted`, never folded into "attempted, nothing".
            "pages_attempted": len(attempted),
            "pages_recovered": len(recovered),
            "pages_no_text": len(no_text),
            "pages_not_attempted": len(not_attempted),
            # Recovered but weak. Separated from `pages_recovered` so nonempty text can
            # never read as clean success.
            "pages_low_confidence": len(weak),
            # Pages whose detected text runs vertically: read, but almost certainly
            # sideways, so most of the page was missed. Counted separately AND
            # exclusively -- it is a DIFFERENT fact from low confidence, because these
            # pages come back confident and wrong. A page is never in both buckets.
            "pages_orientation_suspect": len(suspect),
            "mean_confidence": (
                round(sum(confidences) / len(confidences), 4) if confidences else None
            ),
            # Which bound ended the work, or null when the whole document was read.
            "stopped_reason": stopped,
        }
        # The typed outcome Core escalates on. rag_api states WHAT it could not read
        # well; it does not call, choose or pay for the fallback, and it owns no policy
        # about whether escalating is worth it.
        receipt["escalation"] = {
            "recommended": bool(escalate),
            "reason": (
                _OCR_REASON_TO_UNIT_REASON.get(units[escalate[0]]["ocr"], units[escalate[0]]["ocr"])
                if escalate
                else None
            ),
            "locators": [loc for loc in escalate if loc is not None],
        }
        # THE LOAD-BEARING ONE. A document with pages still needing a better reader must
        # never present as `complete` on the field consumers already read -- including
        # the case where every page yielded SOME text but the engine does not vouch for
        # it. Nonempty text is not success. `empty` is left alone: that is the 422 path
        # and is already the strongest possible statement of failure.
        if escalate and receipt["status"] == "complete":
            receipt["status"] = "partial"

    # --- a read that was STOPPED is never a read that FINISHED ----------------------
    #
    # The same rule the escalation signal enforces, for the other way a document can be
    # short: a configured bound stopped the loader before the end of the file. Every page
    # already read is kept and stored -- this is not a refusal -- but `complete` would be a
    # false statement about coverage on the exact field consumers gate on, and the pages
    # that were never opened have no locators to appear in `empty_locators`, so without
    # this block a truncated document could look flawless.
    if extraction_stop is not None:
        receipt["extraction_bound"] = {
            "stopped_reason": extraction_stop["stopped_reason"],
            "pages_read": extraction_stop["pages_read"],
            # None means the file's own page count could not be established. Reported as
            # unknown rather than zero: "we did not open any more" and "there were no more"
            # are different claims.
            "pages_not_included": extraction_stop["pages_not_included"],
        }
        if receipt["status"] == "complete":
            receipt["status"] = "partial"

    # --- a DEGRADED read is never a COMPLETE one (CARD-DEGRADED-EXTRACTION-SIGNAL) -----
    #
    # `locator_kind: "none"` means two different things -- "nothing to address" and "we
    # failed to address it" -- and this block is the only place the second is stated. The
    # loader stamps `DEGRADED_KEY` ONLY on a degraded read (the DOCX fail-safe), so a
    # document that legitimately has no addressable units carries NO block: absent means
    # "nothing degraded", never "unknown". `scope: "document"` because the fallback folds
    # the whole document into the unnamed unit, so EVERY unit of this receipt lost its
    # per-unit locator; `units_affected` counts them. No `locators` list: the degradation
    # is precisely that there are none to name, and an empty list would read as "measured,
    # none affected". Text is kept (the fail-safe never drops text); what is lost is where
    # each passage sits. `status` is forced to `partial` for the same reason the escalation
    # and bound rules force it: `complete` would misstate what can be cited on the exact
    # field consumers gate on. `empty` is left alone (the 422 path).
    if degraded_reasons:
        receipt["degraded"] = {
            "reason": degraded_reasons[0],
            "scope": "document",
            "lost": "unit_locators",
            "units_affected": units_total,
        }
        if len(degraded_reasons) > 1:
            # Not reachable from any loader today (one loader, one reason per read). Kept so
            # a second reason is never silently dropped if one ever is.
            receipt["degraded"]["reasons"] = list(degraded_reasons)
        if receipt["status"] == "complete":
            receipt["status"] = "partial"

    # --- D-F05: text coverage and image/OCR coverage, recorded SEPARATELY -----------
    #
    # Richard's ruling (2026-09-21): a text layer alone does not establish full coverage
    # of a page containing images. The loader stamps each page's `image_ocr_coverage`
    # (not_applicable / not_attempted / attempted / unknown); here they roll up to the
    # WORST across the document, so an un-OCR'd or un-inspected image anywhere is never
    # rounded up. Present whenever a real embedded image is seen (NOT gated on the OCR
    # kill switch), so disclosure does not depend on OCR having run.  
    image_states = [
        units[loc]["image_ocr_coverage"]
        for loc in order
        if units[loc]["image_ocr_coverage"] is not None
    ]
    doc_image_coverage = None
    for st in image_states:
        doc_image_coverage = _worse_image_coverage(doc_image_coverage, st)
    # Present the block ONLY when there is real image content to speak to. An imageless
    # native PDF rolls up to `not_applicable`, and emitting a block for it would break the
    # kill switch's byte-identical guarantee for the format the feature touches; there is
    # also nothing to disclose. `attempted`/`not_attempted`/`unknown` all get the block.
    if doc_image_coverage is not None and doc_image_coverage != "not_applicable":
        # Text dimension, independent of the image downgrade below: what the text layer /
        # OCR actually produced across units.
        text_coverage = (
            "none" if units_extracted == 0
            else "complete" if units_extracted == units_total
            else "partial"
        )
        receipt["coverage"] = {"text": text_coverage, "image_ocr": doc_image_coverage}
        # A page whose image was never OCR'd (or could not be inspected) means the page
        # may carry text this service did not read. `complete` would claim otherwise on
        # the exact field consumers gate on, so it is downgraded -- the same rule the
        # escalation and read-bound signals already enforce for the other ways a document
        # can be short. `not_applicable` (no image) and `attempted` (image was OCR'd) do
        # not downgrade. `empty` is left alone (the 422 path).
        if receipt["status"] == "complete" and doc_image_coverage in _IMAGE_COVERAGE_INCOMPLETE:
            receipt["status"] = "partial"

    # PER-PAGE PROVENANCE: which engine produced which page's text. Core needs this at
    # page granularity, not as one document-level label, because a citation has to be
    # able to say that page 3 came from OCR and page 4 from the native text layer.
    # Grouped rather than one object per page so a long document stays compact.
    if ocr_locs or any(units[loc]["source"] for loc in order):
        sources: dict = {}
        for loc in order:
            source = units[loc]["source"]
            if source is None:
                source = "native" if units[loc]["content"] else "none"
            sources.setdefault(source, []).append(loc)
        receipt["text_sources"] = {
            name: sorted((l for l in locs if l is not None), key=_sort_key)
            for name, locs in sorted(sources.items())
        }

    # Present ONLY for formats that report a formula scan (spreadsheets today), so
    # every existing receipt keeps its exact shape.
    # Present ONLY when the year-display pass actually ran, so every existing receipt
    # keeps its exact shape. `reduced` is omitted, never empty, when nothing was lost:
    # an empty list reads as "we measured and found none", which is a different claim
    # from "every rewrite was lossless" and would put the alarm on the normal case.
    if date_normalised is not None:
        receipt["dates"] = {"display_normalised": date_normalised}
        if date_reduced:
            receipt["dates"]["reduced"] = sorted(date_reduced)

    if formula_scan is not None:
        receipt["formulas"] = {
            "scan": formula_scan,
            "uncached_cells_total": sum(len(c) for c in uncached_cells.values()),
            "uncached": [
                {"locator": loc, "cells": uncached_cells[loc]}
                for loc in order
                if loc in uncached_cells
            ],
        }

    return receipt


#: Schemes a caller-supplied `link` may use. HTTPS only, deliberately.
_ALLOWED_LINK_SCHEMES = ("https",)

#: A strict authority host allow-list (RV-197D N10): letters, digits, hyphen, dot. `parsed.hostname`
#: is already lower-cased with userinfo and port dropped, so a WHATWG-valid unbracketed host matches
#: this, while the parser-differential chars `<` `^` `|` (Python stores them in the host, WHATWG
#: rejects them) do not. `\Z` anchors the end so a trailing newline cannot slip through.
_HOST_CHAR_RE = re.compile(r"^[a-z0-9.\-]+\Z")


def _governed_link_hosts() -> tuple:
    """Operator-configured governed-HOST allowlist for citation links (CARD-P2-01 S4, G1-A).

    The scheme guard (`_reject_ungoverned_link`) proves a link is https; it does NOT prove the
    host is one the platform actually governs. `#556` shipped the scheme/storage/presign half in
    Core, but the host-level rule (RV-145 N1) had no source of truth in rag_api. This is it: the
    PRODUCER-SIDE allowlist, so a citation link is trusted by host, not merely by scheme.

    Read ONCE from `RAG_GOVERNED_LINK_HOSTS` at import (comma- and/or whitespace-separated
    hostnames), lower-cased. Two entry shapes, per the rule recorded at `_reject_ungoverned_link`:
      * an exact host  -- "a.example.com" matches only "a.example.com"
      * a dot-prefixed suffix -- ".example.com" matches "a.example.com" (any subdomain) but NOT
        the bare "example.com", and NOT a look-alike like "evilexample.com"

    CONSERVATIVE DEFAULT, deliberately: UNSET/empty => the host check is DISABLED and the current
    https-only behaviour is preserved with ZERO new rejections. The allowlist VALUE is a Richard
    policy/disclosure call (CARD-P2-01 §11, OPEN FOR RICHARD); shipping a half-guessed host rule
    would be worse than shipping none, so nothing is invented here -- no default host, no list.
    """
    raw = os.getenv("RAG_GOVERNED_LINK_HOSTS", "") or ""
    return tuple(h.strip().lower() for h in raw.replace(",", " ").split() if h.strip())


#: Governed-host allowlist, resolved ONCE at import. Empty tuple == host check disabled.
_GOVERNED_LINK_HOSTS = _governed_link_hosts()


def _host_is_governed(hostname: str, allow: tuple) -> bool:
    """True iff `hostname` is admitted by the allowlist `allow` (hostname-only, case-folded).

    `hostname` is what `urlparse(...).hostname` returns: already lower-cased, with any userinfo
    (credentials) and port dropped -- so the match is on the host and nothing else. An exact
    entry matches only itself; a dot-prefixed entry matches its subdomains, never the bare parent
    and never a suffix look-alike (`.example.com` does not match `evilexample.com`, because that
    string does not end with the leading dot).
    """
    if not hostname:
        return False
    host = hostname.lower()
    for entry in allow:
        if entry.startswith("."):
            if host.endswith(entry):
                return True
        elif host == entry:
            return True
    return False


def _raw_authority(link: str) -> str:
    """The authority substring of `link` AS WRITTEN, before urlparse can sanitize it (RV-197 F2).

    Everything after the first `://` up to the first `/`, `?` or `#`. A backslash is DELIBERATELY
    not treated as a terminator here -- Python's urlparse does not treat it as one either, which is
    exactly the WHATWG differential -- so a `\\` inside the authority stays inside and is caught.
    Reading the RAW string (not `urlparse().netloc`) also catches whitespace/control chars that
    Python's urlsplit strips out of the URL before parsing.
    """
    marker = link.find("://")
    if marker == -1:
        return ""
    rest = link[marker + 3:]
    for i, ch in enumerate(rest):
        if ch in "/?#":
            return rest[:i]
    return rest


def _raise_malformed_authority(file_id: str, kind: str) -> None:
    """Raise the typed 422 for a malformed / ambiguous authority (RV-197 F2). NEVER echoes the raw
    link -- only a fixed `kind` TOKEN naming which element was bad (never caller-supplied text)."""
    logger.warning(
        "[embed_file] refused a link whose authority is malformed [file_id=%s][kind=%s]",
        file_id, kind,
    )
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail={
            "message": (
                "The 'link' supplied for this file has an authority a browser would parse "
                "differently (a backslash, control character, whitespace, %-encoding, embedded "
                "credentials, or a non-ASCII/punycode host), so nothing was stored. Send the "
                "source document's plain https URL, or omit 'link'."
            ),
            "link": {
                "reason": "link_malformed_authority",
                "kind": kind,
            },
        },
    )


def _reject_malformed_authority(link: str, parsed, file_id: str) -> None:
    """Refuse a link whose AUTHORITY a WHATWG parser (browsers, Core's `isGovernedUrl` / `new URL`)
    reads differently than Python's urlparse, that carries userinfo, or that is a non-ASCII/punycode
    host (RV-197 F2 SECURITY + RV-197 re-review; parity with Core's ADV-2 rule).

    `parsed` is the already-computed `urlparse(link)` result. Only reached when the host allowlist is
    CONFIGURED (the caller returns early when it is unset), so the conservative default adds ZERO new
    rejections. Typed 422; the raw link is NEVER echoed.

    Defences, in order:
      (a) CONTROL CHARS ANYWHERE. Python and WHATWG both DELETE \\t \\r \\n (and other C0 controls)
          wherever they appear, so a control char can hide structure -- e.g. split `://` so the raw
          authority scan finds nothing while urlsplit still reads an allowed host (the RV-197
          re-review T16-T19/T36 bypass). Refuse the whole link before trusting any positional parse.
      (b) THE RAW AUTHORITY MUST BE EXACTLY WHAT PYTHON PARSED. `_raw_authority` (a positional scan)
          and `parsed.netloc` must agree; if they differ, the per-char scan below and the host match
          downstream are looking at different strings. Independent of (a), per the reviewer.
      (c) PER-CHAR AUTHORITY CHECKS: a backslash (a WHATWG path separator), a userinfo `@` (stores a
          secret and bypasses the host match), a `%`-encoded delimiter, whitespace, or a non-ASCII
          char (WHATWG-invalid or an IDN the governed-host list -- ASCII -- cannot name).
      (d) PUNYCODE. stdlib IDNA is lenient and admits invalid `xn--` labels that WHATWG rejects
          (T05). The governed hosts are plain ASCII, so refuse any punycode label outright.
    """
    # (a)
    for ch in link:
        o = ord(ch)
        if o < 0x20 or o == 0x7F:
            _raise_malformed_authority(file_id, "control_char")
    # (b)
    authority = _raw_authority(link)
    if authority != (parsed.netloc or ""):
        _raise_malformed_authority(file_id, "authority_mismatch")
    # (c)
    for ch in authority:
        o = ord(ch)
        if ch == "\\":
            _raise_malformed_authority(file_id, "backslash")
        if ch == "@":
            _raise_malformed_authority(file_id, "userinfo")
        if ch == "%":
            _raise_malformed_authority(file_id, "percent_encoded_delimiter")
        if o > 0x7F:
            _raise_malformed_authority(file_id, "non_ascii")
        if ch.isspace() or o < 0x20 or o == 0x7F:
            _raise_malformed_authority(file_id, "control_or_whitespace")
    # (d)
    hostname = parsed.hostname or ""
    for label in hostname.split("."):
        if label.startswith("xn--"):
            _raise_malformed_authority(file_id, "idna_punycode")
    # (e) PORT (RV-197D N10). Python STORES an out-of-range or non-numeric port that WHATWG rejects:
    #     `parsed.hostname` drops the port, so the host still matches the allowlist and the link is
    #     admitted. The `.port` PROPERTY validates it (0-65535, numeric) and raises ValueError only on
    #     ACCESS -- so nothing looked at it. Access it inside a try: a bad port is this same typed 422,
    #     never the untyped 500 an unguarded `.port` would produce.
    try:
        parsed.port
    except ValueError:
        _raise_malformed_authority(file_id, "bad_port")
    # (f) HOST CHARACTERS (RV-197D N10). A WHATWG authority host is either a plain ASCII hostname or a
    #     bracketed IP literal. Python admits `<` `^` `|` (and other non-host chars) in a hostname, and
    #     an IPvFuture literal `[v1...]` WHATWG rejects; both STORE and, on a suffix allowlist, even
    #     MATCH (`[v1.contoso.sharepoint.com]` -> host v1.contoso.sharepoint.com, ends in
    #     .sharepoint.com). Require a bracketed authority to be a VALID IP address (rejecting IPvFuture
    #     and any non-IP), and an unbracketed host to match the strict host-character allow-list.
    if hostname:
        netloc = parsed.netloc or ""
        if "[" in netloc or "]" in netloc:
            try:
                ipaddress.ip_address(hostname)
            except ValueError:
                _raise_malformed_authority(file_id, "bad_host_char")
        elif not _HOST_CHAR_RE.match(hostname):
            _raise_malformed_authority(file_id, "bad_host_char")


def _reject_ungoverned_link(link: Optional[str], file_id: str) -> None:
    """Refuse a caller-supplied `link` that is not an https URL (F-EMBED-LINK-VALIDATE).

    `link` arrives on POST /embed as a form field and used to be stamped VERBATIM into chunk
    cmetadata, which Core opens from a citation. The producer promised nothing about it, so
    an entitled caller could put `javascript:`, `data:`, `http:` or any host in front of a
    reader's browser. That is the producer half of CORE-CITATION-GOVERNED-LINK; Core keeps
    its own consumer gate, permanently, because this cannot clean rows already written.

    SAFE BY MEASUREMENT, not by assumption (STEP 1, 2026-09-23): Core's only sender is the
    connector sync loop (`fileSyncListener.js:517`), which always sends the source system's
    own https item URL -- SharePoint/OneDrive Graph `webUrl`, Box `shared_link.url`. Organic
    uploads send no link at all. So https-only refuses nothing legitimate today.

    ABSENT IS NOT A REFUSAL. Organic uploads omit `link`, and that path must stay exactly as
    it was -- this returns immediately for None/"".

    HOST allowlist (CARD-P2-01 S4, G1-A): AFTER the scheme guard passes, an https link is ALSO
    checked against the operator-configured governed-host allowlist (`_GOVERNED_LINK_HOSTS`, from
    `RAG_GOVERNED_LINK_HOSTS`; hostname-only match, exact host or dot-prefixed suffix). CONSERVATIVE
    DEFAULT: when the allowlist is UNSET/empty the host check is DISABLED and scheme-only behaviour
    is preserved with zero new rejections -- the allowlist VALUE is a Richard policy call (§11), so
    nothing is invented here. When it IS configured, a scheme-valid link on a non-allowlisted host
    is refused with the typed reason `link_host_not_allowed` (same 422 envelope as the scheme case).

    TYPED REFUSAL, never a silent drop (Rule 28): a caller that sends a bad link learns why,
    so Core's callers can surface it under the D1/D7 STATUS-field rule rather than discover a
    missing citation link much later. The shape mirrors this module's existing refusal
    (`_assert_extractable_content`): a human `message` plus a machine-readable key.

    The rejected value is NOT echoed back -- only its scheme (scheme case) or its redacted
    hostname (host case). A `javascript:` payload or a token-bearing query reflected into an error
    body is just the same problem wearing a different hat.
    """
    if not link:
        return
    try:
        parsed = urlparse(link)
    except ValueError:
        # N5 (RV-197 re-review): urlparse raises ValueError on an NFKC-unsafe or bad-IPv6 authority
        # (a fullwidth @ / slash, or `[host]` that is not an IP). That used to surface as an untyped
        # 500. Refuse it with the same typed 422 as any other malformed authority (Rule 28): nothing
        # is stored and the raw link is never echoed. An unparseable URL is malformed regardless of
        # the allowlist, so this applies in every state, and it refuses nothing that was previously
        # ADMITTED -- these inputs already failed closed (with a 500).
        _raise_malformed_authority(file_id, "unparseable")
    scheme = (parsed.scheme or "").lower()
    # SCHEME GUARD FIRST: a non-https link is refused as before, regardless of the host rule.
    if scheme not in _ALLOWED_LINK_SCHEMES:
        # RV-130 N4: `scheme` is reflected in the response and the log. urlparse already
        # constrains it to URL-scheme characters (letter then letters/digits/+.-), so it cannot
        # carry markup -- but its LENGTH is caller-chosen, so cap what we echo. A real scheme is a
        # handful of chars; anything past 32 is not a scheme we need to name back verbatim.
        reported_scheme = scheme[:32] if scheme else None
        logger.warning(
            "[embed_file] refused a link whose scheme is not allowed [file_id=%s][scheme=%r]",
            file_id, reported_scheme,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "message": (
                    "The 'link' supplied for this file is not an https URL, so nothing was "
                    "stored. Send the source document's https URL, or omit 'link'."
                ),
                "link": {
                    "reason": "link_scheme_not_allowed",
                    "scheme": reported_scheme,
                    "allowed_schemes": list(_ALLOWED_LINK_SCHEMES),
                },
            },
        )

    # HOST GUARD (CARD-P2-01 S4, G1-A): only when the allowlist is CONFIGURED. Unset/empty means
    # the host check is disabled -- the conservative default -- so a scheme-valid link ingests
    # exactly as it did before, with zero new rejections. Never invent a host value here.
    allow = _GOVERNED_LINK_HOSTS
    if not allow:
        return
    # AUTHORITY PARITY GUARD (RV-197 F2): BEFORE matching the host, refuse a link whose authority a
    # WHATWG parser (browsers, Core's isGovernedUrl) would read differently than urlparse, or that
    # carries userinfo -- so the host we match is the host that will actually open, and no secret is
    # stored. Only reached here, once the allowlist is configured, so UNSET stays scheme-only.
    _reject_malformed_authority(link, parsed, file_id)
    # `parsed.hostname` is lower-cased with userinfo (credentials) and port already dropped, so
    # the allowlist is matched on the host alone -- the same extraction `_redact_quarantined_link`
    # uses. A https URL with no host (rare, but urlparse can return None) is not governed.
    hostname = parsed.hostname or ""
    if _host_is_governed(hostname, allow):
        return
    # The raw link is NEVER echoed back (it can carry a token in the query, credentials in the
    # userinfo, or a payload) -- only the redacted hostname, the reason, and the allowed hosts, so
    # the caller can correct the source without the untrusted value being reflected. The hostname
    # is host-character-constrained by urlparse; its length is caller-chosen, so cap it (a real
    # FQDN is <= 253 chars).
    reported_host = hostname[:253] if hostname else None
    logger.warning(
        "[embed_file] refused a link whose host is not allowed [file_id=%s][host=%r]",
        file_id, reported_host,
    )
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail={
            "message": (
                "The 'link' supplied for this file is https but its host is not on the "
                "platform's governed-host allowlist, so nothing was stored. Send the source "
                "document's URL on an approved host, or omit 'link'."
            ),
            "link": {
                "reason": "link_host_not_allowed",
                "host": reported_host,
                "allowed_hosts": list(allow),
            },
        },
    )


def _assert_extractable_content(
    data: Iterable[Document], filename: Optional[str]
) -> dict:
    """Empty-extraction guard + extraction receipt (KI-02 WP-C / WP-G1).

    Extraction that yields no Document, or only whitespace, must never be stored
    as a successful embed: a corrupt/scanned/empty file would otherwise return
    HTTP 200 with zero vector rows, indistinguishable from a real ingest. Raising
    here — before any `add_documents` call — guarantees no vector rows are written
    for an empty extraction. Called by every embed route.

    `data` must be a materialized sequence (all embed paths pass
    `list(loader.lazy_load())`), so this scan does not consume a one-shot
    iterator.

    Emptiness is decided from the extraction receipt: `units_extracted == 0` iff
    no unit has content that survives `clean_text(...).strip()` — the SAME
    normalization the pipeline persists (`_prepare_documents_sync` runs
    `clean_text` on the PDF path, and `clean_text` strips NUL and invalid UTF-8).
    `str.strip()` alone leaves NUL bytes and lone surrogates intact, so a page
    that is only NUL / invalid-UTF8 would pass a raw-strip guard and then be
    cleaned to '' and embedded as an empty chunk — "empty extraction counting as
    success", the one invariant this guard exists to enforce. This is byte-for-
    byte the same predicate as the prior `any(... clean_text ...)` guard.

    Returns the extraction receipt so the caller can attach it to the SUCCESS
    response (additive; existing fields byte-preserved). On an empty extraction
    the receipt (status 'empty') is embedded in the 422 body alongside the
    original human-readable message.
    """
    receipt = _extraction_receipt(data)
    if receipt["units_extracted"] == 0:
        name = filename or "uploaded file"
        bound = receipt.get("extraction_bound")
        if bound is not None:
            # A CONFIGURED LIMIT STOPPED THE READ, so the file is not the thing that went wrong
            # and must not be described as though it were. Measured in review: a ten-page document
            # whose first page is a cover sheet, with PDF_EXTRACT_MAX_PAGES=1, was refused with
            # "the file may be empty, image-only/scanned, corrupted, or password-protected" --
            # four accusations about a perfectly readable file, none of them true, and the real
            # cause was our own setting. The same nine pages extract fine unbounded.
            #
            # The refusal itself stands: nothing was extracted, so there is nothing to store and
            # a 200 would be the fake success this guard exists to prevent. What changes is that
            # it says WHOSE limit stopped it and which knob moves it.
            message = (
                f"No text was extracted from '{name}' before a configured read bound stopped "
                f"the service after {bound['pages_read']} page(s) "
                f"({bound['stopped_reason']}). This is a limit on THIS SERVICE, not a verdict "
                f"on the file: pages beyond the bound were never read and may well contain "
                f"text. Raise PDF_EXTRACT_MAX_PAGES / PDF_EXTRACT_TIME_BUDGET_SECONDS, or "
                f"split the document. Nothing was stored."
            )
        elif receipt.get("locator_kind") == "row":
            # THE FILE PARSED. Every row it parsed into is present and none of them
            # yielded a value -- a different fact from a file that could not be read. The
            # generic message below would accuse it of being empty, image-only, corrupted
            # or password-protected: four things it demonstrably is not, since we counted
            # its rows.
            #
            # Stated as a fact about the PARSE, not about the file, because those can
            # differ: a repeated column name collapses in csv.DictReader and its earlier
            # columns never reach us, so a file with visible data can parse to nothing.
            # The message says so rather than contradicting what the operator can see.
            #
            # This branch is reachable ONLY because of the CSV row locator. Before it, a
            # file like this returned 200 and indexed its column labels, so this guard was
            # never reached for it -- a repair that makes a new input class reachable
            # leaves the guard at the end of that path untested unless someone looks.
            message = (
                f"'{name}' parsed as {receipt['units_total']} row(s) and none of them "
                f"yielded a value, so there is nothing to store. That is a statement "
                f"about what was READ, not about what the file contains: if it visibly "
                f"has data, check for repeated column names — a repeated header collapses "
                f"and only the last column of that name survives the parse. The file is "
                f"not unreadable and it is not protected. Nothing was stored."
            )
        else:
            message = (
                f"No extractable text found in '{name}'. The file may be empty, "
                f"image-only/scanned, corrupted, or password-protected. Nothing "
                f"was stored."
            )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": message, "extraction": receipt},
        )
    return receipt


async def _index_receipt(file_id: str, ingest_id: str, prepared: int, executor) -> dict:
    """The INDEX state of one write, read back from the store (KC-FILES-1).

    PARSE != INDEX. `extraction` reports what the loader read; nothing reported what the
    table then held, so a consumer could only take HTTP 200 as "indexed". This counts the
    rows carrying this write's `ingest_id` after the insert returned:

      indexed     every prepared chunk is in the table (and there was at least one)
      partial     the table holds a different number of this write's chunks than were
                  prepared -- a short (or over-counted) write is never `indexed`
      unverified  the store cannot be read back, or the read failed. UNKNOWN, reported
                  as such: never promoted to `indexed` because the insert did not raise.

    A read failure must not fail an upload whose insert succeeded, so it degrades to
    `unverified` rather than raising.
    """
    confirmed = None
    counter = getattr(vector_store, "count_rows_for_ingest", None)
    if counter is not None:
        try:
            if isinstance(vector_store, AsyncPgVector):
                confirmed = await counter(file_id, ingest_id, executor=executor)
            else:
                confirmed = counter(file_id, ingest_id)
            confirmed = int(confirmed)
        except Exception as read_error:  # noqa: BLE001 - see docstring: degrade to unknown
            logger.warning(
                "Could not read back rows of %s after insert (%s); index state unverified",
                file_id, type(read_error).__name__,
            )
            confirmed = None
    if confirmed is None:
        state = "unverified"
    elif prepared > 0 and confirmed == prepared:
        state = "indexed"
    else:
        state = "partial"
    return {
        "status": state,
        "ingest_id": ingest_id,
        "chunks_prepared": prepared,
        "chunks_confirmed": confirmed,
    }


async def _undo_abandoned_insert(
    file_id: str, rows_before_insert: Optional[List[str]], executor
) -> Optional[int]:
    """Remove the rows an abandoned write added: everything present now that was not
    present before it inserted. Returns how many, or None when the store cannot list rows
    (then nothing can be removed safely, and the log says so rather than claiming 0).

    Why this cannot remove ANOTHER request's rows: it runs inside the file_id's write
    lock (F02, `store_data_in_vector_db`), so no other write of this file_id is between
    the capture and now. That holds on pgvector; a store with NoFileWriteLock (Atlas, the
    in-memory test models) has no such guarantee, and there a concurrent writer's rows
    would be removed too."""
    if rows_before_insert is None:
        return None
    before = set(rows_before_insert)
    if isinstance(vector_store, AsyncPgVector):
        now = await vector_store.get_row_uuids(file_id, executor=executor)
        added = [u for u in now if u not in before]
        return await vector_store.delete_rows_by_uuid(added, executor=executor)
    now = vector_store.get_row_uuids(file_id)
    added = [u for u in now if u not in before]
    return vector_store.delete_rows_by_uuid(added)


#: One writer per file_id (FILES-01 F02). Only pgvector has a shared database to lock in;
#: tests/conftest.py installs NoFileWriteLock for the in-memory table models.
file_write_lock = (
    PgAdvisoryFileLock(PSQLDatabase.get_pool)
    if VECTOR_DB_TYPE == VectorDBType.PGVECTOR
    else NoFileWriteLock()
)

#: HTTP 409 when another write of the same file_id did not finish in time.
FILE_BUSY_STATUS = 409


async def store_data_in_vector_db(
    data: Iterable[Document],
    file_id: str,
    user_id: str = "",
    clean_content: bool = False,
    executor=None,
    document_origin_type: str = DocumentOriginType.ORGANIC.value,
    filename: str = None,
    link: str = None,
    subscription_id: str = None,
    tenant_id: str = None,
    replace: bool = False,
    still_wanted: Optional[StillWanted] = None,
) -> dict:
    """Store one file's chunks while holding that file_id's write lock.

    SIMULTANEOUS WRITES (FILES-01 F02). Without the lock, two `replace` uploads of one
    file_id both captured the same original rows, both inserted, and each deleted only
    its own capture -- leaving BOTH new versions retrievable, with the first reporting
    `complete`. Measured through the real route; see app/services/file_write_lock.py.
    Held from before the captures to after the last delete, so the second writer
    supersedes the first. Everything else is `_store_data_in_vector_db_unlocked`.
    """

    async def _stop_waiting():
        await _stop_if_caller_gone(still_wanted, "waiting for another write of this file")

    try:
        async with file_write_lock.hold(
            file_id, stop_waiting=_stop_waiting, max_wait=FILE_WRITE_LOCK_WAIT_SECONDS
        ):
            return await _store_data_in_vector_db_unlocked(
                data, file_id, user_id, clean_content, executor, document_origin_type,
                filename, link, subscription_id, tenant_id, replace, still_wanted,
            )
    except CallerGone as gone:
        # Only reachable while WAITING: inside the section the unlocked body turns
        # CallerGone into its own 499 after undoing what it wrote. Here nothing was.
        logger.warning(
            "Caller stopped waiting for the write lock | File ID: %s | nothing written",
            file_id,
        )
        raise HTTPException(
            status_code=CALLER_GONE_STATUS,
            detail={
                "message": "The caller stopped waiting before the file was stored; "
                "nothing from this request was kept.",
                "stage": gone.stage,
                "rows_removed": 0,
            },
        ) from gone
    except FileWriteBusy as busy:
        raise HTTPException(
            status_code=FILE_BUSY_STATUS,
            detail=(
                f"Another upload of this file was still being stored after "
                f"{busy.waited:.0f}s; nothing from this request was stored. "
                "Retry once it has finished."
            ),
        ) from busy


async def _store_data_in_vector_db_unlocked(
    data: Iterable[Document],
    file_id: str,
    user_id: str = "",
    clean_content: bool = False,
    executor=None,
    document_origin_type: str = DocumentOriginType.ORGANIC.value,
    filename: str = None,
    link: str = None,
    subscription_id: str = None,
    tenant_id: str = None,
    replace: bool = False,
    still_wanted: Optional[StillWanted] = None,
) -> dict:
    """Store one file's chunks. With `replace`, supersede the file's current rows.

    ABANDONED REQUESTS (FILES-01 F04). With `still_wanted` (a route passes
    `caller_still_waiting(request)`), the write stops once the caller has gone: before the
    first insert, before every later batch, and once more after the last insert -- the
    last point at which the result can still be undone. Anything this call inserted is
    then removed, the superseded version of a replacement is NOT deleted, and `CallerGone`
    becomes a 499. So a caller that timed out, and told its user the upload failed, never
    finds the file retrievable afterwards. See `CallerGone` for the measurement.

    That guarantee needs a store that can list its rows (`get_row_uuids`) -- pgvector,
    which is what runs in production. On Atlas (no row listing) the write still STOPS at
    the next check, but rows already inserted by an additive upload stay, and the 499
    reports `rows_removed: null` (unknown) rather than claiming they were removed.
    (`replace` is already refused there with a 501.)

    REPLACEMENT SEMANTICS (FILES-01 F3, contract agreed with Core 2026-09-20).

    Measured before this existed: a second upload under the same file_id ADDED rows. Both
    versions stayed retrievable under one identity, a query returned the old limit and the
    new limit side by side, and nothing on either row said which was current. The scoped
    delete that handles the OCR->native swap keys on `text_source`, a PRODUCER axis, so it
    cannot separate two versions from the same producer -- two .txt uploads both carry
    `text_source = None`.

    `replace` captures the file's CURRENT row primary keys BEFORE the insert, inserts, and
    then deletes exactly those captured rows. Three properties, in the order they matter:

    1. The capture is taken BEFORE the insert and is a list of ROW identities, not "delete
       everything except what I just wrote". Those are not the same instruction. If the new
       version produces a chunk byte-identical to an old one -- the ordinary case when a
       document is edited in one place -- an "except what I wrote" rule either deletes the
       row it just created or spares a superseded one. The primary key cannot be confused
       this way, and it is why the identity is the row and not its content or digest.
    2. Insert first, delete second, so the document never passes through zero rows. A
       reader querying during the swap sees the old version or both, never nothing. This is
       the same ordering the OCR escalation path already uses.
    3. A failed insert never removes the old version. Two different mechanisms, and the
       second was missing until independent review demonstrated the loss: the single-shot
       path RAISES before `delete_rows_by_uuid` is reached, and the BATCHED paths (the
       production default is EMBEDDING_BATCH_SIZE=500) roll back only the rows this call
       inserted instead of deleting by file_id. The earlier wording here claimed the first
       mechanism covered both. It did not: a failure on any batch after the first left the
       file with ZERO rows and answered 400, so a caller retrying only on 5xx would have
       treated the document as done with the only good copy gone.

    The count removed is reported, never assumed. A replacement that did not remove what it
    superseded leaves stale content retrievable, which is a fact the caller has to receive
    rather than infer from a 200.
    """
    superseded_rows = None
    if replace:
        if not hasattr(vector_store, "get_row_uuids"):
            # Refuse rather than silently ingest without replacing. A caller that asked to
            # supersede and got a 200 would believe the old version is gone.
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail=(
                    "replace is not supported by this vector store; nothing was stored. "
                    "The previous version would have remained retrievable."
                ),
            )
        if isinstance(vector_store, AsyncPgVector):
            superseded_rows = await vector_store.get_row_uuids(
                file_id, user_id=user_id or None, tenant_id=tenant_id, executor=executor
            )
            all_rows_before = await vector_store.get_row_uuids(
                file_id, user_id=user_id or None, executor=executor
            )
        else:
            superseded_rows = vector_store.get_row_uuids(
                file_id, user_id=user_id or None, tenant_id=tenant_id
            )
            all_rows_before = vector_store.get_row_uuids(file_id, user_id=user_id or None)
        # ROWS OF THIS CALLER'S OWN FILE that the TENANT filter cannot see, and therefore
        # cannot supersede. Counted because independent review found the silent case:
        # rows written before `tenant_id` was populated carry no such key, so a
        # tenant-scoped capture returns NOTHING for them. The delete then removes 0 of 0
        # captured rows and `removed == len(captured)` reads as a complete replacement --
        # while the old version is still there and still retrievable.
        #
        # SCOPED BY `user_id`, and that scoping is the whole correctness of this number.
        # It was unscoped at first, which swept in rows belonging to ANY tenant that
        # happened to use the same `file_id` -- and `file_id` arrives in the form body,
        # so a caller chooses it. Measured 2026-09-20: tenant B held 4 rows under
        # `quarterly-board-pack`; tenant A uploaded its own file under that name and
        # replaced it, and got back `out_of_scope_rows: 4` with `status: incomplete`
        # against a control of 0 and `complete`. Three defects in one number -- an
        # existence oracle for a caller-chosen id, the exact row count of a document the
        # caller is not entitled to, and a FALSE ALARM about the caller's own data that
        # a consumer renders to a person as "a previous version may still be
        # retrievable".
        #
        # `user_id` keeps exactly the case this field exists for -- same owner, missing
        # tenant key -- and excludes a stranger's rows, whose `user_id` differs. Same
        # shape as the `/ids` disclosure fixed in #38: an unscoped primitive reachable
        # from a request.
        #
        # A count, never content: the caller already named this file_id, and a number is
        # what it takes to stop a 200 meaning "the old version is gone" when it is not.
        out_of_scope_rows = max(0, len(all_rows_before) - len(superseded_rows))

    # Named (it was generated inline) so the index receipt can read back exactly the rows
    # of THIS write -- see `_index_receipt`.
    ingest_id = str(uuid.uuid4())

    # Run document preparation in executor to avoid blocking the event loop
    loop = asyncio.get_running_loop()
    docs = await loop.run_in_executor(
        executor,
        _prepare_documents_sync,
        data,
        file_id,
        user_id,
        clean_content,
        document_origin_type,
        filename,
        link,
        subscription_id,
        tenant_id,
        # F03: a new id for THIS write. Only a write that succeeds leaves rows carrying it:
        # a failed or abandoned one is rolled back (and a replacement deletes the version
        # it supersedes only after its own insert succeeded), so a reader always sees the
        # id that belongs to the content in front of them.
        ingest_id,
    )

    # F04: the rows this file ALREADY had, captured before anything is inserted, so an
    # abandoned write removes exactly what this call added. Deleting by file_id would
    # also destroy the prior version -- the additive default keeps earlier rows on
    # purpose, and under `replace` they are the only good copy until this call succeeds.
    #
    # A capture that fails must not fail the UPLOAD: the capture exists only for the rare
    # abandoned case, and a caller who is still waiting is owed their file. Without it an
    # abandoned write cannot be undone precisely, and the 499 then reports the rows it
    # left as unknown (None), never as 0.
    rows_before_insert = None
    if still_wanted is not None and hasattr(vector_store, "get_row_uuids"):
        try:
            if isinstance(vector_store, AsyncPgVector):
                rows_before_insert = await vector_store.get_row_uuids(
                    file_id, executor=executor
                )
            else:
                rows_before_insert = vector_store.get_row_uuids(file_id)
        except Exception as capture_error:  # noqa: BLE001 - see above: fail towards storing
            logger.warning(
                "Could not list existing rows for %s before insert (%s); an abandoned "
                "write of this request could not be undone precisely",
                file_id, type(capture_error).__name__,
            )

    try:
        await _stop_if_caller_gone(still_wanted, "before insert")
        if EMBEDDING_BATCH_SIZE <= 0:
            # synchronously embed the file and insert into vector store in one go
            if isinstance(vector_store, AsyncPgVector):
                ids = await vector_store.aadd_documents(
                    docs, ids=[file_id] * len(docs), executor=executor
                )
            else:
                ids = vector_store.add_documents(docs, ids=[file_id] * len(docs))
        else:
            # asynchronously embed the file and insert into vector store as it is embedding
            # to lessen memory impact and speed up slightly as the majority of the document
            # is inserted into db by the time it is fully embedded

            if isinstance(vector_store, AsyncPgVector):
                ids = await _process_documents_async_pipeline(
                    docs, file_id, vector_store, executor,
                    protected_row_uuids=superseded_rows,
                    still_wanted=still_wanted,
                )
            else:
                # Fallback to batched processing for sync vector stores
                ids = await _process_documents_batched_sync(
                    docs, file_id, vector_store, executor,
                    protected_row_uuids=superseded_rows,
                    still_wanted=still_wanted,
                )

        # F04: the last point at which this write can still be undone. A single-shot
        # insert cannot be interrupted part-way, so this is the check that catches a
        # caller who left DURING it -- the measured case.
        await _stop_if_caller_gone(still_wanted, "after insert")

        result = {"message": "Documents added successfully", "ids": ids, "docs": docs}
        result["index"] = await _index_receipt(file_id, ingest_id, len(docs), executor)

        if superseded_rows is not None:
            # Only now -- the new rows exist, so removing the old ones cannot empty the
            # document. Reached only on the success path; the except below re-raises.
            if isinstance(vector_store, AsyncPgVector):
                removed = await vector_store.delete_rows_by_uuid(
                    superseded_rows, executor=executor
                )
            else:
                removed = vector_store.delete_rows_by_uuid(superseded_rows)
            result["replacement"] = {
                "superseded_rows": len(superseded_rows),
                "removed": removed,
                # Rows for this file that the caller's own scope could not see and
                # therefore could not supersede. Zero is the ordinary case.
                "out_of_scope_rows": out_of_scope_rows,
                # `complete` requires BOTH: every captured row gone, AND nothing left
                # behind outside the capture's scope. Either shortfall means superseded
                # content is still retrievable, and saying `complete` would be the fake
                # success this receipt exists to prevent.
                "status": (
                    "complete"
                    if removed == len(superseded_rows) and out_of_scope_rows == 0
                    else "incomplete"
                ),
            }
        return result

    except CallerGone as gone:
        rolled_back = await _undo_abandoned_insert(file_id, rows_before_insert, executor)
        logger.warning(
            "Caller stopped waiting; write abandoned | File ID: %s | User ID: %s | stage: %s"
            " | rows removed: %s | superseded version kept: %s",
            file_id, user_id, gone.stage,
            "unknown (store cannot list rows)" if rolled_back is None else rolled_back,
            superseded_rows is not None,
        )
        raise HTTPException(
            status_code=CALLER_GONE_STATUS,
            detail={
                "message": "The caller stopped waiting before the file was stored; "
                "nothing from this request was kept.",
                "stage": gone.stage,
                "rows_removed": rolled_back,
            },
        ) from gone

    except Exception as e:
        logger.error(
            "Failed to store data in vector DB | File ID: %s | User ID: %s | Error: %s | Traceback: %s",
            file_id,
            user_id,
            str(e),
            traceback.format_exc(),
        )
        # FILES-01 F3 -- PROPAGATE, so the caller can attribute the failure.
        #
        # This used to return {"message": "An error occurred...", "error": str(e)}. Both that and the
        # success value are truthy dicts, so the four callers each invented their own way to read it
        # and only one was right:
        #     /summarize     `if not result or "error" in result:`  correct
        #     /local/embed   `if result:`                           ALWAYS true -> 200 {"status": true}
        #     /embed-upload  `if not result:`                       NEVER true  -> 200 {"status": true}
        #     /embed         has an `if "error" in result` check, but sets response_message = the RAW
        #                    exception and falls through to the 200 success return
        # A vector-store outage was therefore reported to the uploader and to Core as a successful
        # ingest with zero rows written -- and on /embed it also handed the caller str(e).
        #
        # My first fix returned None. That killed the fake success, but an independent review showed it
        # traded one harm for another: swallowing the exception left every store failure indistinguishable,
        # so an outage and a PERMANENT content fault both became a flat 500. `describe_failure` classifies
        # a psycopg2/sqlalchemy DataError as content (`_CONTENT_FAULT_TYPE_NAMES`) precisely because the
        # value being written is text extracted from the upload -- a NUL byte in a non-PDF extraction
        # reaches pgvector unmodified, since `clean_text` only runs when clean_content is True. Under the
        # None fix that permanent fault was answered 5xx, so a listener keying retry on 5xx would retry
        # forever a file that can never store. I introduced that; this corrects it.
        #
        # Raising is also the fix that cannot be misread: there is no sentinel value for a caller to
        # interpret, so `if result:` / `if not result:` / `"error" in result` are all moot. Every caller
        # already has `except Exception -> describe_failure`, the same seam the loader path uses, so an
        # outage becomes a retryable 503 that exonerates the file and a content fault stays a permanent
        # 400. The exception and traceback are logged here, where they happen, before it leaves.
        raise


@router.post("/local/embed")
async def embed_local_file(
    document: StoreDocument, request: Request, entity_id: str = None
):
    file_path = validate_file_path(RAG_UPLOAD_DIR, document.filepath)

    # Check if the file exists and if it is within the allowed upload directory
    if file_path is None or not os.path.exists(file_path):
        logger.warning("Path validation failed for local embed: %s", document.filepath)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=ERROR_MESSAGES.FILE_NOT_FOUND,
        )

    if not hasattr(request.state, "user"):
        user_id = entity_id if entity_id else "public"
    else:
        user_id = entity_id if entity_id else request.state.user.get("id")

    # Entitlement (D-KSPT-1): embedding writes under the resolved entity; that
    # entity must be within the token entitlement and write must be granted.
    ent = _require_entity(request, "write", user_id)
    tenant_id = ent["tenant_id"]

    try:
        # Loads through the shared `load_file_content`, like every other embed route,
        # instead of repeating get_loader + lazy_load here. That is what gives this
        # route the terminal verdicts too (KI-02 SP-01.5): the inline copy left an
        # encrypted or damaged workbook reported as a generic 400 here while /embed
        # answered honestly. The helper also owns the temp-encoding-file cleanup, so
        # the local `loader`/`finally` pair below is no longer needed.
        data, known_type, file_ext = await load_file_content(
            document.filename,
            document.file_content_type,
            file_path,
            request.app.state.thread_pool,
            still_wanted=caller_still_waiting(request),
        )

        # Empty-extraction guard (KI-02 WP-C): never store an empty extraction.
        # Returns the additive extraction receipt (KI-02 WP-G1) for the response.
        extraction_receipt = _assert_extractable_content(data, document.filename)

        result = await store_data_in_vector_db(
            data,
            document.file_id,
            user_id,
            clean_content=file_ext == "pdf",
            executor=request.app.state.thread_pool,
            filename=document.filename,
            tenant_id=tenant_id,
            still_wanted=caller_still_waiting(request),
        )

        if result:
            return {
                "status": True,
                "file_id": document.file_id,
                "filename": document.filename,
                "known_type": known_type,
                "extraction": extraction_receipt,
                "index": result.get("index"),
            }
        else:
            # Defensive only: `store_data_in_vector_db` now raises rather than returning a falsy
            # sentinel, so a store failure cannot reach here. Kept as a guard, and given the same
            # message its sibling routes use instead of the generic "Something went wrong :/" --
            # a string this lane's own tests forbid on the attributed path.
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to process/store the file data.",
            )
    except HTTPException as http_exc:
        logger.error(
            "HTTP Exception in embed_local_file | Status: %d | Detail: %s",
            http_exc.status_code,
            http_exc.detail,
        )
        raise http_exc
    except Exception as e:
        # FILES-01 F3 (re-review NOTE-2) -- the last raw `str(e)` on the intake surface.
        #
        # This handler carried BOTH of the defects already fixed on /text:
        #   * `ERROR_MESSAGES.DEFAULT(e)` interpolates the exception verbatim
        #     (`constants.py`: f"Something went wrong :/\n{err}"), so any failure reaching here
        #     handed the caller our internal text -- and at 400, telling Core's listener that a
        #     fault which may well be ours is the uploader's file and must not be retried.
        #   * the `"No pandoc was found" in str(e)` branch was DEAD (the loader failure it targets
        #     is converted to an HTTPException upstream and re-raised by the handler above) AND was
        #     the caller-influenceable substring match that an independent review broke on /text: a
        #     save-path OSError embeds our temp path, which is built from the uploader's filename.
        #
        # Both are now the shared, reviewed `describe_failure`: pandoc keeps its actionable operator
        # message via a match pinned to type and position, a service fault becomes a retryable 503
        # that exonerates the file, and anything unclassified keeps 400 without the raw text. The
        # exception and traceback stay in the log under the reference the caller is given.
        logger.error(
            "Error in embed_local_file | File: %s | Error: %s | Traceback: %s",
            document.filename,
            str(e),
            traceback.format_exc(),
        )
        raise failure_http_exception(e, document.filename) from e


async def _summarize_within_timeout(loop, executor, llm_instance, grouped):
    """Run the summarizer worker under a wall-clock bound (FILES-01 F04).

    `summarize_files` makes a synchronous LLM call; on a slow/hung model it would otherwise
    hold a pool thread and its request forever. `asyncio.wait_for` bounds the AWAIT, so the
    caller is freed after SUMMARY_TIMEOUT_SECONDS with `asyncio.TimeoutError`. It does NOT
    kill the worker thread (the future is cancelled; the thread runs on) -- documented in
    app/config.py -- but it stops a request hanging indefinitely, which is the reachable half.
    """
    return await asyncio.wait_for(
        loop.run_in_executor(executor, summarize_files, llm_instance, grouped),
        timeout=SUMMARY_TIMEOUT_SECONDS,
    )


async def _generate_summary_background(
    file_id: str,
    user_id: str,
    docs: List[Document],
    executor,
    llm_instance,
) -> None:
    """Generate and persist a file summary in the background (non-blocking)."""
    try:
        if SUM_UP_KNOWLEDGE_FILES is False:
            logger.info(f"Summary turned off [user_id=%s][file_id=%s]", user_id, file_id)
            return

        loop = asyncio.get_running_loop()
        summary = await _summarize_within_timeout(
            loop, executor, llm_instance, {file_id: docs}
        )
        if summary:
            s = summary[0]
            await upsert_file_summary(file_id, user_id, s["summary"], s["chunk_count"])
            logger.info(
                "Background summary completed for file %s (%d chunks)",
                file_id,
                s["chunk_count"],
            )
    except asyncio.TimeoutError:
        # A background task has no caller to answer; bounding it just stops one hung model
        # call from holding a pool thread's request past the limit. The embeddings are
        # already stored, so the file is fully usable without the summary.
        logger.warning(
            "Background summary timed out after %ss for file %s (embeddings preserved)",
            SUMMARY_TIMEOUT_SECONDS, file_id,
        )
    except Exception as e:
        logger.warning(
            "Background summary failed for file %s: %s (embeddings preserved)",
            file_id,
            e,
        )


@router.post("/embed")
async def embed_file(
    request: Request,
    background_tasks: BackgroundTasks,
    file_id: str = Form(...),
    file: UploadFile = File(...),
    entity_id: str = Form(None),
    document_owner_type: Optional[DocumentOwnerType] = Form(DocumentOwnerType.AGENT),
    document_origin_type: DocumentOriginType = Form(DocumentOriginType.ORGANIC),
    link: Optional[str] = Form(None),
    subscription_id: Optional[str] = Form(None),
    replace: bool = Form(False),
):
    response_status = True
    response_message = "File processed successfully."
    known_type = None
    extraction_receipt = None
    replacement_receipt = None
    index_receipt = None

    user_id = get_user_id(request, entity_id)
    logger.info(
        "[embed_file] request [file_id=%s][filename=%s][user_id=%s][owner_type=%s][origin_type=%s][subscription_id=%s]",
        file_id, file.filename, user_id, document_owner_type, document_origin_type, subscription_id,
    )
    # Before ANY work: a link we would refuse must not cost an upload, an extraction or an
    # embedding first. Refusing here also means nothing is written that we would then have
    # to unpick.
    _reject_ungoverned_link(link, file_id)
    validated_file_path = _make_unique_temp_path(user_id, file.filename)

    if validated_file_path is None:
        logger.warning("Path validation failed for embed: %s", file.filename)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=ERROR_MESSAGES.DEFAULT("Invalid request"),
            # Typed (CARD-P2-01 S1 D): a refused upload PATH, before any work -- fix the request.
            headers=_failure_headers("request:invalid_path"),
        )

    # Entitlement (D-KSPT-1): embedding writes under the resolved entity; that
    # entity must be within the token entitlement and write must be granted.
    ent = _require_entity(request, "write", user_id)
    tenant_id = ent["tenant_id"]

    try:
        os.makedirs(os.path.dirname(validated_file_path), exist_ok=True)
        await save_upload_file_async(file, validated_file_path)
        data, known_type, file_ext = await load_file_content(
            file.filename,
            file.content_type,
            validated_file_path,
            request.app.state.thread_pool,
            still_wanted=caller_still_waiting(request),
        )

        # Empty-extraction guard (KI-02 WP-C): never store an empty extraction.
        # Returns the additive extraction receipt (KI-02 WP-G1) for the response.
        extraction_receipt = _assert_extractable_content(data, file.filename)

        result = await store_data_in_vector_db(
            data=data,
            file_id=file_id,
            user_id=user_id,
            clean_content=file_ext == "pdf",
            executor=request.app.state.thread_pool,
            document_origin_type=document_origin_type.value,
            filename=file.filename,
            link=link,
            subscription_id=subscription_id,
            tenant_id=tenant_id,
            replace=replace,
            still_wanted=caller_still_waiting(request),
        )

        if not result:
            response_status = False
            response_message = "Failed to process/store the file data."
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to process/store the file data.",
            )

        replacement_receipt = result.get("replacement")
        index_receipt = result.get("index")

        logger.info(
            "[embed_file] stored [file_id=%s][chunks=%d][replace=%s][superseded=%s]",
            file_id, len(result.get("docs", [])), replace,
            (replacement_receipt or {}).get("removed"),
        )

        if "error" in result:
            response_status = False
            response_message = "Failed to process/store the file data."
            if isinstance(result["error"], str):
                response_message = result["error"]
            else:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="An unspecified error occurred.",
                )

        # Schedule summary generation as a background task (non-blocking)
        if (
            document_owner_type == DocumentOwnerType.KNOWLEDGE
            and llm is not None
            and VECTOR_DB_TYPE == VectorDBType.PGVECTOR
            and "docs" in result
        ):
            background_tasks.add_task(
                _generate_summary_background,
                file_id,
                user_id,
                result["docs"],
                request.app.state.thread_pool,
                llm,
            )

    except HTTPException as http_exc:
        response_status = False
        response_message = f"HTTP Exception: {http_exc.detail}"
        logger.error(
            "HTTP Exception in embed_file | Status: %d | Detail: %s",
            http_exc.status_code,
            http_exc.detail,
        )
        raise http_exc
    except Exception as e:
        # KI-02 SP-01.10 — same attribution the loader seam uses, for failures that happen OUTSIDE
        # loading (vector-store writes, storage). A connection error to the vector DB is our fault and
        # is ours -- and SP-01.10b is what actually makes that true: psycopg2 and sqlalchemy
        # errors are not OSError subclasses, so until module-based detection existed this comment
        # described an intention the code did not implement. The raw exception stays in the log.
        response_status = False
        raise failure_http_exception(e, getattr(file, "filename", None))
    finally:
        await cleanup_temp_file_async(validated_file_path)

    return {
        "status": response_status,
        "message": response_message,
        "file_id": file_id,
        "filename": file.filename,
        "known_type": known_type,
        "extraction": extraction_receipt,
        # KC-FILES-1: the INDEX state, read back from the store; `extraction` is the parse.
        "index": index_receipt,
        # PRESENT ONLY when the caller asked to replace, so every existing response keeps
        # its exact shape. Absent means "nothing was superseded", never "we did not check".
        **({"replacement": replacement_receipt} if replacement_receipt is not None else {}),
    }


@router.get("/documents/{id}/context")
async def load_document_context(request: Request, id: str):
    ent = _require_action(request, "read")
    ids = [id]
    try:
        if isinstance(vector_store, AsyncPgVector):
            documents = await vector_store.get_documents_by_ids(
                ids, executor=request.app.state.thread_pool
            )
        else:
            documents = vector_store.get_documents_by_ids(ids)

        # Entitlement filter (D-KSPT-1): only the owning entity's document is
        # visible. An id outside the entitlement is not found and not disclosed.
        documents = [
            d for d in documents if d.metadata.get("user_id") in ent["entity_ids"]
        ]
        if not documents:
            raise HTTPException(
                status_code=404, detail="The specified file_id was not found"
            )

        # Ensure documents list is not empty
        if not documents:
            raise HTTPException(
                status_code=404, detail="No document found for the given ID"
            )

        return process_documents(documents)
    except HTTPException as http_exc:
        logger.error(
            "HTTP Exception in load_document_context | Status: %d | Detail: %s",
            http_exc.status_code,
            http_exc.detail,
        )
        raise http_exc
    except Exception as e:
        # Kept at 400 (the status this route already returned) -- this change removes the
        # raw exception text, not the status contract.
        raise client_safe_error(
            e, f"Error loading document context | Document ID: {id}",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


@router.post("/embed-upload")
async def embed_file_upload(
    request: Request,
    file_id: str = Form(...),
    uploaded_file: UploadFile = File(...),
    entity_id: str = Form(None),
    replace: bool = Form(False),
):
    user_id = get_user_id(request, entity_id)

    validated_temp_file_path = _make_unique_temp_path(user_id, uploaded_file.filename)

    if validated_temp_file_path is None:
        logger.warning(
            "Path validation failed for embed-upload: %s", uploaded_file.filename
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=ERROR_MESSAGES.DEFAULT("Invalid request"),
            # Typed (CARD-P2-01 S1 D): a refused upload PATH, before any work -- fix the request.
            headers=_failure_headers("request:invalid_path"),
        )

    # Entitlement (D-KSPT-1): write under the resolved entity, which must be
    # within the token entitlement and have write granted.
    ent = _require_entity(request, "write", user_id)
    tenant_id = ent["tenant_id"]
    extraction_receipt = None
    replacement_receipt = None
    index_receipt = None

    try:
        os.makedirs(os.path.dirname(validated_temp_file_path), exist_ok=True)
        await save_upload_file_async(uploaded_file, validated_temp_file_path)
        data, known_type, file_ext = await load_file_content(
            uploaded_file.filename,
            uploaded_file.content_type,
            validated_temp_file_path,
            request.app.state.thread_pool,
            still_wanted=caller_still_waiting(request),
        )

        # Empty-extraction guard (KI-02 WP-C): never store an empty extraction.
        # Returns the additive extraction receipt (KI-02 WP-G1) for the response.
        extraction_receipt = _assert_extractable_content(data, uploaded_file.filename)

        result = await store_data_in_vector_db(
            data,
            file_id,
            user_id,
            clean_content=file_ext == "pdf",
            executor=request.app.state.thread_pool,
            filename=uploaded_file.filename,
            tenant_id=tenant_id,
            replace=replace,
            still_wanted=caller_still_waiting(request),
        )

        if not result:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to process/store the file data.",
            )

        replacement_receipt = result.get("replacement")
        index_receipt = result.get("index")
    except HTTPException as http_exc:
        logger.error(
            "HTTP Exception in embed_file_upload | Status: %d | Detail: %s",
            http_exc.status_code,
            http_exc.detail,
        )
        raise http_exc
    except Exception as e:
        # KI-02 SP-01.10 — see `describe_failure`. Attribution by status code, sentence to the caller,
        # exception and traceback to the log under a shared reference.
        raise failure_http_exception(e, uploaded_file.filename)
    finally:
        await cleanup_temp_file_async(validated_temp_file_path)

    return {
        "status": True,
        "message": "File processed successfully.",
        "file_id": file_id,
        "filename": uploaded_file.filename,
        "known_type": known_type,
        "extraction": extraction_receipt,
        "index": index_receipt,
        **({"replacement": replacement_receipt} if replacement_receipt is not None else {}),
    }


# response_model as on `/query` (#45, F-QC1): SIBLING ROUTE, MEASURED byte-identical on the
# SUCCESS path. The model describes only the 2xx body, which this route reaches ONLY with a
# non-empty list (an empty result raises 404 before returning). That 404 -- `{"detail": ...}` --
# is produced by the exception handler, NOT the response_model, so declaring the model here does
# not touch it; byte-identity of both the 200 body and the 404 body was proven before/after (see
# the test file). Empty-result behaviour therefore DIFFERS from `/query` and `/query/{entity_id}`,
# which return `[]` 200: that difference is real and undocumented, so it is PINNED in the test
# file rather than changed here (changing it would move the wire and is Core/Demian's call).
# `metadata` stays an OPEN dict for the same silent-deletion reason as `/query`.
@router.post("/query_multiple", response_model=List[QueryHit])
async def query_embeddings_by_file_ids(request: Request, body: QueryMultipleBody):
    # Entitlement (D-KSPT-1): file ids are only filters. Constrain retrieval to
    # the authorized entity set and defensively drop any document owned by an
    # entity outside the entitlement.
    ent = _require_action(request, "read")
    try:
        # Get the embedding of the query text
        embedding = await asyncio.to_thread(get_cached_query_embedding, body.query)

        filters = {"file_id": body.file_ids, "user_id": list(ent["entity_ids"])}

        # Perform hybrid (or dense-only) search filtered by the file_ids in metadata
        documents = await _retrieve_documents(
            request,
            body.query,
            embedding,
            body.k,
            filters,
        )

        documents = _authorized_only(documents, ent["entity_ids"])

        # Empty result aligned to [] (200), matching /query and /query/{entity_id}.
        # Was 404 {"detail":"No documents found for the given query"}; that divergence
        # was pinned by #52 and is now removed. Core has ZERO call sites of this route
        # (`git grep query_multiple` == 0 at Core 881a124cf and Candidate B) and asked
        # Files to unify empty -> []/200 in a separate explicit PR; see
        # C:/fswt/.coord/CORE-TO-FILES-CONTRACT-ANSWERS-20260921.md (Q3). This branch
        # covers both "no hits" and "hits all filtered out by entitlement" -- exactly as
        # /query collapses both into [] -- so no auth/validation error is masked here
        # (auth is enforced by _require_action above; a genuine fault still raises 500).
        if not documents:
            return []

        return _on_the_wire(documents)
    except HTTPException as http_exc:
        logger.error(
            "HTTP Exception in query_embeddings_by_file_ids | Status: %d | Detail: %s",
            http_exc.status_code,
            http_exc.detail,
        )
        raise http_exc
    except Exception as e:
        raise client_safe_error(e, f"Error in query multiple embeddings | File IDs: {body.file_ids}")


@router.post("/text")
async def extract_text_from_file(
    request: Request,
    file_id: str = Form(...),
    file: UploadFile = File(...),
    entity_id: str = Form(None),
):
    """
    Extract text content from an uploaded file without creating embeddings.
    Returns the raw text content for text parsing purposes.
    """
    user_id = get_user_id(request, entity_id)
    validated_temp_file_path = _make_unique_temp_path(user_id, file.filename)

    if validated_temp_file_path is None:
        logger.warning("Path validation failed for text extraction: %s", file.filename)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=ERROR_MESSAGES.DEFAULT("Invalid request"),
            # Typed (CARD-P2-01 S1 D): a refused upload PATH, before any work -- fix the request.
            headers=_failure_headers("request:invalid_path"),
        )

    # Entitlement (D-KSPT-1): /text only extracts and returns text from the
    # uploaded bytes; it writes no vectors, so it is a READ operation (Core mints
    # act=['read'] for it). The resolved entity must be within the entitlement.
    _require_entity(request, "read", user_id)

    try:
        os.makedirs(os.path.dirname(validated_temp_file_path), exist_ok=True)
        await save_upload_file_async(file, validated_temp_file_path)
        data, known_type, file_ext = await load_file_content(
            file.filename,
            file.content_type,
            validated_temp_file_path,
            request.app.state.thread_pool,
            still_wanted=caller_still_waiting(request),
        )

        # Extract text content from loaded documents
        text_content = extract_text_from_documents(data, file_ext)

        return {
            "text": text_content,
            "file_id": file_id,
            "filename": file.filename,
            "known_type": known_type,
            # CARD-P2-01 S1 (additive): the SAME extraction receipt the embed routes return, so a
            # /text caller can tell complete / partial / empty / degraded from a TYPED field instead
            # of inferring it from the text. Before this, an empty or partial extraction here was a
            # 200 whose only signal was the string itself. /text stores nothing and never refused an
            # empty read, so it still does not: `status: "empty"` rides a 200 on this route.
            "extraction": _extraction_receipt(data),
        }

    except HTTPException as http_exc:
        logger.error(
            "HTTP Exception in extract_text_from_file | Status: %d | Detail: %s",
            http_exc.status_code,
            http_exc.detail,
        )
        raise http_exc
    except Exception as e:
        # FILES-01 F2 -- the last caller-facing `str(e)` on the /text intake path. (NOT the last in the
        # file: /local/embed's else-branch still returns ERROR_MESSAGES.DEFAULT(e), which interpolates
        # str(e) verbatim. That route is outside this increment; recorded, not silently absorbed.)
        #
        # `save_upload_file_async` (SP-01.13) and `load_file_content` (SP-01.10) now raise
        # `HTTPException` and are re-raised untouched above. Two calls in the `try` are behind neither
        # seam: `os.makedirs`, whose `PermissionError`/`OSError` carries OUR temp directory in `str(e)`,
        # and `extract_text_from_documents`. Both landed here and were echoed to the caller verbatim --
        # proven at route level, with an injected marker that reached the response body.
        #
        # Worse than the disclosure: every one of them was answered 400, telling the caller their file is
        # bad and telling Core's listener not to retry, for faults that are ours. `describe_failure`
        # attributes it instead -- a service fault becomes a retryable 503 that exonerates the file, a
        # missing pandoc keeps its actionable operator message, and anything unclassified keeps its 400
        # but says the cause is not established rather than guessing. The exception and traceback stay in
        # the log, under the reference the caller is given.
        #
        # The `"No pandoc was found"` branch that stood here is gone deliberately, not dropped: it could
        # no longer execute (the loader failure it targets is converted to an `HTTPException` upstream),
        # and the answer it produced now comes from `describe_failure` where it is reachable again.
        logger.error(
            "Error during text extraction | File: %s | Error: %s | Traceback: %s",
            file.filename,
            str(e),
            traceback.format_exc(),
        )
        raise failure_http_exception(e, file.filename) from e
    finally:
        await cleanup_temp_file_async(validated_temp_file_path)


@router.post("/summarize/{entity_id}")
async def summarize_entity_files(
    request: Request,
    entity_id: str,
    file_id: str = Form(...),
    knowledge_id: str = Form(...),
):
    """Retrieve all documents for an entity, group by file_id, summarize each file,
    and embed the combined summary into the vector store under the given file_id."""
    if llm is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM provider not configured. Set LLM_PROVIDER env var.",
        )

    user_id = get_user_id(request, entity_id)
    # Entitlement (D-KSPT-1): summarization reads the entity's documents and
    # writes the summary under knowledge_id. Both the source entity and the
    # destination knowledge id must be within the token entitlement, and write
    # must be granted.
    ent = _require_entity(request, "write", user_id)
    if str(knowledge_id) not in ent["entity_ids"]:
        raise HTTPException(
            status_code=403, detail="Not authorized for the requested knowledge id"
        )
    tenant_id = ent["tenant_id"]
    logger.info(
        "[summarize_entity_files] request [entity_id=%s][user_id=%s][file_id=%s][knowledge_id=%s]",
        entity_id, user_id, file_id, knowledge_id,
    )

    try:
        # Try to load cached summaries first (PGVector only)
        cached_summaries = []
        cached_file_ids = set()
        if VECTOR_DB_TYPE == VectorDBType.PGVECTOR:
            try:
                cached_summaries = await get_summaries_by_user(user_id)
                cached_file_ids = {s["file_id"] for s in cached_summaries}
            except Exception as cache_err:
                logger.warning("Failed to load cached summaries: %s", cache_err)

        if isinstance(vector_store, AsyncPgVector):
            grouped_docs = await vector_store.get_documents_grouped_by_file_id(
                user_id=user_id, executor=request.app.state.thread_pool
            )
        else:
            grouped_docs = vector_store.get_documents_grouped_by_file_id(
                user_id=user_id
            )

        if not grouped_docs:
            logger.info("[summarize_entity_files] no documents found [entity_id=%s]", entity_id)
            return {
                "entity_id": entity_id,
                "file_count": 0,
                "summaries": [],
            }

        logger.info(
            "[summarize_entity_files] documents loaded [entity_id=%s][total_files=%d][cached=%d][to_compute=%d]",
            entity_id, len(grouped_docs), len(cached_file_ids),
            sum(1 for fid in grouped_docs if fid not in cached_file_ids),
        )

        # Build results: use cached summaries where available, compute on-the-fly for the rest
        summaries = []
        files_to_summarize = {}

        for fid, docs in grouped_docs.items():
            if fid in cached_file_ids:
                cached = next(s for s in cached_summaries if s["file_id"] == fid)
                summaries.append({
                    "file_id": fid,
                    "summary": cached["summary"],
                    "chunk_count": cached["chunk_count"],
                })
            else:
                files_to_summarize[fid] = docs

        # Compute on-the-fly summaries for files without cache
        if files_to_summarize:
            loop = asyncio.get_running_loop()
            try:
                on_the_fly = await _summarize_within_timeout(
                    loop, request.app.state.thread_pool, llm, files_to_summarize
                )
            except asyncio.TimeoutError as timeout_error:
                # F04: bound the request rather than hang it. A retryable 503 -- the model
                # did not answer in time; this is not the file's fault and not a fake
                # success (we return no summary rather than an empty/invented one).
                logger.warning(
                    "On-the-fly summary timed out after %ss for entity %s (%d file(s))",
                    SUMMARY_TIMEOUT_SECONDS, entity_id, len(files_to_summarize),
                )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=(
                        "Summary generation timed out; nothing was summarised. Retry, or "
                        "request fewer files."
                    ),
                ) from timeout_error
            summaries.extend(on_the_fly)

            # Persist newly computed summaries to DB for future requests
            if VECTOR_DB_TYPE == VectorDBType.PGVECTOR:
                for s in on_the_fly:
                    try:
                        await upsert_file_summary(
                            s["file_id"], user_id, s["summary"], s["chunk_count"]
                        )
                    except Exception as persist_err:
                        logger.warning(
                            "Failed to persist summary for file %s: %s",
                            s["file_id"],
                            persist_err,
                        )

        # Embed the combined summary text into the vector store under the provided file_id
        combined_summary_text = "\n\n".join(
            s["summary"] for s in summaries if s.get("summary")
        )
        if combined_summary_text:
            summary_documents = [Document(
                page_content=combined_summary_text,
                metadata={"source": entity_id},
            )]
            result = await store_data_in_vector_db(
                data=summary_documents,
                file_id=file_id,
                user_id=knowledge_id,
                clean_content=False,
                executor=request.app.state.thread_pool,
                tenant_id=tenant_id,
                still_wanted=caller_still_waiting(request),
            )
            if not result or "error" in result:
                error_detail = result.get("error", "Unknown error") if result else "No result"
                logger.error(
                    "Failed to embed summary for entity %s | file_id: %s | Error: %s",
                    entity_id,
                    file_id,
                    error_detail,
                )
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Summary generated but embedding failed: {error_detail}",
                )

        return {
            "entity_id": entity_id,
            "file_id": file_id,
            "file_count": len(grouped_docs),
            "summaries": summaries,
        }
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        logger.error(
            "Error summarizing files for entity %s | Error: %s | Traceback: %s",
            entity_id,
            str(e),
            traceback.format_exc(),
        )
        # FILES-01 F3 -- this handler became REACHABLE for store failures when
        # `store_data_in_vector_db` started propagating instead of swallowing, so leaving `str(e)` here
        # would have turned a fix into a new leak on a route that previously never saw those exceptions.
        # Same reviewed contract as every other intake path: attribution by status code, a sentence plus
        # a reference to the caller, the exception and traceback to the log.
        #
        # `None`, not `file_id`: this route has no filename in scope, and passing the id put an
        # internal identifier where the sentence says "filename" -- which would have told a user to
        # "shorten the file name" of something that is not a name they chose. `describe_failure`
        # falls back to "the uploaded file": vaguer, but not wrong.
        raise failure_http_exception(e, None) from e
