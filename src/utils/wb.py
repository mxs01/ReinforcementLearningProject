"""
@fileoverview: Utility methods to interact with W&B Api like downloading model artifacts
and bulk-deleting artifacts/runs using multithreading.
"""

import logging
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from utils.constants import DOWNLOADED_MODELS_DIR

import urllib3
import wandb
from wandb.apis.public import Api as WandbApi

# Suppress noisy "Connection pool is full, discarding connection" warnings that
# appear when the thread count exceeds urllib3's default pool size.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)


def download_model_artifact(artifact_name: str, run_path: str, tag: str) -> str:
    """Utility Method to download model artifact from W&B.

    Args:
            artifact_name (str): Name of the model artifact.
            run_path (str): W&B path containing at least "entity/project" (a run_id suffix is ignored).
            tag (str): Alias tag of the artifact to download.

    Returns:
            str: Path to the downloaded artifact file.
    """
    api = wandb.Api(timeout=60)
    logging.info(f"Downloading artifact {artifact_name}:{tag} from run {run_path}...")

    # Extract entity and project from run_path (entity/project[/...])
    parts = run_path.split("/")
    if len(parts) < 2:
        raise ValueError(f"run_path must be at least 'entity/project', got: {run_path}")
    entity, project = parts[0], parts[1]

    artifact_path = f"{entity}/{project}/{artifact_name}:{tag}"
    logging.info(f"Downloading artifact {artifact_name}:{tag} — full path: {artifact_path}")
    artifact = api.artifact(artifact_path)

    artifact_dir = artifact.download(root=DOWNLOADED_MODELS_DIR)
    return artifact_dir


# ---------------------------------------------------------------------------
#  Bulk deletion helpers
# ---------------------------------------------------------------------------

# The W&B Python client uses urllib3 under the hood.  Its default connection
# pool size is 10, so using more threads than that causes harmless but noisy
# "Connection pool is full" warnings.  We cap the default worker count at 10
# to stay within that limit while still giving good throughput.
_DEFAULT_MAX_WORKERS = 10
_MAX_RETRIES = 3
_RETRY_BACKOFF_BASE = 5  # seconds; waits 5, 10, 20 ...


@dataclass
class DeletionResult:
    """Aggregated result of a bulk deletion operation."""

    deleted: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)


def _delete_with_retry(delete_fn: Callable[[], None], label: str) -> tuple[str, bool, str]:
    """Call ``delete_fn`` with exponential-backoff retries on server errors.

    Retries on HTTP 500 / timeout errors up to ``_MAX_RETRIES`` times.

    Args:
        delete_fn: A zero-argument callable that performs the actual deletion.
        label: Human-readable identifier for logging.

    Returns:
        Tuple of ``(label, success, message)``.
    """
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            delete_fn()
            return (label, True, "deleted")
        except Exception as exc:
            err = str(exc)
            is_retryable = "500" in err or "timeout" in err.lower() or "deadline" in err.lower()
            if is_retryable and attempt < _MAX_RETRIES:
                wait = _RETRY_BACKOFF_BASE * (2 ** (attempt - 1))
                logging.info(f"Retrying {label} in {wait}s (attempt {attempt}/{_MAX_RETRIES}): {err}")
                time.sleep(wait)
            else:
                return (label, False, err)
    return (label, False, "max retries exceeded")


def _delete_single_artifact_version(version: "wandb.Artifact") -> tuple[str, bool, str]:
    """Delete a single artifact version. Intended to run inside a thread.

    Args:
        version: A W&B ``Artifact`` object (a specific version).

    Returns:
        Tuple of ``(qualified_name, success, message)``.
    """
    qualified = f"{version.name} (v{version.version})"
    return _delete_with_retry(lambda: version.delete(delete_aliases=True), qualified)


def _extract_version_number(version: "wandb.Artifact") -> int | None:
    """Extract the integer version number from an artifact version.

    ``version.version`` is typically a string like ``"v0"``, ``"v42"``, etc.
    We strip the leading ``v`` and parse the remainder as an integer.  Returns
    ``None`` if parsing fails.
    """
    raw = str(version.version)
    raw = raw.lstrip("v")
    try:
        return int(raw)
    except (ValueError, TypeError):
        return None


def _fetch_artifact_version(api: WandbApi, artifact_path: str) -> tuple[str, "wandb.Artifact | None", str]:
    """Fetch a single artifact version by its fully qualified path.

    Returns:
        Tuple of ``(artifact_path, artifact_or_none, error_message)``.
    """
    try:
        artifact = api.artifact(artifact_path)
        return (artifact_path, artifact, "")
    except Exception as exc:
        return (artifact_path, None, str(exc))


def _get_run_username(run: "wandb.apis.public.Run") -> str | None:
    """Extract the W&B username from a run object.

    The username lives in ``run._attrs["user"]["username"]`` rather than being
    directly accessible as ``run.user``.
    """
    try:
        return run._attrs.get("user", {}).get("username")
    except Exception:
        return None


def _get_artifact_logged_by_user(version: "wandb.Artifact", user: str) -> bool:
    """Check whether an artifact version was logged by a run owned by ``user``.

    The W&B ``Artifact`` object exposes ``.logged_by()`` which returns the run
    that created it.  We compare the run's username extracted from its internal
    attrs dict.
    """
    try:
        source_run = version.logged_by()
        if source_run is None:
            return False
        return _get_run_username(source_run) == user
    except Exception:
        return False


def delete_artifacts(
    entity: str,
    project: str,
    *,
    artifact_type: str = "model",
    name_pattern: str | None = None,
    keep_aliases: set[str] | None = None,
    user: str | None = None,
    delete_whole_collection: bool = False,
    dry_run: bool = False,
    max_workers: int = _DEFAULT_MAX_WORKERS,
    batch_size: int = 100,
    max_version: int | None = None,
) -> DeletionResult:
    """Delete artifact versions from a W&B project using multiple threads.

    When ``delete_whole_collection`` is ``True`` *and* no ``keep_aliases`` or
    ``user`` filter is set, versions are fetched from matched collections in
    pages of ``batch_size`` and deleted in parallel.  This avoids the W&B
    server-side "context deadline exceeded" error that occurs when trying to
    delete very large collections in a single API call.

    Args:
        entity: W&B entity (team or user).
        project: W&B project name.
        artifact_type: Only consider artifacts of this type (default ``"model"``).
        name_pattern: Optional regex applied to the artifact *collection* name.
            Only collections whose name matches are processed.
        keep_aliases: Set of alias strings (e.g. ``{"best", "latest"}``) whose
            versions should be preserved.  ``None`` means keep nothing.
        user: Only delete artifact versions logged by runs belonging to this
            W&B username.  ``None`` means no user filtering.
        delete_whole_collection: Delete all versions of matching collections
            in batches instead of applying per-version filters.  Incompatible
            with ``keep_aliases`` and ``user`` (falls back to per-version mode).
        dry_run: If ``True``, only log what *would* be deleted without actually
            deleting anything.
        max_workers: Number of threads for parallel deletion.
        batch_size: Number of versions to fetch and delete per batch when using
            ``delete_whole_collection`` (default 100).
        max_version: If set, only delete artifact versions whose version number
            is strictly less than this value (e.g. ``max_version=20000`` deletes
            v0 through v19999).  ``None`` means no version filtering.

    Returns:
        A ``DeletionResult`` summarising deleted / skipped / failed items.
    """
    api: WandbApi = wandb.Api(timeout=60)
    result = DeletionResult()

    compiled_pattern = re.compile(name_pattern) if name_pattern else None
    keep_aliases = keep_aliases or set()

    collections = list(api.artifact_type(type_name=artifact_type, project=f"{entity}/{project}").collections())
    matched_collections = [c for c in collections if not compiled_pattern or compiled_pattern.search(c.name)]

    if not matched_collections:
        logging.info("No artifact collections matched the name pattern.")
        return result

    # -- Fast path: batch-delete all versions of matched collections ------------
    can_bulk_delete = delete_whole_collection and not keep_aliases and not user
    if can_bulk_delete:
        for collection in matched_collections:
            logging.info(f"Batch-deleting versions of collection '{collection.name}'" + (f" with version < {max_version}" if max_version is not None else "") + " ...")
            total_deleted = 0
            batch_num = 0

            if max_version is not None:
                # Direct version construction: build artifact paths
                # ``entity/project/collection_name:vN`` for N in [0, max_version)
                # and fetch+delete them in batches.  This avoids the extremely
                # slow ``collection.artifacts()`` iterator.
                total_versions = max_version
                for start in range(0, total_versions, batch_size):
                    end = min(start + batch_size, total_versions)
                    batch_num += 1
                    paths = [f"{entity}/{project}/{collection.name}:v{n}" for n in range(start, end)]

                    if dry_run:
                        for p in paths:
                            result.deleted.append(p)
                        total_deleted += len(paths)
                        logging.info(f"[DRY RUN] Would delete batch {batch_num} (v{start}-v{end - 1}, {total_deleted}/{total_versions} total)")
                        continue

                    # Fetch artifact objects in parallel
                    fetched: list[wandb.Artifact] = []
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        fetch_futures = {pool.submit(_fetch_artifact_version, api, p): p for p in paths}
                        for future in as_completed(fetch_futures):
                            path, artifact, err = future.result()
                            if artifact is not None:
                                fetched.append(artifact)
                            else:
                                result.failed.append((path, f"fetch failed: {err}"))

                    # Delete fetched artifacts in parallel
                    if fetched:
                        with ThreadPoolExecutor(max_workers=max_workers) as pool:
                            del_futures = {pool.submit(_delete_single_artifact_version, v): v for v in fetched}
                            for future in as_completed(del_futures):
                                qualified, success, msg = future.result()
                                if success:
                                    result.deleted.append(qualified)
                                    total_deleted += 1
                                else:
                                    result.failed.append((qualified, msg))
                                    logging.warning(f"Failed to delete {qualified}: {msg}")
                    logging.info(f"Batch {batch_num} done (v{start}-v{end - 1}) — deleted {total_deleted} versions so far.")
            else:
                # No version filter — keep fetching + deleting until the
                # collection is empty.  Each call to collection.artifacts()
                # returns the *current* first page, so after deleting a
                # batch the next call gets the next set.
                while True:
                    batch: list[wandb.Artifact] = []
                    for version in collection.artifacts():
                        batch.append(version)
                        if len(batch) >= batch_size:
                            break

                    if not batch:
                        break

                    batch_num += 1
                    if dry_run:
                        for v in batch:
                            label = f"{v.name} (v{v.version})"
                            result.deleted.append(label)
                        total_deleted += len(batch)
                        logging.info(f"[DRY RUN] Would delete batch {batch_num} ({len(batch)} versions, {total_deleted} total)")
                        # In dry-run we can't re-fetch the same page forever, so
                        # just count one pass and stop.
                        break
                    else:
                        with ThreadPoolExecutor(max_workers=max_workers) as pool:
                            futures = {pool.submit(_delete_single_artifact_version, v): v for v in batch}
                            for future in as_completed(futures):
                                qualified, success, msg = future.result()
                                if success:
                                    result.deleted.append(qualified)
                                    total_deleted += 1
                                else:
                                    result.failed.append((qualified, msg))
                                    logging.warning(f"Failed to delete {qualified}: {msg}")
                        logging.info(f"Batch {batch_num} done — deleted {total_deleted} versions so far.")

            logging.info(f"Finished collection '{collection.name}': {total_deleted} versions deleted.")
        return result

    # -- Per-version path (supports keep_aliases / user / max_version filters) ---
    versions_to_delete: list[wandb.Artifact] = []
    for collection in matched_collections:
        logging.info(f"Scanning collection '{collection.name}' for versions to delete ...")
        for version in collection.artifacts():
            # --- version number filter ---
            if max_version is not None:
                ver_num = _extract_version_number(version)
                if ver_num is None or ver_num >= max_version:
                    result.skipped.append(f"{version.name} (v{version.version}) [version >= {max_version}]")
                    continue
            version_aliases: set[str] = set(version.aliases)
            if keep_aliases and version_aliases & keep_aliases:
                result.skipped.append(f"{version.name} (v{version.version}) [aliases: {version_aliases}]")
                continue
            if user and not _get_artifact_logged_by_user(version, user):
                result.skipped.append(f"{version.name} (v{version.version}) [user mismatch]")
                continue
            versions_to_delete.append(version)

    if not versions_to_delete:
        logging.info("No artifact versions matched the deletion criteria.")
        return result

    logging.info(f"{'[DRY RUN] ' if dry_run else ''}Found {len(versions_to_delete)} artifact version(s) to delete.")

    if dry_run:
        for v in versions_to_delete:
            name = f"{v.name} (v{v.version})"
            result.deleted.append(name)
            logging.info(f"[DRY RUN] Would delete {name}")
        return result

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_delete_single_artifact_version, v): v for v in versions_to_delete}
        for future in as_completed(futures):
            qualified, success, msg = future.result()
            if success:
                result.deleted.append(qualified)
                logging.info(f"Deleted {qualified}")
            else:
                result.failed.append((qualified, msg))
                logging.warning(f"Failed to delete {qualified}: {msg}")

    return result


def _delete_single_run(run: "wandb.apis.public.Run", delete_artifacts_too: bool) -> tuple[str, bool, str]:
    """Delete a single W&B run. Intended to run inside a thread.

    When ``delete_artifacts_too`` is ``False`` we pass that straight through to
    ``run.delete()``.  When it is ``True`` the caller is expected to have
    already removed the artifacts externally (see ``_purge_run_artifacts``)
    so we always call ``run.delete(delete_artifacts=False)`` to avoid the
    server-side timeout that occurs when the API tries to cascade-delete
    many artifact versions in a single request.

    Args:
        run: A W&B ``Run`` object.
        delete_artifacts_too: Legacy flag — kept for signature compatibility
            but the actual artifact deletion is handled separately.

    Returns:
        Tuple of ``(run_id, success, message)``.
    """
    return _delete_with_retry(lambda: run.delete(delete_artifacts=False), run.id)


def _purge_run_artifacts(
    run: "wandb.apis.public.Run",
    *,
    max_workers: int = _DEFAULT_MAX_WORKERS,
    batch_size: int = 100,
    dry_run: bool = False,
) -> DeletionResult:
    """Delete all artifact versions logged by a single run in batches.

    This avoids the W&B server-side ``context deadline exceeded`` error that
    occurs when ``run.delete(delete_artifacts=True)`` tries to cascade-delete
    many artifact versions in one API call.

    Args:
        run: A W&B ``Run`` object.
        max_workers: Number of threads for parallel deletion.
        batch_size: Artifact versions deleted per batch.
        dry_run: If ``True``, only log what *would* be deleted.

    Returns:
        A ``DeletionResult`` for the artifact versions of this run.
    """
    result = DeletionResult()
    try:
        artifacts = list(run.logged_artifacts())
    except Exception as exc:
        logging.warning(f"Could not fetch artifacts for run {run.id}: {exc}")
        return result

    if not artifacts:
        return result

    logging.info(f"Purging {len(artifacts)} artifact version(s) for run {run.id} ...")

    for batch_start in range(0, len(artifacts), batch_size):
        batch = artifacts[batch_start : batch_start + batch_size]
        batch_num = batch_start // batch_size + 1

        if dry_run:
            for v in batch:
                label = f"{v.name} (v{v.version})"
                result.deleted.append(label)
                logging.info(f"[DRY RUN] Would delete artifact {label} (run {run.id})")
            continue

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_delete_single_artifact_version, v): v for v in batch}
            for future in as_completed(futures):
                qualified, success, msg = future.result()
                if success:
                    result.deleted.append(qualified)
                else:
                    result.failed.append((qualified, msg))
                    logging.warning(f"Failed to delete artifact {qualified}: {msg}")

        logging.info(f"  Run {run.id} artifact batch {batch_num} done ({len(result.deleted)} deleted so far).")

    return result


def _run_has_artifact(run: "wandb.apis.public.Run", artifact_name: str) -> tuple[str, bool]:
    """Check whether a run logged at least one artifact whose name contains ``artifact_name``.

    Returns:
        Tuple of ``(run_id, matched)``.
    """
    try:
        for art in run.logged_artifacts():
            if artifact_name in art.name:
                return (run.id, True)
    except Exception:
        pass
    return (run.id, False)


def delete_runs(
    entity: str,
    project: str,
    *,
    run_ids: list[str] | None = None,
    name_pattern: str | None = None,
    user: str | None = None,
    artifact_name: str | None = None,
    delete_artifacts_too: bool = False,
    failed_only: bool = False,
    dry_run: bool = False,
    max_workers: int = _DEFAULT_MAX_WORKERS,
    batch_size: int = 100,
) -> DeletionResult:
    """Delete runs from a W&B project using multiple threads.

    When neither ``run_ids`` nor ``name_pattern`` is provided **all** runs in the
    project are targeted (subject to other filters).

    Filtering order (cheapest first):
        1. Server-side user filter via W&B API ``filters`` parameter.
        2. Server-side state filter when ``failed_only`` is ``True``.
        3. Client-side regex on run name.
        4. Multithreaded artifact-name check (most expensive, runs last on
           the smallest possible set).

    Args:
        entity: W&B entity (team or user).
        project: W&B project name.
        run_ids: Optional explicit list of run IDs to delete.
        name_pattern: Optional regex applied to the run *name*. Only matching
            runs are deleted.
        user: Only delete runs created by this W&B username.  Pushed to the
            W&B API as a server-side filter when fetching runs.
        artifact_name: Only delete runs that logged an artifact whose name
            contains this substring (e.g. ``"SAC_selfplay"``).
        delete_artifacts_too: Also purge artifacts logged by each run.
        failed_only: Only delete runs whose state is ``"failed"`` or
            ``"crashed"``.  Pushed to the server as a filter when possible.
        dry_run: Log what would be deleted without actually deleting.
        max_workers: Number of threads for parallel deletion.
        batch_size: Number of runs to delete per batch (default 100).

    Returns:
        A ``DeletionResult`` summarising deleted / skipped / failed items.
    """
    api: WandbApi = wandb.Api(timeout=300)
    result = DeletionResult()

    compiled_pattern = re.compile(name_pattern) if name_pattern else None

    # -- Fetch runs (with server-side user filter when possible) ----------------
    _FAILED_STATES = {"failed", "crashed"}
    if run_ids:
        runs = [api.run(f"{entity}/{project}/{rid}") for rid in run_ids]
        # When explicit IDs are given, apply user filter client-side.
        if user:
            filtered: list = []
            for r in runs:
                run_user = _get_run_username(r)
                if run_user == user:
                    filtered.append(r)
                else:
                    result.skipped.append(f"{r.id} ({r.name}) [user: {run_user}]")
            runs = filtered
        if failed_only:
            before = len(runs)
            runs = [r for r in runs if r.state in _FAILED_STATES]
            logging.info(f"Filtered to {len(runs)}/{before} failed/crashed runs (from explicit IDs).")
    else:
        filters: dict = {}
        if user:
            filters["username"] = user
        if failed_only:
            # W&B server-side filter: "$or" matches multiple state values.
            filters["$or"] = [{"state": s} for s in sorted(_FAILED_STATES)]
        logging.info(f"Fetching runs from {entity}/{project}" + (f" (user={user})" if user else "") + (" (failed/crashed only)" if failed_only else "") + " ...")
        runs_iter = api.runs(f"{entity}/{project}", filters=filters or None, per_page=1000)
        runs = []
        for r in runs_iter:
            runs.append(r)
            if len(runs) % 500 == 0:
                logging.info(f"  fetched {len(runs)} runs so far ...")
        logging.info(f"Fetched {len(runs)} run(s).")

    # -- Client-side name filter ------------------------------------------------
    if compiled_pattern:
        runs = [r for r in runs if compiled_pattern.search(r.name)]

    # -- Artifact-name filter (expensive: parallelised) -------------------------
    if artifact_name and runs:
        logging.info(f"Checking {len(runs)} run(s) for artifact '{artifact_name}' (using {max_workers} threads) ...")
        runs_by_id = {r.id: r for r in runs}
        matched_ids: set[str] = set()
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_run_has_artifact, r, artifact_name): r for r in runs}
            done_count = 0
            for future in as_completed(futures):
                run_id, has_match = future.result()
                done_count += 1
                if done_count % 20 == 0 or done_count == len(futures):
                    logging.info(f"  artifact check progress: {done_count}/{len(futures)}")
                if has_match:
                    matched_ids.add(run_id)
                else:
                    r = runs_by_id[run_id]
                    result.skipped.append(f"{r.id} ({r.name}) [no artifact matching '{artifact_name}']")
        runs = [runs_by_id[rid] for rid in matched_ids]

    if not runs:
        logging.info("No runs matched the deletion criteria.")
        return result

    logging.info(f"{'[DRY RUN] ' if dry_run else ''}Found {len(runs)} run(s) to delete.")

    if dry_run:
        for r in runs:
            label = f"{r.id} ({r.name}) [user: {_get_run_username(r)}]"
            result.deleted.append(label)
            logging.info(f"[DRY RUN] Would delete run {label}")
        return result

    # Delete in batches to avoid overloading the W&B API
    total_deleted = 0
    for batch_start in range(0, len(runs), batch_size):
        batch = runs[batch_start : batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        logging.info(f"Deleting batch {batch_num} ({len(batch)} runs, {total_deleted}/{len(runs)} done so far) ...")

        # Step 1: If artifacts should be removed, purge them first per-run
        # to avoid the server-side "context deadline exceeded" timeout.
        if delete_artifacts_too:
            for r in batch:
                art_result = _purge_run_artifacts(
                    r, max_workers=max_workers, batch_size=batch_size, dry_run=False,
                )
                if art_result.deleted:
                    logging.info(f"  Purged {len(art_result.deleted)} artifact(s) for run {r.id}.")
                if art_result.failed:
                    logging.warning(f"  {len(art_result.failed)} artifact deletion(s) failed for run {r.id}.")

        # Step 2: Delete the runs themselves (artifacts already removed above).
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_delete_single_run, r, False): r for r in batch}
            for future in as_completed(futures):
                run_id, success, msg = future.result()
                if success:
                    result.deleted.append(run_id)
                    total_deleted += 1
                    logging.info(f"Deleted run {run_id}")
                else:
                    result.failed.append((run_id, msg))
                    logging.warning(f"Failed to delete run {run_id}: {msg}")

        logging.info(f"Batch {batch_num} done — {total_deleted}/{len(runs)} runs deleted so far.")

    return result
