#!/usr/bin/env python3
"""CLI entrypoint for bulk-deleting W&B artifacts and/or runs.

Uses multithreaded deletion from ``src/utils/wb.py``.

Examples
--------
Delete an entire artifact collection (fastest for large collections):
    python "remove_runs_from_w&B.py" artifacts --name-pattern "^SAC_selfplay$" --delete-collection --dry-run

Delete artifacts by a specific user matching a name pattern:
    python "remove_runs_from_w&B.py" artifacts --user max --name-pattern "sac_selfplay"

Delete runs by a specific user that logged "SAC_selfplay" artifacts:
    python "remove_runs_from_w&B.py" runs --user max --artifact-name SAC_selfplay --delete-artifacts

Delete all runs and their artifacts for a given user:
    python "remove_runs_from_w&B.py" all --user max --dry-run

Delete specific runs by ID:
    python "remove_runs_from_w&B.py" runs --run-ids abc123 def456

Keep only "best" aliased artifact versions:
    python "remove_runs_from_w&B.py" artifacts --keep-aliases best

Delete only artifact versions below v20000:
    python "remove_runs_from_w&B.py" artifacts --name-pattern "^SAC_selfplay$" --delete-collection --max-version 20000

Delete all failed/crashed runs for a specific user:
    python "remove_runs_from_w&B.py" runs --user maximilian-schnitt --failed-only --delete-artifacts --dry-run
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from utils.constants import ENTITY_NAME, PROJECT_NAME
from utils.wb import DeletionResult, delete_artifacts, delete_runs


def _print_summary(label: str, result: DeletionResult) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {label} Summary")
    print(f"{'=' * 60}")
    print(f"  Deleted : {len(result.deleted)}")
    print(f"  Skipped : {len(result.skipped)}")
    print(f"  Failed  : {len(result.failed)}")
    if result.failed:
        print("\n  Failures:")
        for name, reason in result.failed:
            print(f"    - {name}: {reason}")
    print()


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--entity", default=ENTITY_NAME, help=f"W&B entity (default: {ENTITY_NAME})")
    parser.add_argument("--project", default=PROJECT_NAME, help=f"W&B project (default: {PROJECT_NAME})")
    parser.add_argument("--user", default=None, help="Only target runs/artifacts created by this W&B username")
    parser.add_argument("--dry-run", action="store_true", help="Preview what would be deleted without actually deleting")
    parser.add_argument("--workers", type=int, default=40, help="Number of threads for parallel deletion (default: 10)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bulk-delete W&B artifacts and/or runs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- artifacts sub-command ---
    art_parser = subparsers.add_parser("artifacts", help="Delete artifact versions")
    _add_common_args(art_parser)
    art_parser.add_argument("--type", default="model", dest="artifact_type", help='Artifact type to target (default: "model")')
    art_parser.add_argument("--name-pattern", default=None, help="Regex filter on artifact collection name")
    art_parser.add_argument("--keep-aliases", nargs="*", default=None, help="Aliases whose versions should be preserved (e.g. best latest)")
    art_parser.add_argument(
        "--delete-collection",
        action="store_true",
        help="Delete entire matching collections in one API call (fast, ignores --keep-aliases and --user)",
    )
    art_parser.add_argument("--batch-size", type=int, default=100, help="Versions per batch when using --delete-collection (default: 100)")
    art_parser.add_argument("--max-version", type=int, default=None, help="Only delete versions with version number < this value (e.g. 20000 deletes v0-v19999)")

    # --- runs sub-command ---
    run_parser = subparsers.add_parser("runs", help="Delete runs")
    _add_common_args(run_parser)
    run_parser.add_argument("--run-ids", nargs="*", default=None, help="Specific run IDs to delete")
    run_parser.add_argument("--name-pattern", default=None, help="Regex filter on run name")
    run_parser.add_argument("--artifact-name", default=None, help="Only delete runs that logged an artifact containing this name (e.g. sac_selfplay)")
    run_parser.add_argument("--delete-artifacts", action="store_true", help="Also delete artifacts logged by each run")
    run_parser.add_argument("--failed-only", action="store_true", help="Only delete runs with state 'failed' or 'crashed'")
    run_parser.add_argument("--created-before", default=None, help="Only delete runs created before this date (format: YYYY-MM-DD, e.g. 2026-01-10)")

    # --- all sub-command ---
    all_parser = subparsers.add_parser("all", help="Delete both artifacts and runs")
    _add_common_args(all_parser)
    all_parser.add_argument("--type", default="model", dest="artifact_type", help='Artifact type to target (default: "model")')
    all_parser.add_argument("--artifact-name", default=None, help="Only delete runs that logged an artifact containing this name")
    all_parser.add_argument("--keep-aliases", nargs="*", default=None, help="Aliases whose artifact versions should be preserved")
    all_parser.add_argument("--failed-only", action="store_true", help="Only delete runs with state 'failed' or 'crashed'")
    all_parser.add_argument("--created-before", default=None, help="Only delete runs created before this date (format: YYYY-MM-DD, e.g. 2026-01-10)")
    all_parser.add_argument(
        "--delete-collection",
        action="store_true",
        help="Delete entire matching collections in one API call (fast, ignores --keep-aliases and --user)",
    )
    all_parser.add_argument("--batch-size", type=int, default=100, help="Versions per batch when using --delete-collection (default: 100)")
    all_parser.add_argument("--max-version", type=int, default=None, help="Only delete versions with version number < this value (e.g. 20000 deletes v0-v19999)")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.command in ("artifacts", "all"):
        keep = set(args.keep_aliases) if args.keep_aliases else None
        art_result = delete_artifacts(
            entity=args.entity,
            project=args.project,
            artifact_type=args.artifact_type,
            name_pattern=getattr(args, "name_pattern", None),
            keep_aliases=keep,
            user=args.user,
            delete_whole_collection=getattr(args, "delete_collection", False),
            dry_run=args.dry_run,
            max_workers=args.workers,
            batch_size=getattr(args, "batch_size", 100),
            max_version=getattr(args, "max_version", None),
        )
        _print_summary("Artifact Deletion", art_result)

    if args.command in ("runs", "all"):
        created_before = None
        if getattr(args, "created_before", None):
            created_before = datetime.strptime(args.created_before, "%Y-%m-%d")
        run_result = delete_runs(
            entity=args.entity,
            project=args.project,
            run_ids=getattr(args, "run_ids", None),
            name_pattern=getattr(args, "name_pattern", None),
            user=args.user,
            artifact_name=getattr(args, "artifact_name", None),
            delete_artifacts_too=getattr(args, "delete_artifacts", False) or args.command == "all",
            failed_only=getattr(args, "failed_only", False),
            created_before=created_before,
            dry_run=args.dry_run,
            max_workers=args.workers,
        )
        _print_summary("Run Deletion", run_result)


if __name__ == "__main__":
    main()
