"""Fetch Sumo API data into a cache organized by basho.

Layout under data/raw/:
    <basho_id>/metadata.json
    <basho_id>/banzuke/<division>.json
    <basho_id>/torikumi/<division>_<day>.json
    <basho_id>/measurements.json
    rikishi/list_<skip>.json

Each response is valid, not-yet-available, or nonexistent. Not-yet-available
responses are never written. Nonexistent responses get a small .empty.json
marker. Valid responses for a complete basho are permanent; valid responses
for an upcoming or in-progress basho are refreshed on the next run.
Files ending in .empty.json are markers, not data, and must be excluded when
reading raw data.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Literal
from urllib.parse import quote

import httpx


BASE_URL = "https://sumo-api.com"
DIVISIONS = ("Makuuchi", "Juryo")
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_BACKFILL_START = "201501"
EARLIEST_VERIFIED_BASHO = "195803"
MEASUREMENTS_PAGE_LIMIT = 1000
MEASUREMENTS_MAX_PAGES = 100
ResponseState = Literal["valid", "not_yet_available", "nonexistent"]
BashoStatus = Literal["upcoming", "in_progress", "complete", "nonexistent"]


@dataclass(frozen=True)
class FetchResult:
    state: ResponseState
    data: dict[str, Any] | list[Any] | None = None


def _validate_basho_id(basho_id: str) -> tuple[int, int]:
    if len(basho_id) != 6 or not basho_id.isdigit():
        raise ValueError(f"Invalid basho ID: {basho_id!r}")
    year, month = int(basho_id[:4]), int(basho_id[4:])
    if month not in (1, 3, 5, 7, 9, 11):
        raise ValueError(f"Invalid basho month in ID: {basho_id!r}")
    return year, month


def latest_basho_id(today: date | None = None) -> str:
    """Return the current or most recent odd-month basho ID."""
    today = today or date.today()
    month = today.month if today.month in (1, 3, 5, 7, 9, 11) else today.month - 1
    return f"{today.year}{month:02d}"


def next_basho_id(today: date | None = None) -> str:
    """Return the next odd-month basho ID after today."""
    today = today or date.today()
    next_month = next(
        (month for month in (1, 3, 5, 7, 9, 11) if month > today.month),
        None,
    )
    if next_month is None:
        return f"{today.year + 1}01"
    return f"{today.year}{next_month:02d}"


def iter_basho_ids(
    start: str = DEFAULT_BACKFILL_START,
    end: str | None = None,
    *,
    today: date | None = None,
) -> Iterable[str]:
    """Yield basho IDs in chronological order between the inclusive bounds."""
    start_year, _ = _validate_basho_id(start)
    if end is None:
        end = latest_basho_id(today)
    end_year, _ = _validate_basho_id(end)

    for year in range(start_year, end_year + 1):
        for month in (1, 3, 5, 7, 9, 11):
            basho_id = f"{year}{month:02d}"
            if start <= basho_id <= end:
                yield basho_id


def _real_api_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        return None
    return parsed if parsed.year > 1 else None


def classify_basho_status(
    basho_id: str,
    metadata: dict[str, Any],
    today: date | None = None,
) -> BashoStatus:
    """Classify a basho using metadata dates and its yusho result."""
    today = today or date.today()
    start_date = _real_api_date(metadata.get("startDate"))
    end_date = _real_api_date(metadata.get("endDate"))

    if start_date is not None and end_date is not None:
        if today < start_date:
            return "upcoming"
        if today >= end_date + timedelta(days=2) and metadata.get("yusho") is not None:
            return "complete"
        return "in_progress"

    if basho_id < EARLIEST_VERIFIED_BASHO:
        return "nonexistent"

    current_id = latest_basho_id(today)
    if basho_id > current_id:
        return "upcoming"
    if basho_id == current_id:
        return "in_progress"
    return "nonexistent"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
        raise


def _marker_path(cache_path: Path) -> Path:
    return cache_path.with_suffix(".empty.json")


def is_marker_file(path: Path) -> bool:
    """Return whether a raw JSON path is an empty marker."""
    return path.name.endswith(".empty.json")


def _bounded_retry_after(seconds: float) -> float | None:
    if math.isnan(seconds):
        return None
    if seconds == math.inf:
        return 60.0
    if seconds == -math.inf:
        return 0.0
    return min(60.0, max(0.0, seconds))


def _retry_after_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return _bounded_retry_after(float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return _bounded_retry_after(
            (retry_at - datetime.now(timezone.utc)).total_seconds()
        )


class SumoAPIClient:
    def __init__(
        self,
        raw_dir: Path = DEFAULT_RAW_DIR,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
        retries: int = 3,
        retry_delay: float = 0.5,
        request_delay: float = 0.1,
        today: date | None = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.retries = max(1, retries)
        self.retry_delay = retry_delay
        self.request_delay = request_delay
        self.today = today
        self._client = httpx.Client(timeout=timeout, transport=transport)
        self._last_request_at: float | None = None
        self.request_count = 0
        self.missing_items: list[str] = []
        self.not_yet_available_items: list[str] = []
        self.skipped_bashos: list[tuple[str, BashoStatus, str]] = []
        self.day16_no_playoff = {division: 0 for division in DIVISIONS}

    def __enter__(self) -> SumoAPIClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _today(self) -> date:
        return self.today or date.today()

    def _throttle(self) -> None:
        now = time.monotonic()
        if self._last_request_at is not None:
            remaining = self.request_delay - (now - self._last_request_at)
            if remaining > 0:
                time.sleep(remaining)
        self._last_request_at = time.monotonic()

    def _record_missing(
        self,
        endpoint: str,
        marker_path: Path,
        status: int,
        *,
        no_playoff_division: str | None = None,
    ) -> None:
        _atomic_write_json(
            marker_path,
            {"state": "nonexistent", "endpoint": endpoint, "status": status},
        )
        if no_playoff_division is not None:
            self.day16_no_playoff[no_playoff_division] += 1
        else:
            self.missing_items.append(endpoint)

    def _fetch_json(
        self,
        endpoint: str,
        cache_path: Path,
        *,
        status: BashoStatus,
        is_valid: Callable[[Any], bool],
        refresh: bool = False,
        persist: bool = True,
        no_playoff_division: str | None = None,
    ) -> FetchResult:
        marker_path = _marker_path(cache_path)
        if marker_path.exists() and not refresh:
            if no_playoff_division is not None and status == "complete":
                self.day16_no_playoff[no_playoff_division] += 1
            else:
                self.missing_items.append(endpoint)
            return FetchResult("nonexistent")

        if persist and status == "complete" and cache_path.exists() and not refresh:
            return FetchResult(
                "valid",
                json.loads(cache_path.read_text(encoding="utf-8")),
            )

        url = f"{BASE_URL}/{endpoint.lstrip('/')}"
        last_error: Exception | None = None

        for attempt in range(self.retries):
            try:
                self._throttle()
                self.request_count += 1
                response = self._client.get(url)
            except httpx.TransportError as error:
                last_error = error
                if attempt + 1 < self.retries:
                    time.sleep(self.retry_delay * (2**attempt))
                continue

            if response.status_code == 429 or response.status_code >= 500:
                last_error = httpx.HTTPStatusError(
                    f"HTTP {response.status_code}",
                    request=response.request,
                    response=response,
                )
                if attempt + 1 < self.retries:
                    delay = _retry_after_seconds(response.headers.get("Retry-After"))
                    time.sleep(
                        delay if delay is not None else self.retry_delay * (2**attempt)
                    )
                    continue
                break

            if response.status_code >= 400:
                if response.status_code != 404:
                    response.raise_for_status()
                if status in ("upcoming", "in_progress"):
                    self.not_yet_available_items.append(endpoint)
                    return FetchResult("not_yet_available")
                self._record_missing(
                    endpoint,
                    marker_path,
                    response.status_code,
                    no_playoff_division=(
                        no_playoff_division if status == "complete" else None
                    ),
                )
                return FetchResult("nonexistent")

            try:
                payload = response.json()
            except ValueError as error:
                raise RuntimeError(f"Invalid JSON response from {url}") from error

            if is_valid(payload):
                if persist:
                    _atomic_write_json(cache_path, payload)
                return FetchResult("valid", payload)

            if status in ("upcoming", "in_progress"):
                self.not_yet_available_items.append(endpoint)
                return FetchResult("not_yet_available")

            self._record_missing(
                endpoint,
                marker_path,
                response.status_code,
                no_playoff_division=(
                    no_playoff_division if status == "complete" else None
                ),
            )
            return FetchResult("nonexistent")

        raise RuntimeError(f"Failed to fetch {url}") from last_error

    def fetch_rikishi(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        limit = 1000
        skip = 0

        while True:
            endpoint = f"api/rikishis?limit={limit}&skip={skip}"
            result = self._fetch_json(
                endpoint,
                self.raw_dir / "rikishi" / f"list_{skip:06d}.json",
                status="complete",
                is_valid=lambda payload: (
                    isinstance(payload, dict)
                    and isinstance(payload.get("records"), list)
                ),
                refresh=True,
            )
            if result.state != "valid" or not isinstance(result.data, dict):
                break

            page_records = result.data["records"]
            records.extend(
                record for record in page_records if isinstance(record, dict)
            )
            total = result.data.get("total")
            skip += limit
            if not isinstance(total, int) or skip >= total:
                break

        return records

    def fetch_metadata(self, basho_id: str) -> tuple[FetchResult, BashoStatus]:
        cache_path = self.raw_dir / basho_id / "metadata.json"
        marker_path = _marker_path(cache_path)

        if marker_path.exists():
            self.missing_items.append(f"api/basho/{basho_id}")
            return FetchResult("nonexistent"), "nonexistent"

        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                cached_status = classify_basho_status(basho_id, cached, self._today())
                if cached_status == "complete":
                    return FetchResult("valid", cached), cached_status

        fallback_status = classify_basho_status(basho_id, {}, self._today())
        result = self._fetch_json(
            f"api/basho/{basho_id}",
            cache_path,
            status=fallback_status,
            is_valid=lambda payload: (
                isinstance(payload, dict)
                and _real_api_date(payload.get("startDate")) is not None
                and _real_api_date(payload.get("endDate")) is not None
            ),
            refresh=True,
        )
        if result.state == "valid" and isinstance(result.data, dict):
            return (
                result,
                classify_basho_status(basho_id, result.data, self._today()),
            )
        return result, fallback_status

    def fetch_banzuke(
        self,
        basho_id: str,
        division: str,
        *,
        status: BashoStatus = "complete",
    ) -> FetchResult:
        endpoint = f"api/basho/{basho_id}/banzuke/{quote(division, safe='')}"
        cache_path = self.raw_dir / basho_id / "banzuke" / f"{division}.json"

        def is_valid(payload: Any) -> bool:
            if not isinstance(payload, dict) or not {"east", "west"} <= payload.keys():
                raise RuntimeError(f"Unrecognized banzuke response from {endpoint}")
            east, west = payload["east"], payload["west"]
            if east is None and west is None:
                return False
            if not isinstance(east, list) or not isinstance(west, list):
                raise RuntimeError(f"Unrecognized banzuke response from {endpoint}")
            if not east and not west and status in ("upcoming", "in_progress"):
                raise RuntimeError(f"Unrecognized banzuke response from {endpoint}")
            return bool(east or west)

        return self._fetch_json(
            endpoint,
            cache_path,
            status=status,
            is_valid=is_valid,
        )

    def fetch_torikumi(
        self,
        basho_id: str,
        division: str,
        day: int,
        *,
        status: BashoStatus = "complete",
    ) -> FetchResult:
        endpoint = (
            f"api/basho/{basho_id}/torikumi/"
            f"{quote(division, safe='')}/{day}"
        )
        cache_path = (
            self.raw_dir
            / basho_id
            / "torikumi"
            / f"{division}_{day:02d}.json"
        )
        return self._fetch_json(
            endpoint,
            cache_path,
            status=status,
            is_valid=lambda payload: (
                isinstance(payload, dict)
                and isinstance(payload.get("torikumi"), list)
                and bool(payload["torikumi"])
            ),
            no_playoff_division=(
                division if day == 16 and division in self.day16_no_playoff else None
            ),
        )

    def fetch_measurements(
        self, basho_id: str, *, status: BashoStatus = "complete"
    ) -> FetchResult:
        cache_path = self.raw_dir / basho_id / "measurements.json"
        marker_path = _marker_path(cache_path)
        if marker_path.exists():
            self.missing_items.append(f"api/measurements?bashoId={basho_id}")
            return FetchResult("nonexistent")
        if status == "complete" and cache_path.exists():
            return FetchResult(
                "valid",
                json.loads(cache_path.read_text(encoding="utf-8")),
            )

        combined: list[dict[str, Any]] = []
        seen_ids: set[str | int] = set()
        skip = 0

        for _ in range(MEASUREMENTS_MAX_PAGES):
            endpoint = (
                f"api/measurements?bashoId={basho_id}"
                f"&limit={MEASUREMENTS_PAGE_LIMIT}&skip={skip}"
            )
            result = self._fetch_json(
                endpoint,
                cache_path,
                status=status,
                is_valid=lambda payload: (
                    isinstance(payload, list)
                    and all(
                        isinstance(record, dict)
                        and isinstance(record.get("id"), (str, int))
                        for record in payload
                    )
                ),
                refresh=True,
                persist=False,
            )
            if result.state != "valid" or not isinstance(result.data, list):
                return result

            page = result.data
            page_ids = [record["id"] for record in page]
            if len(set(page_ids)) != len(page_ids) or any(
                record_id in seen_ids for record_id in page_ids
            ):
                break

            combined.extend(page)
            seen_ids.update(page_ids)
            if len(page) < MEASUREMENTS_PAGE_LIMIT:
                break
            skip += MEASUREMENTS_PAGE_LIMIT
        else:
            raise RuntimeError(
                f"Measurement pagination exceeded {MEASUREMENTS_MAX_PAGES} pages "
                f"for basho {basho_id}"
            )

        _atomic_write_json(cache_path, combined)
        return FetchResult("valid", combined)

    def _record_skipped_basho(
        self, basho_id: str, status: BashoStatus, reason: str
    ) -> None:
        self.skipped_bashos.append((basho_id, status, reason))

    def fetch_basho(self, basho_id: str) -> BashoStatus:
        metadata_result, status = self.fetch_metadata(basho_id)
        if status != "complete" or metadata_result.state != "valid":
            metadata = metadata_result.data
            if metadata_result.state == "not_yet_available":
                reason = "not yet available"
            elif isinstance(metadata, dict) and metadata.get("yusho") is None:
                reason = "null yusho"
            elif status == "nonexistent":
                reason = "nonexistent"
            else:
                reason = "not complete"
            self._record_skipped_basho(basho_id, status, reason)
            return status

        for division in DIVISIONS:
            self.fetch_banzuke(basho_id, division, status="complete")
            for day in range(1, 17):
                self.fetch_torikumi(
                    basho_id,
                    division,
                    day,
                    status="complete",
                )
        self.fetch_measurements(basho_id, status="complete")
        return "complete"

    @staticmethod
    def _has_started(banzuke: dict[str, Any]) -> bool:
        started = False
        for side in ("east", "west"):
            entries = banzuke.get(side)
            if not isinstance(entries, list):
                raise RuntimeError(f"Unrecognized banzuke {side} entries")
            for entry in entries:
                if not isinstance(entry, dict):
                    raise RuntimeError("Unrecognized banzuke entry")
                wins, losses = entry.get("wins"), entry.get("losses")
                if (
                    isinstance(wins, bool)
                    or isinstance(losses, bool)
                    or not isinstance(wins, (int, float))
                    or not isinstance(losses, (int, float))
                    or not math.isfinite(wins)
                    or not math.isfinite(losses)
                ):
                    raise RuntimeError("Unrecognized banzuke win/loss fields")
                started = started or wins + losses > 0
        return started

    def _fetch_upcoming_banzuke(
        self, basho_id: str
    ) -> tuple[bool, bool]:
        results = [
            self.fetch_banzuke(basho_id, division, status="upcoming")
            for division in DIVISIONS
        ]
        if not all(result.state == "valid" for result in results):
            return False, False
        if any(not isinstance(result.data, dict) for result in results):
            raise RuntimeError(f"Unrecognized banzuke response for {basho_id}")
        started = any(
            self._has_started(result.data)
            for result in results
            if isinstance(result.data, dict)
        )
        return True, started

    def fetch_upcoming(
        self,
        today: date | None = None,
        basho_id: str | None = None,
    ) -> tuple[str, bool]:
        today = today or self._today()
        if basho_id is not None:
            _validate_basho_id(basho_id)
            selected = basho_id
            published, _ = self._fetch_upcoming_banzuke(selected)
            print(f"Using basho {selected}: explicitly requested.")
        else:
            current_candidate = (
                f"{today.year}{today.month:02d}"
                if today.month in (1, 3, 5, 7, 9, 11)
                else None
            )
            if current_candidate is not None:
                current_published, current_started = self._fetch_upcoming_banzuke(
                    current_candidate
                )
                if current_published and not current_started:
                    selected = current_candidate
                    published = True
                    reason = "current-month banzukes are published and have no results"
                else:
                    selected = next_basho_id(today)
                    published, _ = self._fetch_upcoming_banzuke(selected)
                    if not current_published:
                        reason = (
                            f"current basho {current_candidate} banzukes are "
                            "not published"
                        )
                    else:
                        reason = f"current basho {current_candidate} has results"
                    reason += f"; selected the next basho {selected}"
            else:
                selected = next_basho_id(today)
                published, _ = self._fetch_upcoming_banzuke(selected)
                reason = "selected the next odd-month basho"
            print(f"Using basho {selected}: {reason}.")

        if not published:
            print(f"Banzuke for upcoming basho {selected} is not yet published.")
        return selected, published

    def print_summary(self) -> None:
        print(f"HTTP requests made: {self.request_count}")
        print(
            "day 16 with no playoff: "
            f"Makuuchi {self.day16_no_playoff['Makuuchi']}, "
            f"Juryo {self.day16_no_playoff['Juryo']}"
        )
        if self.skipped_bashos:
            print(f"Skipped bashos ({len(self.skipped_bashos)}):")
            for basho_id, status, reason in self.skipped_bashos:
                print(f"  {basho_id}: status={status}; reason={reason}")
        if self.missing_items:
            print(f"Known missing items ({len(self.missing_items)}):")
            for item in self.missing_items:
                print(f"  {item}")
        if self.not_yet_available_items:
            print(
                "Not-yet-available items "
                f"({len(self.not_yet_available_items)}):"
            )
            for item in self.not_yet_available_items:
                print(f"  {item}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch and cache Sumo API data")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--backfill",
        nargs="?",
        const=DEFAULT_BACKFILL_START,
        metavar="START_BASHO",
        help="Fetch complete basho from START_BASHO through --end",
    )
    modes.add_argument(
        "--upcoming",
        nargs="?",
        const="",
        metavar="BASHO_ID",
        help="Fetch an upcoming basho's Makuuchi and Juryo banzuke",
    )
    parser.add_argument(
        "--end",
        metavar="END_BASHO",
        help="Inclusive end basho for backfill (use the same ID for one basho)",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory for cached API JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.upcoming is not None and args.end is not None:
        parser.error("--end can only be used with --backfill")

    with SumoAPIClient(args.raw_dir) as client:
        if args.upcoming is not None:
            client.fetch_upcoming(basho_id=args.upcoming or None)
        else:
            start = args.backfill
            end = args.end or latest_basho_id()
            try:
                _validate_basho_id(start)
                _validate_basho_id(end)
            except ValueError as error:
                parser.error(str(error))
            if end < start:
                parser.error("--end must be on or after START_BASHO")

            client.fetch_rikishi()
            for basho_id in iter_basho_ids(start, end):
                client.fetch_basho(basho_id)

        client.print_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
