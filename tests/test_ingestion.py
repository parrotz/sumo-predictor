import copy
import json
import os
from datetime import date
from pathlib import Path

import httpx
import pytest


from ingest import fetch_api


FIXTURES = json.loads(
    (Path(__file__).parent / "fixtures" / "api_responses.json").read_text(
        encoding="utf-8"
    )
)


def _fixture(name):
    return copy.deepcopy(FIXTURES[name])


def _banzuke_fixture(name, basho_id, division):
    payload = _fixture(name)
    payload["bashoId"] = basho_id
    payload["division"] = division
    return payload


def _client(tmp_path, handler, **kwargs):
    return fetch_api.SumoAPIClient(
        tmp_path,
        transport=httpx.MockTransport(handler),
        request_delay=0,
        **kwargs,
    )


def test_latest_and_next_basho_ids_are_injectable() -> None:
    assert fetch_api.latest_basho_id(date(2026, 11, 28)) == "202611"
    assert fetch_api.latest_basho_id(date(2026, 12, 1)) == "202611"
    assert fetch_api.next_basho_id(date(2026, 11, 28)) == "202701"
    assert fetch_api.next_basho_id(date(2026, 2, 1)) == "202603"


def test_iter_basho_ids_uses_inclusive_odd_month_bounds() -> None:
    assert list(fetch_api.iter_basho_ids("202605", "202611")) == [
        "202605",
        "202607",
        "202609",
        "202611",
    ]


def test_complete_status_requires_real_dates_two_day_grace_and_yusho() -> None:
    metadata = _fixture("complete_metadata")

    assert (
        fetch_api.classify_basho_status("202609", metadata, date(2026, 9, 28))
        == "in_progress"
    )
    assert (
        fetch_api.classify_basho_status("202609", metadata, date(2026, 9, 29))
        == "complete"
    )
    assert (
        fetch_api.classify_basho_status(
            "202609",
            _fixture("null_yusho_metadata"),
            date(2026, 10, 5),
        )
        == "in_progress"
    )
    assert (
        fetch_api.classify_basho_status(
            "202701",
            _fixture("sentinel_metadata"),
            date(2026, 11, 28),
        )
        == "upcoming"
    )
    assert (
        fetch_api.classify_basho_status(
            "195801",
            {"startDate": None, "endDate": None, "yusho": None},
            date(2026, 11, 28),
        )
        == "nonexistent"
    )


def test_complete_basho_cache_is_permanent_but_in_progress_refreshes(tmp_path) -> None:
    counts = {"complete": 0, "in_progress": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        key = "complete" if "202609" in str(request.url) else "in_progress"
        counts[key] += 1
        return httpx.Response(
            200,
            json=_banzuke_fixture("published_banzuke", key, "Makuuchi"),
            request=request,
        )

    with _client(tmp_path, handler) as client:
        first = client.fetch_banzuke("202609", "Makuuchi", status="complete")
        second = client.fetch_banzuke("202609", "Makuuchi", status="complete")
        client.fetch_banzuke("202611", "Makuuchi", status="in_progress")
        client.fetch_banzuke("202611", "Makuuchi", status="in_progress")

    assert first.state == second.state == "valid"
    assert counts == {"complete": 1, "in_progress": 2}


def test_rikishi_response_is_refetched_each_run(tmp_path) -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(200, json=_fixture("rikishi_page"), request=request)

    with _client(tmp_path, handler) as client:
        assert len(client.fetch_rikishi()) == 1
        assert len(client.fetch_rikishi()) == 1

    assert request_count == 2
    assert (tmp_path / "rikishi" / "list_000000.json").exists()


@pytest.mark.parametrize("status_code", [400, 403])
@pytest.mark.parametrize("status", ["complete", "upcoming", "in_progress"])
def test_non_404_client_errors_raise_without_markers(
    tmp_path, status_code, status
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, request=request)

    with _client(tmp_path, handler) as client:
        with pytest.raises(httpx.HTTPStatusError):
            client.fetch_banzuke("202609", "Makuuchi", status=status)

    assert not list(tmp_path.rglob("*.empty.json"))


def test_404_is_marked_for_complete_data_but_not_pending_data(tmp_path) -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(404, request=request)

    with _client(tmp_path, handler) as client:
        complete = client.fetch_banzuke("202609", "Makuuchi", status="complete")
        repeated = client.fetch_banzuke("202609", "Makuuchi", status="complete")
        upcoming1 = client.fetch_banzuke("202701", "Makuuchi", status="upcoming")
        upcoming2 = client.fetch_banzuke("202701", "Makuuchi", status="upcoming")

    assert complete.state == repeated.state == "nonexistent"
    assert upcoming1.state == upcoming2.state == "not_yet_available"
    assert request_count == 3
    assert (
        tmp_path / "202609" / "banzuke" / "Makuuchi.empty.json"
    ).exists()
    assert not (
        tmp_path / "202701" / "banzuke" / "Makuuchi.empty.json"
    ).exists()


def test_validated_empty_response_gets_marker(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_fixture("empty_banzuke"),
            request=request,
        )

    with _client(tmp_path, handler) as client:
        result = client.fetch_banzuke(
            "195801",
            "Makuuchi",
            status="nonexistent",
        )

    assert result.state == "nonexistent"
    assert (
        tmp_path / "195801" / "banzuke" / "Makuuchi.empty.json"
    ).exists()


def test_unpublished_banzuke_is_not_cached_and_unknown_shape_raises(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_fixture("unpublished_banzuke"),
            request=request,
        )

    with _client(tmp_path, handler) as client:
        result = client.fetch_banzuke(
            "202701",
            "Makuuchi",
            status="upcoming",
        )

    assert result.state == "not_yet_available"
    assert not list(tmp_path.rglob("*.json"))

    def malformed_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_fixture("unknown_banzuke"),
            request=request,
        )

    with _client(tmp_path / "malformed", malformed_handler) as client:
        with pytest.raises(RuntimeError, match="Unrecognized banzuke"):
            client.fetch_banzuke("202701", "Makuuchi", status="upcoming")


def test_retries_remote_protocol_error(tmp_path) -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        if request_count == 1:
            raise httpx.RemoteProtocolError("connection dropped", request=request)
        return httpx.Response(
            200,
            json=_banzuke_fixture("published_banzuke", "202609", "Makuuchi"),
            request=request,
        )

    with _client(tmp_path, handler, retry_delay=0) as client:
        result = client.fetch_banzuke("202609", "Makuuchi", status="complete")

    assert result.state == "valid"
    assert request_count == 2


def test_day_16_no_playoff_summary_counts_per_division(tmp_path, capsys) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "Makuuchi/16" in str(request.url):
            return httpx.Response(200, json=_fixture("empty_day_16"), request=request)
        return httpx.Response(
            200,
            json=_fixture("empty_torikumi_day_16"),
            request=request,
        )

    with _client(tmp_path, handler) as client:
        client.fetch_torikumi("202609", "Makuuchi", 16, status="complete")
        client.fetch_torikumi("202609", "Juryo", 16, status="complete")
        client.print_summary()

    output = capsys.readouterr().out
    assert "day 16 with no playoff: Makuuchi 1, Juryo 1" in output
    assert "Known missing items" not in output
    assert (
        tmp_path / "202609" / "torikumi" / "Makuuchi_16.empty.json"
    ).exists()
    assert (
        tmp_path / "202609" / "torikumi" / "Juryo_16.empty.json"
    ).exists()


def test_day_16_bout_keeps_match_number(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_fixture("torikumi_day_16"),
            request=request,
        )

    with _client(tmp_path, handler) as client:
        result = client.fetch_torikumi("202211", "Makuuchi", 16)

    assert result.state == "valid"
    assert result.data["torikumi"][0]["matchNo"] == 2


def test_skipped_basho_summary_includes_status_and_reason(tmp_path, capsys) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_fixture("null_yusho_metadata"),
            request=request,
        )

    with _client(tmp_path, handler, today=date(2026, 10, 5)) as client:
        assert client.fetch_basho("202609") == "in_progress"
        client.print_summary()

    output = capsys.readouterr().out
    assert "Skipped bashos (1):" in output
    assert "202609: status=in_progress; reason=null yusho" in output


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("120", 60.0),
        ("-1", 0.0),
        ("inf", 60.0),
        ("-inf", 0.0),
        ("nan", None),
    ],
)
def test_retry_after_is_clamped(header, expected) -> None:
    assert fetch_api._retry_after_seconds(header) == expected


def test_retry_after_date_is_clamped() -> None:
    assert fetch_api._retry_after_seconds("Wed, 01 Jan 2099 00:00:00 GMT") == 60.0


def test_measurements_pagination_stops_on_short_page_and_writes_combined(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(fetch_api, "MEASUREMENTS_PAGE_LIMIT", 2)
    requests: list[str] = []
    first_page = _fixture("measurements_page")
    second_page = [dict(first_page[0], id="202609-9999")]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        payload = first_page if "skip=0" in str(request.url) else second_page
        return httpx.Response(200, json=payload, request=request)

    with _client(tmp_path, handler) as client:
        result = client.fetch_measurements("202609")

    saved = tmp_path / "202609" / "measurements.json"
    assert result.state == "valid"
    assert len(result.data) == 3
    assert len(requests) == 2
    assert "skip=0" in requests[0]
    assert "skip=2" in requests[1]
    assert json.loads(saved.read_text(encoding="utf-8")) == result.data
    assert not list(saved.parent.glob("*.tmp"))


def test_measurements_pagination_stops_on_repeated_ids(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(fetch_api, "MEASUREMENTS_PAGE_LIMIT", 2)
    page = _fixture("measurements_page")
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(200, json=page, request=request)

    with _client(tmp_path, handler) as client:
        result = client.fetch_measurements("202609")

    assert result.state == "valid"
    assert result.data == page
    assert request_count == 2


def test_measurements_page_cap_raises_without_partial_cache(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(fetch_api, "MEASUREMENTS_PAGE_LIMIT", 2)
    monkeypatch.setattr(fetch_api, "MEASUREMENTS_MAX_PAGES", 2)
    page = _fixture("measurements_page")
    next_page = [dict(record, id=f"{record['id']}-next") for record in page]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = page if "skip=0" in str(request.url) else next_page
        return httpx.Response(200, json=payload, request=request)

    with _client(tmp_path, handler) as client:
        with pytest.raises(RuntimeError, match="exceeded 2 pages"):
            client.fetch_measurements("202609")

    assert not (tmp_path / "202609" / "measurements.json").exists()


def test_measurements_failure_never_writes_partial_list(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(fetch_api, "MEASUREMENTS_PAGE_LIMIT", 2)
    first_page = _fixture("measurements_page")

    def handler(request: httpx.Request) -> httpx.Response:
        if "skip=0" in str(request.url):
            return httpx.Response(200, json=first_page, request=request)
        return httpx.Response(503, request=request)

    with _client(tmp_path, handler, retry_delay=0) as client:
        with pytest.raises(RuntimeError, match="Failed to fetch"):
            client.fetch_measurements("202609")

    assert not (tmp_path / "202609" / "measurements.json").exists()


def test_marker_helper_and_atomic_write(tmp_path, monkeypatch) -> None:
    marker = tmp_path / "Makuuchi.empty.json"
    data = tmp_path / "Makuuchi.json"
    assert fetch_api.is_marker_file(marker)
    assert not fetch_api.is_marker_file(data)

    data.write_text('{"old": true}', encoding="utf-8")

    def fail_replace(source: str | os.PathLike, destination: str | os.PathLike) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(fetch_api.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        fetch_api._atomic_write_json(data, {"new": True})

    assert json.loads(data.read_text(encoding="utf-8")) == {"old": True}
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize(
    ("today", "selected_when_available", "selected_when_unavailable"),
    [
        (date(2026, 12, 20), "202701", "202701"),
        (date(2027, 1, 5), "202701", "202703"),
        (date(2027, 2, 24), "202703", "202703"),
        (date(2027, 3, 5), "202703", "202705"),
        (date(2026, 11, 28), "202701", "202701"),
    ],
)
@pytest.mark.parametrize("available", [True, False])
def test_upcoming_selection_for_calendar_dates(
    tmp_path,
    today,
    selected_when_available,
    selected_when_unavailable,
    available,
    capsys,
) -> None:
    current_candidate = (
        f"{today.year}{today.month:02d}"
        if today.month in (1, 3, 5, 7, 9, 11)
        else None
    )
    selected_expected = (
        selected_when_available if available else selected_when_unavailable
    )

    def handler(request: httpx.Request) -> httpx.Response:
        parts = request.url.path.split("/")
        requested_basho = parts[3]
        division = parts[5]

        if requested_basho == current_candidate:
            if today.month == 11:
                payload = _banzuke_fixture(
                    "started_banzuke", requested_basho, division
                )
            elif available:
                payload = _banzuke_fixture(
                    "published_banzuke", requested_basho, division
                )
            else:
                payload = _banzuke_fixture(
                    "unpublished_banzuke", requested_basho, division
                )
        elif available:
            payload = _banzuke_fixture(
                "published_banzuke", requested_basho, division
            )
        else:
            payload = _banzuke_fixture(
                "unpublished_banzuke", requested_basho, division
            )
        return httpx.Response(200, json=payload, request=request)

    with _client(tmp_path, handler, today=today) as client:
        selected, published = client.fetch_upcoming()

    assert selected == selected_expected
    assert published is available
    assert f"Using basho {selected}:" in capsys.readouterr().out


def test_upcoming_banzuke_with_unknown_win_loss_shape_fails(tmp_path) -> None:
    banzuke = _banzuke_fixture("published_banzuke", "202701", "Makuuchi")
    del banzuke["east"][0]["wins"]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=banzuke, request=request)

    with _client(tmp_path, handler, today=date(2026, 12, 20)) as client:
        with pytest.raises(RuntimeError, match="win/loss fields"):
            client.fetch_upcoming()


def test_upcoming_parser_accepts_optional_explicit_basho_id() -> None:
    args = fetch_api.build_parser().parse_args(["--upcoming", "202701"])
    assert args.upcoming == "202701"


def test_explicit_upcoming_id_bypasses_calendar_selection(tmp_path, capsys) -> None:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        division = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(
            200,
            json=_banzuke_fixture("published_banzuke", "202609", division),
            request=request,
        )

    with _client(tmp_path, handler, today=date(2027, 1, 5)) as client:
        selected, published = client.fetch_upcoming(basho_id="202609")

    assert selected == "202609"
    assert published
    assert all("/202609/" in path for path in requested)
    assert "explicitly requested" in capsys.readouterr().out


def test_empty_lists_are_not_treated_as_unpublished_banzuke(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_fixture("empty_banzuke"), request=request)

    with _client(tmp_path, handler) as client:
        with pytest.raises(RuntimeError, match="Unrecognized banzuke"):
            client.fetch_banzuke("202701", "Makuuchi", status="upcoming")


def test_complete_basho_fetches_day_16_and_measurements(tmp_path) -> None:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path + "?" + request.url.query.decode())
        if request.url.path.endswith("/202609"):
            return httpx.Response(
                200,
                json=_fixture("complete_metadata"),
                request=request,
            )
        if "/banzuke/" in request.url.path:
            division = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json=_banzuke_fixture("published_banzuke", "202609", division),
                request=request,
            )
        if "/torikumi/" in request.url.path:
            if request.url.path.endswith("/16"):
                return httpx.Response(
                    200,
                    json=_fixture("torikumi_day_16"),
                    request=request,
                )
            return httpx.Response(
                200,
                json=_fixture("empty_torikumi"),
                request=request,
            )
        return httpx.Response(
            200,
            json=_fixture("measurements_page"),
            request=request,
        )

    with _client(tmp_path, handler, today=date(2026, 10, 5)) as client:
        status = client.fetch_basho("202609")

    assert status == "complete"
    assert any("/torikumi/Makuuchi/16" in url for url in requested)
    assert any("/torikumi/Juryo/16" in url for url in requested)
    assert any(url.startswith("/api/measurements?bashoId=202609") for url in requested)
