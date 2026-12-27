"""Fast tests that need no downloads. Run with: pytest"""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from hiddenquakes import catalog, stations
from hiddenquakes.associate import Associator, scramble
from hiddenquakes.live import merge, to_check, was_checked
from hiddenquakes.magnitude import MagnitudeModel
from hiddenquakes.picker import Picks
from hiddenquakes.quality import QualityModel, choose_threshold, false_alarm_rate
from hiddenquakes.stations import Station
from hiddenquakes.traveltime import default, solve


@pytest.fixture(scope="module")
def network():
    rng = np.random.default_rng(3)
    return [
        Station("XX", f"S{i:02d}", "", "HH", 19.0 + rng.uniform(0, 0.9), -155.9 + rng.uniform(0, 0.9), 500, 1e9, 3)
        for i in range(20)
    ]


@pytest.fixture(scope="module")
def assoc(network):
    return Associator(network)


def quake_picks(A, x, y, z, t, rng, n=12, noise=0.08):
    d = np.hypot(A.sx - x, A.sy - y)
    return [
        (t + float(A.tt.time(d[s], z, ph)) + rng.normal(0, noise), int(s), ph, 0.8)
        for s in np.argsort(d)[:n]
        for ph in (False, True)
    ]


def test_travel_time_matches_exact_answer_in_uniform_rock():
    t = solve(np.full((80, 60), 5.0), 0.5)
    i, j = np.meshgrid(np.arange(80), np.arange(60), indexing="ij")
    exact = np.hypot(i, j) * 0.5 / 5.0
    assert np.abs(t - exact).max() < 0.12


def test_waves_take_longer_from_farther_away():
    tt = default()
    assert np.all(np.diff(tt.p(np.arange(1, 150), 10.0)) > 0)
    assert tt.time(30, 10, True) > tt.time(30, 10, False)


def test_finds_and_locates_a_quake_hidden_in_noise(assoc):
    rng = np.random.default_rng(5)
    rows = quake_picks(assoc, 3, -8, 12, 1000.0, rng)
    rows += [(rng.uniform(900, 1300), int(rng.integers(20)), bool(rng.integers(2)), 0.4) for _ in range(60)]
    ev = min(assoc.run(Picks.build(rows)), key=lambda e: abs(e.time - 1000))
    assert abs(ev.time - 1000) < 0.5
    assert np.hypot(ev.x - 3, ev.y + 8) < 2.5
    assert abs(ev.depth - 12) < 4


def test_separates_two_quakes_twelve_seconds_apart(assoc):
    rng = np.random.default_rng(6)
    rows = quake_picks(assoc, -15, 10, 8, 500.0, rng) + quake_picks(assoc, 20, -15, 20, 512.0, rng)
    times = [e.time for e in assoc.run(Picks.build(rows))]
    assert len(times) == 2
    assert times == pytest.approx([500, 512], abs=0.6)


def test_echoes_after_a_strong_quake_do_not_become_a_second_quake(assoc):
    rng = np.random.default_rng(7)
    rows = quake_picks(assoc, 0, 0, 10, 100.0, rng, n=20)
    rows += [(t + rng.uniform(1.0, 3.5), s, bool(rng.integers(2)), 0.3) for t, s, is_s, _ in rows if is_s]
    assert len(assoc.run(Picks.build(rows))) == 1


@pytest.mark.parametrize("beyond", [30, 60])
def test_a_quake_far_out_at_sea_is_not_placed_on_the_island(assoc, beyond):
    rng = np.random.default_rng(11)
    west = assoc.bounds[0] - beyond
    rows = quake_picks(assoc, west, -40, 10, 200.0, rng, n=20)
    assert assoc.run(Picks.build(rows)) == []


def test_an_island_quake_survives_a_quake_at_sea_soon_after(assoc):
    rng = np.random.default_rng(12)
    rows = quake_picks(assoc, 5, 5, 10, 140.0, rng, n=14)
    rows += quake_picks(assoc, assoc.bounds[0] - 60, -40, 10, 200.0, rng, n=20)
    assert [e.time for e in assoc.run(Picks.build(rows))] == pytest.approx([140], abs=0.6)


def test_scrambling_destroys_quakes_but_keeps_every_arrival(assoc):
    rng = np.random.default_rng(8)
    p = Picks.build(quake_picks(assoc, 0, 0, 10, 1500.0, rng))
    s = scramble(p, 0, 3600, rng)
    assert len(assoc.run(p)) == 1 and assoc.run(s) == []
    assert np.array_equal(np.bincount(p.station), np.bincount(s.station))
    # The delay between P and S at one station is part of that station's behaviour.
    gap = lambda q: np.ptp(q.time[q.station == p.station[0]])  # noqa: E731
    assert gap(p) == pytest.approx(gap(s))


def test_no_arrivals_means_no_quakes(assoc):
    assert assoc.run(Picks.build([])) == []


def test_magnitude_model_recovers_known_values():
    rng = np.random.default_rng(9)
    station = rng.normal(0, 0.2, 10)
    obs, mags = [], []
    for _ in range(80):
        m, heard = rng.uniform(0.5, 3), rng.choice(10, 6, replace=False)
        r = rng.uniform(5, 60, 6)
        amp = m - (1.6 * np.log10(r) + 3 + station[heard]) + rng.normal(0, 0.05, 6)
        obs.append(list(zip(heard, amp, r, strict=True)))
        mags.append(m)
    model = MagnitudeModel.fit(obs[:60], mags[:60], 10)
    assert np.abs([model.predict(o) - m for o, m in zip(obs[60:], mags[60:], strict=True)]).max() < 0.2
    assert model.predict(obs[0][:1]) is None


def test_false_alarm_rate_and_threshold():
    real, fake = [0.9] * 90 + [0.2] * 10, [0.2] * 100
    assert false_alarm_rate(real, fake, copies=10, cutoff=0.1) == pytest.approx(0.1)
    cut = choose_threshold(real, fake, copies=10, target=0.05)
    assert 0.2 < cut <= 0.9


def test_quality_model_prefers_well_supported_quakes():
    def f(n, hit):
        return {
            "picks": n,
            "stations": n - 1,
            "pairs": n // 3,
            "hit_rate": hit,
            "rms": 0.2,
            "mean_prob": 0.5,
            "gap": 120,
            "nearest_km": 5,
        }

    q = QualityModel.fit([f(n, 0.9) for n in range(10, 30)], [f(n, 0.4) for n in range(5, 9)] * 5)
    assert q.score(f(20, 0.9)) > 0.9 > 0.3 > q.score(f(5, 0.4))


def test_station_choice_prefers_three_components_and_spreads_out():
    row = "XX|{}||{}|19.{}|-155.{}|100|0|0|0|x|1000|1|M/S|100|2020|"
    text = "\n".join(
        [row.format("A", c, 10, 10) for c in ("HHZ", "HHN", "HHE", "EHZ")]
        + [row.format("B", "EHZ", 11, 10), row.format("C", "HHZ", 90, 90)]
    )
    got = stations.parse(text)
    assert [(s.sta, s.band, s.components) for s in got] == [("A", "HH", 3), ("B", "EH", 1), ("C", "HH", 1)]
    assert "C" in {s.sta for s in stations.spread_out(got, 2)}


def test_catalog_parser_skips_incomplete_rows():
    q = catalog.parse(
        "#head\nid1|2026-01-02T03:04:05.5|19.1|-155.2|7|hv|hv|hv|id1|ml|2.1|hv|Pahala\n"
        "id2|2026-01-02|1|2|3|a|b|c|d|e||f|g"
    )
    assert len(q) == 1 and q[0].mag == 2.1
    assert q[0].time == datetime(2026, 1, 2, 3, 4, 5, 500000, UTC).timestamp()


def test_merge_keeps_first_seen_and_drops_repeats_and_old_quakes():
    now = datetime(2026, 1, 20, tzinfo=UTC)

    def q(hours, second=0):
        return {"time": (now - timedelta(hours=hours, seconds=second)).isoformat(), "n": hours}

    old = [{**q(5), "first_seen": "earlier"}, {**q(24 * 15), "first_seen": "long ago"}]
    out = merge(old, [q(5, 2), q(1)], now)
    assert [x["n"] for x in out] == [5, 1]
    assert out[0]["first_seen"] == "earlier" and out[1]["first_seen"].startswith("2026-01-20")


def test_late_or_failed_runs_leave_no_gap():
    end = datetime(2026, 1, 20, 11, 0)
    def hour(text):  # one processed hour that ends at this time
        return [(datetime.fromisoformat(text) - timedelta(seconds=3690)).isoformat() + "+00:00", 3690]
    def all_checked(covered, first):
        done = covered + [[s.isoformat() + "+00:00", length] for s, length in to_check(covered, end)]
        t0 = datetime.fromisoformat(first + "+00:00").timestamp()
        last = end.replace(tzinfo=UTC).timestamp() - 45
        return all(was_checked(t, done) for t in np.arange(t0, last, 5))

    assert len(to_check([], end)) == 1
    assert len(to_check([hour("2026-01-20T10:00:00")], end)) == 1
    assert len(to_check([hour("2026-01-20T10:58:00")], end)) == 1  # two runs close together
    late = [hour("2026-01-20T04:00:00")]
    assert len(to_check(late, end)) == 7 and all_checked(late, "2026-01-20T03:00:00")
    slightly_late = [hour("2026-01-20T09:57:00")]
    assert len(to_check(slightly_late, end)) == 2 and all_checked(slightly_late, "2026-01-20T09:00:00")
    # The hour from 07:00 to 08:00 failed earlier: go back for it.
    failed = [hour(f"2026-01-20T{h}:00:00") for h in ("06", "07", "09", "10")]
    assert len(to_check(failed, end)) == 2 and all_checked(failed, "2026-01-20T05:00:00")
    # After a very long break, take the last three days and no more.
    assert len(to_check([hour("2025-12-01T00:00:00")], end)) == 72
    assert all(length >= 3600 for c in (late, slightly_late, failed) for _, length in to_check(c, end))


def test_only_checked_times_can_be_missed():
    covered = [["2026-12-27T07:58:30.000+00:00", 3690]]  # until 09:00:00
    at = lambda text: datetime.fromisoformat(text + "+00:00").timestamp()  # noqa: E731
    assert was_checked(at("2026-12-27T08:30:00"), covered)
    assert not was_checked(at("2026-12-27T09:22:25"), covered)  # after the last hour we processed
    assert not was_checked(at("2026-12-27T07:00:00"), covered)  # an hour that was skipped


def test_redoing_an_hour_removes_quakes_that_are_no_longer_found():
    now = datetime(2026, 12, 27, 12, tzinfo=UTC)
    q = lambda clock: {"id": clock, "time": f"2026-12-27T{clock}.000+00:00"}  # noqa: E731
    old = [q("07:30:00"), q("08:10:00"), q("08:40:00")]
    redone = [["2026-12-27T07:58:30.000+00:00", 3690]]
    left = [e["id"] for e in merge(old, [q("08:10:01")], now, redone)]
    assert left == ["07:30:00", "08:10:00"]  # untouched hour, found again; the last one is gone
