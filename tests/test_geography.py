"""The map builder: projection, paths and the things a viewer needs to read it."""

from __future__ import annotations

import numpy as np

from arbofit import dashboard


def square(lon0, lat0, size=1.0):
    return [[(lon0, lat0), (lon0 + size, lat0), (lon0 + size, lat0 + size), (lon0, lat0 + size), (lon0, lat0)]]


def test_the_projection_preserves_area():
    """Two one-degree cells, one five degrees further north, keep their true area ratio.

    A degree of longitude shortens towards the pole, so the northern cell really is smaller on
    the sphere; an equal-area projection must reproduce that ratio and not the 1:1 that plotting
    raw degrees would give. A choropleth is read by area as well as by colour, which is why this
    is worth a test rather than a comment.
    """
    feats = {"south": square(-84, 25), "north": square(-84, 30)}
    g = dashboard.geography(feats, [{"id": "v", "label": "v", "values": {"south": 1, "north": 2}}])

    def drawn(path):
        pts = [tuple(map(float, q.split(","))) for q in path.lstrip("M").rstrip("Z").split("L")]
        x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2

    def spherical(lat0):
        return np.sin(np.radians(lat0 + 1)) - np.sin(np.radians(lat0))

    drawn_ratio = drawn(g["paths"]["north"]) / drawn(g["paths"]["south"])
    true_ratio = spherical(30) / spherical(25)
    assert abs(drawn_ratio - true_ratio) < 0.01
    assert drawn_ratio < 1  # the northern cell is the smaller one

    # And the plate carree answer, which this is guarding against, is 1.0.
    assert abs(true_ratio - 1.0) > 0.02


def test_the_payload_carries_what_the_page_needs():
    feats = {"a": square(-82, 27), "b": square(-81, 27)}
    g = dashboard.geography(
        feats,
        [{"id": "cases", "label": "Cases", "values": {"a": 10, "b": 0}, "unit": "cases"}],
        names={"a": "Alpha", "b": "Beta"},
        outline={"keys": ["a"], "label": "cluster"},
        facts={"a": {"residents": "1,000"}},
        note="a note",
    )
    assert set(g["paths"]) == {"a", "b"}
    assert g["paths"]["a"].startswith("M") and g["paths"]["a"].endswith("Z")
    assert g["height"] > 0 and g["width"] > 0
    assert g["names"]["a"] == "Alpha"
    assert g["outline"]["keys"] == ["a"]
    assert g["scale_bar"]["px"] < g["width"] * 0.25
    assert g["note"] == "a note"


def test_a_unit_with_no_value_is_still_drawn():
    """A county that reported nothing must keep its boundary; dropping it leaves a hole in the
    map that reads as missing data rather than as a zero."""
    feats = {"a": square(-82, 27), "b": square(-81, 27)}
    g = dashboard.geography(feats, [{"id": "v", "label": "v", "values": {"a": 3}}])
    assert "b" in g["paths"]
