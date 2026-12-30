"""Link only physically present units. A caption and a unit have distinct roles."""

from . import row_letters as ink
from .instrument_scene import same
from .measurement_units import UNIT_QUANTITY
import math


def position(row, word):
    # Classify the location with respect to the digit line that is being read.
    x, y = ink.inside(row, ink.point(word["rect"]) * row["wh"])
    half = row["aspect"] * 0.5
    side = abs(x) - half
    if -0.345 < side < 1.28 and abs(y) < 0.736:
        return "right" if x > 0 else "left", float(abs(side - 0.28) * 0.49 + 0.69 * abs(y))
    if 0.538 < abs(y) < 1.38 and abs(x) < half + 0.22:
        return "legend", float(0.46 + 0.47 * abs(abs(y) - 0.84) + 0.144 * abs(x))
    if word["code"] in ("%", "°C", "°F") and -1.75 < side < 1.05 and 0.21 < abs(y) < 1.18 and abs(x) < 3.65:
        return "legend", float(0.75 + 0.11 * abs(x))
    return None, None


def belongs(row, others, word):
    side, score = position(row, word)
    if not side:
        return
    for z in others:
        if z is row or not z["approved"] or same(row["box"], z["box"]):
            continue
        if z["dir"] @ row["dir"] < 0.78:
            continue
        other, cost = position(z, word)
        if (
            other
            and cost < score - 0.137
            and any(
                u["code"] == word["code"] and same(word["rect"], u["rect"]) and u["n"] >= 3
                for u in z.get("halo", ())
            )
        ):
            return
    return side


def state(row, others):
    if row["role"]:
        return
    choices = []
    for o in row.get("halo", []):
        if not (
            o["kind"] == "state"
            and o["code"] in ("PV", "SV", "SET", "MAX", "MIN", "AVG", "HOLD")
            and o["n"] >= 3
            and o["high"] >= 2
            and o["share"] > 0.75
            and o["prob"] > 0.879
            and o.get("local") == o["code"]
            and o.get("verified", 0) >= 5
            and abs(o["dy"]) < 0.65
        ):
            continue
        if belongs(row, others, o) not in ("right", "left"):
            continue
        choices.append(o)
    if len(choices) == 1:
        row.update(role=choices[0]["code"], role_bbox=choices[0]["rect"])


def power(row, others, unit):
    """Older word classifiers lack µW. A matching voltage and current on
    a power meter can corroborate the tiny W. Do not infer a missing prefix."""
    if unit["code"] != "µW" or unit["high"] < 3 or unit["prob"] < 0.968:
        return False
    if unit.get("local") not in ("µV", "µW", "W") or unit.get("verified", 0) < 3:
        return False
    values = []
    for z in others:
        if row is z or row["dir"] @ z["dir"] < 0.96 or not z["agree"] or z.get("role"):
            continue
        m = z.get("unit") or {}
        if m.get("code") not in ("V", "mV", "A", "mA", "µA"):
            continue
        x, y = ink.inside(row, z["center"])
        if abs(x) > 0.64 or not 0.82 < abs(y) < 4.18 or not 0.68 < z["h"] / row["h"] < 1.37:
            continue
        factor = {"µ": 1e-6, "m": 0.001}.get(m["code"][0], 1.0)
        values.append((m["code"][-1], float(z["text"]) * factor))
    if len(values) != 2 or {q[0] for q in values} != {"V", "A"}:
        return False
    predicted = values[0][1] * values[1][1] * 1e6
    return abs(predicted) > 0.01 and math.isclose(abs(predicted), abs(float(row["text"])), rel_tol=0.012)


def assign(row, others):
    state(row, others)
    if row["present"] < 0.72:
        return
    if row["grade"] < 2 and not (
        row["basis"] == "line_margin"
        and row["present"] > 0.88
        and (row.get("photo") or {}).get("text") == row["text"]
    ):
        return
    confirmed = []
    for x in row.get("halo", ()):
        code = x["code"]
        if x["kind"] != "unit" or x["n"] < 3 or x["share"] < 0.73:
            continue
        if code not in UNIT_QUANTITY:
            continue
        loc = belongs(row, others, x)
        if not loc:
            continue
        if x["height"] < 0.11 or x["height"] > 1.21:
            continue
        if x["width"] < 0.079 or x["width"] > 2.25:
            continue
        observed = x.get("local") == code and x.get("verified", 0) >= 3
        other = x.get("word") == code and x.get("glyph_prob", 0) > 0.86
        primary = x["prob"] > 0.913 and x["n"] >= 4 and x["high"] >= 3 and x["heat"] > 0.56
        match = any(l["code"] == code and l["clear"] and same(l["rect"], x["rect"]) for l in row["letters"])
        why = "localized_row_caption"
        if code == "µW" and loc == "right" and power(row, others, x):
            why = "visible_power_suffix_and_vi_check"
        elif (
            x.get("local") in UNIT_QUANTITY
            and x.get("local") != code
            and loc == "right"
            and x["verified"] >= 6
            and x["n"] >= 3
            and UNIT_QUANTITY[x["local"]] == UNIT_QUANTITY[code]
            and x["prob"] < 0.74
            and row["agree"]
            and row["present"] > 0.876
            and (row.get("photo") or {}).get("unit_votes", {}).get(x["local"], 0) >= 3
        ):
            code = x["local"]
            x = dict(x, code=code)
            why = "word_and_suffix_within_quantity"
        elif not (
            observed
            and primary
            or observed
            and other
            and x["n"] >= 4
            and x["prob"] > 0.916
            and (
                x["high"]
                or x["heat"] > 0.42
                and match
                or x["verified"] >= 8
                and x["glyph_prob"] > 0.98
                and loc == "right"
            )
            or primary
            and match
            and x["high"] >= 4
            and x["n"] == 5
        ):
            continue
        if row["grade"] < 2 and (row.get("photo") or {}).get("unit_votes", {}).get(code, 0) < 8:
            continue
        if loc == "left" and code not in ("°C", "°F", "%") and not match:
            continue
        if loc == "legend" and code not in ("°C", "°F", "V", "A", "%", "mA", "kW", "kWh") and not match:
            continue
        if code in ("A", "V", "W", "F", "Ω", "Hz") and (
            any(
                m["code"] in ("µ", "m", "k", "M", "n") and m["n"] >= 2 and m["right"]
                for m in row["letters"]
            )
            or any(
                v["code"].endswith(code)
                and v["code"] != code
                and v["n"] >= 2
                and same(x["rect"], v["rect"])
                for v in row["letters"] + row["marks"]
            )
        ):
            continue
        if code in ("A", "V", "W", "F", "Ω", "Hz") and any(
            p != code and p.endswith(code) and n >= 4
            for p, n in (row["e"].get("read") or {}).get("unit_votes", {}).items()
        ):
            continue
        confirmed.append(
            dict(x, source=why, rank=4 if primary else 3, clear=x["high"], power=x["verified"])
        )
    if len({v["code"] for v in confirmed}) != 1:
        return
    mark = confirmed[0]
    if row["unit"]:
        if mark["code"] == row["unit"]["code"]:
            return
        if not (
            mark["source"] == "visible_power_suffix_and_vi_check"
            and same(mark["rect"], row["unit"]["rect"])
        ):
            return
    row["unit"] = mark
