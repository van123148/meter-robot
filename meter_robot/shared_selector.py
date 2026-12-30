"""Directional eligibility of instrument selectors, separate from mode reading."""


def conflicting_legend(label, proof):
    """Reject a competing second indication, preserving a verified DC bar."""
    ctx = proof.get("word_context")
    if not ctx or ctx["dc_symbol"] or label.get("units") == "°C":
        return False
    weak_single = (
        label["units"] in ("A", "V", "Ω")
        and label["units_alternative"] == "other"
        and label["units_confidence"] < 0.97
    )
    if ctx["edge"] < 0.96:
        return False
    # One crop touching another range is common. Require disagreement in
    # the centred view too: either a joint legend, or uncertain local letters.
    if ctx["wide"] > 0.70 and label["units_confidence"] < 0.975:
        return True
    return weak_single and (proof.get("local_word") or {}).get("score", 1.0) < 0.98
