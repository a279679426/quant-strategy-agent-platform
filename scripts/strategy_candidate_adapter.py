"""Lossless envelope compatibility; never create or tune strategy parameters."""
def unwrap_candidate(candidate, allowed_keys):
    if not isinstance(candidate, dict):
        raise ValueError("Candidate must be an object")
    if "params" in candidate:
        if not isinstance(candidate["params"], dict):
            raise ValueError("params must be an object")
        if set(candidate) & set(allowed_keys):
            raise ValueError("Ambiguous nested and flat parameter fields")
        if set(candidate) - {"params", "rationale"}:
            raise ValueError("Unknown candidate envelope fields")
        result = dict(candidate["params"])
    else:
        result = dict(candidate)
    if not result or not (set(result) & set(allowed_keys)):
        raise ValueError("Candidate contains no recognized parameter")
    if set(result) - set(allowed_keys):
        raise ValueError("Unknown parameter fields")
    return result
