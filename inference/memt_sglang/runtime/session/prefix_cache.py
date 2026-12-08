"""Worker-issued prefix namespaces tied to immutable published content."""

import hashlib
import json


def cache_identity(sessions, rid):
    prepared = sessions.requests[rid]
    if prepared.request.operation != "query":
        return None
    state = sessions.states.resolve(prepared.state_handle)
    origin = state.content_origin or (state.handle.state_id, state.content_version)
    return {
        "origin": list(origin),
        "memory_read": sessions.memory_read[prepared.request.session],
    }


def cache_namespace(epoch, rank, identity, *, write_nonce=None, owner=None):
    if write_nonce is not None:
        return "memt-write:" + epoch + ":" + write_nonce
    if (
        not isinstance(identity, dict)
        or set(identity) != {"origin", "memory_read"}
        or type(identity["memory_read"]) is not bool
        or not isinstance(identity["origin"], (tuple, list))
        or len(identity["origin"]) != 2
        or any(type(n) is not int or n < 0 for n in identity["origin"])
    ):
        raise ValueError("Invalid worker prefix-cache identity")
    content = [epoch, rank, identity]
    if owner is not None:
        if not isinstance(owner, str) or not owner:
            raise ValueError("Invalid authenticated cache owner")
        content.append(owner)
    payload = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return "memt-query:" + hashlib.sha256(payload.encode()).hexdigest()
