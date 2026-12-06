"""Static graph buffer ownership and generation-checked per-replay bindings."""


class GraphPoolOwners:
    def __init__(self):
        self.layers = {}

    def retain(self, layer, tensor):
        owner = self.layers.setdefault(layer, (tensor, tensor.data_ptr()))
        if owner[0] is not tensor or owner[1] != tensor.data_ptr():
            raise RuntimeError("Captured memory pool storage changed")

    def validate(self, runtime):
        for layer in self.layers:
            self.retain(layer, runtime.pool.storage[layer])


def replay_bindings(runtime):
    lease = runtime._residency_lease
    if runtime.plan is None:
        raise RuntimeError("Memory graph requires an active step")
    if not runtime.plan.samples:
        return {}
    if lease is None or (runtime.residency.dynamic and not lease.graph):
        raise RuntimeError("Dynamic graph replay requires a read-only graph lease")
    runtime.residency.pins.validate_active(lease)
    bindings = {}
    for state in lease.states:
        if state.write:
            raise RuntimeError("Graph replay cannot bind a writable candidate")
        runtime.pool.validate_slot(state.physical)
        bindings[state.handle] = state
    return bindings
